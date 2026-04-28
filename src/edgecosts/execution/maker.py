"""Passive (maker) execution with queue position, cancels, timeouts and adverse selection.

An order joins the back of the queue at the near touch (buy at the bid, sell
at the ask), so the displayed size at that moment is the queue ahead of it.
On later bars:

* if prices trade *through* the order's price, the queue ahead is gone and the
  bar's aggressive volume on our side reaches the order;
* if they trade *at* it, a share of that bar's aggressive volume on our side
  (``touch_volume_share``) consumes the queue ahead, then our order;
* the order fills once the volume that reached it covers its size, so big
  orders need more volume (capacity is not free);
* orders ahead of us also cancel at ``queue_cancel_rate`` per bar;
* if the touch moves away, the order is cancelled and re-joined at the new
  touch at the back of the queue (``reprice``), keeping its original clock;
* after ``timeout_bars`` an entry is cancelled (and not retried until the
  target changes) while an exit crosses the spread (``exit_timeout_action``);
* the last bar of each session cancels everything and flattens as a taker.

Adverse selection is not a fudge factor: it comes out of the data. A resting
bid fills exactly when sellers push the price down to and through it, and
in this market selling pressure persists, so passive fills are followed by
moves against the position more often than not.

Fills are recorded only once the whole order has traded (no partial fills).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from edgecosts.execution.base import Fills, FillStats, FloatArray, MarketView, effective_target


@dataclass
class _Order:
    """Working order state; mutable, private to one simulation run."""

    side: int
    qty: float
    price: float
    ahead: float
    born: int
    placed: int
    is_exit: bool
    progress: float = 0.0


@dataclass(frozen=True)
class MakerFill:
    fee_per_contract: float
    impact_coef_ticks: float = 0.5
    touch_volume_share: float = 0.35
    queue_cancel_rate: float = 0.05
    timeout_bars: int = 30
    reprice: bool = True
    exit_timeout_action: Literal["cross", "cancel"] = "cross"

    @property
    def name(self) -> str:
        return "maker"

    @property
    def rests_orders(self) -> bool:
        return True

    def fill(self, market: MarketView, target: FloatArray) -> Fills:
        return _MakerSimulation(self, market, effective_target(market, target)).run()


class _MakerSimulation:
    """Event loop over bars. Skips stretches where nothing can happen."""

    def __init__(self, spec: MakerFill, market: MarketView, target: FloatArray) -> None:
        self.spec, self.market, self.target = spec, market, target
        n = len(market)
        self.qty = np.zeros(n)
        self.price = np.full(n, np.nan)
        self.fee = np.zeros(n)
        self.passive = np.zeros(n, dtype=bool)
        self.pos = 0.0
        self.order: _Order | None = None
        self.skip: float | None = None
        self.counts = dict.fromkeys(FillStats.__dataclass_fields__, 0)
        self.low, self.high = market.low.tolist(), market.high.tolist()
        self.bid, self.ask = market.bid.tolist(), market.ask.tolist()
        self.bid_size, self.ask_size = market.bid_size.tolist(), market.ask_size.tolist()
        self.buy_vol, self.sell_vol = market.buy_volume.tolist(), market.sell_volume.tolist()
        self.tgt = target.tolist()
        self.end = market.session_end.tolist()

    def run(self) -> Fills:
        changes = np.flatnonzero(np.diff(self.target, prepend=np.nan) != 0)
        wake = np.union1d(changes, np.flatnonzero(self.market.session_end))
        i, n = 0, len(self.market)
        while i < n:
            if self._idle(i):
                nxt = int(np.searchsorted(wake, i, side="right"))
                if nxt >= wake.shape[0]:
                    break
                i = int(wake[nxt])
                continue
            self._step(i)
            i += 1
        return Fills(self.qty, self.price, self.fee, self.passive, FillStats(**self.counts))

    def _idle(self, i: int) -> bool:
        if self.order is not None or self.end[i]:
            return False
        return bool(self.pos == self.tgt[i] or self.tgt[i] == self.skip)

    def _step(self, i: int) -> None:
        if self.end[i]:
            self._end_of_session(i)
            return
        if self.order is not None and self.order.placed < i:
            self._progress(i)
        self._reconcile(i)

    def _record(self, i: int, qty: float, price: float, passive: bool) -> None:
        self.qty[i], self.price[i], self.passive[i] = qty, price, passive
        self.fee[i] = abs(qty) * self.spec.fee_per_contract
        self.pos += qty
        self.counts["fills"] += 1
        self.counts["passive_fills"] += int(passive)

    def _take(self, i: int, qty: float) -> None:
        """Marketable order on bar ``i``: same pricing rule as ``taker_price``."""
        depth = self.ask_size[i] if qty > 0 else self.bid_size[i]
        impact = (
            self.spec.impact_coef_ticks
            * self.market.tick_size
            * math.sqrt(abs(qty) / max(depth, 1.0))
        )
        price = self.ask[i] + impact if qty > 0 else self.bid[i] - impact
        self._record(i, qty, price, passive=False)

    def _end_of_session(self, i: int) -> None:
        if self.order is not None:
            self.counts["cancels"] += 1
            self.order = None
        if self.pos != 0:
            self.counts["forced_flatten"] += 1
            self._take(i, -self.pos)
        self.skip = None

    def _progress(self, i: int) -> None:
        order = self.order
        assert order is not None
        if self._check_fill(order, i):
            self.order = None
            self._record(i, order.side * order.qty, order.price, passive=True)
        elif i - order.born >= self.spec.timeout_bars:
            self._timeout(order, i)
        elif self.spec.reprice and self._moved_away(order, i):
            self.counts["cancels"] += 1
            self.order = self._new_order(i, order.side, order.qty, order.is_exit, born=order.born)

    def _timeout(self, order: _Order, i: int) -> None:
        self.counts["timeouts"] += 1
        self.order = None
        if order.is_exit and self.spec.exit_timeout_action == "cross":
            signed = order.side * order.qty
            reduce = -self.pos if abs(signed) > abs(self.pos) else signed
            self.counts["crossed"] += 1
            self._take(i, reduce)
            return
        self.counts["cancels"] += 1
        if not order.is_exit:
            self.skip = self.tgt[i]

    def _check_fill(self, order: _Order, i: int) -> bool:
        """Advance the order through the queue with bar ``i``'s prints; True once fully filled.

        A print *through* our price means every order ahead of us at that price is gone,
        and the bar's whole aggressive volume on our side passed our level. A print *at*
        our price gives us ``touch_volume_share`` of it, after the queue ahead. Either
        way the order fills only when enough volume has reached it, so a large order
        needs more than one lucky print (no free capacity).
        """
        if order.side > 0:
            extreme, aggressive = self.low[i], self.sell_vol[i]
            through = extreme < order.price
        else:
            extreme, aggressive = self.high[i], self.buy_vol[i]
            through = extreme > order.price
        if through:
            order.ahead = 0.0
            traded = float(aggressive)
        elif extreme == order.price:
            order.ahead *= 1.0 - self.spec.queue_cancel_rate
            traded = self.spec.touch_volume_share * aggressive
        else:
            order.ahead *= 1.0 - self.spec.queue_cancel_rate
            traded = 0.0
        reach = traded - order.ahead
        order.ahead = max(order.ahead - traded, 0.0)
        if reach > 0:
            order.progress += reach
        return order.progress >= order.qty

    def _moved_away(self, order: _Order, i: int) -> bool:
        if order.side > 0:
            return bool(self.bid[i] > order.price)
        return bool(self.ask[i] < order.price)

    def _new_order(self, i: int, side: int, qty: float, is_exit: bool, born: int) -> _Order:
        price = self.bid[i] if side > 0 else self.ask[i]
        ahead = self.bid_size[i] if side > 0 else self.ask_size[i]
        return _Order(side, qty, price, float(ahead), born=born, placed=i, is_exit=is_exit)

    def _reconcile(self, i: int) -> None:
        desired = self.tgt[i] - self.pos
        if self.order is not None:
            if self.order.side * self.order.qty == desired:
                return
            self.counts["cancels"] += 1
            self.order = None
        if desired == 0:
            return
        if self.skip is not None:
            if self.tgt[i] == self.skip:
                return
            self.skip = None
        is_exit = abs(self.tgt[i]) < abs(self.pos) or self.tgt[i] * self.pos < 0
        self.counts["orders"] += 1
        self.order = self._new_order(i, 1 if desired > 0 else -1, abs(desired), is_exit, born=i)
