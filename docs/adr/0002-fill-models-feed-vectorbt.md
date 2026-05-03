# ADR 0002: Fill models decide, vectorbt accounts

- Status: accepted
- Context: vectorbt's built-in order simulation fills at a given price with optional
  slippage. It has no notion of queues, partial liquidity or latency, and adding those
  through callbacks would hide the execution logic inside the accounting engine.
- Decision: one `FillModel` interface (`fill(market, target) -> Fills`) with naive,
  taker, maker and latency implementations. Fill models return per-bar quantity, price
  and fees. `vbt.Portfolio.from_orders` receives them as `size` (NaN where nothing
  filled), `price` and `fixed_fees`, with prices scaled by the contract multiplier so
  cash P&L is futures P&L. `run_backtest` checks that vectorbt filled every order it
  was handed.
- Consequences: execution logic is plain Python that can be unit- and property-tested
  without vectorbt (taker never beats the touch, maker only fills on prints at or
  through its price, positions equal the sum of fills). vectorbt contributes what it is
  good at: positions, trade records and P&L, fast.
