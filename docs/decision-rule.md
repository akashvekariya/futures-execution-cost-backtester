# Pre-registered decision rule

This file was committed **before any strategy code existed and before any
backtest was run**. Its commit precedes every strategy, backtest and result
commit in `git log`, which anyone can check with:

```bash
git log --format='%h %ad %s' --date=iso -- docs/decision-rule.md src/edgecosts/strategies
```

`edgecosts report` parses the YAML block at the bottom of this file and applies
it mechanically. The thresholds live here, in one place, so they cannot drift
quietly into the code after the results are known.

## What is fixed in advance

- **Data.** `configs/default.yaml` as committed alongside this file, seed 7,
  500 sessions of 10-second bars. Seed shopping is a form of overfitting too,
  so the seed is pinned here.
- **Hypotheses and grids.** Three strategies, each with a 3 x 3 x 3 parameter
  grid listed in `configs/default.yaml`: 81 configurations in total.
- **Execution style.** Each strategy declares how it would really trade:
  `ofi_momentum` and `opening_range_breakout` cross the spread (taker),
  `vwap_reversion` rests passive orders (maker). The *primary* model for a
  strategy is its declared style with 50 ms latency, one contract per order.
- **Unit of observation.** Strategies are flat at every close, so sessions are
  independent. The session P&L of one contract is the return series used for
  Sharpe ratios, folds and the bootstrap.

## Fill models evaluated for every configuration

| label | meaning |
| --- | --- |
| naive | fill at the signal bar's mid, no spread, no fees, no latency ("gross") |
| taker | cross the spread at the signal bar, square-root impact, fees |
| taker+latency | taker, order arrives 50 ms later |
| maker | join the queue at the touch, queue/adverse-selection model, fees |
| maker+latency | maker, order arrives 50 ms later |

## Validation protocol

1. **Walk-forward.** 6 expanding folds, at least 150 training sessions, the
   remaining sessions split into 6 contiguous test blocks. Training sessions
   within `purge_sessions` (1) before a test block and within
   `embargo_sessions` (2) after one are dropped.
2. **Selection.** In every fold and for every strategy, pick the configuration
   with the highest training Sharpe. Stitch the test blocks into one
   out-of-sample (OOS) series. This is done twice: under the primary model
   (net) and under the naive model (gross).
3. **Deflated Sharpe Ratio** (Bailey and Lopez de Prado, 2014). For each
   strategy take the best full-sample configuration. `N` = all 81
   configurations in the study, `V[SR]` = variance of their 81 Sharpe ratios,
   `T` = 500 sessions, skewness and kurtosis of the chosen series.
4. **Probability of backtest overfitting** via CSCV (Bailey, Borwein,
   Lopez de Prado and Zhu) on each strategy's 27 configurations under the
   primary model, 10 blocks, with purge and embargo applied at block edges.
5. **Edge per trade** in ticks per contract (1 tick = 1 index point, about
   2 bp), with a 95% session-block bootstrap confidence interval (2000
   resamples, seed 11) on the OOS trades.
6. **Fold hit rate.** Share of the 6 test blocks with positive net P&L.
7. **Stress.** Re-run the walk-forward-selected configurations on their test
   blocks with fees x 1.5 and latency x 2 (100 ms).

## The rule

For each strategy, in this order:

- **KEEP** if all hold under the primary model:
  DSR >= 0.95; lower 95% bound of OOS net edge per trade > 0 ticks;
  PBO <= 0.25; fold hit rate >= 0.6; stressed OOS net edge per trade > 0.
- **REWORK** if not KEEP, but the signal itself is real: lower 95% bound of
  the OOS *gross* edge per trade > 0 ticks and the gross DSR >= 0.95. The
  idea survives; the way it is traded does not.
- **RETIRE** otherwise. There is no convincing evidence of an edge even before
  costs.

## Deviations

Any change to the generator, fill models or validation code made after this
commit that could affect the numbers is listed in `docs/report.md` under
"Deviations from the pre-registration", with the reason.

## Machine-readable rule

```yaml
rule_version: 1
seed: 7
config: configs/default.yaml
primary_latency_ms: 50
order_size: 1
trials: all_configurations
keep:
  min_dsr: 0.95
  min_net_edge_ci_low_ticks: 0.0
  max_pbo: 0.25
  min_fold_hit_rate: 0.6
  stress_fee_multiplier: 1.5
  stress_latency_multiplier: 2.0
  min_stressed_net_edge_ticks: 0.0
rework:
  min_gross_edge_ci_low_ticks: 0.0
  min_gross_dsr: 0.95
```
