# ADR 0003: Sessions are the unit of research; run the grid once

- Status: accepted
- Context: walk-forward selection over 81 configurations and 5 fill models, 6 folds,
  plus CSCV with 252 splits, would mean thousands of backtests if each fold re-ran them.
- Decision: every strategy is flat at the close, so sessions are independent. Each
  (configuration, fill model) is backtested once over the full sample, producing a
  session P&L vector and a trade table. Folds, CSCV splits and bootstrap resamples are
  slices of those matrices. Signals are computed once per configuration and reused across
  fill models. Bootstrap intervals resample whole sessions, keeping the dependence
  between trades of the same day.
- Consequences: the full study runs in about two and a half minutes on a laptop. The
  design relies on the flat-at-close rule; a strategy that holds overnight would need
  per-fold re-runs and returns stitched within each contract across rolls.
