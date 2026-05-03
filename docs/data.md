# The synthetic market

**All data in this project is synthetic.** It is produced by `edgecosts generate` from
`configs/default.yaml` and a seed; nothing is downloaded and no real market is
represented. The contract `EAX` is fictional: its tick size, multiplier, fees and
calendar were invented for this project.

The same config and seed always produce byte-identical parquet files
(`tests/market/test_generator.py`, `tests/market/test_golden.py`).

## Output tables (`data/market/*.parquet`)

| Table | One row per | Columns |
| --- | --- | --- |
| `bars` | 10 s bar and listed contract | `ts` (bar close), `session_date`, `session`, `bar`, `contract`, `is_active`, `bid`, `ask`, `bid_size`, `ask_size`, `high`, `low`, `last`, `volume`, `buy_volume`, `sell_volume`, `trades` |
| `rolls` | session | `active` and `secondary` contract, their expiries, `secondary_share` of volume |
| `events` | event session | `session`, `release_ts`, `release_bar` (the public calendar) |
| `sessions` | session | `regime`, `has_event` |
| `truth` | 10 s bar | latent `sigma`, `informed_flow`, `imbalance`, `efficient_price`, `jump` |

`manifest.json` records the seed, a fingerprint of the full config and a SHA-256 of
every file. `load_market` refuses data generated from a different config.

`truth` is the state real data never gives you. Tests and notebooks use it to check
that the generator does what it claims; strategies never see it.

## The model, in order

1. **Calendar.** `n_sessions` consecutive weekdays from `start_date`, no holidays.
   Sessions run `open_time`-`close_time` (09:30-16:00) in `bar_seconds` bars (2,340 bars).
2. **Volatility.** Per-bar log-return volatility is the product of
   - a base level from `annual_vol` (with `overnight_var_share` of daily variance
     moved to the overnight gap),
   - the **U-shape** `1 + open_amplitude * exp(-t / open_decay) + close_amplitude * exp(-(T - t) / close_decay)`,
     normalised to mean 1,
   - a **daily regime** from a symmetric Markov chain over `regimes.vol_multipliers`
     (rescaled so the mean variance multiplier is 1) that stays put with
     `stay_probability`,
   - an **intraday log-AR(1)** multiplier with `stoch_vol.half_life_minutes` and
     `stationary_sd` (volatility clustering inside the day),
   - an **event** multiplier that jumps to `events.vol_multiplier` at the release and
     decays with `decay_minutes`.
3. **Order flow and the planted edge** (`flow`). A latent informed flow `f` follows a
   unit-variance AR(1) with `half_life_minutes`. Noise flow `n` is i.i.d. The observed
   aggressor imbalance is `tanh(imbalance_gain * (informed_weight * f + n) / sqrt(informed_weight^2 + 1))`.
   The efficient return is
   `r_t = sigma_t * (kappa * f_{t-1} + zeta * n_t + sqrt(1 - kappa^2 - zeta^2) * eps_t)`
   with `kappa = predictive_strength` and `zeta = noise_flow_impact`. Noise flow moves
   the price in the same bar and is then forgotten; informed flow is persistent and leaks
   into the next bars. That leak is the only edge in the market.
4. **Events** (`events`). Each session has an event with `probability`, released at
   `release_time`. The release bar gets a jump with standard deviation `jump_sd_bps`.
   For `pre_event_minutes` before it, spreads widen by `spread_multiplier` and depth
   thins to `depth_multiplier`; both decay back with `decay_minutes` afterwards.
5. **Contracts and rolls** (`contract`). Quarterly contracts in `expiry_months` expire
   on the `expiry_nth_weekday`-th `expiry_weekday` (third Friday). The active contract
   rolls `roll_days_before_expiry` calendar days before expiry. The next month is listed
   `listing_lead_sessions` sessions before the roll, and the old month trades until
   expiry, so two months overlap around every roll. Each contract's fair price is the
   efficient price times `exp(carry_rate * time_to_expiry)`, so the deferred month
   trades at a premium (the calendar spread). The secondary month gets
   5% to 40% of the volume, one extra tick of spread and a fraction of the depth.
6. **Quotes** (`noise`, `spread`, `depth`). The mid is the fair price plus an AR(1)
   microstructure noise of `mid_noise_ticks` with `persistence`. The spread in ticks is
   `base_ticks * vol_level^vol_elasticity * event multiplier * lognormal(noise_sd)`,
   rounded and clipped to `[1, max_ticks]`. Bid and ask are placed on the tick grid
   around the mid. Displayed size at each touch scales as
   `mean_contracts * vol_level^vol_elasticity` (thinner when volatile) with lognormal
   noise.
7. **Volume** (`volume`). Poisson with mean `mean_per_bar * vol_level^vol_elasticity`
   times lognormal noise and the contract's volume share; split into buyer- and
   seller-initiated volume with a binomial draw at the imbalance; trades counted with
   `mean_trade_size`.
8. **Traded range.** The intra-bar high and low of the mid come from an exact
   Brownian-bridge maximum draw, but the printed range is kept consistent with volume
   and depth: prints span the touch levels seen at the start and end of the bar, and a
   wick beyond them reaches at most `floor(aggressive volume / displayed depth)` extra
   levels. Trading through a price level needs real volume. Without that rule a resting
   order would be filled by free wicks and adverse selection would vanish.

## Default parameters

| Section | Parameter | Default | Meaning |
| --- | --- | --- | --- |
| contract | `tick_size` | 1.0 | index points per tick (about 2 bp at 5000): a large-tick contract |
| contract | `multiplier` | 10 | currency per index point, so a tick is worth 10.00 |
| contract | `fees` | 0.80 + 0.15 + 0.45 | exchange, clearing and broker fee per contract per side (1.40, about 0.14 ticks) |
| contract | `roll_days_before_expiry` | 8 | calendar days |
| contract | `listing_lead_sessions` | 5 | sessions of overlap before the roll |
| session | `bar_seconds` | 10 | 2,340 bars per 6.5-hour session |
| market | `n_sessions` | 500 | about two years, eight rolls |
| market | `initial_price` | 5000 | index points |
| market | `annual_vol` | 0.16 | annualised volatility |
| market | `overnight_var_share` | 0.2 | share of daily variance in the overnight gap |
| market | `carry_rate` | 0.03 | annual carry: the deferred month trades about 37 points higher |
| profile | `open_amplitude`, `open_decay_minutes` | 1.5, 25 | size and decay of the open's variance bump |
| profile | `close_amplitude`, `close_decay_minutes` | 0.8, 20 | same for the close |
| regimes | `vol_multipliers` | 0.75, 1.0, 1.7 | calm, normal, stressed (before rescaling) |
| regimes | `stay_probability` | 0.92 | daily persistence |
| stoch_vol | `half_life_minutes`, `stationary_sd` | 30, 0.25 | intraday volatility clustering |
| events | `probability` | 0.15 | share of sessions with a 10:00 release |
| events | `jump_sd_bps` | 20 | release jump size |
| events | `vol_multiplier`, `decay_minutes` | 3.0, 10 | post-release volatility |
| events | `pre_event_minutes`, `spread_multiplier`, `depth_multiplier` | 2, 2.0, 0.4 | quotes before the release |
| spread | `base_ticks`, `vol_elasticity`, `noise_sd`, `max_ticks` | 1.0, 1.5, 0.25, 8 | spread model |
| depth | `mean_contracts`, `vol_elasticity`, `noise_sd` | 150, -1.0, 0.4 | displayed size at the touch |
| depth | `deferred_multiplier` | 0.3 | depth of the secondary month |
| volume | `mean_per_bar`, `vol_elasticity`, `noise_sd`, `mean_trade_size` | 60, 1.0, 0.5, 2.0 | volume model |
| flow | `half_life_minutes` | 3 | persistence of informed flow |
| flow | `predictive_strength` (`kappa`) | 0.05 | next-bar return per unit of informed flow, in bar standard deviations |
| flow | `noise_flow_impact` (`zeta`) | 0.35 | same-bar price impact of noise flow |
| flow | `informed_weight`, `imbalance_gain` | 0.8, 0.6 | how visible the informed flow is in the imbalance |
| noise | `mid_noise_ticks`, `persistence` | 0.3, 0.3 | microstructure noise on the mid |

## What the defaults produce (seed 7, checked in the tests)

- about 76% of bars have a one-tick spread; mean absolute 10 s move about 0.8 ticks;
- volatility, volume and spreads U-shaped through the day; spread correlates with
  latent volatility above 0.3;
- absolute returns autocorrelated for hours (clustering); mid changes slightly
  negatively autocorrelated (noise);
- release-bar moves on event days several times larger than on other days;
- the planted signal: two-minute order-flow imbalance has an information coefficient of
  roughly 0.05 to 0.1 with the next five minutes' move. That is weak per trade, but over
  thousands of trades a strategy that follows it reaches a gross Sharpe in the teens, which
  is the profile that costs destroy;
- a roll gap (calendar spread) of roughly 35-40 points at each roll.

## Calibration history

The values were chosen before any strategy existed (see `git log`). One change was made
while building the fill models, also before any strategy existed: the first draft had a
0.25-point tick and free intra-bar wicks. At that tick size the price moved about 3 ticks
per bar, so every resting order was filled within a bar and passive execution showed no
adverse selection at all. Moving to a large-tick contract with deep queues, and requiring
volume for every level traded through, made queue position and adverse selection appear in
the data on their own.
