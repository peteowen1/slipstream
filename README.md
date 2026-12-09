# slipstream

Formula 1 driver & constructor rating, multi-stage race simulation, and
market-benchmarked odds forecasting engine.

## Architecture

Built by transferring proven cross-sport modelling lessons from `pannaverse`,
`bouncerverse`, `dropshotverse`, `darts`, `citiusverse`, `brownlow`, and `awards`:

- **Joint Constructor + Driver Online Adaptive Kalman Filter (`src/slipstream/ratings.py`):**
  Decomposes continuous qualifying pace (`% off pole`) and probit race finish
  scores into ~80% constructor (car) and ~20% driver skill using explicit
  within-team teammate H2H updates, mechanical-DNF masking, innovation-adaptive
  mid-season upgrade shocks (`Q_t`), FIA regulation-reset variance jumps
  (2014/2017/2022/2026), 2-horizon fast/slow car momentum, and circuit-archetype
  affinity (`downforce`, `power`, `street`, `wet`, `overtaking_difficulty`).
- **Stage-Aware Zero-Leakage Pipeline (`src/slipstream/features.py`):**
  Strictly separates Stage 0 (`pre_weekend`), Stage 1 (`post_fp`: FP1/FP2/FP3 +
  2024+ Sprint), and Stage 2 (`post_quali`: qualifying pace, grid position,
  grid penalties, `grid × overtaking_difficulty`).
- **Top-5 Plackett-Luce Conditional-Logit + 5,000-Draw DNF MC Simulator (`src/slipstream/models.py`):**
  Vectorized L-BFGS-B within-race softmax extracts ~4× more signal per season
  than winner-only classification, feeding a coherent Gumbel-Max + explicit
  mechanical/crash DNF simulator that prices Race Winner, Top-Scoring Constructor,
  Podium, Top 6, Top 10, and H2H jointly.
- **Correlated Full-Season WDC & WCC Simulator (`src/slipstream/season_sim.py`):**
  10,000-draw season Monte Carlo with empirically calibrated off-season AR(1)
  constructor shocks (`2011–2026`, `n=182` team-seasons: stable `slope=0.863,
  sd=0.365`; reg-reset `slope=0.799, sd=0.420`), mid-season upgrade drift,
  and full FIA race + sprint scoring.

## Verified OOS Results (2024–2026 vs Polymarket CLOB & Kalshi)

- **GP Race Winner (Post-Quali vs T-30m Close, `n=54` races / `973` runners):**
  Beats Closing Market outright (`Bin LL 0.09968 vs 0.10201`; `Cat LL 1.1027 vs 1.1288`;
  `>=5pp` Flat ROI `+8.8%`, Quarter-Kelly `+22.3%`).
- **GP Top-Scoring Constructor (Post-Quali vs T-30m Close, `n=26` races / `267` runners):**
  Beats Closing Market significantly (`Bin LL 0.11562 vs 0.13683`, `p=0.013`;
  `Cat LL 0.6962 vs 0.8828`; `0/21` settlement disagreements).
- **GP Podium Top 3 (Post-Quali vs T-30m Close, `n=21` races / `447` runners):**
  Beats Closing Market on Categorical LL (`0.8698 vs 0.8706`) & 50/50 blend
  (`0.21532 vs 0.21742`; Flat ROI `+33.4%`, Quarter-Kelly `+31.3%`).
- **GP Race Winner (Pre-Weekend Thu Open, `n=53` races):**
  `>=5pp` Flat ROI `+53.9%`, Quarter-Kelly `+63.0%` (beats Thu Open outright
  on `2026 R6–23` `-0.0037 LL`).
- **Qualifying Pole (Post-FP, `n=32` races):**
  Market better (`0.13505 vs 0.12113`, `p=0.039`) — honestly gated off live betting.

## Install & Run

```powershell
pip install -e . --no-deps
python scripts/01_ingest_history.py
python scripts/02_ingest_markets.py
python scripts/03_train_and_benchmark.py
python scripts/04_live_forecast.py
python -m pytest tests -q
```
