# slipstream <img src="man/figures/logo.png" align="right" height="139" alt="slipstream hex logo" />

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

## Verified OOS Results (v1.1, 2024–2026 vs Polymarket CLOB & Kalshi, 0 Settlement Disagreements)

- **GP Race Winner (Post-Quali vs T-30m Close, `n=54` races / `973` runners):**
  Beats Closing Market outright (`Bin LL 0.09951 vs 0.10201`; `Cat LL 1.0996 vs 1.1288`;
  `>=5pp` Flat ROI `+5.7%`, Quarter-Kelly `+20.8%`).
- **GP Top-Scoring Constructor (Post-Quali vs T-30m Close, `n=26` races / `267` runners):**
  Beats Closing Market significantly (`Bin LL 0.11664 vs 0.13683`, `p=0.023`;
  `Cat LL 0.7032 vs 0.8828`; `0/267` settlement disagreements).
- **GP Podium Top 3 (Post-Quali vs T-30m Close, `n=21` races / `447` runners):**
  Beats Closing Market on Categorical LL (`0.8698 vs 0.8706`) & 50/50 blend
  (`0.21542 vs 0.21742`; `>=3pp` Flat ROI `+31.3%`, Quarter-Kelly `+30.9%`).
- **GP Top 5 & Top 10 / Points (Post-Quali vs Kalshi Close, `n=7` races, `0` disagreements):**
  Top 5 beats Close (`0.21841 vs 0.23076`, `>=3pp` qK `+18.1%`); Top 10 beats Close
  (`0.32130 vs 0.34449`, 50/50 blend `p=0.013`, `>=3pp` Flat `+25.6%` / qK `+59.0%`).
- **Driver H2H (Post-Quali vs Polymarket + Kalshi Close, `n=34` races / `552` matchups, `0` disagreements):**
  Beats Close (`0.59679 vs 0.60785`, Acc `68.7% vs 65.8%`, `>=5pp` Flat `+16.7%` / qK `+19.4%`;
  holds on liquid `vol>=$1k` non-0.50 quotes `-0.0039 LL`).
- **GP Race Winner (Post-FP vs Pre-Quali, `n=48` races):**
  OpenF1 Soft+Long-Run pace cut `-0.00153 LL` (`0.13432 -> 0.13279`); 50/50 blend beats Pre-Quali Market (`0.12870 vs 0.12920`).
- **Qualifying Pole (Post-FP, `n=32` races):**
  OpenF1 Soft+Long-Run pace cut `-0.00242 LL` (`0.13505 -> 0.13263`), but market remains better (`0.12113`) — honestly gated off live betting.

## Install & Run

```powershell
pip install -e . --no-deps
python scripts/01_ingest_history.py --with-openf1
python scripts/02_ingest_markets.py
python scripts/03_train_and_benchmark.py
python scripts/04_live_forecast.py
python scripts/05_weekend_pricer.py --season 2026 --round 23 --stage post_quali
python scripts/06_publish_r2.py --refresh
python -m pytest tests -q
```
