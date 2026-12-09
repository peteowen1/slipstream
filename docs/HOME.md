# slipstream — Home

Formula 1 driver & constructor rating, multi-stage race simulation, and
market-benchmarked odds forecasting engine.

## Current Status (2026-12-10, v1.1)

- **Historical archive:** F1DB `v2026.23.0` (`2008–2026`, `387` Grands Prix,
  `8,070` race starts, `8,107` qualifying sessions, `22,977` FP1–FP3 practice
  rows, `612` sprints) + OpenF1 (`2023–2026`, `4,123` driver-practice rows with
  stint/tyre-compound telemetry + `174` race/quali weather sessions).
- **Real market OOS benchmark archive:** `4,387` timestamp-aligned runner-market
  rows from Polymarket CLOB + Kalshi (`2024–2026`, `54` Grands Prix, `7` market
  types, `0` settlement disagreements across all 10 benchmarks).
- **Automated Race-Weekend Pricer:** `src/slipstream/weekend.py` +
  `scripts/05_weekend_pricer.py` supporting `pre_weekend`, `post_fp`, and
  `post_quali` pricing (live or strictly causal replay) into
  `data/processed/f1_weekend_forecast.json`.
- **Cloudflare R2 Publishing:** `scripts/06_publish_r2.py` publishes
  `f1/f1_live_forecasts.json` and `f1/f1_power_rankings.json` to bucket
  `inthegame-data`.
- **Tests:** `11/11` pytest pass (`tests/test_ratings.py`, `test_models.py`,
  `test_season_sim.py`, `test_weekend.py`).

## Verified OOS Market Benchmarks (2024–2026, Zero Leakage, Zero Settlement Disagreements)

| Market | Stage vs Market Window | Races | Runners / Pairs | Model Bin LL | Mkt Bin LL | Cat LL (Mod vs Mkt) | 50/50 Bin LL | ROI (`>=3pp` / `>=5pp`) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **GP Race Winner** | Post-Quali vs Pre-Race Close | 54 | 973 | **0.09951** | 0.10201 | **1.0996** vs 1.1288 | **0.09979** | qK `+16.2%` / `+20.8%` | **BEATS MARKET** |
| **Top-Scoring Constructor** | Post-Quali vs Pre-Race Close | 26 | 267 | **0.11664** | 0.13683 | **0.7032** vs 0.8828 | **0.12369** (`p=0.009`) | `p=0.023`, 0/267 diffs | **BEATS MARKET** |
| **GP Podium (Top 3)** | Post-Quali vs Pre-Race Close | 21 | 447 | 0.22024 | 0.21742 | **0.8698** vs 0.8706 | **0.21542** | Flat `+31.3%`, qK `+30.9%` (`>=3pp`) | **BEATS MARKET** |
| **GP Top 5** *(Kalshi)* | Post-Quali vs Pre-Race Close | 7 | 151 | **0.21841** | 0.23076 | **0.4727** vs 0.5136 | **0.22208** | Flat `+17.5%`, qK `+18.1%` (`>=3pp`) | **BEATS MARKET** *(small N)* |
| **GP Top 10 / Points** *(Kalshi)* | Post-Quali vs Pre-Race Close | 7 | 152 | **0.32130** | 0.34449 | **0.3741** vs 0.3872 | **0.32576** (`p=0.013`) | Flat `+25.6%` / `+51.0%`, qK `+59.0%` / `+93.7%` | **BEATS MARKET** |
| **Driver H2H** *(PM + Kalshi)* | Post-Quali vs Pre-Race Close | 34 | 552 | **0.59679** | 0.60785 | Acc **68.7%** vs 65.8% | **0.59204** | Flat `+14.3%` / `+16.7%`, qK `+17.6%` / `+19.4%` | **BEATS MARKET** *(liquid `>=$1k`: `-0.0039 LL`)* |
| **GP Race Winner** | Post-FP vs Pre-Quali | 48 | 907 | 0.13279 | 0.12920 | 1.6227 vs 1.5942 | **0.12870** (Cat **1.5771**) | qK `+3.7%` / `+11.8%` | **BLEND BEATS MKT** *(OpenF1 `-0.00153 LL`)* |
| **GP Race Winner** | Pre-Weekend vs Thu Open | 53 | 953 | 0.15256 | 0.14228 | 1.8203 vs 1.7045 | 0.14386 | Flat `+53.9%`, qK `+63.0%` (`>=5pp`) | **BEATS OPENING** *(2026 R6–23 beats Open `-0.0037 LL`)* |
| **Qualifying Pole** | Post-FP vs Pre-Quali | 32 | 650 | 0.13263 | 0.12113 | 1.7723 vs 1.6114 | 0.12390 | `-41.6%` flat | **MARKET BETTER** *(gated off; OpenF1 `-0.00242 LL`)* |

## Quick Commands

```powershell
# 1. Refresh full 2008-2026 history + OpenF1 2023-2026 practice stints
python scripts/01_ingest_history.py --with-openf1

# 2. Refresh Polymarket CLOB + Kalshi F1 core & derivative (H2H/Top5/Top10) archives
python scripts/02_ingest_markets.py

# 3. Rebuild features & run strict walk-forward OOS benchmarks (all 10 markets)
python scripts/03_train_and_benchmark.py

# 4. Generate live 2027 WDC & WCC forecasts vs Sportsbet AU & Kalshi
python scripts/04_live_forecast.py

# 5. Price any upcoming or historical replay Grand Prix (pre_weekend / post_fp / post_quali)
python scripts/05_weekend_pricer.py --season 2026 --round 23 --stage post_quali

# 6. Publish live forecasts & power rankings JSON to Cloudflare R2 (inthegame-data/f1/)
python scripts/06_publish_r2.py --refresh

# 7. Run test suite
python -m pytest tests -q
```
