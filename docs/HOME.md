# slipstream — Home

Formula 1 driver & constructor rating, multi-stage race simulation, and
market-benchmarked odds forecasting engine.

## Current Status (2026-12-10)

- **Historical archive:** F1DB `v2026.23.0` (`2008–2026`, `387` Grands Prix,
  `8,070` race starts, `8,107` qualifying sessions, `22,977` FP1–FP3 practice
  rows, `612` sprints).
- **Real market OOS benchmark archive:** `3,394` timestamp-aligned runner-market
  rows from Polymarket CLOB + Kalshi (`2024–2026`, `54` Grands Prix).
- **Tests:** `7/7` pytest pass (`tests/test_ratings.py`, `test_models.py`,
  `test_season_sim.py`).

## Verified OOS Market Benchmarks (2024–2026, Zero Leakage)

| Market | Stage vs Market Window | Races | Runners | Model Bin LL | Mkt Bin LL | Cat LL (Mod vs Mkt) | 50/50 Cat LL | ROI (`>=3pp` / `>=5pp`) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **GP Race Winner** | Post-Quali vs Pre-Race Close | 54 | 973 | **0.09968** | 0.10201 | **1.1027** vs 1.1288 | **1.1021** | qK `+15.0%` / `+22.3%` | **BEATS MARKET** |
| **Top-Scoring Constructor** | Post-Quali vs Pre-Race Close | 26 | 267 | **0.11562** | 0.13683 | **0.6962** vs 0.8828 | 0.7609 | `p=0.013`, 0/21 settlement diffs | **BEATS MARKET** |
| **GP Podium (Top 3)** | Post-Quali vs Pre-Race Close | 21 | 447 | 0.22010 | 0.21742 | **0.8698** vs 0.8706 | **0.8550** | Flat `+33.4%`, qK `+31.3%` | **BEATS MARKET** |
| **GP Race Winner** | Pre-Weekend vs Thu Open | 53 | 953 | 0.15256 | 0.14228 | 1.8203 vs 1.7045 | 1.7103 | Flat `+53.9%`, qK `+63.0%` (`>=5pp`) | **BEATS OPENING** *(2026 R6-23 beats Open `-0.0037 LL`)* |
| **Qualifying Pole** | Post-FP vs Pre-Quali | 32 | 650 | 0.13505 | 0.12113 | 1.8094 vs 1.6114 | 1.6643 | `-44.7%` flat | **MARKET BETTER** *(gated off)* |

## Quick Commands

```powershell
# 1. Refresh full 2008-2026 history (3s)
python scripts/01_ingest_history.py

# 2. Refresh Polymarket CLOB + Kalshi F1 market archive
python scripts/02_ingest_markets.py

# 3. Rebuild features & run strict walk-forward OOS benchmarks
python scripts/03_train_and_benchmark.py

# 4. Generate live 2027 WDC & WCC forecasts vs Sportsbet AU & Kalshi
python scripts/04_live_forecast.py

# 5. Run test suite
python -m pytest tests -q
```
