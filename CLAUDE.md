# CLAUDE.md — slipstream

Formula 1 driver & constructor rating, multi-stage race simulation, and
market-benchmarked odds forecasting engine. Read `docs/HOME.md` first;
`docs/DECISIONS.md` logs empirical findings and falsifications; `docs/NEXT-STEPS.md`
holds the active queue.

## Shape of the repo

- **Single Python 3.13 repo** (`src/slipstream/`, `scripts/`, `tests/`, `docs/`),
  installed editable (`pip install -e . --no-deps`).
- **Branch discipline:** All work commits to `dev`; merge to `main` via PR
  (never commit directly to `main`, never pass `--delete-branch`).
- **Data & models stay out of git:** `data/` (Parquet raw/processed/markets)
  and `models/` are gitignored and rebuilt cleanly from F1DB + OpenF1 +
  Polymarket/Kalshi public APIs.

## Pipeline

Numbered scripts `01_ingest_history.py` to `04_live_forecast.py` run in order
(history, markets, train and benchmark, live forecast). `04` writes
`data/processed/f1_live_forecasts.json` for ingestion into the `C:\dev\betting`
Value Bets Hub. Scripts `05` and `06` price the weekend and publish to R2.

## Modelling Rules (Learned Across the `C:\dev` Ecosystem)

- **Never mix stages:** `pre_weekend` uses zero weekend session data; `post_fp`
  adds FP1/FP2/FP3 + Sprint (2024+ only, when Sprint precedes Main Quali);
  `post_quali` adds qualifying pace, starting grid, and grid penalties.
  Predicting Pole with `post_quali` features raises a hard `LEAKAGE GUARD` error.
- **Separate car from driver:** ~80% of F1 variance is constructor; ~20% is
  driver. Mechanical DNFs update constructor reliability hazard only (masked
  from driver/car pace scores); explicit within-team teammate H2H updates
  isolate driver skill independent of machinery.
- **Conditional-Logit / Plackett-Luce over binary:logistic:** Within-race
  softmax guarantees sum-to-1 field normalization across 20–22 car grids,
  and top-5 Plackett-Luce extracts ~4× more signal per season than winner-only.
- **Correlated season shocks:** Full-season WDC/WCC sims must draw shared
  per-constructor off-season & mid-season upgrade shocks calibrated separately
  for stable-rules vs FIA regulation-reset winters.
- **Audit extreme ROIs before claiming wins:** Always check settlement agreement
  (`settled_yes` vs recomputed outcome) and market-type filtering (e.g.
  excluding "2nd-most points" constructor markets from "most points").
