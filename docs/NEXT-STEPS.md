# slipstream — Next Steps

1. **Automated Race-Weekend Post-Qualifying Re-Pricer (March 2027 Bahrain GP):**
   Wire a Saturday T+15m post-qualifying trigger (pulling OpenF1 confirmed grid +
   FIA grid penalties + race-day rain forecast via `sportweather`) to re-price
   GP Winner, Top-Scoring Constructor, and Podium markets automatically into the
   ITG Value Bets Hub & ntfy alerts.
2. **OpenF1 Fuel-Corrected Long-Run Stint Pace (`--with-openf1`):**
   Ingest 2023–2026 OpenF1 stint-level lap times + tyre compounds to test whether
   fuel/tyre-corrected FP2 long-run pace closes the `+0.0139 LL` gap on Post-FP
   Qualifying Pole and unlocks live Friday Post-FP edges.
3. **Pre-Season Testing Pace Anchor (Bahrain Feb 2027):**
   Add an optional pre-season testing constructor prior update (like early-round
   reg-reset shock damping) to eliminate the Round 1–5 early-season lag seen
   in 2026 R1–5.
4. **Driver H2H & Points Finish (Top 10) OOS Benchmarks:**
   Extend `ingest_markets.py` to pull Polymarket/Kalshi `KXF1H2H`, `KXF1TOP5`,
   and `KXF1TOP10` historical candlesticks and benchmark our Plackett-Luce MC
   simulator's `sim_p_top6` / `sim_p_top10` / H2H derivatives.
5. **Cloudflare R2 + GitHub Actions Weekly Refresh:**
   Publish `f1_live_forecasts.json` and `f1_ratings.parquet` to R2 (`inthegame.blog`)
   after every 2027 Grand Prix alongside `panna`, `bouncer`, `dropshotverse`, and `darts`.
