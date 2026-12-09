# slipstream — Next Steps

1. **Live Saturday T+15m Post-Qualifying Automation (March 2027 Bahrain GP):**
   Wire `scripts/05_weekend_pricer.py` to pull live OpenF1 qualifying results +
   FIA provisional starting grid penalties + `sportweather` rain forecast
   automatically 15 minutes after Q3 ends, republish `f1/f1_weekend_forecast.json`
   via `scripts/06_publish_r2.py --include-weekend`, and alert high-edge GP Winner,
   Top-Scoring Constructor, Top 10, Podium, and liquid H2H spots to the ITG Hub.
2. **Pre-Season Testing Pace Anchor (Bahrain Feb 2027):**
   Add an optional pre-season testing constructor prior update to reduce Round 1–5
   early-season lag on Thursday opening lines (`pre_weekend` currently trails Thu
   Open by `+0.010 LL` due to R1–5 reg-reset lag, while beating Thu Open `-0.0037 LL`
   on R6–23).
3. **GitHub Actions Weekly Refresh:**
   Add a scheduled post-GP GitHub Action (Monday 06:00 UTC after every 2027 Grand
   Prix) that runs `01_ingest_history.py --with-openf1`, `04_live_forecast.py`,
   and `06_publish_r2.py --refresh` using existing `CLOUDFLARE_ACCOUNT_ID` and
   `CLOUDFLARE_R2_TOKEN` secrets.
4. **Live `inthegame.blog/f1` Dashboard Integration:**
   Consume `f1/f1_live_forecasts.json`, `f1/f1_power_rankings.json`, and
   `f1/f1_weekend_forecast.json` from `inthegame-data` R2 bucket alongside
   football, cricket, tennis, and darts pages.
