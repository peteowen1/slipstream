# slipstream — Next Steps

1. **Live Saturday T+15m Post-Qualifying Automation (March 2027 Bahrain GP):**
   `src/slipstream/weather.py` (`D-16`, `sportweather v0.2.0`) now provides 25/25 F1
   circuit lookups, air-density/wet-track/heat physics, and strictly pre-race
   Open-Meteo forecasts via the shared Parquet cache. Wire `scripts/05_weekend_pricer.py`
   to pull live OpenF1 qualifying results + FIA provisional starting grid penalties +
   `fetch_race_weather_safe()` automatically 15 minutes after Q3 ends, republish
   `f1/f1_weekend_forecast.json` via `scripts/06_publish_r2.py --include-weekend`,
   and alert high-edge GP Winner, Top-Scoring Constructor, Top 10, Podium, and liquid
   H2H spots to the ITG Hub.
2. **Pre-Season Testing Pace Anchor (Bahrain Feb 2027) — DONE (`#16` + `D-14`):**
   Wired into R0 WDC/WCC (`season_sim.py`, `#16`), `pre_weekend` Race Winner
   (with faster-teammate peak/pair states + `l2=25`, slashing Locked `2026`
   reg-reset Thu Open error `-102.6 bps` to beat Open `-4.1 bps` outright), and
   `pre_weekend`/`post_fp` Pole (`-15.5 bps` on Locked `2025–26`, 50/50 blend
   `-7.1 bps`). In February 2027, refresh `openf1_preseason_testing.parquet`
   after Bahrain Day 3 so R1–R5 priors auto-populate.
3. **Penalty/DSQ/DNF Hygiene & Pre-Penalty Pace (`B1 + C2 + D1`) — DONE (`D-15`):**
   Shipped on `dev`: drops `DNP`, fixes formation-lap/spin/medical status bugs,
   excludes DSQs from pace & mechanical/crash hazards (`ratings.py`, `reliability.py`),
   reconstructs pre-penalty on-track finish order from F1DB `timePenaltyMillis`
   for Kalman pace updates, and applies smooth probit grid-penalty de-biasing
   (`beta=0.1567`, frozen `<= 2022`). Locked 2025–26 Post-Quali Winner LL
   `0.084331 -> 0.083448` (`-8.83 bps`, `p1=0.0035`; `-65.39 bps` vs Close, `p=0.0130`).
4. **GitHub Actions Weekly Refresh:**
   Add a scheduled post-GP GitHub Action (Monday 06:00 UTC after every 2027 Grand
   Prix) that runs `01_ingest_history.py --with-openf1`, `04_live_forecast.py`,
   and `06_publish_r2.py --refresh` using existing `CLOUDFLARE_ACCOUNT_ID` and
   `CLOUDFLARE_R2_TOKEN` secrets.
5. **Live `inthegame.blog/f1` Dashboard Integration:**
   Consume `f1/f1_live_forecasts.json`, `f1/f1_power_rankings.json`, and
   `f1/f1_weekend_forecast.json` from `inthegame-data` R2 bucket alongside
   football, cricket, tennis, and darts pages.
