# Autoresearch Program: `slipstream` (Formula 1 OOS Loop)

Karpathy-style autonomous overnight research protocol for `C:\dev\slipstream` (Formula 1 driver/constructor Kalman + Top-5 Plackett-Luce conditional-logit + coherent race simulator).

## 1. Locked Evaluation Contract

- **Locked Holdout Window:** `2025` and `2026` Formula 1 seasons (`47` Grands Prix, `n = 922` runner-market rows on `race_winner | post_quali` vs Polymarket & Kalshi Pre-Race Close `p_pre_race`).
- **Strict Expanding Walk-Forward Causality:** Retrains every 3 rounds strictly on prior races `(season < s) or (season == s and round < r)` from 2010 onward. ZERO future races and ZERO market odds ever enter feature construction, Kalman updates, or Plackett-Luce fitting.
- **Live Recompute:** Runs `build_feature_table(save=False)` and `walk_forward_predict()` directly from live `src/slipstream/` code without writing production artifacts.
- **Primary Metric:** Runner-level binary `log_loss` on locked 2025-2026 `race_winner | post_quali` vs Pre-Race Close (`p_pre_race`, lower is better).
- **Secondary Visibility:** Reports `brier`, `delta_ll_vs_market`, race pairwise concordance (`conc`), plus locked 2025-2026 `h2h`, `race_constructor`, `podium`, `post_fp` race winner, and `pole | post_fp` market deltas so no change silently improves Winner at the expense of H2H/Constructor/Pole.

## 2. Exact Command to Run

```powershell
# Run evaluation without logging (quick check)
python scripts/autoresearch/eval_oos.py

# Run evaluation and append a row to scripts/autoresearch/experiments.tsv
python scripts/autoresearch/eval_oos.py --log "<short_hypothesis_slug>"

# Only after a KEEP breakthrough is promoted to become the new reference:
python scripts/autoresearch/eval_oos.py --update-baseline --log "promote_<slug>"
```

Every run prints a standardized machine-readable line:
```text
AUTORESEARCH_RESULT: {...}
```

## 3. Strict Acceptance Gate & Keep/Revert Loop

A candidate change passes the gate (`gate_pass = true`) **ONLY IF ALL THREE** hold:
1. `delta_ll_vs_baseline < 0` (strictly lowers locked 2025-2026 Post-Quali Winner OOS `log_loss` vs `baseline_v0`).
2. `bootstrap_p_value < 0.05` (2,000-resample **race-clustered** paired bootstrap one-sided p-value vs locked `baseline_v0`).
3. `leakage_pass == true` (Pole post-quali leakage guard intact, zero settlement disagreements, per-race winner probs sum to 1.0, strictly locked 2025-2026 seasons).

**Autonomous Iteration Loop:**
1. Check `git status` is clean on branch `dev`. Never commit to `main` and never modify `scripts/autoresearch/eval_oos.py` or `data/processed/autoresearch_baseline_preds.parquet`.
2. Pick ONE focused hypothesis from Section 4 (or a clean refinement of a prior `KEEP`).
3. Implement the edit cleanly inside `src/slipstream/` (`ratings.py`, `features.py`, `models.py`, `circuits.py`).
4. Run `python scripts/autoresearch/eval_oos.py --log "<hypothesis>"`.
5. Run `pytest` on any candidate passing the gate to ensure all unit and leakage-guard tests stay green.
6. **Decision Rule:**
   - If `gate_pass == true` AND `pytest` passes AND secondary markets (`h2h`, `race_constructor`, `podium`) show no severe degradation: mark `KEEP`, commit ONLY changed `src/slipstream/` files + `scripts/autoresearch/experiments.tsv` via explicit-path `git add`.
   - If `gate_pass == false`: log `DISCARD` (already appended by `--log`), revert `src/slipstream/` edits (`git checkout -- src/`), retain the `DISCARD` row in `scripts/autoresearch/experiments.tsv`, and move to the next hypothesis.

**Do NOT re-test already falsified ideas** (see `docs/DECISIONS.md`): `xgb_weight > 0` residual boosting on small-N grids (D-04), race-day OpenF1 `rain_frac` lookahead (D-08 V1), fixed compound tyre deltas confounded by fuel load (D-08 V4), or strict 5-lap stint filters (D-08 V3).

## 4. Queued High-ROI Research Hypotheses (Overnight Backlog)

1. **H1 - Quali-to-Race Tyre Degradation Slope (`fp2_longrun_deg_slope`) Interaction:**
   Use `data/raw/openf1_fp2_longrun_deg.parquet` (causal Friday FP2 high-fuel lap degradation per stint) interacted with circuit abrasion/overtaking difficulty (`circuits.py`) so high-deg cars starting P1-P3 are properly discounted relative to low-deg pursuers starting P2-P5.
2. **H2 - Track-Archetype Transfer & Downforce-Family Hierarchical Shrinkage:**
   Refine the 2-axis EB track-affinity ridge (`high_speed` vs `street_high_downforce`) by separating constructor chassis affinity from driver track affinity with independent shrinkage priors (`kappa_car` vs `kappa_driver`) and recency decay across regulation eras.
3. **H3 - Pre-Race Forecast Wet-Weather Interaction (`openf1_prerace_weather.parquet`):**
   Unlike race-day `rain_frac` (rejected for lookahead), use strictly pre-race forecast / pre-lights-out precipitation probability interacted with causal driver wet-weather skill delta (historical rain-race residual vs dry pace) and grid-position compression (reduced grid lock-in in wet races).
4. **H4 - Teammate Qualifying-vs-Race Gap Shrinkage (`racecraft_mu` & `quali_to_race_delta`):**
   Decompose each driver's causal Sunday-minus-Saturday residual (`race_pace_z - quali_pace_z`) relative to their teammate with adaptive sample-size shrinkage (`n / (n + kappa)`), separating true Sunday race-pace specialists from Saturday one-lap overachievers.
5. **H5 - Starting Grid Penalty Recovery Asymmetry by Circuit Overtaking Index:**
   When a fast car takes an engine/gearbox grid penalty (`grid_penalty > 0`), its win/podium probability depends heavily on circuit overtaking ease (Monza/Spa/Bahrain vs Monaco/Hungary/Singapore). Interact `grid_penalty_places` and `car_pace_minus_grid_pace` with causal circuit overtaking rate.
6. **H6 - Lap-1 Launch & Dirty-Side Grid Position Effect (`grid_pos` Non-Linearity):**
   Test a smooth log-grid + front-row (`P1` vs `P2` vs `P3-P5`) + odd/even clean-side grid parameterization in `ConditionalLogitRaceModel` instead of purely linear/rank grid features, capturing pole-sitter clean-air advantage on low-overtaking circuits.
7. **H7 - Sprint-Weekend Race Pace Signal (`sprint_pace_z`, 2024+ Strictly Causal):**
   On 2024+ Sprint weekends, Saturday morning Sprint finishes BEFORE Main Qualifying and Sunday GP. Extract teammate-adjusted Sprint race pace and Sprint tyre degradation (`laps 5-18`) as a strictly causal `post_quali` signal for Sunday long-run pace.
8. **H8 - Constructor Mid-Season Upgrade Velocity (`q_fast - q_mu` & Asymmetric `q_car_race`):**
   Test whether allowing asymmetric Kalman process noise (faster upward adaptation after confirmed 2-race upgrade jumps vs slower downward reaction to single bad street-circuit weekends) cuts early-upgrade lag in `race_winner` and `race_constructor`.
9. **H9 - Causal Pit-Stop / Strategy Reliability & Safety-Car Variance Scaling (`gumbel_scale` by Circuit SC Rate):**
   In `simulate_race_markets()`, modulate the Gumbel noise scale (`gumbel_scale`) using strictly causal historical circuit Safety Car / Red Flag frequency (`openf1_safety_car.parquet`) so high-chaos street circuits widen underdog podium/H2H variance while dry processional circuits stay sharp.
10. **H10 - Pre-Season Testing Prior Anchor for Early-Season Rounds (R1-R5):**
    Wire `openf1_preseason_testing.parquet` strictly as a Round 1-5 constructor Kalman prior anchor (decaying cleanly by R6) to close the early-season `pre_weekend` and `post_fp` regulation-reset lag without disturbing mid/late-season accuracy.
