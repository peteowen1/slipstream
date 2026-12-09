"""Stage-aware, strictly zero-leakage feature table builder for F1.

Three distinct forecasting stages — mirroring real betting market liquidity windows:
  - Stage 0 (`pre_weekend`): Uses ONLY pre-race Kalman ratings, circuit profile,
    driver age/experience, DNF hazards, and weather forecast. Zero weekend data!
  - Stage 1 (`post_fp`): Adds OpenF1 FP1/FP2/FP3 single-lap & long-run pace
    (plus Sprint result on sprint weekends if available). Still zero qualifying!
  - Stage 2 (`post_quali`): Adds confirmed qualifying pace (`quali_gap_pct`),
    starting grid position (`grid`), grid penalty delta (`grid - quali_pos`),
    and `grid × overtaking_difficulty` interaction!

Enforcing separate feature column lists per stage prevents the #1 F1 modeling
leak (accidentally feeding Saturday qualifying grid into a Thursday pre-weekend
or Pole Position model!).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .paths import PROCESSED, RAW, ensure_dirs
from .ratings import F1KalmanEngine, KalmanConfig

# Explicitly audited feature lists per stage (zero leakage by construction!)
STAGE0_FEATURES: list[str] = [
    "comb_q_mu",
    "comb_r_mu",
    "comb_fast_mu",
    "comb_q_mu_rel_top",
    "comb_r_mu_rel_top",
    "comb_fast_mu_rel_top",
    "comb_q_mu_rel_mean",
    "comb_r_mu_rel_mean",
    "car_q_mu",
    "car_r_mu",
    "car_q_fast",
    "car_r_fast",
    "car_q_mu_rel_top",
    "car_r_mu_rel_top",
    "car_q_fast_rel_top",
    "car_r_fast_rel_top",
    "car_q_mom",
    "car_r_mom",
    "drv_q_mu",
    "drv_r_mu",
    "drv_q_mom",
    "drv_r_mom",
    "drv_racecraft",
    "drv_q_vs_teammate",
    "comb_q_sd",
    "comb_r_sd",
    "car_circ_aff",
    "drv_circ_aff",
    "car_mech_dnf_rate",
    "drv_crash_dnf_rate",
    "est_dnf_prob",
    "drv_is_rookie",
    "drv_age_peak_dev",
    "drv_recent_wins",
    "drv_recent_podiums",
    "drv_season_pts_rel",
    "car_season_pts_rel",
]

STAGE1_FP_EXTRA: list[str] = [
    "fp3_z",
    "fp2_z",
    "fp_wavg_z",
    "fp_wavg_rel_top",
    "fp_car_wavg_z",
    "fp_vs_prior_surprise",
    "fp_longrun_z",
    "sprint_pace_z",
    "sprint_has_data",
    "fp_has_data",
]

STAGE2_QUALI_EXTRA: list[str] = [
    "quali_pace_z",
    "quali_pace_rel_pole",
    "grid_log",
    "grid_inv",
    "grid_x_overtake",
    "grid_penalty_places",
    "is_front_row",
    "is_pole",
    "is_p2",
    "is_p3",
    "quali_vs_prior_surprise",
    "car_quali_pace_z",
]

STAGE_FEATURES: dict[str, list[str]] = {
    "pre_weekend": STAGE0_FEATURES,
    "post_fp": STAGE0_FEATURES + STAGE1_FP_EXTRA,
    "post_quali": STAGE0_FEATURES + STAGE1_FP_EXTRA + STAGE2_QUALI_EXTRA,
}


def _align_openf1_to_races(
    openf1_df: pd.DataFrame, races_df: pd.DataFrame
) -> pd.DataFrame:
    """Match OpenF1 meeting_key/date_start to Jolpica (season, round) by nearest date."""
    if openf1_df.empty or races_df.empty:
        return pd.DataFrame()
    meetings = (
        openf1_df[["season", "meeting_key", "date_start", "circuit_short_name", "country_name"]]
        .drop_duplicates(subset=["season", "meeting_key"])
        .copy()
    )
    meetings["_dt"] = pd.to_datetime(meetings["date_start"], utc=True, errors="coerce")
    r = races_df[["season", "round", "race_date", "circuit_id", "country"]].copy()
    r["_rdt"] = pd.to_datetime(r["race_date"], utc=True, errors="coerce")

    map_rows = []
    for _, m in meetings.iterrows():
        sub = r[r["season"] == m["season"]].copy()
        if sub.empty or pd.isna(m["_dt"]):
            continue
        sub["_diff"] = (sub["_rdt"] - m["_dt"]).abs().dt.total_seconds() / 86400.0
        best = sub.sort_values("_diff").iloc[0]
        if best["_diff"] <= 6.0:
            map_rows.append({
                "season": int(m["season"]),
                "meeting_key": int(m["meeting_key"]),
                "round": int(best["round"]),
            })
    if not map_rows:
        return pd.DataFrame()
    return openf1_df.merge(pd.DataFrame(map_rows), on=["season", "meeting_key"], how="inner")


def build_feature_table(
    cfg: KalmanConfig | None = None,
    save: bool = True,
) -> tuple[pd.DataFrame, F1KalmanEngine]:
    """Build the complete 2008-2026 zero-leakage feature panel & return the final Kalman state."""
    ensure_dirs()
    res_df = pd.read_parquet(RAW / "f1_results.parquet")
    quali_df = pd.read_parquet(RAW / "f1_qualifying.parquet")
    races_df = pd.read_parquet(RAW / "f1_races.parquet")

    # Merge qualifying into results on (season, round, driver_id)
    q_cols = ["season", "round", "driver_id", "quali_pos", "best_q_sec", "quali_gap_pct"]
    df = res_df.merge(
        quali_df[q_cols].drop_duplicates(["season", "round", "driver_id"]),
        on=["season", "round", "driver_id"],
        how="left",
    )

    # Merge exact starting grid penalties if available
    grid_path = RAW / "f1_starting_grid.parquet"
    if grid_path.exists():
        grid_df = pd.read_parquet(grid_path)[["season", "round", "driver_id", "grid_pos", "grid_penalty_pos"]].drop_duplicates(["season", "round", "driver_id"])
        df = df.merge(grid_df, on=["season", "round", "driver_id"], how="left")
        df["grid"] = df["grid"].where(df["grid"] > 0, df["grid_pos"].fillna(20)).astype(int)

    # Note: OpenF1 race-day weather is NOT auto-loaded into pre-race snapshots
    # (strict zero-leakage + OOS ablation V1 showed 2023-2026 rain_frac slightly hurt
    # all three targets; see D-08 in docs/DECISIONS.md). Pre-race weather forecasts
    # can still be passed explicitly at inference time via weekend.py (`is_wet`).
    weather_by_race: dict[tuple[int, int], float] = {}

    # Run online Kalman ratings strictly sequentially
    engine = F1KalmanEngine(cfg=cfg)
    df = engine.run_history(df, weather_by_race=weather_by_race)

    # Relative championship points (normalized within race)
    for col in ("drv_season_pts", "car_season_pts"):
        mx = df.groupby(["season", "round"])[col].transform("max")
        df[f"{col}_rel"] = np.where(mx > 0, df[col] / mx, 0.0)

    # Stage 1: Merge F1DB FP1/FP2/FP3 practice pace across ALL 2008-2026 seasons!
    # Weight FP3 (quali dress rehearsal) highest, FP2 second, FP1 lowest (green track).
    fp_f1db_path = RAW / "f1_practice_f1db.parquet"
    if fp_f1db_path.exists():
        fp = pd.read_parquet(fp_f1db_path)
        w_map = {1: 0.15, 2: 0.35, 3: 0.50}
        fp["_w"] = fp["fp_session"].map(w_map).fillna(0.25)
        med = fp.groupby(["season", "round", "fp_session"])["fp_gap_pct"].transform("median")
        sd = fp.groupby(["season", "round", "fp_session"])["fp_gap_pct"].transform("std").clip(lower=0.35)
        fp["_fp_z"] = ((med - fp["fp_gap_pct"]) / sd).clip(-3.0, 3.0)
        fp["_fp2_z"] = np.where(fp["fp_session"] == 2, fp["_fp_z"], np.nan)
        fp["_fp3_z"] = np.where(fp["fp_session"] == 3, fp["_fp_z"], np.nan)

        fp["_wz"] = fp["_fp_z"] * fp["_w"]
        fp["_w_valid"] = np.where(fp["_fp_z"].notna(), fp["_w"], 0.0)
        agg = fp.groupby(["season", "round", "driver_id"], as_index=False).agg(
            _wz_sum=("_wz", "sum"),
            _w_sum=("_w_valid", "sum"),
            fp2_z=("_fp2_z", "mean"),
            fp3_z=("_fp3_z", "mean"),
        )
        agg["fp_wavg_z"] = np.where(agg["_w_sum"] > 0, agg["_wz_sum"] / agg["_w_sum"], np.nan)
        agg["fp_longrun_z"] = agg["fp2_z"].fillna(agg["fp_wavg_z"])
        agg["fp_has_data"] = 1.0
        df = df.merge(
            agg[["season", "round", "driver_id", "fp2_z", "fp3_z", "fp_wavg_z", "fp_longrun_z", "fp_has_data"]],
            on=["season", "round", "driver_id"],
            how="left",
        )

    # Enrich Stage 1 with Sprint Race results on Sprint weekends (runs BEFORE Main Qualifying in 2024+!)
    sprint_path = RAW / "f1_sprints.parquet"
    if sprint_path.exists():
        sp = pd.read_parquet(sprint_path).drop_duplicates(["season", "round", "driver_id"])
        # Only use Sprint as Stage 1 feature in 2024+ (when Sprint ran Saturday morning BEFORE Main Quali;
        # in 2021-2022 Sprint ran after Quali so keep sprint_has_data=0 for pre-2024 to prevent ANY leakage!)
        sp = sp[sp["season"] >= 2024].copy()
        if not sp.empty:
            from scipy.stats import norm
            n_sp = sp.groupby(["season", "round"])["driver_id"].transform("count").clip(lower=2)
            u_sp = (n_sp - sp["sprint_pos"].clip(1, n_sp) + 0.625) / (n_sp + 0.25)
            sp["sprint_pace_z"] = norm.ppf(u_sp.clip(0.02, 0.98))
            sp["sprint_has_data"] = 1.0
            df = df.merge(
                sp[["season", "round", "driver_id", "sprint_pace_z", "sprint_has_data"]],
                on=["season", "round", "driver_id"],
                how="left",
            )

    # Enrich 2023-2026 practice pace from OpenF1 if cached (V8 verified OOS winner:
    # Soft-compound-only low-fuel quali-sim pace for `fp_wavg_z` + 102%-108.5% high-fuel
    # long-run window for `fp_longrun_z`; improves Pole Post-FP, Win Post-FP, & Win Post-Quali!)
    fp_of1_path = RAW / "openf1_practice.parquet"
    if fp_of1_path.exists():
        fp_raw = pd.read_parquet(fp_of1_path)
        fp_aligned = _align_openf1_to_races(fp_raw, races_df)
        if not fp_aligned.empty:
            if "fp_soft_gap_pct" in fp_aligned.columns:
                sw_map = {"Practice 1": 0.15, "Practice 2": 0.35, "Practice 3": 0.50}
                fp_aligned["_sw"] = fp_aligned["session_name"].map(sw_map).fillna(0.25)
                s_med = fp_aligned.groupby("session_key")["fp_soft_gap_pct"].transform("median")
                s_sd = fp_aligned.groupby("session_key")["fp_soft_gap_pct"].transform("std").clip(lower=0.35)
                fp_aligned["_sf_z"] = ((s_med - fp_aligned["fp_soft_gap_pct"]) / s_sd).clip(-3.0, 3.0)
                fp_aligned["_sf_wz"] = fp_aligned["_sf_z"] * fp_aligned["_sw"]
                fp_aligned["_sf_w"] = np.where(fp_aligned["_sf_z"].notna(), fp_aligned["_sw"], 0.0)
                sf_agg = fp_aligned.groupby(["season", "round", "driver_code"], as_index=False).agg(
                    _sf_wz_sum=("_sf_wz", "sum"),
                    _sf_w_sum=("_sf_w", "sum"),
                )
                sf_agg["_sf_wavg"] = np.where(
                    sf_agg["_sf_w_sum"] > 0, sf_agg["_sf_wz_sum"] / sf_agg["_sf_w_sum"], np.nan
                )
                df = df.merge(
                    sf_agg[["season", "round", "driver_code", "_sf_wavg"]],
                    on=["season", "round", "driver_code"],
                    how="left",
                )
                df["fp_wavg_z"] = df["_sf_wavg"].combine_first(
                    df.get("fp_wavg_z", pd.Series(np.nan, index=df.index))
                )
                df.drop(columns=["_sf_wavg"], inplace=True)

            if "fp_longrun_gap_pct" in fp_aligned.columns:
                med = fp_aligned.groupby("session_key")["fp_longrun_gap_pct"].transform("median")
                sd = fp_aligned.groupby("session_key")["fp_longrun_gap_pct"].transform("std").clip(lower=0.35)
                fp_aligned["_lr_z"] = ((med - fp_aligned["fp_longrun_gap_pct"]) / sd).clip(-3.0, 3.0)
                lr_agg = fp_aligned.groupby(["season", "round", "driver_code"], as_index=False)["_lr_z"].mean()
                df = df.merge(lr_agg, on=["season", "round", "driver_code"], how="left")
                df["fp_longrun_z"] = df["_lr_z"].combine_first(
                    df.get("fp_longrun_z", pd.Series(np.nan, index=df.index))
                )
                df.drop(columns=["_lr_z"], inplace=True)

    for col in ("fp2_z", "fp3_z", "fp_wavg_z", "fp_longrun_z", "fp_has_data", "sprint_pace_z", "sprint_has_data"):
        if col not in df.columns:
            df[col] = np.nan
    df["fp_has_data"] = df["fp_has_data"].fillna(0.0)
    df["sprint_has_data"] = df["sprint_has_data"].fillna(0.0)
    df["fp_wavg_z"] = df["fp_wavg_z"].fillna(df["comb_q_mu_rel_mean"])
    df["fp3_z"] = df["fp3_z"].fillna(df["fp_wavg_z"])
    df["fp2_z"] = df["fp2_z"].fillna(df["fp_wavg_z"])
    df["fp_longrun_z"] = df["fp_longrun_z"].fillna(df["comb_r_mu_rel_mean"])
    df["sprint_pace_z"] = df["sprint_pace_z"].fillna(df["fp_wavg_z"])
    fp_top = df.groupby(["season", "round"])["fp_wavg_z"].transform("max")
    df["fp_wavg_rel_top"] = df["fp_wavg_z"] - fp_top
    df["fp_car_wavg_z"] = df.groupby(["season", "round", "constructor_lineage"])["fp_wavg_z"].transform("max")
    df["fp_vs_prior_surprise"] = df["fp_wavg_z"] - df["comb_q_mu_rel_mean"]

    # Stage 2: Qualifying & Starting Grid features (strictly Saturday evening / pre-race!)
    grid_clean = df["grid"].where(df["grid"] > 0, 20).clip(1, 22).astype(float)
    qpos_clean = df["quali_pos"].fillna(grid_clean).where(df["quali_pos"].fillna(grid_clean) > 0, 20).clip(1, 22).astype(float)
    qgap = df["quali_gap_pct"].copy()
    med_q = df.groupby(["season", "round"])["quali_gap_pct"].transform("median")
    sd_q = df.groupby(["season", "round"])["quali_gap_pct"].transform("std").clip(lower=0.35)
    quali_z = ((med_q - qgap) / sd_q).clip(-3.0, 3.0)
    # Fallback when quali lap missing (e.g. crash in Q1 -> back of grid)
    quali_z_fb = (10.5 - qpos_clean) / 5.5
    df["quali_pace_z"] = quali_z.fillna(quali_z_fb)
    pole_z = df.groupby(["season", "round"])["quali_pace_z"].transform("max")
    df["quali_pace_rel_pole"] = df["quali_pace_z"] - pole_z
    df["car_quali_pace_z"] = df.groupby(["season", "round", "constructor_lineage"])["quali_pace_z"].transform("max")

    df["grid_clean"] = grid_clean
    df["grid_log"] = -np.log(grid_clean)
    df["grid_inv"] = 1.0 / grid_clean
    df["grid_x_overtake"] = df["grid_log"] * df["circ_overtake_diff"]
    # Positive = driver took a grid penalty (car is faster than starting slot!)
    df["grid_penalty_places"] = (grid_clean - qpos_clean).clip(-5.0, 15.0)
    df["is_front_row"] = (grid_clean <= 2.0).astype(float)
    df["is_pole"] = (grid_clean == 1.0).astype(float)
    df["is_p2"] = (grid_clean == 2.0).astype(float)
    df["is_p3"] = (grid_clean == 3.0).astype(float)
    # Surprise vs pre-weekend rating (detects one-lap over-performers / setup breakthroughs)
    df["quali_vs_prior_surprise"] = df["quali_pace_z"] - df["comb_q_mu_rel_mean"]

    # Binary targets
    df["y_win"] = (df["position"] == 1).astype(int)
    df["y_podium"] = (df["position"] <= 3).astype(int)
    df["y_top5"] = (df["position"] <= 5).astype(int)
    df["y_top6"] = (df["position"] <= 6).astype(int)
    df["y_top10"] = (df["position"] <= 10).astype(int)
    df["y_pole"] = (qpos_clean == 1.0).astype(int)

    if save:
        out_path = PROCESSED / "f1_features.parquet"
        df.to_parquet(out_path, index=False)
        print(f"[features] Saved {len(df)} driver-race rows ({df['season'].min()}-{df['season'].max()}) -> {out_path}", flush=True)

    return df, engine
