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
from .ratings import (
    F1KalmanEngine,
    KalmanConfig,
    compute_pole_state_features,
    compute_race_peak_state_features,
)
from .season_sim import REG_RESET_SEASONS, build_preseason_testing_priors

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
    "is_pole_x_overtake",
    "is_p3_p5",
    "is_clean_side",
    "clean_side_front",
    "quali_vs_prior_surprise",
    "car_quali_pace_z",
]

STAGE_FEATURES: dict[str, list[str]] = {
    "pre_weekend": STAGE0_FEATURES,
    "post_fp": STAGE0_FEATURES + STAGE1_FP_EXTRA,
    "post_quali": STAGE0_FEATURES + STAGE1_FP_EXTRA + STAGE2_QUALI_EXTRA,
}

# Dedicated strictly zero-leakage Pole Position feature sets (v1.2):
# - Adds qualifying-specific state-space features (faster-teammate ceiling, driver-car pair,
#   adaptive teammate H2H, pole/front-row EWMAs, driver-circuit qualifying residuals)
# - Uses Top-10-anchored physical FP/SQ gaps (immune to backmarker std compression),
#   strictly 2024+ Sprint Qualifying SQ3 anchor, and clean non-mixed OpenF1 dry-soft
#   theoretical+top2 sectors (never uses sprint_pace_z fillna(fp_wavg_z)!).
POLE_STAGE0_EXTRA: list[str] = [
    "pair_q_mu",
    "pair_q_fast",
    "pair_q_phys",
    "pair_q_mu_rel_top",
    "pair_q_fast_rel_top",
    "pair_q_phys_rel_top",
    "car_q_peak_mu",
    "car_q_peak_fast",
    "car_q_peak_phys",
    "car_q_peak_mu_rel_top",
    "car_q_peak_fast_rel_top",
    "comb_q_fast_pure",
    "comb_q_fast_pure_rel_top",
    "comb_peak_q",
    "comb_peak_q_rel_top",
    "car_recent_poles",
    "car_recent_fr",
    "drv_tm_q_fast",
    "drv_tm_q_slow",
    "drv_recent_poles",
    "drv_recent_fr",
    "drv_circ_q_hist",
]

POLE_STAGE1_FP_EXTRA: list[str] = [
    "fp_z10_wavg",
    "fp_z10_wavg_rel_top",
    "fp_final_z10",
    "fp_final_z10_rel_top",
    "fp_gap_t3_wavg",
    "fp_gap_t3_wavg_rel_top",
    "fp_final_gap_t3",
    "fp_final_gap_t3_rel_top",
    "fp_exp_p1",
    "fp_wavg_exp_p1",
    "fp_z10_car_best",
    "fp_z10_vs_tm",
    "fp3_vs_fp2_z10_gain",
    "car_fp_surprise",
    "drv_fp_surprise",
    "bayes_fused_q",
    "bayes_fused_q_rel_top",
    "fp_x_reg_reset",
    "fp_gap_x_reg_reset",
    "fp3_z",
    "fp2_z",
    "fp_wavg_z",
    "fp_car_wavg_z",
    "fp_longrun_z",
    "fp_has_data",
]

POLE_STAGE_FEATURES: dict[str, list[str]] = {
    "pre_weekend": STAGE0_FEATURES + POLE_STAGE0_EXTRA,
    "post_fp": STAGE0_FEATURES + POLE_STAGE0_EXTRA + POLE_STAGE1_FP_EXTRA,
}

# Verified pre-weekend Race Winner feature set (D-14):
# Adds strictly pre-race faster-teammate ceiling & driver-car pair states (qualifying & race)
# to eliminate #2-seat drag without touching post_fp or post_quali feature sets.
PRE_WEEKEND_RACE_EXTRA: list[str] = [
    "car_q_peak_mu",
    "car_q_peak_fast",
    "car_q_peak_mu_rel_top",
    "car_q_peak_fast_rel_top",
    "pair_q_mu",
    "pair_q_fast",
    "pair_q_mu_rel_top",
    "pair_q_fast_rel_top",
    "car_r_peak_mu",
    "car_r_peak_fast",
    "car_r_peak_mu_rel_top",
    "car_r_peak_fast_rel_top",
    "pair_r_mu",
    "pair_r_fast",
    "pair_r_mu_rel_top",
    "pair_r_fast_rel_top",
    "drv_tm_q_fast",
]

PRE_WEEKEND_RACE_FEATURES: list[str] = STAGE0_FEATURES + PRE_WEEKEND_RACE_EXTRA

# Strictly pre-R1 Bahrain Pre-Season Testing utility overlay defaults (D-14,
# frozen on 2023-2025 Tune and locked-verified on 2026 reg-reset & 2025-2026 Pole).
PRESEASON_TESTING_OVERLAY_ALPHA: float = 0.85
PRESEASON_TESTING_OVERLAY_DECAY_ROUNDS: float = 2.5
PRESEASON_TESTING_OVERLAY_REG_MULT: float = 1.5


def apply_preseason_testing_utility_overlay(
    utilities: np.ndarray,
    race_df: pd.DataFrame,
    alpha: float = PRESEASON_TESTING_OVERLAY_ALPHA,
    decay_rounds: float = PRESEASON_TESTING_OVERLAY_DECAY_ROUNDS,
    reg_reset_mult: float = PRESEASON_TESTING_OVERLAY_REG_MULT,
) -> np.ndarray:
    """Add exponentially decaying pre-R1 Bahrain Pre-Season Testing pace prior to race utilities.

    Strictly causal: ``test_car_z`` is computed from February pre-season testing before Round 1
    and decays smoothly via ``alpha * (reg_reset_mult if reg_reset else 1.0) * exp(-(round - 1) / decay_rounds)``.
    Returns ``utilities`` unchanged when ``alpha <= 0`` or testing data is unavailable.
    """
    u = np.asarray(utilities, dtype=np.float64).copy()
    if alpha <= 0.0 or len(race_df) == 0:
        return u
    if "test_car_z" not in race_df.columns or "test_has" not in race_df.columns:
        return u
    has_arr = pd.to_numeric(race_df["test_has"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    if float(has_arr.mean()) <= 0.5:
        return u
    season = int(race_df["season"].iloc[0])
    round_num = max(1, int(race_df["round"].iloc[0]))
    is_rr = season in REG_RESET_SEASONS
    w_r = float(alpha) * (float(reg_reset_mult) if is_rr else 1.0) * float(np.exp(-(round_num - 1) / max(float(decay_rounds), 1e-4)))
    tz = pd.to_numeric(race_df["test_car_z"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    return u + w_r * tz


# Verified untouched-2026 OOS winner (V1_ExpA1_FP2_LR_Deg):
# Fold 6.0 * within-stint tyre-deg slope into fuel- & compound-adjusted FP2 long-run pace
# before standardizing into `fp_longrun_z`.
FP2_LR_DEG_WEIGHT: float = 6.0


def compute_fp2_longrun_deg_z(
    lr_df: pd.DataFrame,
    gap_col: str = "lr_fuel_comp_gap_pct",
    deg_col: str = "lr_deg_slope_pct",
    deg_weight: float = FP2_LR_DEG_WEIGHT,
) -> pd.DataFrame:
    """Compute within-race z-score of fuel/compound-adjusted long-run pace + deg_weight * deg_slope.

    Returns a DataFrame with columns ``['season', 'round', 'driver_code', 'fp_lr_deg_z']``.
    Returns an empty DataFrame cleanly when ``lr_df`` is empty or lacks usable stint data.
    """
    out_cols = ["season", "round", "driver_code", "fp_lr_deg_z"]
    if lr_df.empty or not {"season", "round", "driver_code", gap_col}.issubset(lr_df.columns):
        return pd.DataFrame(columns=out_cols)
    sub = lr_df.copy()
    gap = pd.to_numeric(sub[gap_col], errors="coerce")
    if deg_col in sub.columns:
        deg = pd.to_numeric(sub[deg_col], errors="coerce").fillna(0.0)
    else:
        deg = pd.Series(0.0, index=sub.index)
    eff = gap + float(deg_weight) * deg
    if not eff.notna().any():
        return pd.DataFrame(columns=out_cols)
    sub["_eff"] = eff
    med_e = sub.groupby(["season", "round"])["_eff"].transform("median")
    sd_e = sub.groupby(["season", "round"])["_eff"].transform("std").clip(lower=0.35)
    sub["fp_lr_deg_z"] = ((med_e - sub["_eff"]) / sd_e).clip(-3.0, 3.0)
    agg = sub.groupby(["season", "round", "driver_code"], as_index=False)["fp_lr_deg_z"].mean()
    return agg[agg["fp_lr_deg_z"].notna()].reset_index(drop=True)


def _compute_session_top_k_z10(
    sub_df: pd.DataFrame,
    gap_col: str,
    prefix: str,
) -> pd.DataFrame:
    """Compute top-3 gap & top-10 IQR-normalized z-score per (season, round) without groupby lambdas."""
    if sub_df.empty:
        return pd.DataFrame(columns=["season", "round", "driver_id", f"{prefix}_gap_t3", f"{prefix}_z10"])
    sub = sub_df.sort_values(["season", "round"]).reset_index(drop=True)
    seasons = sub["season"].to_numpy(dtype=np.int64)
    rounds = sub["round"].to_numpy(dtype=np.int64)
    vals = pd.to_numeric(sub[gap_col], errors="coerce").to_numpy(dtype=np.float64)
    n = len(sub)
    keys = seasons * 1000 + rounds
    change = np.flatnonzero(keys[1:] != keys[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [n]))

    gap_t3 = np.full(n, np.nan, dtype=np.float64)
    z10 = np.full(n, np.nan, dtype=np.float64)
    for s_idx, e_idx in zip(starts, ends):
        v = vals[s_idx:e_idx]
        valid = v[np.isfinite(v)]
        nv = len(valid)
        if nv == 0:
            continue
        sv = np.sort(valid)
        t3 = float(np.median(sv[: min(3, nv)]))
        m10 = float(np.median(sv[: min(10, nv)]))
        top12 = sv[: min(12, nv)]
        q75, q25 = np.quantile(top12, [0.75, 0.25])
        iqr = max(float(q75 - q25) / 1.349, 0.25)
        gap_t3[s_idx:e_idx] = np.clip(t3 - v, -3.5, 1.5)
        z10[s_idx:e_idx] = np.clip((m10 - v) / iqr, -3.0, 3.0)

    return pd.DataFrame({
        "season": sub["season"].to_numpy(),
        "round": sub["round"].to_numpy(),
        "driver_id": sub["driver_id"].to_numpy(),
        f"{prefix}_gap_t3": gap_t3,
        f"{prefix}_z10": z10,
    })


def _align_openf1_to_races(
    openf1_df: pd.DataFrame, races_df: pd.DataFrame
) -> pd.DataFrame:
    """Match OpenF1 meeting_key/date_start to Jolpica (season, round) by nearest date."""
    if openf1_df.empty or races_df.empty:
        return pd.DataFrame()
    meetings = (
        openf1_df[["season", "meeting_key", "date_start"]]
        .drop_duplicates(subset=["season", "meeting_key"])
        .copy()
    )
    m_ns = pd.to_datetime(meetings["date_start"], utc=True, errors="coerce").astype("int64").to_numpy()
    m_valid = m_ns != np.iinfo(np.int64).min
    m_seasons = meetings["season"].to_numpy(dtype=np.int64)
    m_keys = meetings["meeting_key"].to_numpy(dtype=np.int64)

    r_ns = pd.to_datetime(races_df["race_date"], utc=True, errors="coerce").astype("int64").to_numpy()
    r_seasons = races_df["season"].to_numpy(dtype=np.int64)
    r_rounds = races_df["round"].to_numpy(dtype=np.int64)
    races_by_season: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for s in np.unique(r_seasons):
        mk = (r_seasons == s) & (r_ns != np.iinfo(np.int64).min)
        if mk.any():
            races_by_season[int(s)] = (r_ns[mk], r_rounds[mk])

    max_diff_ns = int(6.0 * 86400.0 * 1e9)
    map_rows = []
    for i in range(len(meetings)):
        if not m_valid[i]:
            continue
        s_i = int(m_seasons[i])
        r_pair = races_by_season.get(s_i)
        if r_pair is None:
            continue
        r_times, r_rnds = r_pair
        diffs = np.abs(r_times - m_ns[i])
        best_j = int(np.argmin(diffs))
        if diffs[best_j] <= max_diff_ns:
            map_rows.append({
                "season": s_i,
                "meeting_key": int(m_keys[i]),
                "round": int(r_rnds[best_j]),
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
    # Attach strictly pre-race qualifying & race peak/pair state-space features
    df = compute_pole_state_features(df)
    df = compute_race_peak_state_features(df)

    # Attach strictly pre-R1 Bahrain Pre-Season Testing constructor z-scores when cached
    test_path = RAW / "openf1_preseason_testing.parquet"
    test_z = np.zeros(len(df), dtype=np.float64)
    test_has = np.zeros(len(df), dtype=np.float64)
    if test_path.exists():
        tp_map = build_preseason_testing_priors(pd.read_parquet(test_path))
        if tp_map:
            for idx_i, (szn_i, cid_i) in enumerate(zip(df["season"].tolist(), df["constructor_lineage"].astype(str).tolist())):
                s_tp = tp_map.get(int(szn_i))
                if s_tp and cid_i in s_tp:
                    test_z[idx_i] = float(s_tp[cid_i])
                    test_has[idx_i] = 1.0
    df["test_car_z"] = test_z
    df["test_has"] = test_has

    # Relative championship points (normalized within race)
    for col in ("drv_season_pts", "car_season_pts"):
        mx = df.groupby(["season", "round"])[col].transform("max")
        df[f"{col}_rel"] = np.where(mx > 0, df[col] / mx, 0.0)

    # Stage 1: Merge F1DB FP1/FP2/FP3 practice pace across ALL 2008-2026 seasons!
    # Weight FP3 (quali dress rehearsal) highest, FP2 second, FP1 lowest (green track).
    fp_f1db_path = RAW / "f1_practice_f1db.parquet"
    fp_f1db_raw: pd.DataFrame | None = None
    if fp_f1db_path.exists():
        fp_f1db_raw = pd.read_parquet(fp_f1db_path)
        fp = fp_f1db_raw.copy()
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
    fp_aligned_all = pd.DataFrame()
    if fp_of1_path.exists():
        fp_raw = pd.read_parquet(fp_of1_path)
        fp_aligned_all = _align_openf1_to_races(fp_raw, races_df)
        fp_aligned = (
            fp_aligned_all[fp_aligned_all["session_name"].isin(("Practice 1", "Practice 2", "Practice 3"))].copy()
            if not fp_aligned_all.empty
            else pd.DataFrame()
        )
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

            # V1_ExpA1_FP2_LR_Deg: stint >= 5 fuel- & compound-adjusted FP2 (or Sprint FP1)
            # long-run pace + 6.0 * deg_slope folded into `fp_longrun_z` when present in openf1_practice.
            if "fp_lr_fuel_comp_gap_pct" in fp_aligned.columns:
                races_with_fp2 = set(
                    zip(
                        fp_aligned.loc[fp_aligned["session_name"] == "Practice 2", "season"],
                        fp_aligned.loc[fp_aligned["session_name"] == "Practice 2", "round"],
                    )
                )
                is_fp2_or_sprint_fp1 = (fp_aligned["session_name"] == "Practice 2") | (
                    (fp_aligned["session_name"] == "Practice 1")
                    & (~pd.Series(list(zip(fp_aligned["season"], fp_aligned["round"])), index=fp_aligned.index).isin(races_with_fp2))
                )
                lr_deg_z = compute_fp2_longrun_deg_z(
                    fp_aligned[is_fp2_or_sprint_fp1],
                    gap_col="fp_lr_fuel_comp_gap_pct",
                    deg_col="fp_lr_deg_slope_pct",
                )
                if not lr_deg_z.empty:
                    df = df.merge(lr_deg_z, on=["season", "round", "driver_code"], how="left")
                    df["fp_longrun_z"] = df["fp_lr_deg_z"].combine_first(
                        df.get("fp_longrun_z", pd.Series(np.nan, index=df.index))
                    )
                    df.drop(columns=["fp_lr_deg_z"], inplace=True)

    # Also fold pre-cached `openf1_fp2_longrun_deg.parquet` (V1_ExpA1_FP2_LR_Deg) when present;
    # cleanly skipped when absent so `fp_longrun_z` falls back to OpenF1 practice / F1DB / Kalman.
    fp2_deg_path = RAW / "openf1_fp2_longrun_deg.parquet"
    if fp2_deg_path.exists():
        fp2_lr_aligned = _align_openf1_to_races(pd.read_parquet(fp2_deg_path), races_df)
        lr_deg_z = compute_fp2_longrun_deg_z(
            fp2_lr_aligned,
            gap_col="lr_fuel_comp_gap_pct",
            deg_col="lr_deg_slope_pct",
        )
        if not lr_deg_z.empty:
            df = df.merge(lr_deg_z, on=["season", "round", "driver_code"], how="left")
            df["fp_longrun_z"] = df["fp_lr_deg_z"].combine_first(
                df.get("fp_longrun_z", pd.Series(np.nan, index=df.index))
            )
            df.drop(columns=["fp_lr_deg_z"], inplace=True)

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

    # Stage 1 Pole v1.2 features: Top-10-anchored physical FP gaps + non-mixed OpenF1 Soft Theoretical/Top2
    # sectors + strictly 2024+ Sprint Qualifying (SQ3) anchor + Bayesian uncertainty fusion!
    code_lu = df[["season", "round", "driver_id", "driver_code"]].drop_duplicates(["season", "round", "driver_id"])
    if fp_f1db_raw is not None:
        fp_p = fp_f1db_raw.drop_duplicates(["season", "round", "fp_session", "driver_id"]).copy()
        fp_p = fp_p.merge(code_lu, on=["season", "round", "driver_id"], how="left")
        if not fp_aligned_all.empty and "fp_soft_theo_gap_pct" in fp_aligned_all.columns:
            sname_to_num = {"Practice 1": 1, "Practice 2": 2, "Practice 3": 3}
            of1_fp = fp_aligned_all[fp_aligned_all["session_name"].isin(sname_to_num)].copy()
            of1_fp["fp_session"] = of1_fp["session_name"].map(sname_to_num)
            # Pure dry-soft theoretical + top2 (validated on 2024 OOS: rho=0.7906, P1=64.3%!)
            soft_top2 = of1_fp["fp_soft_top2_gap_pct"] if "fp_soft_top2_gap_pct" in of1_fp.columns else of1_fp["fp_soft_theo_gap_pct"]
            soft_comp = 0.70 * of1_fp["fp_soft_theo_gap_pct"] + 0.30 * soft_top2.fillna(of1_fp["fp_soft_theo_gap_pct"])
            # Fill any non-soft driver in a dry-soft session with tyre-corrected gap (same Soft scale!)
            soft_filled = soft_comp.combine_first(of1_fp.get("fp_tyre_corr_gap_pct", pd.Series(np.nan, index=of1_fp.index)))
            n_soft = of1_fp.groupby(["season", "round", "fp_session"])["fp_soft_theo_gap_pct"].transform("count")
            # Only apply soft scale when >= 14 drivers ran Softs (prevents compound-mixing in FP1/FP2!)
            theo_all = of1_fp["fp_theo_gap_pct"] if "fp_theo_gap_pct" in of1_fp.columns else of1_fp["fp_best_gap_pct"]
            of1_fp["_clean_gap"] = np.where(n_soft >= 14, soft_filled, theo_all)
            smin = of1_fp.groupby(["season", "round", "fp_session"])["_clean_gap"].transform("min")
            of1_fp["_clean_gap"] = (of1_fp["_clean_gap"] - smin).clip(0.0, 8.0)
            of1_fp = of1_fp.drop_duplicates(["season", "round", "fp_session", "driver_code"])
            fp_p = fp_p.merge(
                of1_fp[["season", "round", "fp_session", "driver_code", "_clean_gap"]],
                on=["season", "round", "fp_session", "driver_code"],
                how="left",
            )
            fp_p["fp_eff"] = fp_p["_clean_gap"].combine_first(fp_p["fp_gap_pct"])
        else:
            fp_p["fp_eff"] = fp_p["fp_gap_pct"]

        for sess_num, sname in ((1, "fp1"), (2, "fp2"), (3, "fp3")):
            sub = fp_p[fp_p["fp_session"] == sess_num].drop_duplicates(["season", "round", "driver_id"])
            z_df = _compute_session_top_k_z10(sub, "fp_eff", sname)
            df = df.merge(z_df, on=["season", "round", "driver_id"], how="left")

    # Sprint Qualifying (SQ1/SQ2/SQ3): strictly 2024+ ONLY when SQ runs Friday BEFORE Main Quali!
    sq_path = RAW / "f1_sprint_qualifying.parquet"
    if sq_path.exists():
        sq = pd.read_parquet(sq_path).drop_duplicates(["season", "round", "driver_id"]).copy()
        sq = sq[sq["season"] >= 2024].copy()
        if not sq.empty:
            sq = sq.merge(code_lu, on=["season", "round", "driver_id"], how="left")
            if not fp_aligned_all.empty and "fp_theo_gap_pct" in fp_aligned_all.columns:
                of1_sq = fp_aligned_all[
                    (fp_aligned_all["season"] >= 2024) & (fp_aligned_all["session_name"] == "Sprint Qualifying")
                ].drop_duplicates(["season", "round", "driver_code"]).copy()
                if not of1_sq.empty:
                    sq = sq.merge(
                        of1_sq[["season", "round", "driver_code", "fp_theo_gap_pct"]],
                        on=["season", "round", "driver_code"],
                        how="left",
                    )
                    sq["sq_eff_gap"] = (0.5 * sq["sq_gap_pct"] + 0.5 * sq["fp_theo_gap_pct"].fillna(sq["sq_gap_pct"])).clip(0.0, 8.0)
                else:
                    sq["sq_eff_gap"] = sq["sq_gap_pct"]
            else:
                sq["sq_eff_gap"] = sq["sq_gap_pct"]
            sq_z_df = _compute_session_top_k_z10(sq, "sq_eff_gap", "sq")
            df = df.merge(sq_z_df, on=["season", "round", "driver_id"], how="left")

    for col in ("fp1_gap_t3", "fp1_z10", "fp2_gap_t3", "fp2_z10", "fp3_gap_t3", "fp3_z10", "sq_gap_t3", "sq_z10"):
        if col not in df.columns:
            df[col] = np.nan

    has_sq = df["sq_z10"].notna()
    w1 = np.where(has_sq, 0.10, 0.12) * df["fp1_z10"].notna().astype(float)
    w2 = np.where(has_sq, 0.00, 0.28) * df["fp2_z10"].notna().astype(float)
    w3 = np.where(has_sq, 0.00, 0.60) * df["fp3_z10"].notna().astype(float)
    ws = np.where(has_sq, 0.90, 0.00) * df["sq_z10"].notna().astype(float)
    wt = w1 + w2 + w3 + ws
    df["fp_z10_wavg"] = np.where(
        wt > 0,
        (w1 * df["fp1_z10"].fillna(0) + w2 * df["fp2_z10"].fillna(0) + w3 * df["fp3_z10"].fillna(0) + ws * df["sq_z10"].fillna(0)) / wt,
        np.nan,
    )
    df["fp_gap_t3_wavg"] = np.where(
        wt > 0,
        (w1 * df["fp1_gap_t3"].fillna(0) + w2 * df["fp2_gap_t3"].fillna(0) + w3 * df["fp3_gap_t3"].fillna(0) + ws * df["sq_gap_t3"].fillna(0)) / wt,
        np.nan,
    )
    df["fp_final_z10"] = df["sq_z10"].combine_first(df["fp3_z10"]).combine_first(df["fp2_z10"]).combine_first(df["fp1_z10"])
    df["fp_final_gap_t3"] = df["sq_gap_t3"].combine_first(df["fp3_gap_t3"]).combine_first(df["fp2_gap_t3"]).combine_first(df["fp1_gap_t3"])

    df["fp_z10_wavg"] = df["fp_z10_wavg"].fillna(df["comb_q_mu_rel_mean"])
    df["fp_final_z10"] = df["fp_final_z10"].fillna(df["fp_z10_wavg"])
    df["fp_gap_t3_wavg"] = df["fp_gap_t3_wavg"].fillna(df["comb_q_mu_rel_top"] * 0.45)
    df["fp_final_gap_t3"] = df["fp_final_gap_t3"].fillna(df["fp_gap_t3_wavg"])

    for col in ("fp_z10_wavg", "fp_final_z10", "fp_gap_t3_wavg", "fp_final_gap_t3"):
        df[f"{col}_rel_top"] = df[col] - df.groupby(["season", "round"])[col].transform("max")

    df["fp_exp_p1"] = np.exp(df["fp_final_gap_t3_rel_top"].clip(-4.0, 0.0) / 0.35)
    df["fp_wavg_exp_p1"] = np.exp(df["fp_gap_t3_wavg_rel_top"].clip(-4.0, 0.0) / 0.35)
    df["fp_z10_car_best"] = df.groupby(["season", "round", "constructor_lineage"])["fp_z10_wavg"].transform("max")
    tm_fp = df.groupby(["season", "round", "constructor_lineage"])["fp_z10_wavg"].transform("mean")
    df["fp_z10_vs_tm"] = 2.0 * (df["fp_z10_wavg"] - tm_fp)
    df["fp3_vs_fp2_z10_gain"] = (df["fp3_z10"] - df["fp2_z10"]).fillna(0.0).clip(-2.0, 2.0)

    car_fp_med = df.groupby(["season", "round"])["fp_z10_car_best"].transform("median")
    df["car_fp_surprise"] = (df["fp_z10_car_best"] - car_fp_med) - df["car_q_peak_mu"]
    df["drv_fp_surprise"] = df["fp_z10_wavg"] - df["pair_q_mu"]

    var_eff = np.maximum(df["car_q_var"].to_numpy(dtype=float) - 0.10, 0.02)
    w_fp_dyn = np.clip(var_eff / (var_eff + 0.55), 0.10, 0.78)
    df["bayes_fused_q"] = (1.0 - w_fp_dyn) * df["pair_q_mu"] + w_fp_dyn * df["fp_z10_wavg"]
    df["bayes_fused_q_rel_top"] = df["bayes_fused_q"] - df.groupby(["season", "round"])["bayes_fused_q"].transform("max")
    df["fp_x_reg_reset"] = df["fp_final_z10"] * df["is_reg_reset_early"]
    df["fp_gap_x_reg_reset"] = df["fp_final_gap_t3"] * df["is_reg_reset_early"]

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
    df["is_pole_x_overtake"] = df["is_pole"] * df["circ_overtake_diff"]
    df["is_p2"] = (grid_clean == 2.0).astype(float)
    df["is_p3"] = (grid_clean == 3.0).astype(float)
    df["is_p3_p5"] = ((grid_clean >= 3.0) & (grid_clean <= 5.0)).astype(float)
    df["is_clean_side"] = ((grid_clean.astype(int) % 2) == 1).astype(float)
    df["clean_side_front"] = df["is_clean_side"] * df["grid_inv"]
    # Surprise vs pre-weekend rating (detects one-lap over-performers / setup breakthroughs)
    df["quali_vs_prior_surprise"] = df["quali_pace_z"] - df["comb_q_mu_rel_mean"]

    # H9/H12: Strictly causal circuit Safety Car / VSC frequency (prior seasons only, EB-blended with static circ_sc_rate)
    sc_path = RAW / "openf1_safety_car.parquet"
    df["causal_sc_rate"] = df["circ_sc_rate"].astype(float)
    if sc_path.exists():
        sc_raw = pd.read_parquet(sc_path)
        sc_aligned = _align_openf1_to_races(sc_raw, races_df)
        if not sc_aligned.empty:
            sc_aligned = sc_aligned.merge(
                races_df[["season", "round", "circuit_id"]].drop_duplicates(["season", "round"]),
                on=["season", "round"],
                how="inner",
            )
            sc_aligned["_any_sc"] = ((sc_aligned["has_full_sc"] > 0) | (sc_aligned["has_vsc"] > 0)).astype(float)
            sc_by_cs = sc_aligned.groupby(["circuit_id", "season"], as_index=False)["_any_sc"].agg(
                sc_sum="sum", sc_n="count"
            )
            sc_map: dict[tuple[str, int], tuple[float, float]] = {}
            all_seasons = sorted(int(s) for s in df["season"].unique())
            for cid_g, grp in sc_by_cs.groupby("circuit_id"):
                for s_val in all_seasons:
                    prior = grp[grp["season"] < s_val]
                    if not prior.empty:
                        sc_map[(str(cid_g), s_val)] = (float(prior["sc_sum"].sum()), float(prior["sc_n"].sum()))
            if sc_map:
                prior_n = 4.0
                c_ids = df["circuit_id"].astype(str).tolist()
                s_ids = df["season"].astype(int).tolist()
                base_sc = df["circ_sc_rate"].to_numpy(dtype=float)
                causal_sc = base_sc.copy()
                for idx_i, (cid_i, s_i) in enumerate(zip(c_ids, s_ids)):
                    hit = sc_map.get((cid_i, s_i))
                    if hit is not None:
                        causal_sc[idx_i] = (prior_n * base_sc[idx_i] + hit[0]) / (prior_n + hit[1])
                df["causal_sc_rate"] = causal_sc

    # Binary targets (defragment before final column assignments)
    df = df.copy()
    df["y_win"] = (df["position"] == 1).astype(int)
    df["y_podium"] = (df["position"] <= 3).astype(int)
    df["y_top5"] = (df["position"] <= 5).astype(int)
    df["y_top6"] = (df["position"] <= 6).astype(int)
    df["y_top10"] = (df["position"] <= 10).astype(int)
    df["y_pole"] = (qpos_clean == 1.0).astype(int)

    if save:
        out_path = PROCESSED / "f1_features.parquet"
        df.to_parquet(out_path, index=False, compression="snappy")
        print(f"[features] Saved {len(df)} driver-race rows ({df['season'].min()}-{df['season'].max()}) -> {out_path}", flush=True)

    return df, engine
