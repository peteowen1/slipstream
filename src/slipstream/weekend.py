"""Automated Race-Weekend Multi-Stage Pricer (Stage 0 Pre-Weekend / Stage 1 Post-FP / Stage 2 Post-Quali).

Prices any upcoming 2027+ Grand Prix OR strictly causal historical replay
(e.g. 2026 Abu Dhabi GP Round 23) using:
  - Strictly pre-race Joint Constructor+Driver Kalman ratings
  - Circuit overtaking / downforce / power / street profile
  - Confirmed starting grid, qualifying pace gap, FIA grid penalties, and optional rain fraction
  - Coherent Top-5 Plackett-Luce Conditional-Logit + 10,000-draw DNF MC Simulator

Outputs mutually coherent probabilities for:
  - Race Winner (`p_win`, sum == 1.0)
  - Top-Scoring Constructor (`p_top_constructor`, sum == 1.0)
  - Podium Top 3 (`p_podium`, sum == 3.0)
  - Top 5 (`p_top5`, sum == 5.0)
  - Top 6 (`p_top6`, sum == 6.0)
  - Points Finish Top 10 (`p_top10`, sum == 10.0)
  - Top Driver H2H pairs (all intra-team teammate battles + top front-grid cross-team battles)

Writes machine-readable JSON to `data/processed/f1_weekend_forecast.json`.
"""

from __future__ import annotations

import copy
import json
import math
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .circuits import get_circuit_profile
from .features import (
    POLE_STAGE_FEATURES,
    PRE_WEEKEND_RACE_FEATURES,
    PRESEASON_TESTING_OVERLAY_ALPHA,
    STAGE_FEATURES,
    apply_preseason_testing_utility_overlay,
    build_feature_table,
)
from .finish_order import FinishOrderConfig, FinishOrderRankModel
from .live import CALENDAR_2027, get_2027_lineup_from_latest_grid, next_race
from .models import ConditionalLogitRaceModel, _softmax_groups, simulate_race_markets
from .paths import PROCESSED, RAW, ensure_dirs
from .ratings import F1KalmanEngine
from .season_sim import load_preseason_testing_priors
from .reliability import (
    ClassificationHazardConfig,
    ClassificationHazardModel,
    compute_causal_classification_features,
)
from .safety_car import (
    SafetyCarModel,
    build_safety_car_forecast,
    load_openf1_safety_car_history,
)

MODEL_VERSION = "slipstream_v1.3_kalman_openf1"
R2_BUCKET = "inthegame-data"
R2_PREFIX = "f1"
R2_WEEKEND_KEY = f"{R2_PREFIX}/f1_weekend_forecast.json"

OOS_PROVEN_STAGES: frozenset[str] = frozenset({"post_fp2", "post_quali"})

EXPORT_STAGE_TO_MODEL_STAGE: dict[str, str] = {
    "pre_weekend": "pre_weekend",
    "post_fp2": "post_fp",
    "post_fp": "post_fp",
    "post_quali": "post_quali",
}

CANONICAL_EXPORT_STAGE: dict[str, str] = {
    "pre_weekend": "pre_weekend",
    "post_fp2": "post_fp2",
    "post_fp": "post_fp2",
    "post_quali": "post_quali",
}

MARKET_REGISTRY_IDS: dict[str, str] = {
    "top_constructor": "slipstream_f1_top_constructor",
    "race_winner": "slipstream_f1_race_winner",
    "podium": "slipstream_f1_podium",
    "top5": "slipstream_f1_top5",
    "top6": "slipstream_f1_top6",
    "top10": "slipstream_f1_top10",
    "to_be_classified": "slipstream_f1_to_be_classified",
    "pole": "slipstream_f1_pole",
    "h2h": "slipstream_f1_h2h",
    "safety_car": "slipstream_f1_safety_car",
}

GP_ID_TO_NAME: dict[str, str] = {
    "abu-dhabi": "Abu Dhabi Grand Prix",
    "australia": "Australian Grand Prix",
    "austria": "Austrian Grand Prix",
    "azerbaijan": "Azerbaijan Grand Prix",
    "bahrain": "Bahrain Grand Prix",
    "barcelona-catalunya": "Barcelona-Catalunya Grand Prix",
    "belgium": "Belgian Grand Prix",
    "canada": "Canadian Grand Prix",
    "china": "Chinese Grand Prix",
    "emilia-romagna": "Emilia Romagna Grand Prix",
    "great-britain": "British Grand Prix",
    "hungary": "Hungarian Grand Prix",
    "italy": "Italian Grand Prix",
    "japan": "Japanese Grand Prix",
    "las-vegas": "Las Vegas Grand Prix",
    "mexico": "Mexico City Grand Prix",
    "miami": "Miami Grand Prix",
    "monaco": "Monaco Grand Prix",
    "netherlands": "Dutch Grand Prix",
    "portugal": "Portuguese Grand Prix",
    "qatar": "Qatar Grand Prix",
    "sao-paulo": "Sao Paulo Grand Prix",
    "saudi-arabia": "Saudi Arabian Grand Prix",
    "singapore": "Singapore Grand Prix",
    "spain": "Spanish Grand Prix",
    "turkey": "Turkish Grand Prix",
    "united-states": "United States Grand Prix",
}


def _apply_grid_overrides(
    race_df: pd.DataFrame,
    grid_overrides: list[dict[str, Any]] | None,
    circuit_id: str,
) -> pd.DataFrame:
    """Apply confirmed qualifying / starting grid / penalty / FP overrides to a single-race DataFrame."""
    df = race_df.copy()
    prof = get_circuit_profile(circuit_id)

    if grid_overrides:
        by_did = {str(o["driver_id"]): o for o in grid_overrides if o.get("driver_id")}
        by_code = {str(o["driver_code"]).upper(): o for o in grid_overrides if o.get("driver_code")}
        for idx, row in df.iterrows():
            ov = by_did.get(str(row["driver_id"])) or by_code.get(str(row.get("driver_code", "")).upper())
            if not ov:
                continue
            for col in ("grid", "quali_pos", "quali_gap_pct", "fp2_z", "fp3_z", "fp_wavg_z", "fp_longrun_z"):
                if col in ov and ov[col] is not None:
                    df.at[idx, col] = float(ov[col])
            if "grid_penalty_places" in ov and ov["grid_penalty_places"] is not None:
                df.at[idx, "_explicit_penalty"] = float(ov["grid_penalty_places"])

    # Recompute derived Stage 2 grid & qualifying features cleanly so overrides stay 100% consistent
    grid_clean = pd.to_numeric(df.get("grid", 10), errors="coerce").fillna(20).clip(1, 22).astype(float)
    qpos_clean = pd.to_numeric(df.get("quali_pos", grid_clean), errors="coerce").fillna(grid_clean).clip(1, 22).astype(float)
    qgap = pd.to_numeric(df.get("quali_gap_pct", np.nan), errors="coerce")
    if qgap.notna().sum() >= 6:
        med_q = float(qgap.median())
        sd_q = max(float(qgap.std()), 0.35)
        quali_z = ((med_q - qgap) / sd_q).clip(-3.0, 3.0)
    else:
        quali_z = pd.Series(np.nan, index=df.index)
    quali_z_fb = (10.5 - qpos_clean) / 5.5

    df["grid_clean"] = grid_clean
    df["quali_pos"] = qpos_clean
    df["quali_pace_z"] = quali_z.fillna(quali_z_fb)
    df["quali_pace_rel_pole"] = df["quali_pace_z"] - float(df["quali_pace_z"].max())
    df["car_quali_pace_z"] = df.groupby("constructor_lineage")["quali_pace_z"].transform("max")
    df["grid_log"] = -np.log(grid_clean)
    df["grid_inv"] = 1.0 / grid_clean
    df["grid_x_overtake"] = df["grid_log"] * prof.overtake_diff
    if "_explicit_penalty" in df.columns:
        df["grid_penalty_places"] = df["_explicit_penalty"].fillna(grid_clean - qpos_clean).clip(-5.0, 15.0)
        df.drop(columns=["_explicit_penalty"], inplace=True)
    else:
        df["grid_penalty_places"] = (grid_clean - qpos_clean).clip(-5.0, 15.0)
    df["is_front_row"] = (grid_clean <= 2.0).astype(float)
    df["is_pole"] = (grid_clean == 1.0).astype(float)
    df["is_pole_x_overtake"] = df["is_pole"] * prof.overtake_diff
    df["is_p2"] = (grid_clean == 2.0).astype(float)
    df["is_p3"] = (grid_clean == 3.0).astype(float)
    df["is_p3_p5"] = ((grid_clean >= 3.0) & (grid_clean <= 5.0)).astype(float)
    df["is_clean_side"] = ((grid_clean.astype(int) % 2) == 1).astype(float)
    df["clean_side_front"] = df["is_clean_side"] * df["grid_inv"]
    df["quali_vs_prior_surprise"] = df["quali_pace_z"] - df["comb_q_mu_rel_mean"]
    return df


def _build_upcoming_race_df(
    engine: F1KalmanEngine,
    season: int,
    round_num: int,
    race_name: str,
    circuit_id: str,
    lineup_df: pd.DataFrame,
    is_wet: float = 0.0,
    grid_overrides: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Build a zero-leakage single-race feature table for an upcoming Grand Prix."""
    eng = copy.deepcopy(engine)
    if eng.current_season is not None and season > eng.current_season:
        eng._apply_offseason_transition(season)
        eng.current_season = season

    rows = []
    for i, lrow in lineup_df.reset_index(drop=True).iterrows():
        snap = eng.snapshot_entry(
            driver_id=str(lrow["driver_id"]),
            constructor_id=str(lrow["constructor_lineage"]),
            circuit_id=circuit_id,
            season=season,
            is_wet=is_wet,
        )
        snap.update({
            "season": season,
            "round": round_num,
            "race_name": race_name,
            "circuit_id": circuit_id,
            "driver_id": str(lrow["driver_id"]),
            "driver_name": str(lrow["driver_name"]),
            "driver_code": str(lrow.get("driver_code", "")),
            "constructor_lineage": str(lrow["constructor_lineage"]),
            "constructor_name": str(lrow.get("constructor_name", lrow["constructor_lineage"])),
            "is_wet": float(is_wet),
            "grid": float(i + 1),
            "quali_pos": float(i + 1),
            "quali_gap_pct": np.nan,
        })
        rows.append(snap)

    df = pd.DataFrame(rows)
    # Within-race relative Kalman features (matching ratings.py run_history exactly)
    for col in ("comb_q_mu", "comb_r_mu", "comb_fast_mu", "car_q_mu", "car_r_mu", "car_q_fast", "car_r_fast", "drv_q_mu", "drv_r_mu"):
        df[f"{col}_rel_top"] = df[col] - float(df[col].max())
        df[f"{col}_rel_mean"] = df[col] - float(df[col].mean())
    tm_mean = df.groupby("constructor_lineage")["drv_q_mu"].transform("mean")
    df["drv_q_vs_teammate"] = 2.0 * (df["drv_q_mu"] - tm_mean)

    for col in ("drv_season_pts", "car_season_pts"):
        mx = float(df[col].max())
        df[f"{col}_rel"] = df[col] / mx if mx > 0 else 0.0

    # Stage 1 defaults (fall back to Kalman prior unless overrides supply FP pace)
    df["fp_has_data"] = 0.0
    df["sprint_has_data"] = 0.0
    df["fp_wavg_z"] = df["comb_q_mu_rel_mean"]
    df["fp3_z"] = df["fp_wavg_z"]
    df["fp2_z"] = df["fp_wavg_z"]
    df["fp_longrun_z"] = df["comb_r_mu_rel_mean"]
    df["sprint_pace_z"] = df["fp_wavg_z"]
    if grid_overrides:
        has_fp = any(
            any(k in o and o[k] is not None for k in ("fp2_z", "fp3_z", "fp_wavg_z", "fp_longrun_z"))
            for o in grid_overrides
        )
        if has_fp:
            df["fp_has_data"] = 1.0

    # If no explicit grid overrides for an upcoming race, order default grid by comb_q_mu
    if not grid_overrides:
        q_order = df["comb_q_mu"].rank(ascending=False, method="first")
        df["grid"] = q_order
        df["quali_pos"] = q_order

    df = _apply_grid_overrides(df, grid_overrides, circuit_id)
    df["fp_wavg_rel_top"] = df["fp_wavg_z"] - float(df["fp_wavg_z"].max())
    df["fp_car_wavg_z"] = df.groupby("constructor_lineage")["fp_wavg_z"].transform("max")
    df["fp_vs_prior_surprise"] = df["fp_wavg_z"] - df["comb_q_mu_rel_mean"]

    # Pole v1.2 state-space & physical FP fallbacks for upcoming live races
    df["pair_q_mu"] = df["comb_q_mu"]
    df["pair_q_fast"] = df["car_q_fast"] + df["drv_q_mu"]
    df["pair_q_phys"] = df["comb_q_mu"] * 0.45 - 0.8
    df["car_q_peak_mu"] = df["car_q_mu"]
    df["car_q_peak_fast"] = df["car_q_fast"]
    df["car_q_peak_phys"] = df["car_q_mu"] * 0.45 - 0.8
    df["comb_q_fast_pure"] = df["car_q_fast"] + df["drv_q_mu"] + df["car_circ_aff"] + df["drv_circ_aff"]
    df["comb_peak_q"] = df["car_q_mu"] + 0.325 * df["drv_q_vs_teammate"]
    df["car_recent_poles"] = 0.0
    df["car_recent_fr"] = 0.0
    df["drv_tm_q_fast"] = 0.5 * df["drv_q_vs_teammate"]
    df["drv_tm_q_slow"] = 0.5 * df["drv_q_vs_teammate"]
    df["drv_recent_poles"] = df["drv_recent_wins"]
    df["drv_recent_fr"] = df["drv_recent_podiums"] * 0.6
    df["drv_circ_q_hist"] = df["drv_circ_aff"]
    df["is_reg_reset_early"] = 0.0
    for col in ("pair_q_mu", "pair_q_fast", "pair_q_phys", "car_q_peak_mu", "car_q_peak_fast", "comb_peak_q", "comb_q_fast_pure"):
        df[f"{col}_rel_top"] = df[col] - float(df[col].max())

    # Pre-weekend race peak/pair fallbacks + pre-R1 Bahrain Testing prior for upcoming live races
    df["pair_r_mu"] = df["comb_r_mu"]
    df["pair_r_fast"] = df["car_r_fast"] + df["drv_r_mu"]
    df["car_r_peak_mu"] = df["car_r_mu"]
    df["car_r_peak_fast"] = df["car_r_fast"]
    for col in ("pair_r_mu", "pair_r_fast", "car_r_peak_mu", "car_r_peak_fast"):
        df[f"{col}_rel_top"] = df[col] - float(df[col].max())

    tp = load_preseason_testing_priors(season)
    df["test_car_z"] = [float(tp.get(str(c), 0.0)) for c in df["constructor_lineage"]]
    df["test_has"] = [1.0 if str(c) in tp else 0.0 for c in df["constructor_lineage"]]

    df["fp_z10_wavg"] = df["fp_wavg_z"]
    df["fp_final_z10"] = df["fp3_z"]
    df["fp_gap_t3_wavg"] = df["fp_wavg_rel_top"] * 0.45
    df["fp_final_gap_t3"] = (df["fp3_z"] - float(df["fp3_z"].max())) * 0.45
    for col in ("fp_z10_wavg", "fp_final_z10", "fp_gap_t3_wavg", "fp_final_gap_t3"):
        df[f"{col}_rel_top"] = df[col] - float(df[col].max())
    df["fp_exp_p1"] = np.exp(df["fp_final_gap_t3_rel_top"].clip(-4.0, 0.0) / 0.35)
    df["fp_wavg_exp_p1"] = np.exp(df["fp_gap_t3_wavg_rel_top"].clip(-4.0, 0.0) / 0.35)
    df["fp_z10_car_best"] = df.groupby("constructor_lineage")["fp_z10_wavg"].transform("max")
    tm_fp = df.groupby("constructor_lineage")["fp_z10_wavg"].transform("mean")
    df["fp_z10_vs_tm"] = 2.0 * (df["fp_z10_wavg"] - tm_fp)
    df["fp3_vs_fp2_z10_gain"] = (df["fp3_z"] - df["fp2_z"]).clip(-2.0, 2.0)
    df["car_fp_surprise"] = (df["fp_z10_car_best"] - float(df["fp_z10_car_best"].median())) - df["car_q_peak_mu"]
    df["drv_fp_surprise"] = df["fp_z10_wavg"] - df["pair_q_mu"]
    var_eff = np.maximum(df["car_q_var"].to_numpy(dtype=float) - 0.10, 0.02)
    w_fp_dyn = np.clip(var_eff / (var_eff + 0.55), 0.10, 0.78)
    df["bayes_fused_q"] = (1.0 - w_fp_dyn) * df["pair_q_mu"] + w_fp_dyn * df["fp_z10_wavg"]
    df["bayes_fused_q_rel_top"] = df["bayes_fused_q"] - float(df["bayes_fused_q"].max())
    df["fp_x_reg_reset"] = 0.0
    df["fp_gap_x_reg_reset"] = 0.0
    return df


def _extract_top_h2h_pairs(
    sim_df: pd.DataFrame,
    h2h_df: pd.DataFrame,
    max_cross_pairs: int = 10,
) -> list[dict[str, Any]]:
    """Build curated Driver H2H pairs: all teammate battles + top front-grid cross-team battles."""
    info = {
        str(r["driver_id"]): {
            "driver_name": str(r["driver_name"]),
            "driver_code": str(r["driver_code"]),
            "constructor_lineage": str(r["constructor_lineage"]),
            "constructor_name": str(r["constructor_name"]),
            "p_win": float(r["sim_p_win"]),
            "exp_pos": float(r["sim_exp_pos"]),
        }
        for _, r in sim_df.iterrows()
    }
    pairs: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def _add_pair(da: str, db: str, mtype: str) -> None:
        key = (min(da, db), max(da, db))
        if key in seen or da not in h2h_df.index or db not in h2h_df.columns:
            return
        seen.add(key)
        p_ab = float(h2h_df.loc[da, db])
        p_ba = float(h2h_df.loc[db, da])
        # Put the slight favorite as driver_a for clean display
        if p_ba > p_ab:
            da, db = db, da
            p_ab, p_ba = p_ba, p_ab
        pairs.append({
            "matchup_type": mtype,
            "driver_a": da,
            "driver_a_name": info[da]["driver_name"],
            "driver_a_code": info[da]["driver_code"],
            "driver_a_team": info[da]["constructor_name"],
            "driver_b": db,
            "driver_b_name": info[db]["driver_name"],
            "driver_b_code": info[db]["driver_code"],
            "driver_b_team": info[db]["constructor_name"],
            "p_a_beats_b": round(p_ab, 4),
            "p_b_beats_a": round(p_ba, 4),
            "fair_odds_a": round(1.0 / max(p_ab, 1e-4), 2),
            "fair_odds_b": round(1.0 / max(p_ba, 1e-4), 2),
        })

    # 1. All teammate H2H battles (sorted by team strength)
    team_order = (
        sim_df.groupby("constructor_lineage")["sim_exp_pos"].min().sort_values().index.tolist()
    )
    for cid in team_order:
        mates = sim_df[sim_df["constructor_lineage"] == cid]["driver_id"].astype(str).tolist()
        if len(mates) >= 2:
            _add_pair(mates[0], mates[1], "teammate")

    # 2. Top front-grid cross-team battles (adjacent pairs among top 8 expected finishers)
    top_drvs = sim_df.sort_values("sim_exp_pos")["driver_id"].astype(str).tolist()[:8]
    added_cross = 0
    for i in range(len(top_drvs)):
        for j in range(i + 1, len(top_drvs)):
            da, db = top_drvs[i], top_drvs[j]
            if info[da]["constructor_lineage"] == info[db]["constructor_lineage"]:
                continue
            p_ab = float(h2h_df.loc[da, db])
            # Prefer competitive matchups (within 25%–75%)
            if 0.25 <= p_ab <= 0.75:
                _add_pair(da, db, "front_grid")
                added_cross += 1
                if added_cross >= max_cross_pairs:
                    break
        if added_cross >= max_cross_pairs:
            break

    return pairs


def price_race_weekend(
    season: int | None = None,
    round_num: int | None = None,
    stage: str = "post_quali",
    grid_overrides: list[dict[str, Any]] | None = None,
    is_wet: float | None = None,
    n_sims: int = 10_000,
    l2_reg: float = 6.0,
    pl_top_k: int = 5,
    gumbel_scale: float = 1.18,
    seed: int = 42,
    save: bool = True,
    out_path: Path | None = None,
    feat_df: pd.DataFrame | None = None,
    engine: F1KalmanEngine | None = None,
) -> dict[str, Any]:
    """Price any upcoming or historical replay Grand Prix cleanly with coherent MC probabilities."""
    assert stage in STAGE_FEATURES, f"Unknown stage '{stage}', expected one of {list(STAGE_FEATURES)}"
    ensure_dirs()

    if feat_df is None or engine is None:
        feat_df, engine = build_feature_table(save=False)

    # Resolve target race (default: next upcoming race on the 2027 calendar)
    if season is None or round_num is None:
        nxt = next_race()
        season = int(season or 2027)
        round_num = int(round_num or nxt["round"])

    match = feat_df[(feat_df["season"] == season) & (feat_df["round"] == round_num)].copy()
    is_replay = not match.empty

    if is_replay:
        # Strictly causal training on races BEFORE (season, round_num)
        train_mask = (
            ((feat_df["season"] < season) | ((feat_df["season"] == season) & (feat_df["round"] < round_num)))
            & (feat_df["season"] >= 2010)
        )
        train_df = feat_df[train_mask].copy()
        race_df = match.sort_values("driver_id").reset_index(drop=True)
        race_name = str(race_df["race_name"].iloc[0])
        circuit_id = str(race_df["circuit_id"].iloc[0])
        if is_wet is not None:
            race_df["is_wet"] = float(is_wet)
        if grid_overrides:
            race_df = _apply_grid_overrides(race_df, grid_overrides, circuit_id)
        wet_used = float(race_df["is_wet"].iloc[0]) if "is_wet" in race_df.columns else 0.0
    else:
        train_df = feat_df[feat_df["season"] >= 2010].copy()
        cal_match = [c for c in CALENDAR_2027 if int(c["round"]) == int(round_num)]
        if cal_match:
            race_name = str(cal_match[0]["race_name"])
            circuit_id = str(cal_match[0]["circuit_id"])
        else:
            race_name = f"Grand Prix Round {round_num}"
            circuit_id = "bahrain"
        lineup = get_2027_lineup_from_latest_grid()
        wet_used = float(is_wet) if is_wet is not None else 0.0
        race_df = _build_upcoming_race_df(
            engine=engine,
            season=season,
            round_num=round_num,
            race_name=race_name,
            circuit_id=circuit_id,
            lineup_df=lineup,
            is_wet=wet_used,
            grid_overrides=grid_overrides,
        )

    n_train_races = int(train_df[["season", "round"]].drop_duplicates().shape[0])
    if stage == "pre_weekend" and all(c in train_df.columns and c in race_df.columns for c in PRE_WEEKEND_RACE_FEATURES):
        fcols = PRE_WEEKEND_RACE_FEATURES
        race_l2 = 25.0 if l2_reg == 6.0 else l2_reg
    else:
        fcols = STAGE_FEATURES[stage]
        race_l2 = l2_reg
    model = ConditionalLogitRaceModel(
        feature_cols=fcols,
        l2_reg=race_l2,
        pl_top_k=pl_top_k,
    ).fit(train_df, rank_col="position", target_col="y_win")

    u_race = model.predict_utility(race_df)
    if stage == "pre_weekend":
        u_race = apply_preseason_testing_utility_overlay(u_race, race_df, alpha=PRESEASON_TESTING_OVERLAY_ALPHA)
    gids_race = race_df["season"].to_numpy(dtype=np.int64) * 1000 + race_df["round"].to_numpy(dtype=np.int64)
    p_win_exact = _softmax_groups(u_race, gids_race)

    # For pre-qualifying stages (`pre_weekend` / `post_fp`), also compute strictly zero-leakage Pole odds!
    p_pole_map: dict[str, float] = {}
    if stage in POLE_STAGE_FEATURES:
        pole_cols = [c for c in POLE_STAGE_FEATURES[stage] if c in train_df.columns and c in race_df.columns]
        pole_l2 = 80.0 if stage == "pre_weekend" else 25.0
        pole_model = ConditionalLogitRaceModel(
            feature_cols=pole_cols,
            l2_reg=pole_l2,
            pl_top_k=pl_top_k,
        ).fit(train_df, rank_col="quali_pos", target_col="y_pole")
        pole_model.calibrate_temperature_oof(train_df, rank_col="quali_pos", target_col="y_pole", n_cal_seasons=4)
        u_pole = apply_preseason_testing_utility_overlay(
            pole_model.predict_utility(race_df), race_df, alpha=PRESEASON_TESTING_OVERLAY_ALPHA
        )
        p_pole_arr = _softmax_groups(u_pole, gids_race)
        p_pole_map = dict(zip(race_df["driver_id"].astype(str), p_pole_arr.astype(float)))

    sim_df, h2h_df = simulate_race_markets(
        race_df,
        utilities=u_race,
        dnf_probs=race_df["est_dnf_prob"].to_numpy(),
        epistemic_sd=race_df["comb_r_sd"].to_numpy(),
        n_sims=n_sims,
        gumbel_scale=gumbel_scale,
        seed=seed,
        return_h2h=True,
    )
    sim_df["p_win_cl"] = p_win_exact
    sim_df["grid"] = race_df["grid_clean"].astype(int).to_numpy()
    sim_df["quali_pos"] = race_df["quali_pos"].fillna(race_df["grid_clean"]).astype(int).to_numpy()
    sim_df["grid_penalty_places"] = race_df["grid_penalty_places"].astype(float).to_numpy()
    sim_df["est_dnf_prob"] = race_df["est_dnf_prob"].astype(float).to_numpy()
    if is_replay and "position" in race_df.columns:
        sim_df["actual_pos"] = race_df["position"].astype(int).to_numpy()

    # Format drivers sorted by sim_p_win descending
    drivers_out = []
    for _, r in sim_df.sort_values(["sim_p_win", "sim_exp_pos"], ascending=[False, True]).iterrows():
        pw = float(r["sim_p_win"])
        pp = float(r["sim_p_podium"])
        rec: dict[str, Any] = {
            "driver_id": str(r["driver_id"]),
            "driver_name": str(r["driver_name"]),
            "driver_code": str(r["driver_code"]),
            "constructor_lineage": str(r["constructor_lineage"]),
            "constructor_name": str(r["constructor_name"]),
            "grid": int(r["grid"]),
            "quali_pos": int(r["quali_pos"]),
            "grid_penalty_places": round(float(r["grid_penalty_places"]), 1),
            "p_win": round(pw, 5),
            "p_win_cl": round(float(r["p_win_cl"]), 5),
            "fair_win_odds": round(1.0 / max(pw, 1e-4), 2),
            "p_podium": round(pp, 5),
            "fair_podium_odds": round(1.0 / max(pp, 1e-4), 2),
            "p_top5": round(float(r["sim_p_top5"]), 5),
            "p_top6": round(float(r["sim_p_top6"]), 5),
            "p_top10": round(float(r["sim_p_top10"]), 5),
            "exp_pos": round(float(r["sim_exp_pos"]), 2),
            "exp_pts": round(float(r["sim_exp_pts"]), 2),
            "est_dnf_prob": round(float(r["est_dnf_prob"]), 4),
        }
        if p_pole_map:
            ppole = float(p_pole_map.get(str(r["driver_id"]), 0.0))
            rec["p_pole"] = round(ppole, 5)
            rec["fair_pole_odds"] = round(1.0 / max(ppole, 1e-4), 2)
        if is_replay and "actual_pos" in r:
            rec["actual_pos"] = int(r["actual_pos"])
        drivers_out.append(rec)

    # Format constructors sorted by sim_p_top_constructor descending
    con_rows = []
    for cid, grp in sim_df.groupby("constructor_lineage"):
        ptc = float(grp["sim_p_top_constructor"].iloc[0])
        crec: dict[str, Any] = {
            "constructor_lineage": str(cid),
            "constructor_name": str(grp["constructor_name"].iloc[0]),
            "drivers": grp["driver_code"].astype(str).tolist(),
            "p_top_constructor": round(ptc, 5),
            "fair_odds": round(1.0 / max(ptc, 1e-4), 2),
            "p_any_win": round(float(grp["sim_p_win"].sum()), 5),
            "exp_pts": round(float(grp["sim_exp_pts"].sum()), 2),
        }
        if p_pole_map:
            cpole = sum(float(p_pole_map.get(str(d), 0.0)) for d in grp["driver_id"].astype(str))
            crec["p_constructor_pole"] = round(cpole, 5)
            crec["fair_pole_odds"] = round(1.0 / max(cpole, 1e-4), 2)
        con_rows.append(crec)
    con_rows.sort(key=lambda x: (-x["p_top_constructor"], -x["exp_pts"]))

    h2h_pairs = _extract_top_h2h_pairs(sim_df, h2h_df, max_cross_pairs=10)
    prof = get_circuit_profile(circuit_id)

    coherence: dict[str, float] = {
        "sum_p_win": round(float(sim_df["sim_p_win"].sum()), 4),
        "sum_p_top_constructor": round(sum(c["p_top_constructor"] for c in con_rows), 4),
        "sum_p_podium": round(float(sim_df["sim_p_podium"].sum()), 4),
        "sum_p_top5": round(float(sim_df["sim_p_top5"].sum()), 4),
        "sum_p_top6": round(float(sim_df["sim_p_top6"].sum()), 4),
        "sum_p_top10": round(float(sim_df["sim_p_top10"].sum()), 4),
    }
    if p_pole_map:
        coherence["sum_p_pole"] = round(float(sum(p_pole_map.values())), 4)

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "replay" if is_replay else "live",
        "season": int(season),
        "round": int(round_num),
        "race_name": race_name,
        "circuit_id": circuit_id,
        "circuit_profile": {
            "overtake_diff": prof.overtake_diff,
            "downforce": prof.downforce,
            "power_sens": prof.power_sens,
            "is_street": prof.is_street,
            "tyre_deg": prof.tyre_deg,
            "sc_base_rate": prof.sc_base_rate,
        },
        "stage": stage,
        "is_wet": round(wet_used, 3),
        "n_sims": int(n_sims),
        "n_train_races": n_train_races,
        "coherence": coherence,
        "drivers": drivers_out,
        "constructors": con_rows,
        "h2h_pairs": h2h_pairs,
    }

    if save:
        dest = out_path or (PROCESSED / "f1_weekend_forecast.json")
        dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[weekend] Wrote {season} R{round_num} {race_name} ({stage}) -> {dest}", flush=True)

    return payload


def normalize_export_stage(stage: str) -> tuple[str, str]:
    """Return `(export_stage, model_stage)` mapping `post_fp`/`post_fp2` cleanly."""
    key = str(stage or "").strip().lower()
    if key not in EXPORT_STAGE_TO_MODEL_STAGE:
        raise ValueError(
            f"Unknown stage '{stage}'; expected one of pre_weekend, post_fp2, post_quali"
        )
    return CANONICAL_EXPORT_STAGE[key], EXPORT_STAGE_TO_MODEL_STAGE[key]


def _fair_odds(p: float) -> float:
    return round(1.0 / max(float(p), 1e-4), 2)


def round_preserving_sum(
    probs: list[float],
    target_sum: float,
    decimals: int = 6,
) -> list[float]:
    """Round probabilities in [0, 1] via largest-remainder so sum equals target_sum exactly."""
    n = len(probs)
    if n == 0:
        return []
    scale = 10**decimals
    target_units = int(round(float(target_sum) * scale))
    clamped = [min(1.0, max(0.0, float(p))) for p in probs]
    scaled = [p * scale for p in clamped]
    floors = [min(scale, max(0, math.floor(s))) for s in scaled]
    rems = [s - f for s, f in zip(scaled, floors)]

    diff = target_units - sum(floors)
    while diff > 0:
        elig = [i for i in range(n) if floors[i] < scale]
        if not elig:
            break
        elig.sort(key=lambda i: (-rems[i], -scaled[i], i))
        step = min(diff, len(elig))
        for idx in elig[:step]:
            floors[idx] += 1
        diff -= step
    while diff < 0:
        elig = [i for i in range(n) if floors[i] > 0]
        if not elig:
            break
        elig.sort(key=lambda i: (rems[i], scaled[i], i))
        step = min(-diff, len(elig))
        for idx in elig[:step]:
            floors[idx] -= 1
        diff += step

    return [round(f / scale, decimals) for f in floors]


def _clean_gp_name(gp_id: str | None, fallback_race_name: str) -> str:
    if gp_id:
        key = str(gp_id).strip().lower()
        if key in GP_ID_TO_NAME:
            return GP_ID_TO_NAME[key]
        return f"{key.replace('-', ' ').title()} Grand Prix"
    return str(fallback_race_name)


def resolve_target_race(
    feat_df: pd.DataFrame,
    season: int | None = None,
    round_num: int | None = None,
    upcoming: bool = False,
    now_utc: datetime | None = None,
) -> tuple[int, int]:
    """Resolve `(season, round)` for export, supporting auto-detection of upcoming or latest GP."""
    if season is not None and round_num is not None:
        return int(season), int(round_num)

    if season is not None:
        sub = feat_df[feat_df["season"] == int(season)]
        if not sub.empty:
            return int(season), int(sub["round"].max())
        return int(season), 1

    now = now_utc or datetime.now(timezone.utc)
    if upcoming:
        for cal in CALENDAR_2027:
            dt = datetime.fromisoformat(f"{cal['date']}T15:00:00+00:00")
            if dt >= now:
                return 2027, int(cal["round"])
        return 2027, int(CALENDAR_2027[0]["round"])

    # Auto-detect: if an upcoming 2027 GP is within the next 10 days, select it;
    # otherwise select the latest completed GP in historical features.
    for cal in CALENDAR_2027:
        dt = datetime.fromisoformat(f"{cal['date']}T15:00:00+00:00")
        days_until = (dt - now).total_seconds() / 86400.0
        if -1.0 <= days_until <= 10.0:
            return 2027, int(cal["round"])

    latest = feat_df.sort_values(["season", "round"]).iloc[-1]
    return int(latest["season"]), int(latest["round"])


def resolve_race_metadata(
    season: int,
    round_num: int,
    fallback_race_name: str,
    circuit_id: str,
) -> tuple[str, str]:
    """Return clean `(gp_name, race_start_utc)` from F1DB races table or 2027 calendar."""
    races_path = RAW / "f1_races.parquet"
    if races_path.exists():
        races_df = pd.read_parquet(races_path)
        rm = races_df[(races_df["season"] == int(season)) & (races_df["round"] == int(round_num))]
        if not rm.empty:
            row = rm.iloc[0]
            gp_id = row.get("grandPrixId") if "grandPrixId" in rm.columns else None
            gp_name = _clean_gp_name(gp_id, str(row.get("race_name", fallback_race_name)))
            rdate = str(row.get("race_date") or "").strip()
            rtime = str(row.get("race_time_utc") or "14:00:00Z").strip()
            if rdate:
                if not rtime.endswith("Z") and "+" not in rtime:
                    rtime = f"{rtime}Z"
                race_start_utc = f"{rdate}T{rtime}"
            else:
                race_start_utc = f"{season}-01-01T14:00:00Z"
            return gp_name, race_start_utc

    cal_match = [c for c in CALENDAR_2027 if int(c["round"]) == int(round_num)]
    if cal_match:
        gp_name = str(cal_match[0]["race_name"])
        race_start_utc = f"{cal_match[0]['date']}T15:00:00Z"
        return gp_name, race_start_utc

    return str(fallback_race_name), f"{season}-03-14T15:00:00Z"


def validate_weekend_forecast_payload(
    payload: dict[str, Any],
    tol: float = 1e-6,
) -> None:
    """Assert schema, probability sum invariants, and strict oos_proven gating."""
    stage = payload["stage"]
    if stage not in ("pre_weekend", "post_fp2", "post_quali"):
        raise ValueError(f"Invalid export stage: {stage}")

    markets = payload["markets"]
    expected_sums = {
        "top_constructor": 1.0,
        "race_winner": 1.0,
        "pole": 1.0,
        "podium": 3.0,
        "top5": 5.0,
        "top6": 6.0,
        "top10": 10.0,
    }
    for mkt_name, target_sum in expected_sums.items():
        rows = markets[mkt_name]
        if not rows:
            raise ValueError(f"Market '{mkt_name}' is empty")
        total = sum(float(r["p_model"]) for r in rows)
        if abs(total - target_sum) > tol:
            raise ValueError(
                f"Market '{mkt_name}' probabilities sum to {total:.8f}, expected {target_sum:.1f}"
            )
        if mkt_name == "top_constructor":
            expected_proven = stage in OOS_PROVEN_STAGES
        elif mkt_name in ("top6", "top10"):
            expected_proven = stage == "post_quali"
        else:
            expected_proven = False
        expected_reg = MARKET_REGISTRY_IDS[mkt_name]
        for r in rows:
            p = float(r["p_model"])
            if p < -tol or p > 1.0 + tol:
                raise ValueError(f"Market '{mkt_name}' has out-of-range p_model={p}")
            if r["registry_id"] != expected_reg:
                raise ValueError(
                    f"Market '{mkt_name}' has registry_id={r['registry_id']!r}, expected {expected_reg!r}"
                )
            if bool(r["oos_proven"]) is not expected_proven:
                raise ValueError(
                    f"Market '{mkt_name}' at stage='{stage}' has oos_proven={r['oos_proven']!r}, "
                    f"expected {expected_proven!r}"
                )

    if "to_be_classified" in markets:
        tbc_rows = markets["to_be_classified"]
        if not tbc_rows:
            raise ValueError("Market 'to_be_classified' is empty")
        expected_tbc_proven = stage == "post_quali"
        for r in tbc_rows:
            p = float(r["p_model"])
            p_no = float(r.get("p_no", 1.0 - p))
            if p <= 0.0 or p >= 1.0 or abs((p + p_no) - 1.0) > tol:
                raise ValueError(f"Market 'to_be_classified' has invalid probability p={p}, p_no={p_no}")
            if r["registry_id"] != MARKET_REGISTRY_IDS["to_be_classified"]:
                raise ValueError(f"to_be_classified row has unexpected registry_id={r['registry_id']!r}")
            if bool(r["oos_proven"]) is not expected_tbc_proven:
                raise ValueError(
                    f"Market 'to_be_classified' at stage='{stage}' has oos_proven={r['oos_proven']!r}, "
                    f"expected {expected_tbc_proven!r}"
                )

    h2h_rows = markets["h2h"]
    if not h2h_rows:
        raise ValueError("Market 'h2h' is empty")
    for r in h2h_rows:
        pa = float(r["p_a"])
        pb = float(r["p_b"])
        if abs((pa + pb) - 1.0) > tol:
            raise ValueError(f"H2H pair {r['driver_a']} vs {r['driver_b']} sums to {pa + pb:.8f}")
        if r["registry_id"] != MARKET_REGISTRY_IDS["h2h"]:
            raise ValueError(f"H2H row has unexpected registry_id={r['registry_id']!r}")
        if r["oos_proven"] is not False:
            raise ValueError("H2H rows must have oos_proven=False")

    if "safety_car" in markets:
        sc_rows = markets["safety_car"]
        if len(sc_rows) != 2:
            raise ValueError(f"Market 'safety_car' must have 2 rows (Yes/No), got {len(sc_rows)}")
        sc_sum = sum(float(r["p_model"]) for r in sc_rows)
        if abs(sc_sum - 1.0) > tol:
            raise ValueError(f"Market 'safety_car' probabilities sum to {sc_sum:.8f}, expected 1.0")
        for r in sc_rows:
            if r["registry_id"] != MARKET_REGISTRY_IDS["safety_car"]:
                raise ValueError(f"safety_car row has unexpected registry_id={r['registry_id']!r}")


def export_f1_weekend_forecast(
    season: int | None = None,
    round_num: int | None = None,
    stage: str | None = None,
    upcoming: bool = False,
    grid_overrides: list[dict[str, Any]] | None = None,
    is_wet: float | None = None,
    n_sims: int = 10_000,
    l2_reg: float = 6.0,
    pl_top_k: int = 5,
    gumbel_scale: float = 1.18,
    seed: int = 42,
    save: bool = True,
    out_path: Path | None = None,
    feat_df: pd.DataFrame | None = None,
    engine: F1KalmanEngine | None = None,
) -> dict[str, Any]:
    """Export GP weekend forecasts in the stable betting hub schema using promoted v1.3 engine."""
    ensure_dirs()
    if feat_df is None or engine is None:
        feat_df, engine = build_feature_table(save=False)

    target_season, target_round = resolve_target_race(
        feat_df=feat_df,
        season=season,
        round_num=round_num,
        upcoming=upcoming,
    )

    match = feat_df[(feat_df["season"] == target_season) & (feat_df["round"] == target_round)].copy()
    is_replay = not match.empty

    if stage is None:
        stage_in = "post_quali" if (is_replay or grid_overrides) else "pre_weekend"
    else:
        stage_in = stage
    export_stage, model_stage = normalize_export_stage(stage_in)

    if is_replay:
        train_mask = (
            (
                (feat_df["season"] < target_season)
                | ((feat_df["season"] == target_season) & (feat_df["round"] < target_round))
            )
            & (feat_df["season"] >= 2010)
        )
        train_df = feat_df[train_mask].copy()
        race_df = match.sort_values("driver_id").reset_index(drop=True)
        race_name = str(race_df["race_name"].iloc[0])
        circuit_id = str(race_df["circuit_id"].iloc[0])
        if is_wet is not None:
            race_df["is_wet"] = float(is_wet)
        if grid_overrides:
            race_df = _apply_grid_overrides(race_df, grid_overrides, circuit_id)
        wet_used = float(race_df["is_wet"].iloc[0]) if "is_wet" in race_df.columns else 0.0
    else:
        train_df = feat_df[feat_df["season"] >= 2010].copy()
        cal_match = [c for c in CALENDAR_2027 if int(c["round"]) == int(target_round)]
        if cal_match:
            race_name = str(cal_match[0]["race_name"])
            circuit_id = str(cal_match[0]["circuit_id"])
        else:
            race_name = f"Grand Prix Round {target_round}"
            circuit_id = "bahrain"
        lineup = get_2027_lineup_from_latest_grid()
        wet_used = float(is_wet) if is_wet is not None else 0.0
        race_df = _build_upcoming_race_df(
            engine=engine,
            season=target_season,
            round_num=target_round,
            race_name=race_name,
            circuit_id=circuit_id,
            lineup_df=lineup,
            is_wet=wet_used,
            grid_overrides=grid_overrides,
        )

    n_train_races = int(train_df[["season", "round"]].drop_duplicates().shape[0])
    if model_stage == "pre_weekend" and all(c in train_df.columns and c in race_df.columns for c in PRE_WEEKEND_RACE_FEATURES):
        fcols = PRE_WEEKEND_RACE_FEATURES
        race_l2 = 25.0 if l2_reg == 6.0 else l2_reg
    else:
        fcols = STAGE_FEATURES[model_stage]
        race_l2 = l2_reg
    race_model = ConditionalLogitRaceModel(
        feature_cols=fcols,
        l2_reg=race_l2,
        pl_top_k=pl_top_k,
    ).fit(train_df, rank_col="position", target_col="y_win")
    u_race = race_model.predict_utility(race_df)
    if model_stage == "pre_weekend":
        u_race = apply_preseason_testing_utility_overlay(u_race, race_df, alpha=PRESEASON_TESTING_OVERLAY_ALPHA)

    # Strictly zero-leakage Pole model: NEVER uses post_quali features!
    pole_stage_internal = "pre_weekend" if model_stage == "pre_weekend" else "post_fp"
    pole_cols = [
        c for c in POLE_STAGE_FEATURES[pole_stage_internal]
        if c in train_df.columns and c in race_df.columns
    ]
    pole_l2 = 80.0 if pole_stage_internal == "pre_weekend" else 25.0
    pole_model = ConditionalLogitRaceModel(
        feature_cols=pole_cols,
        l2_reg=pole_l2,
        pl_top_k=pl_top_k,
    ).fit(train_df, rank_col="quali_pos", target_col="y_pole")
    pole_model.calibrate_temperature_oof(
        train_df, rank_col="quali_pos", target_col="y_pole", n_cal_seasons=4
    )
    gids_race = race_df["season"].to_numpy(dtype=np.int64) * 1000 + race_df["round"].to_numpy(dtype=np.int64)
    u_pole = apply_preseason_testing_utility_overlay(
        pole_model.predict_utility(race_df), race_df, alpha=PRESEASON_TESTING_OVERLAY_ALPHA
    )
    p_pole_arr = _softmax_groups(u_pole, gids_race)
    p_pole_map = dict(zip(race_df["driver_id"].astype(str), p_pole_arr.astype(float)))

    sim_df, h2h_df = simulate_race_markets(
        race_df,
        utilities=u_race,
        dnf_probs=race_df["est_dnf_prob"].to_numpy(),
        epistemic_sd=race_df["comb_r_sd"].to_numpy(),
        n_sims=n_sims,
        gumbel_scale=gumbel_scale,
        seed=seed,
        return_h2h=True,
    )
    sim_df["grid"] = race_df["grid_clean"].astype(int).to_numpy()
    sim_df["p_pole_raw"] = [float(p_pole_map.get(str(d), 0.0)) for d in sim_df["driver_id"]]

    # 1b. Strictly causal D-12 TO_BE_CLASSIFIED hazard + D-13 hybrid POINTS_FINISH (top10) & TOP_6_FINISH (top6)
    race_cls_df = race_df.copy()
    target_race_id = f"{target_season}_{target_round:02d}"
    if "race_id" not in race_cls_df.columns or race_cls_df["race_id"].isna().any():
        race_cls_df["race_id"] = target_race_id
    if "grid_pos" not in race_cls_df.columns:
        race_cls_df["grid_pos"] = race_cls_df["grid_clean"]
    # Strip any outcome fields on the target race to guarantee zero same-race leakage
    for _oc in ("laps", "position_text", "position_num", "is_dnf", "is_mech_dnf", "reason_retired"):
        if _oc in race_cls_df.columns:
            race_cls_df[_oc] = np.nan if _oc not in ("position_text", "reason_retired") else ""
    train_cls_df = train_df.copy()
    if "race_id" not in train_cls_df.columns:
        train_cls_df["race_id"] = (
            train_cls_df["season"].astype(int).astype(str)
            + "_"
            + train_cls_df["round"].astype(int).astype(str).str.zfill(2)
        )
    comb_cls = pd.concat([train_cls_df, race_cls_df], ignore_index=True)
    cls_feat = compute_causal_classification_features(comb_cls, cfg=ClassificationHazardConfig())
    tr_cls_mask = (cls_feat["season"] < target_season) | (
        (cls_feat["season"] == target_season) & (cls_feat["round"] < target_round)
    )
    te_cls = cls_feat[~tr_cls_mask].copy()
    tr_cls = cls_feat[tr_cls_mask & (cls_feat["season"] >= 2010)].copy()
    if len(tr_cls) >= 50 and len(te_cls) == len(race_df):
        cls_mdl = ClassificationHazardModel().fit(tr_cls, ref_season=float(target_season))
        p_cls_arr = cls_mdl.predict_proba(te_cls)
    else:
        p_cls_arr = np.clip(1.0 - race_df["est_dnf_prob"].to_numpy(dtype=float), 0.15, 0.98)
    p_cls_map = dict(zip(te_cls["driver_id"].astype(str), p_cls_arr.astype(float)))
    d12_p_cls = np.array([float(p_cls_map.get(str(d), 0.85)) for d in race_df["driver_id"]], dtype=float)
    d12_dnf = np.clip(1.0 - d12_p_cls, 0.01, 0.45)

    sim_df["p_classified"] = [float(p_cls_map.get(str(d), 0.85)) for d in sim_df["driver_id"]]

    if export_stage == "post_quali" and len(train_cls_df) >= 100:
        pl_d12_df = simulate_race_markets(
            race_df,
            utilities=u_race,
            dnf_probs=d12_dnf,
            epistemic_sd=race_df["comb_r_sd"].to_numpy(),
            n_sims=n_sims,
            gumbel_scale=gumbel_scale,
            seed=seed,
            return_h2h=False,
        )
        fo_cfg = FinishOrderConfig(n_sims=n_sims, gumbel_scale=gumbel_scale)
        fo_mdl = FinishOrderRankModel(fo_cfg).fit(train_cls_df, ref_season=float(target_season))
        fo_df = fo_mdl.simulate_race(race_cls_df, dnf_probs=d12_dnf, n_sims=n_sims, seed=seed + 17)
        w_fo = float(fo_cfg.blend_weight_fo)
        w_pl = 1.0 - w_fo
        pl_top10_map = dict(zip(pl_d12_df["driver_id"].astype(str), pl_d12_df["sim_p_top10"].astype(float)))
        pl_top6_map = dict(zip(pl_d12_df["driver_id"].astype(str), pl_d12_df["sim_p_top6"].astype(float)))
        fo_top10_map = dict(zip(fo_df["driver_id"].astype(str), fo_df["fo_p_top10"].astype(float)))
        fo_top6_map = dict(zip(fo_df["driver_id"].astype(str), fo_df["fo_p_top6"].astype(float)))
        sim_df["hybrid_p_top10"] = [
            w_pl * pl_top10_map[str(d)] + w_fo * fo_top10_map[str(d)] for d in sim_df["driver_id"]
        ]
        sim_df["hybrid_p_top6"] = [
            w_pl * pl_top6_map[str(d)] + w_fo * fo_top6_map[str(d)] for d in sim_df["driver_id"]
        ]
    else:
        sim_df["hybrid_p_top10"] = sim_df["sim_p_top10"].astype(float)
        sim_df["hybrid_p_top6"] = sim_df["sim_p_top6"].astype(float)

    # 1. Top Constructor (exact sum == 1.0; oos_proven ONLY in post_fp2 / post_quali)
    top_con_proven = export_stage in OOS_PROVEN_STAGES
    con_meta = []
    for cid, grp in sim_df.groupby("constructor_lineage"):
        con_meta.append({
            "constructor": str(grp["constructor_name"].iloc[0]),
            "constructor_id": str(cid),
            "drivers": grp["driver_code"].astype(str).tolist(),
            "p_raw": float(grp["sim_p_top_constructor"].iloc[0]),
            "exp_pts": round(float(grp["sim_exp_pts"].sum()), 2),
        })
    con_meta.sort(key=lambda x: (-x["p_raw"], -x["exp_pts"], x["constructor"]))
    con_probs = round_preserving_sum([c["p_raw"] for c in con_meta], target_sum=1.0, decimals=6)
    top_constructor_rows = [
        {
            "constructor": c["constructor"],
            "constructor_id": c["constructor_id"],
            "drivers": c["drivers"],
            "p_model": p_val,
            "fair_odds": _fair_odds(p_val),
            "exp_pts": c["exp_pts"],
            "registry_id": MARKET_REGISTRY_IDS["top_constructor"],
            "oos_proven": top_con_proven,
        }
        for c, p_val in zip(con_meta, con_probs)
    ]

    # 2. Driver finish markets (race_winner=1.0, podium=3.0, top5=5.0, top6=6.0, top10=10.0)
    def _build_driver_market(
        col: str,
        mkt_key: str,
        target_sum: float,
        include_grid: bool = True,
        oos_proven_flag: bool = False,
    ) -> list[dict[str, Any]]:
        ordered = sim_df.sort_values([col, "sim_exp_pos", "driver_id"], ascending=[False, True, True])
        probs = round_preserving_sum(
            ordered[col].astype(float).tolist(),
            target_sum=min(target_sum, float(len(ordered))),
            decimals=6,
        )
        rows_out = []
        for (_, r), p_val in zip(ordered.iterrows(), probs):
            item: dict[str, Any] = {
                "driver": str(r["driver_name"]),
                "driver_id": str(r["driver_id"]),
                "driver_code": str(r["driver_code"]),
                "constructor": str(r["constructor_name"]),
                "constructor_id": str(r["constructor_lineage"]),
            }
            if include_grid:
                item["grid"] = int(r["grid"])
            item["p_model"] = p_val
            item["fair_odds"] = _fair_odds(p_val)
            item["registry_id"] = MARKET_REGISTRY_IDS[mkt_key]
            item["oos_proven"] = bool(oos_proven_flag)
            rows_out.append(item)
        return rows_out

    is_post_quali = export_stage == "post_quali"
    race_winner_rows = _build_driver_market("sim_p_win", "race_winner", 1.0)
    podium_rows = _build_driver_market("sim_p_podium", "podium", 3.0)
    top5_rows = _build_driver_market("sim_p_top5", "top5", 5.0)
    top6_rows = _build_driver_market("hybrid_p_top6", "top6", 6.0, oos_proven_flag=is_post_quali)
    top10_rows = _build_driver_market("hybrid_p_top10", "top10", 10.0, oos_proven_flag=is_post_quali)
    pole_rows = _build_driver_market("p_pole_raw", "pole", 1.0, include_grid=False)

    # 2b. Driver TO_BE_CLASSIFIED (D-12 FIA 90% classification hazard, independent Yes/No per driver)
    tbc_ordered = sim_df.sort_values(["p_classified", "grid", "driver_id"], ascending=[False, True, True])
    to_be_classified_rows = []
    for _, r in tbc_ordered.iterrows():
        p_yes = round(min(0.9999, max(0.0001, float(r["p_classified"]))), 6)
        p_no = round(1.0 - p_yes, 6)
        to_be_classified_rows.append({
            "driver": str(r["driver_name"]),
            "driver_id": str(r["driver_id"]),
            "driver_code": str(r["driver_code"]),
            "constructor": str(r["constructor_name"]),
            "constructor_id": str(r["constructor_lineage"]),
            "grid": int(r["grid"]),
            "p_model": p_yes,
            "p_no": p_no,
            "fair_odds": _fair_odds(p_yes),
            "fair_odds_no": _fair_odds(p_no),
            "registry_id": MARKET_REGISTRY_IDS["to_be_classified"],
            "oos_proven": is_post_quali,
        })

    # 3. Curated Driver H2H pairs (exact p_a + p_b == 1.0)
    raw_pairs = _extract_top_h2h_pairs(sim_df, h2h_df, max_cross_pairs=10)
    h2h_rows = []
    for pair in raw_pairs:
        da = pair["driver_a"]
        db = pair["driver_b"]
        p_a_raw = float(h2h_df.loc[da, db])
        p_a = round(min(1.0, max(0.0, p_a_raw)), 6)
        p_b = round(1.0 - p_a, 6)
        h2h_rows.append({
            "driver_a": pair["driver_a_name"],
            "driver_b": pair["driver_b_name"],
            "driver_a_id": da,
            "driver_b_id": db,
            "driver_a_code": pair["driver_a_code"],
            "driver_b_code": pair["driver_b_code"],
            "driver_a_constructor": pair["driver_a_team"],
            "driver_b_constructor": pair["driver_b_team"],
            "matchup_type": pair["matchup_type"],
            "p_a": p_a,
            "p_b": p_b,
            "fair_odds_a": _fair_odds(p_a),
            "fair_odds_b": _fair_odds(p_b),
            "registry_id": MARKET_REGISTRY_IDS["h2h"],
            "oos_proven": False,
        })

    gp_name, race_start_utc = resolve_race_metadata(
        season=target_season,
        round_num=target_round,
        fallback_race_name=race_name,
        circuit_id=circuit_id,
    )

    # Strictly causal Full Safety Car (VSC-excluded) market forecast
    sc_hist = load_openf1_safety_car_history(feat_df=feat_df)
    sc_model = SafetyCarModel()
    if not sc_hist.empty:
        sc_train = sc_hist[
            (sc_hist["season"] < target_season)
            | ((sc_hist["season"] == target_season) & (sc_hist["round"] < target_round))
        ]
        if len(sc_train) >= 15:
            sc_model.fit(sc_train, target_col="has_full_sc")
    mean_est_dnf = (
        float(pd.to_numeric(race_df.get("est_dnf_prob", 0.10), errors="coerce").mean())
        if "est_dnf_prob" in race_df.columns
        else 0.10
    )
    circ_sc_val = (
        float(pd.to_numeric(race_df["circ_sc_rate"].iloc[0], errors="coerce"))
        if ("circ_sc_rate" in race_df.columns and pd.notna(race_df["circ_sc_rate"].iloc[0]))
        else None
    )
    safety_car_rows = build_safety_car_forecast(
        circuit_id=circuit_id,
        season=int(target_season),
        is_wet=wet_used,
        mean_est_dnf=mean_est_dnf if math.isfinite(mean_est_dnf) else 0.10,
        circ_sc_rate=circ_sc_val if (circ_sc_val is not None and math.isfinite(circ_sc_val)) else None,
        model=sc_model,
        registry_id=MARKET_REGISTRY_IDS["safety_car"],
    )

    payload: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_version": MODEL_VERSION,
        "season": int(target_season),
        "round": int(target_round),
        "gp_name": gp_name,
        "official_race_name": race_name,
        "circuit_id": circuit_id,
        "race_start_utc": race_start_utc,
        "mode": "replay" if is_replay else "live",
        "stage": export_stage,
        "pole_stage": "pre_weekend" if pole_stage_internal == "pre_weekend" else "post_fp2",
        "pole_closed": export_stage == "post_quali",
        "is_wet": round(wet_used, 3),
        "n_sims": int(n_sims),
        "n_train_races": n_train_races,
        "coherence": {
            "top_constructor": round(sum(r["p_model"] for r in top_constructor_rows), 6),
            "race_winner": round(sum(r["p_model"] for r in race_winner_rows), 6),
            "podium": round(sum(r["p_model"] for r in podium_rows), 6),
            "top5": round(sum(r["p_model"] for r in top5_rows), 6),
            "top6": round(sum(r["p_model"] for r in top6_rows), 6),
            "top10": round(sum(r["p_model"] for r in top10_rows), 6),
            "pole": round(sum(r["p_model"] for r in pole_rows), 6),
            "safety_car": round(sum(r["p_model"] for r in safety_car_rows), 6),
            "h2h_max_sum_err": round(
                max((abs(r["p_a"] + r["p_b"] - 1.0) for r in h2h_rows), default=0.0), 8
            ),
        },
        "markets": {
            "top_constructor": top_constructor_rows,
            "race_winner": race_winner_rows,
            "podium": podium_rows,
            "top5": top5_rows,
            "top6": top6_rows,
            "top10": top10_rows,
            "to_be_classified": to_be_classified_rows,
            "pole": pole_rows,
            "h2h": h2h_rows,
            "safety_car": safety_car_rows,
        },
    }

    validate_weekend_forecast_payload(payload)

    if save:
        dest = out_path or (PROCESSED / "f1_weekend_forecast.json")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(
            f"[export] Wrote {target_season} R{target_round} {gp_name} ({export_stage}) -> {dest}",
            flush=True,
        )

    return payload


def build_wrangler_r2_put_cmd(
    local_path: Path,
    bucket: str = R2_BUCKET,
    object_key: str = R2_WEEKEND_KEY,
) -> list[str]:
    """Build the `npx wrangler r2 object put` command with a strict `f1/` prefix guard."""
    key_clean = object_key.lstrip("/")
    if not key_clean.startswith(f"{R2_PREFIX}/"):
        raise ValueError(f"Refusing to write outside '{R2_PREFIX}/' prefix: {key_clean}")
    npx_bin = shutil.which("npx") or "npx"
    return [
        npx_bin,
        "wrangler",
        "r2",
        "object",
        "put",
        f"{bucket}/{key_clean}",
        "--file",
        str(local_path),
        "--content-type",
        "application/json",
        "--remote",
    ]


def upload_weekend_forecast_r2(
    local_path: Path,
    bucket: str = R2_BUCKET,
    object_key: str = R2_WEEKEND_KEY,
    timeout: int = 60,
) -> tuple[bool, str]:
    """Upload `f1_weekend_forecast.json` to Cloudflare R2 via Wrangler CLI."""
    if not local_path.exists():
        return False, f"missing local file: {local_path}"
    try:
        cmd = build_wrangler_r2_put_cmd(local_path=local_path, bucket=bucket, object_key=object_key)
    except ValueError as exc:
        return False, str(exc)

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode == 0:
        out = (proc.stdout or proc.stderr or "uploaded").strip()
        return True, out
    err = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
    return False, err
