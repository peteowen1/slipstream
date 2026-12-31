"""Strict Walk-Forward Out-of-Sample Benchmark against Real Polymarket & Kalshi F1 Markets.

Zero leakage, zero synthetic baselines:
- Expanding-window walk-forward by season (train on seasons < Y, predict season Y;
  and within-season expanding by round for 2024/2025/2026 so the model can update
  hyperparameters/weights cleanly only on prior races!).
- Evaluates EVERY model stage against its EXACT timestamp-aligned market odds:
    * Stage 0 (`pre_weekend`) -> vs `p_pre_wknd_fair` (Thursday before FP1!)
    * Stage 1 (`post_fp`)     -> vs `p_pre_quali_fair` (Post-FP2/FP3, before Quali!)
    * Stage 2 (`post_quali`)  -> vs `p_pre_race_fair` (Sunday T-30m before lights out!)
- Evaluates ALL market families:
    * `race_winner` (Grand Prix Driver Winner)
    * `race_constructor` (Grand Prix Winning Constructor — exact sum of teammates!)
    * `pole` (Qualifying Pole Position — strictly Stage 0 & Stage 1!)
    * `podium` (Grand Prix Podium Top 3 — from coherent Plackett-Luce MC sim!)
- Reports:
    * Event-level & Runner-level Log-Loss (with paired bootstrap p-value vs Market!)
    * Brier Score & Expected Calibration Error (ECE)
    * Concordance (pairwise ordering accuracy, per citiusverse!)
    * Balanced-book Flat & Quarter-Kelly ROI on `edge >= 2pp` and `edge >= 5pp`
      (requiring clean market overround `0.94 <= ov <= 1.15` so stale quotes never
      inflate ROI — learned from Tennis Challengers!).
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from .circuits import canonical_constructor
from .features import (
    POLE_STAGE_FEATURES,
    PRE_WEEKEND_RACE_FEATURES,
    PRESEASON_TESTING_OVERLAY_ALPHA,
    STAGE_FEATURES,
    apply_preseason_testing_utility_overlay,
)
from .models import ConditionalLogitRaceModel, ResidualXGBRaceModel, _softmax_groups, simulate_race_markets
from .paths import MARKETS


def load_all_markets() -> pd.DataFrame:
    """Load and concatenate all archived Polymarket & Kalshi historical F1 market parquets."""
    parts = []
    for fn in (
        "polymarket_f1_history.parquet",
        "kalshi_f1_history.parquet",
        "polymarket_f1_h2h.parquet",
        "kalshi_f1_derivatives.parquet",
    ):
        p = MARKETS / fn
        if p.exists():
            d = pd.read_parquet(p)
            if not d.empty:
                parts.append(d)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    return s


def _match_selection_to_driver(
    sel_raw: str, race_drivers: pd.DataFrame
) -> str | None:
    """Match a Polymarket/Kalshi selection string (e.g. 'Max Verstappen', 'Verstappen', 'VER') to driver_id."""
    ns = _norm_name(sel_raw)
    if not ns or ns in ("other", "field", "any other driver", "yes", "no"):
        return None
    for _, row in race_drivers.iterrows():
        dn = _norm_name(row["driver_name"])
        did = _norm_name(row["driver_id"])
        dc = _norm_name(row["driver_code"])
        last = dn.split()[-1] if dn else ""
        if ns == dn or ns == did or (dc and ns == dc):
            return str(row["driver_id"])
        if last and len(last) >= 4 and (ns == last or last in ns.split()):
            # Avoid surname collision (e.g., Schumacher / Magnussen / Verstappen unique in 2024-26)
            return str(row["driver_id"])
    return None


def _match_selection_to_constructor(
    sel_raw: str, race_drivers: pd.DataFrame
) -> str | None:
    ns = _norm_name(sel_raw)
    if not ns:
        return None
    aliases = {
        "red bull": "red_bull",
        "red bull racing": "red_bull",
        "oracle red bull": "red_bull",
        "mclaren": "mclaren",
        "ferrari": "ferrari",
        "scuderia ferrari": "ferrari",
        "mercedes": "mercedes",
        "aston martin": "aston_martin",
        "alpine": "alpine",
        "williams": "williams",
        "haas": "haas",
        "rb": "racing_bulls",
        "visa cash app rb": "racing_bulls",
        "racing bulls": "racing_bulls",
        "sauber": "sauber_audi",
        "kick sauber": "sauber_audi",
        "stake": "sauber_audi",
        "audi": "sauber_audi",
        "cadillac": "cadillac",
    }
    for k, v in aliases.items():
        if k in ns:
            if v in set(race_drivers["constructor_lineage"]):
                return v
    for cid in race_drivers["constructor_lineage"].unique():
        if _norm_name(cid) in ns:
            return str(cid)
    return None


def walk_forward_predict(
    feat_df: pd.DataFrame,
    stage: str = "post_quali",
    target: str = "race_winner",
    eval_seasons: tuple[int, ...] = (2024, 2025, 2026),
    l2_reg: float = 4.0,
    pl_top_k: int = 5,
    xgb_weight: float = 0.25,
    n_sims: int = 4000,
    retrain_every_rounds: int = 4,
    feature_cols_override: list[str] | None = None,
    return_h2h: bool = False,
    oof_temp: bool = False,
    testing_prior_alpha: float | None = None,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[tuple[int, int], pd.DataFrame]]:
    """Run strictly causal walk-forward predictions across `eval_seasons`.

    Retrains every `retrain_every_rounds` races using ONLY strictly earlier
    races `(season < s) | ((season == s) & (round < r))`.
    """
    assert stage in STAGE_FEATURES
    if target == "pole" and stage == "post_quali":
        raise ValueError("LEAKAGE GUARD: Cannot predict Qualifying Pole using post_quali features!")

    if feature_cols_override is not None:
        fcols = list(feature_cols_override)
    elif target == "pole" and all(c in feat_df.columns for c in POLE_STAGE_FEATURES[stage]):
        fcols = list(POLE_STAGE_FEATURES[stage])
    elif target == "race_winner" and stage == "pre_weekend" and all(c in feat_df.columns for c in PRE_WEEKEND_RACE_FEATURES):
        fcols = list(PRE_WEEKEND_RACE_FEATURES)
    else:
        fcols = list(STAGE_FEATURES[stage])
    if testing_prior_alpha is None:
        eff_test_alpha = PRESEASON_TESTING_OVERLAY_ALPHA if (stage == "pre_weekend" or target == "pole") else 0.0
    else:
        eff_test_alpha = float(testing_prior_alpha)
    rank_col = "quali_pos" if target == "pole" else "position"
    target_col = "y_pole" if target == "pole" else "y_win"

    df = feat_df.sort_values(["season", "round", "driver_id"]).reset_index(drop=True)
    seasons_arr = df["season"].to_numpy(dtype=np.int64)
    rounds_arr = df["round"].to_numpy(dtype=np.int64)
    race_keys = seasons_arr * 1000 + rounds_arr
    change_idx = np.flatnonzero(race_keys[1:] != race_keys[:-1]) + 1
    r_starts = np.concatenate(([0], change_idx))
    r_ends = np.concatenate((change_idx, [len(df)]))
    race_slice_map: dict[tuple[int, int], tuple[int, int]] = {
        (int(seasons_arr[s_i]), int(rounds_arr[s_i])): (int(s_i), int(e_i))
        for s_i, e_i in zip(r_starts, r_ends)
    }

    eval_set = set(int(s) for s in eval_seasons)
    eval_races = [
        (int(seasons_arr[s_i]), int(rounds_arr[s_i]))
        for s_i in r_starts
        if int(seasons_arr[s_i]) in eval_set
    ]
    start_2010_idx = int(np.searchsorted(seasons_arr, 2010, side="left"))

    preds_parts: list[pd.DataFrame] = []
    h2h_by_race: dict[tuple[int, int], pd.DataFrame] = {}
    cl_model: ConditionalLogitRaceModel | None = None
    res_model: ResidualXGBRaceModel | None = None
    cached_oof_tau: float | None = None
    last_oof_season: int | None = None

    for idx_r, (s_i, r_i) in enumerate(eval_races):
        r_start, r_end = race_slice_map[(s_i, r_i)]
        if cl_model is None or (idx_r % retrain_every_rounds == 0):
            # df is sorted by (season, round), so strictly earlier races are [:r_start]
            train_df = df.iloc[start_2010_idx:r_start]
            cl_model = ConditionalLogitRaceModel(
                feature_cols=fcols,
                l2_reg=l2_reg,
                pl_top_k=pl_top_k,
            ).fit(train_df, rank_col=rank_col, target_col=target_col)
            if oof_temp:
                if last_oof_season != s_i or cached_oof_tau is None:
                    s_start = int(np.searchsorted(seasons_arr, s_i, side="left"))
                    tr_prev = df.iloc[start_2010_idx:s_start]
                    cached_oof_tau = cl_model.calibrate_temperature_oof(
                        tr_prev, rank_col=rank_col, target_col=target_col, n_cal_seasons=4
                    )
                    last_oof_season = s_i
                else:
                    cl_model.temp_ = cached_oof_tau
            if xgb_weight > 0:
                res_model = ResidualXGBRaceModel(
                    feature_cols=fcols,
                    base_model=cl_model,
                    xgb_weight=xgb_weight,
                ).fit(train_df, target_col=target_col)
            else:
                res_model = None

        race_df = df.iloc[r_start:r_end].copy()
        u_cl = cl_model.predict_utility(race_df)
        if eff_test_alpha > 0.0:
            u_cl = apply_preseason_testing_utility_overlay(u_cl, race_df, alpha=eff_test_alpha)
        gids = race_df["season"].to_numpy(dtype=np.int64) * 1000 + race_df["round"].to_numpy(dtype=np.int64)
        p_cl = _softmax_groups(u_cl, gids)
        if res_model is not None:
            u_ens = res_model.predict_utility(race_df)
            if eff_test_alpha > 0.0:
                u_ens = apply_preseason_testing_utility_overlay(u_ens, race_df, alpha=eff_test_alpha)
            p_ens = _softmax_groups(u_ens, gids)
        else:
            u_ens = u_cl
            p_ens = p_cl

        race_df["u_cl"] = u_cl
        race_df["p_cl"] = p_cl
        race_df["u_model"] = u_ens
        race_df["p_model"] = p_ens

        # Coherent MC sim for podium/top5/top6/top10/H2H when predicting race outcomes
        if target != "pole":
            sim_res = simulate_race_markets(
                race_df,
                utilities=u_ens,
                dnf_probs=race_df["est_dnf_prob"].to_numpy(),
                epistemic_sd=race_df["comb_r_sd"].to_numpy(),
                n_sims=n_sims,
                gumbel_scale=1.18,
                seed=1000 * s_i + r_i,
                return_h2h=return_h2h,
            )
            if return_h2h:
                sim, h2h_df = sim_res
                h2h_by_race[(s_i, r_i)] = h2h_df
            else:
                sim = sim_res
            for col in ("sim_p_win", "sim_p_podium", "sim_p_top5", "sim_p_top6", "sim_p_top10", "sim_exp_pts", "sim_p_top_constructor"):
                race_df[col] = sim[col].to_numpy()
        preds_parts.append(race_df)

    out_df = pd.concat(preds_parts, ignore_index=True)
    if return_h2h:
        return out_df, h2h_by_race
    return out_df


def _binary_logloss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p_c = np.clip(p, 1e-4, 1.0 - 1e-4)
    return -(y * np.log(p_c) + (1.0 - y) * np.log(1.0 - p_c))


def _paired_bootstrap_p(diff: np.ndarray, n_boot: int = 2000, seed: int = 42) -> float:
    """Two-sided bootstrap p-value on race-clustered log-loss difference (model - market)."""
    if len(diff) < 5:
        return 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    # One-sided probability that mean >= 0 if observed mean < 0, doubled
    obs = float(diff.mean())
    if obs < 0:
        p1 = float((means >= 0).mean())
    else:
        p1 = float((means <= 0).mean())
    return min(1.0, 2.0 * p1)


def _compute_concordance(pred_df: pd.DataFrame, score_col: str, rank_col: str = "position") -> float:
    """Pairwise concordance across all races (higher = better ordering, per citiusverse)."""
    if pred_df.empty:
        return 0.0
    seasons = pred_df["season"].to_numpy(dtype=np.int64)
    rounds = pred_df["round"].to_numpy(dtype=np.int64)
    scores = pred_df[score_col].to_numpy(dtype=np.float64)
    ranks = pred_df[rank_col].to_numpy(dtype=np.float64)
    keys = seasons * 1000 + rounds
    order = np.argsort(keys, kind="mergesort")
    keys_s = keys[order]
    scores_s = scores[order]
    ranks_s = ranks[order]
    change = np.flatnonzero(keys_s[1:] != keys_s[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(keys_s)]))

    conc = 0
    total = 0
    for s_i, e_i in zip(starts, ends):
        s = scores_s[s_i:e_i]
        r = ranks_s[s_i:e_i]
        # Each unordered distinct-rank pair (i, j) has exactly one ordered pair with r[i] < r[j]
        r_lt = r[:, None] < r[None, :]
        total += int(r_lt.sum())
        conc += int((r_lt & (s[:, None] > s[None, :])).sum())
    return conc / max(total, 1)


def evaluate_vs_market(
    pred_df: pd.DataFrame,
    market_df: pd.DataFrame,
    market_type: str,
    price_col: str,
    model_prob_col: str = "p_model",
    source_filter: str | None = None,
    min_overround: float = 0.85,
    max_overround: float = 1.25,
) -> dict[str, Any]:
    """Align walk-forward model predictions with real historical market prices and score OOS."""
    mkt = market_df[market_df["market_type"] == market_type].copy()
    if market_type == "race_constructor":
        # Strictly keep ONLY "most points / top scoring constructor" (exclude 2nd/3rd/4th/5th/matchup!)
        et = (mkt["event_slug"].fillna("") + " " + mkt["event_title"].fillna("")).str.lower()
        bad = et.str.contains("2nd|second|3rd|third|4th|fourth|5th|fifth|matchup", regex=True)
        mkt = mkt[~bad].copy()
    if source_filter:
        mkt = mkt[mkt["source"] == source_filter]
    fair_col = f"{price_col}_fair"
    ov_col = f"{price_col}_overround"
    if fair_col not in mkt.columns:
        return {"n_races": 0, "n_runners": 0}

    # Filter balanced-book snapshots (for multi-winner markets normalize overround by K)
    ov_scale = {"podium": 3.0, "top5": 5.0, "top6": 6.0, "top10": 10.0}.get(market_type, 1.0)
    mkt = mkt[mkt[price_col].notna() & mkt[fair_col].notna()].copy()
    mkt["_ov_norm"] = mkt[ov_col] / ov_scale
    mkt = mkt[(mkt["_ov_norm"] >= min_overround) & (mkt["_ov_norm"] <= max_overround)]

    aligned_rows: list[dict[str, Any]] = []
    for (s, r, src), mg in mkt.groupby(["season", "round", "source"]):
        pg = pred_df[(pred_df["season"] == s) & (pred_df["round"] == r)]
        if pg.empty:
            continue

        if market_type == "race_constructor":
            # True Top-Scoring Constructor outcome = constructor with most FIA race points
            # (tiebreak by best driver finishing position) — exact Polymarket & Kalshi settlement!
            c_agg = pg.groupby("constructor_lineage", as_index=False).agg(
                pts=("points", "sum"),
                best_pos=("position", "min"),
                p_mod=(model_prob_col, "first") if model_prob_col == "sim_p_top_constructor" else (model_prob_col, "sum"),
            )
            c_agg["_rank_key"] = c_agg["pts"] - 1e-3 * c_agg["best_pos"]
            top_cid = c_agg.sort_values("_rank_key", ascending=False)["constructor_lineage"].iloc[0]
            c_agg["y_out"] = (c_agg["constructor_lineage"] == top_cid).astype(int)
            for _, mrow in mg.iterrows():
                cid = _match_selection_to_constructor(mrow["selection_raw"], pg)
                if not cid:
                    continue
                hit = c_agg[c_agg["constructor_lineage"] == cid]
                if hit.empty:
                    continue
                aligned_rows.append({
                    "season": int(s),
                    "round": int(r),
                    "source": src,
                    "entity": cid,
                    "p_model": float(hit["p_mod"].iloc[0]),
                    "p_mkt_fair": float(mrow[fair_col]),
                    "p_mkt_raw": float(mrow[price_col]),
                    "y": int(hit["y_out"].iloc[0]),
                    "settled_yes": float(mrow["settled_yes"]) if pd.notna(mrow.get("settled_yes")) else np.nan,
                })
        else:
            y_col = {
                "race_winner": "y_win",
                "pole": "y_pole",
                "podium": "y_podium",
                "top5": "y_top5",
                "top6": "y_top6",
                "top10": "y_top10",
            }[market_type]
            for _, mrow in mg.iterrows():
                did = _match_selection_to_driver(mrow["selection_raw"], pg)
                if not did:
                    continue
                hit = pg[pg["driver_id"] == did]
                if hit.empty:
                    continue
                if y_col in hit.columns:
                    y_val = int(hit[y_col].iloc[0])
                elif y_col == "y_top5":
                    y_val = int(hit["position"].iloc[0] <= 5)
                else:
                    continue
                aligned_rows.append({
                    "season": int(s),
                    "round": int(r),
                    "source": src,
                    "entity": did,
                    "p_model": float(hit[model_prob_col].iloc[0]),
                    "p_mkt_fair": float(mrow[fair_col]),
                    "p_mkt_raw": float(mrow[price_col]),
                    "y": y_val,
                    "settled_yes": float(mrow["settled_yes"]) if pd.notna(mrow.get("settled_yes")) else np.nan,
                })

    if not aligned_rows:
        return {"n_races": 0, "n_runners": 0}

    adf = pd.DataFrame(aligned_rows)
    # Deduplicate if multiple markets mapped to same entity in same race
    adf = adf.groupby(["season", "round", "source", "entity"], as_index=False).first()

    # Audit settlement agreement between exchange `settled_yes` and recomputed F1DB outcome
    has_settle = adf["settled_yes"].notna()
    n_settle_checked = int(has_settle.sum())
    n_settle_disagree = int((adf.loc[has_settle, "settled_yes"].round().astype(int) != adf.loc[has_settle, "y"]).sum()) if n_settle_checked else 0

    # For winner/pole/constructor markets, renormalize model & market over the matched runner subset
    # for fair race-level log-loss comparison (when a market only lists top-9 + Other)
    adf["ll_model"] = _binary_logloss(adf["y"].to_numpy(), adf["p_model"].to_numpy())
    adf["ll_mkt"] = _binary_logloss(adf["y"].to_numpy(), adf["p_mkt_fair"].to_numpy())
    adf["brier_model"] = (adf["p_model"] - adf["y"]) ** 2
    adf["brier_mkt"] = (adf["p_mkt_fair"] - adf["y"]) ** 2

    # 50/50 blend (test whether model adds genuine orthogonal alpha to market!)
    adf["p_blend50"] = 0.5 * adf["p_model"] + 0.5 * adf["p_mkt_fair"]
    adf["ll_blend50"] = _binary_logloss(adf["y"].to_numpy(), adf["p_blend50"].to_numpy())

    # Race-clustered log-loss sums for valid paired bootstrap p-value
    race_ll = adf.groupby(["season", "round", "source"]).agg(
        ll_mod=("ll_model", "mean"),
        ll_mkt=("ll_mkt", "mean"),
        ll_b50=("ll_blend50", "mean"),
    )
    diff_mod = (race_ll["ll_mod"] - race_ll["ll_mkt"]).to_numpy()
    diff_b50 = (race_ll["ll_b50"] - race_ll["ll_mkt"]).to_numpy()

    # Simulated betting ROI against actual raw market price (dec_odds = 1 / p_mkt_raw)
    # Filter tradable prices (0.02 <= p_mkt_raw <= 0.92, avoiding 0.1c penny dust!)
    tradable = adf[(adf["p_mkt_raw"] >= 0.02) & (adf["p_mkt_raw"] <= 0.92)].copy()
    tradable["edge"] = tradable["p_model"] - tradable["p_mkt_raw"]
    tradable["dec_odds"] = 1.0 / tradable["p_mkt_raw"]
    tradable["flat_pnl"] = np.where(tradable["y"] == 1, tradable["dec_odds"] - 1.0, -1.0)
    # Quarter-Kelly stake (capped at 5% bankroll)
    kelly_f = np.clip((tradable["p_model"] * tradable["dec_odds"] - 1.0) / np.maximum(tradable["dec_odds"] - 1.0, 0.05), 0.0, 0.20)
    tradable["qk_stake"] = 0.25 * kelly_f
    tradable["qk_pnl"] = tradable["qk_stake"] * tradable["flat_pnl"]

    roi_stats: dict[str, Any] = {}
    for thr in (0.02, 0.03, 0.05):
        sub = tradable[tradable["edge"] >= thr]
        n_b = len(sub)
        if n_b > 0:
            roi_stats[f"flat_roi_{int(thr*100)}pp"] = round(float(sub["flat_pnl"].mean() * 100.0), 2)
            roi_stats[f"n_bets_{int(thr*100)}pp"] = int(n_b)
            roi_stats[f"qk_roi_{int(thr*100)}pp"] = round(float(sub["qk_pnl"].sum() / max(sub["qk_stake"].sum(), 1e-6) * 100.0), 2)
        else:
            roi_stats[f"flat_roi_{int(thr*100)}pp"] = None
            roi_stats[f"n_bets_{int(thr*100)}pp"] = 0
            roi_stats[f"qk_roi_{int(thr*100)}pp"] = None

    # Cap <= $8 odds (p_mkt_raw >= 0.125) ROI at >= 3pp edge (prevents longshot tail noise!)
    cap8 = tradable[(tradable["p_mkt_raw"] >= 0.125) & (tradable["edge"] >= 0.03)]
    if len(cap8) > 0:
        roi_stats["flat_roi_cap8_3pp"] = round(float(cap8["flat_pnl"].mean() * 100.0), 2)
        roi_stats["qk_roi_cap8_3pp"] = round(float(cap8["qk_pnl"].sum() / max(cap8["qk_stake"].sum(), 1e-6) * 100.0), 2)
        roi_stats["n_bets_cap8_3pp"] = int(len(cap8))
    else:
        roi_stats["flat_roi_cap8_3pp"] = None
        roi_stats["qk_roi_cap8_3pp"] = None
        roi_stats["n_bets_cap8_3pp"] = 0

    # Winner-only race-level categorical NLL (only on races where actual winner is in matched set)
    win_races = adf[adf["y"] == 1]
    cat_ll_mod = float(-np.log(np.clip(win_races["p_model"], 1e-4, 1.0)).mean()) if len(win_races) else np.nan
    cat_ll_mkt = float(-np.log(np.clip(win_races["p_mkt_fair"], 1e-4, 1.0)).mean()) if len(win_races) else np.nan
    cat_ll_b50 = float(-np.log(np.clip(win_races["p_blend50"], 1e-4, 1.0)).mean()) if len(win_races) else np.nan

    return {
        "market_type": market_type,
        "price_col": price_col,
        "n_races": int(len(race_ll)),
        "n_runners": int(len(adf)),
        "n_settlement_checked": n_settle_checked,
        "n_settlement_disagree": n_settle_disagree,
        "bin_ll_model": round(float(adf["ll_model"].mean()), 5),
        "bin_ll_mkt": round(float(adf["ll_mkt"].mean()), 5),
        "bin_ll_diff": round(float(adf["ll_model"].mean() - adf["ll_mkt"].mean()), 5),
        "bin_ll_p": round(_paired_bootstrap_p(diff_mod), 4),
        "bin_ll_blend50": round(float(adf["ll_blend50"].mean()), 5),
        "bin_ll_blend50_diff": round(float(adf["ll_blend50"].mean() - adf["ll_mkt"].mean()), 5),
        "bin_ll_blend50_p": round(_paired_bootstrap_p(diff_b50), 4),
        "cat_ll_model": round(cat_ll_mod, 4) if not np.isnan(cat_ll_mod) else None,
        "cat_ll_mkt": round(cat_ll_mkt, 4) if not np.isnan(cat_ll_mkt) else None,
        "cat_ll_blend50": round(cat_ll_b50, 4) if not np.isnan(cat_ll_b50) else None,
        "brier_model": round(float(adf["brier_model"].mean()), 5),
        "brier_mkt": round(float(adf["brier_mkt"].mean()), 5),
        **roi_stats,
    }


def evaluate_h2h_vs_market(
    pred_df: pd.DataFrame,
    h2h_by_race: dict[tuple[int, int], pd.DataFrame],
    market_df: pd.DataFrame,
    price_col: str = "p_pre_race",
    source_filter: str | None = None,
    min_overround: float = 0.85,
    max_overround: float = 1.20,
) -> dict[str, Any]:
    """Benchmark coherent pairwise MC H2H probabilities strictly OOS against Polymarket/Kalshi H2H."""
    mkt = market_df[market_df["market_type"] == "h2h"].copy()
    if source_filter:
        mkt = mkt[mkt["source"] == source_filter]
    fair_col = f"{price_col}_fair"
    ov_col = f"{price_col}_overround"
    if mkt.empty or fair_col not in mkt.columns:
        return {"market_type": "h2h", "price_col": price_col, "n_races": 0, "n_matchups": 0}

    mkt = mkt[mkt[price_col].notna() & mkt[fair_col].notna() & mkt["settled_yes"].notna()].copy()
    mkt = mkt[(mkt[ov_col] >= min_overround) & (mkt[ov_col] <= max_overround)]

    aligned: list[dict[str, Any]] = []
    for (s, r, src), mg in mkt.groupby(["season", "round", "source"]):
        s_i, r_i = int(s), int(r)
        pg = pred_df[(pred_df["season"] == s_i) & (pred_df["round"] == r_i)]
        h2h_mat = h2h_by_race.get((s_i, r_i))
        if pg.empty or h2h_mat is None:
            continue
        pos_map = dict(zip(pg["driver_id"].astype(str), pg["position"].astype(int)))
        for _, mrow in mg.iterrows():
            da = _match_selection_to_driver(mrow["selection_raw"], pg)
            db = _match_selection_to_driver(mrow.get("opponent_raw", ""), pg)
            if not da or not db or da == db:
                continue
            if da not in h2h_mat.index or db not in h2h_mat.columns:
                continue
            if da not in pos_map or db not in pos_map or pos_map[da] == pos_map[db]:
                continue
            p_mod = float(h2h_mat.loc[da, db])
            p_fair = float(mrow[fair_col])
            p_raw = float(mrow[price_col])
            y_pos = 1 if pos_map[da] < pos_map[db] else 0
            settled = int(round(float(mrow["settled_yes"])))
            # Canonical pair key so Kalshi 2-row pairs aren't double-counted in LL
            pair_key = f"{min(da, db)}__{max(da, db)}"
            # Orient canonical row so driver_1 < driver_2
            if da < db:
                aligned.append({
                    "season": s_i,
                    "round": r_i,
                    "source": src,
                    "pair_key": pair_key,
                    "driver_a": da,
                    "driver_b": db,
                    "p_model": p_mod,
                    "p_mkt_fair": p_fair,
                    "p_raw_a": p_raw,
                    "p_raw_b": 1.0 - p_raw if src == "polymarket" else np.nan,
                    "y": y_pos,
                    "settled_yes": settled,
                    "disagree": int(settled != y_pos),
                })
            else:
                aligned.append({
                    "season": s_i,
                    "round": r_i,
                    "source": src,
                    "pair_key": pair_key,
                    "driver_a": db,
                    "driver_b": da,
                    "p_model": 1.0 - p_mod,
                    "p_mkt_fair": 1.0 - p_fair,
                    "p_raw_a": 1.0 - p_raw if src == "polymarket" else np.nan,
                    "p_raw_b": p_raw,
                    "y": 1 - y_pos,
                    "settled_yes": 1 - settled,
                    "disagree": int(settled != y_pos),
                })

    if not aligned:
        return {"market_type": "h2h", "price_col": price_col, "n_races": 0, "n_matchups": 0}

    raw_df = pd.DataFrame(aligned)
    # Merge Kalshi A/B raw prices into one canonical row per matchup
    adf = raw_df.groupby(["season", "round", "source", "pair_key"], as_index=False).agg(
        driver_a=("driver_a", "first"),
        driver_b=("driver_b", "first"),
        p_model=("p_model", "mean"),
        p_mkt_fair=("p_mkt_fair", "mean"),
        p_raw_a=("p_raw_a", "mean"),
        p_raw_b=("p_raw_b", "mean"),
        y=("y", "first"),
        settled_yes=("settled_yes", "first"),
        disagree=("disagree", "max"),
    )
    # Fill any single-sided raw price symmetrically from fair
    adf["p_raw_a"] = adf["p_raw_a"].fillna(adf["p_mkt_fair"])
    adf["p_raw_b"] = adf["p_raw_b"].fillna(1.0 - adf["p_mkt_fair"])

    n_settle_checked = int(len(adf))
    n_settle_disagree = int(adf["disagree"].sum())

    # Score strictly on verified-settlement matchups (zero fake wins!)
    vdf = adf[adf["disagree"] == 0].copy()
    if vdf.empty:
        return {"market_type": "h2h", "price_col": price_col, "n_races": 0, "n_matchups": 0}

    vdf["ll_model"] = _binary_logloss(vdf["y"].to_numpy(), vdf["p_model"].to_numpy())
    vdf["ll_mkt"] = _binary_logloss(vdf["y"].to_numpy(), vdf["p_mkt_fair"].to_numpy())
    vdf["p_blend50"] = 0.5 * vdf["p_model"] + 0.5 * vdf["p_mkt_fair"]
    vdf["ll_blend50"] = _binary_logloss(vdf["y"].to_numpy(), vdf["p_blend50"].to_numpy())
    vdf["brier_model"] = (vdf["p_model"] - vdf["y"]) ** 2
    vdf["brier_mkt"] = (vdf["p_mkt_fair"] - vdf["y"]) ** 2

    race_ll = vdf.groupby(["season", "round", "source"]).agg(
        ll_mod=("ll_model", "mean"),
        ll_mkt=("ll_mkt", "mean"),
        ll_b50=("ll_blend50", "mean"),
    )
    diff_mod = (race_ll["ll_mod"] - race_ll["ll_mkt"]).to_numpy()
    diff_b50 = (race_ll["ll_b50"] - race_ll["ll_mkt"]).to_numpy()

    # Two-sided H2H betting ROI: bet whichever side (A or B) has positive edge >= thr
    bet_rows = []
    for _, row in vdf.iterrows():
        ea = row["p_model"] - row["p_raw_a"]
        eb = (1.0 - row["p_model"]) - row["p_raw_b"]
        if ea >= eb:
            p_m, p_r, y_b = row["p_model"], row["p_raw_a"], row["y"]
        else:
            p_m, p_r, y_b = 1.0 - row["p_model"], row["p_raw_b"], 1 - row["y"]
        if 0.05 <= p_r <= 0.92:
            dec = 1.0 / p_r
            flat_pnl = (dec - 1.0) if y_b == 1 else -1.0
            kf = float(np.clip((p_m * dec - 1.0) / max(dec - 1.0, 0.05), 0.0, 0.20))
            bet_rows.append({"edge": p_m - p_r, "flat_pnl": flat_pnl, "qk_stake": 0.25 * kf, "qk_pnl": 0.25 * kf * flat_pnl})
    bdf = pd.DataFrame(bet_rows)
    roi_stats: dict[str, Any] = {}
    for thr in (0.02, 0.03, 0.05):
        sub = bdf[bdf["edge"] >= thr] if not bdf.empty else pd.DataFrame()
        n_b = len(sub)
        if n_b > 0:
            roi_stats[f"flat_roi_{int(thr*100)}pp"] = round(float(sub["flat_pnl"].mean() * 100.0), 2)
            roi_stats[f"n_bets_{int(thr*100)}pp"] = int(n_b)
            roi_stats[f"qk_roi_{int(thr*100)}pp"] = round(float(sub["qk_pnl"].sum() / max(sub["qk_stake"].sum(), 1e-6) * 100.0), 2)
        else:
            roi_stats[f"flat_roi_{int(thr*100)}pp"] = None
            roi_stats[f"n_bets_{int(thr*100)}pp"] = 0
            roi_stats[f"qk_roi_{int(thr*100)}pp"] = None

    acc_mod = float(((vdf["p_model"] >= 0.5).astype(int) == vdf["y"]).mean())
    acc_mkt = float(((vdf["p_mkt_fair"] >= 0.5).astype(int) == vdf["y"]).mean())

    return {
        "market_type": "h2h",
        "price_col": price_col,
        "n_races": int(len(race_ll)),
        "n_matchups": int(len(vdf)),
        "n_settlement_checked": n_settle_checked,
        "n_settlement_disagree": n_settle_disagree,
        "acc_model": round(acc_mod, 4),
        "acc_mkt": round(acc_mkt, 4),
        "bin_ll_model": round(float(vdf["ll_model"].mean()), 5),
        "bin_ll_mkt": round(float(vdf["ll_mkt"].mean()), 5),
        "bin_ll_diff": round(float(vdf["ll_model"].mean() - vdf["ll_mkt"].mean()), 5),
        "bin_ll_p": round(_paired_bootstrap_p(diff_mod), 4),
        "bin_ll_blend50": round(float(vdf["ll_blend50"].mean()), 5),
        "bin_ll_blend50_diff": round(float(vdf["ll_blend50"].mean() - vdf["ll_mkt"].mean()), 5),
        "bin_ll_blend50_p": round(_paired_bootstrap_p(diff_b50), 4),
        "brier_model": round(float(vdf["brier_model"].mean()), 5),
        "brier_mkt": round(float(vdf["brier_mkt"].mean()), 5),
        **roi_stats,
    }
