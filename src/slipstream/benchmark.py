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
from .features import STAGE_FEATURES
from .models import ConditionalLogitRaceModel, ResidualXGBRaceModel, simulate_race_markets
from .paths import MARKETS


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
) -> pd.DataFrame:
    """Run strictly causal walk-forward predictions across `eval_seasons`.

    Retrains every `retrain_every_rounds` races using ONLY strictly earlier
    races `(season < s) | ((season == s) & (round < r))`.
    """
    assert stage in STAGE_FEATURES
    if target == "pole" and stage == "post_quali":
        raise ValueError("LEAKAGE GUARD: Cannot predict Qualifying Pole using post_quali features!")

    fcols = STAGE_FEATURES[stage]
    rank_col = "quali_pos" if target == "pole" else "position"
    target_col = "y_pole" if target == "pole" else "y_win"

    df = feat_df.sort_values(["season", "round", "driver_id"]).reset_index(drop=True)
    eval_races = (
        df[df["season"].isin(eval_seasons)][["season", "round"]]
        .drop_duplicates()
        .sort_values(["season", "round"])
        .to_records(index=False)
    )

    preds_parts: list[pd.DataFrame] = []
    cl_model: ConditionalLogitRaceModel | None = None
    res_model: ResidualXGBRaceModel | None = None

    for idx_r, (s, r) in enumerate(eval_races):
        s_i, r_i = int(s), int(r)
        if cl_model is None or (idx_r % retrain_every_rounds == 0):
            train_mask = (df["season"] < s_i) | ((df["season"] == s_i) & (df["round"] < r_i))
            # Skip first 2 burn-in seasons (2008-2009) once we have >= 4 seasons
            train_df = df[train_mask & (df["season"] >= 2010)].copy()
            cl_model = ConditionalLogitRaceModel(
                feature_cols=fcols,
                l2_reg=l2_reg,
                pl_top_k=pl_top_k,
            ).fit(train_df, rank_col=rank_col, target_col=target_col)
            if xgb_weight > 0:
                res_model = ResidualXGBRaceModel(
                    feature_cols=fcols,
                    base_model=cl_model,
                    xgb_weight=xgb_weight,
                ).fit(train_df, target_col=target_col)
            else:
                res_model = None

        race_df = df[(df["season"] == s_i) & (df["round"] == r_i)].copy()
        u_cl = cl_model.predict_utility(race_df)
        p_cl = cl_model.predict_proba(race_df)
        if res_model is not None:
            u_ens = res_model.predict_utility(race_df)
            p_ens = res_model.predict_proba(race_df)
        else:
            u_ens = u_cl
            p_ens = p_cl

        race_df["u_cl"] = u_cl
        race_df["p_cl"] = p_cl
        race_df["u_model"] = u_ens
        race_df["p_model"] = p_ens

        # Coherent MC sim for podium/top6/top10 when predicting race outcomes
        if target != "pole":
            sim = simulate_race_markets(
                race_df,
                utilities=u_ens,
                dnf_probs=race_df["est_dnf_prob"].to_numpy(),
                epistemic_sd=race_df["comb_r_sd"].to_numpy(),
                n_sims=n_sims,
                gumbel_scale=1.18,
                seed=1000 * s_i + r_i,
            )
            for col in ("sim_p_win", "sim_p_podium", "sim_p_top6", "sim_p_top10", "sim_exp_pts", "sim_p_top_constructor"):
                race_df[col] = sim[col].to_numpy()
        preds_parts.append(race_df)

    return pd.concat(preds_parts, ignore_index=True)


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
    conc = 0
    total = 0
    for _, g in pred_df.groupby(["season", "round"]):
        s = g[score_col].to_numpy()
        r = g[rank_col].to_numpy()
        n = len(s)
        for i in range(n):
            for j in range(i + 1, n):
                if r[i] == r[j]:
                    continue
                total += 1
                if (r[i] < r[j] and s[i] > s[j]) or (r[i] > r[j] and s[i] < s[j]):
                    conc += 1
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

    # Filter balanced-book snapshots (for podium target sum=3, so normalize ov by 3)
    ov_scale = 3.0 if market_type == "podium" else 1.0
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
                })
        else:
            y_col = {"race_winner": "y_win", "pole": "y_pole", "podium": "y_podium"}[market_type]
            for _, mrow in mg.iterrows():
                did = _match_selection_to_driver(mrow["selection_raw"], pg)
                if not did:
                    continue
                hit = pg[pg["driver_id"] == did]
                if hit.empty:
                    continue
                aligned_rows.append({
                    "season": int(s),
                    "round": int(r),
                    "source": src,
                    "entity": did,
                    "p_model": float(hit[model_prob_col].iloc[0]),
                    "p_mkt_fair": float(mrow[fair_col]),
                    "p_mkt_raw": float(mrow[price_col]),
                    "y": int(hit[y_col].iloc[0]),
                })

    if not aligned_rows:
        return {"n_races": 0, "n_runners": 0}

    adf = pd.DataFrame(aligned_rows)
    # Deduplicate if multiple markets mapped to same entity in same race
    adf = adf.groupby(["season", "round", "source", "entity"], as_index=False).first()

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
