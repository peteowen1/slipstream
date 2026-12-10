"""Strictly Leak-Free Chronological OOS Experiments (Exp A & Exp B) for slipstream.

Anti-leakage protocol:
  - ALL hyperparameters, feature recipes, and variance constants were selected
    STRICTLY on 2010-2025 history / 2023-2025 OpenF1 & 2024-2025 markets.
  - ZERO parameters were tuned on 2026.
  - Evaluates ONE-SHOT on untouched 2026 holdout (including R1-R5 vs R6-R23)
    AND full 2024-2026 strict expanding chronological walk-forward across:
      * F1 Pre-Weekend Open (race_winner pre_weekend vs p_pre_wknd)
      * F1 Race Winner      (race_winner post_quali  vs p_pre_race)
      * F1 Podium           (podium      post_quali  vs p_pre_race)
      * F1 Top 5            (top5        post_quali  vs p_pre_race)
      * F1 Top 10           (top10       post_quali  vs p_pre_race)
      * F1 Driver H2H       (h2h         post_quali  vs p_pre_race)
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from slipstream.benchmark import (
    _binary_logloss,
    _match_selection_to_driver,
    _paired_bootstrap_p,
    walk_forward_predict,
)
from slipstream.features import STAGE_FEATURES, _align_openf1_to_races
from slipstream.models import simulate_race_markets
from slipstream.paths import MARKETS, PROCESSED, RAW
from slipstream.ratings import F1KalmanEngine

TEAM_MAP = {
    "red bull racing": "red_bull",
    "mercedes": "mercedes",
    "ferrari": "ferrari",
    "mclaren": "mclaren",
    "aston martin": "aston_martin",
    "alpine": "alpine",
    "williams": "williams",
    "haas f1 team": "haas",
    "alphatauri": "racing_bulls",
    "rb": "racing_bulls",
    "racing bulls": "racing_bulls",
    "alfa romeo": "sauber_audi",
    "kick sauber": "sauber_audi",
    "audi": "sauber_audi",
    "cadillac": "cadillac",
}


def build_testing_priors(test_df: pd.DataFrame) -> dict[int, dict[str, tuple[float, float]]]:
    """Strictly pre-R1 constructor z-scores from Bahrain Pre-Season Testing long-run pace."""
    t = test_df.copy()
    t["cid"] = t["team_name"].str.lower().map(TEAM_MAP)
    priors: dict[int, dict[str, tuple[float, float]]] = {}
    for season, g in t.groupby("season"):
        agg = g.groupby("cid", as_index=False).agg(
            lr_gap=("lr_fuel_comp_gap_pct", "median"),
        )
        v = agg["lr_gap"].astype(float)
        med = float(v.median())
        iqr = float(v.quantile(0.75) - v.quantile(0.25))
        sc = max(iqr / 1.349, float(v.std()) if len(v) > 2 else 0.5, 0.25)
        z = ((med - v) / sc).clip(-2.2, 2.2)
        z = (z - z.mean()) / max(float(z.std()), 0.3) * 0.85
        priors[int(season)] = {
            str(row["cid"]): (float(z.iloc[i]), float(z.iloc[i]))
            for i, (_, row) in enumerate(agg.iterrows())
        }
    return priors


class TestingKalmanEngine(F1KalmanEngine):
    """F1KalmanEngine with strictly pre-R1 Bayesian Bahrain Testing prior update."""

    def __init__(
        self,
        testing_priors: dict[int, dict[str, tuple[float, float]]] | None = None,
        r_test_q: float = 0.50,
        r_test_r: float = 0.50,
    ):
        super().__init__()
        self.testing_priors = testing_priors or {}
        self.r_test_q = float(r_test_q)
        self.r_test_r = float(r_test_r)

    def _apply_offseason_transition(self, new_season: int) -> None:
        super()._apply_offseason_transition(new_season)
        tp = self.testing_priors.get(new_season)
        if not tp:
            return
        for cid, (tq, tr) in tp.items():
            c = self._get_car(cid, new_season)
            kq = c.q_var / (c.q_var + self.r_test_q)
            kr = c.r_var / (c.r_var + self.r_test_r)
            c.q_mu = c.q_mu + kq * (tq - c.q_mu)
            c.r_mu = c.r_mu + kr * (tr - c.r_mu)
            c.q_fast = c.q_mu
            c.r_fast = c.r_mu
            c.q_var = max(0.08, c.q_var * (1.0 - 0.5 * kq))
            c.r_var = max(0.08, c.r_var * (1.0 - 0.5 * kr))


def _bootstrap_ci_and_p(diff: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    """Race-clustered paired bootstrap 95% CI and two-sided p-value on (model_ll - mkt_ll)."""
    if len(diff) < 3:
        return (np.nan, np.nan, 1.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    obs = float(diff.mean())
    p1 = float((means >= 0).mean()) if obs < 0 else float((means <= 0).mean())
    return (ci_lo, ci_hi, min(1.0, 2.0 * p1))


def load_all_markets() -> pd.DataFrame:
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
    return pd.concat(parts, ignore_index=True)


def score_runner_market(
    pred_df: pd.DataFrame,
    market_df: pd.DataFrame,
    market_type: str,
    price_col: str,
    model_prob_col: str,
    min_overround: float = 0.85,
    max_overround: float = 1.25,
) -> dict[str, Any]:
    mkt = market_df[market_df["market_type"] == market_type].copy()
    fair_col = f"{price_col}_fair"
    ov_col = f"{price_col}_overround"
    ov_scale = {"podium": 3.0, "top5": 5.0, "top6": 6.0, "top10": 10.0}.get(market_type, 1.0)
    mkt = mkt[mkt[price_col].notna() & mkt[fair_col].notna()].copy()
    mkt["_ov_norm"] = mkt[ov_col] / ov_scale
    mkt = mkt[(mkt["_ov_norm"] >= min_overround) & (mkt["_ov_norm"] <= max_overround)]

    y_col = {
        "race_winner": "y_win",
        "podium": "y_podium",
        "top5": "y_top5",
        "top10": "y_top10",
    }[market_type]

    rows = []
    for (s, r, src), mg in mkt.groupby(["season", "round", "source"]):
        pg = pred_df[(pred_df["season"] == s) & (pred_df["round"] == r)]
        if pg.empty:
            continue
        for _, mrow in mg.iterrows():
            did = _match_selection_to_driver(mrow["selection_raw"], pg)
            if not did:
                continue
            hit = pg[pg["driver_id"] == did]
            if hit.empty:
                continue
            y_val = int(hit[y_col].iloc[0]) if y_col in hit.columns else int(hit["position"].iloc[0] <= 5)
            rows.append({
                "season": int(s),
                "round": int(r),
                "source": src,
                "entity": did,
                "p_model": float(hit[model_prob_col].iloc[0]),
                "p_mkt_fair": float(mrow[fair_col]),
                "p_mkt_raw": float(mrow[price_col]),
                "y": y_val,
            })
    if not rows:
        return {"n_races": 0, "n_runners": 0}
    adf = pd.DataFrame(rows).groupby(["season", "round", "source", "entity"], as_index=False).first()
    adf["ll_model"] = _binary_logloss(adf["y"].to_numpy(), adf["p_model"].to_numpy())
    adf["ll_mkt"] = _binary_logloss(adf["y"].to_numpy(), adf["p_mkt_fair"].to_numpy())
    adf["ll_b50"] = _binary_logloss(adf["y"].to_numpy(), 0.5 * (adf["p_model"] + adf["p_mkt_fair"]).to_numpy())

    race_ll = adf.groupby(["season", "round", "source"]).agg(
        ll_mod=("ll_model", "mean"),
        ll_mkt=("ll_mkt", "mean"),
        ll_b50=("ll_b50", "mean"),
    )
    diff_mod = (race_ll["ll_mod"] - race_ll["ll_mkt"]).to_numpy()
    diff_b50 = (race_ll["ll_b50"] - race_ll["ll_mkt"]).to_numpy()
    ci_lo, ci_hi, p_val = _bootstrap_ci_and_p(diff_mod)
    b_lo, b_hi, b_p = _bootstrap_ci_and_p(diff_b50)

    tradable = adf[(adf["p_mkt_raw"] >= 0.02) & (adf["p_mkt_raw"] <= 0.92)].copy()
    tradable["edge"] = tradable["p_model"] - tradable["p_mkt_raw"]
    tradable["dec_odds"] = 1.0 / tradable["p_mkt_raw"]
    tradable["flat_pnl"] = np.where(tradable["y"] == 1, tradable["dec_odds"] - 1.0, -1.0)
    kf = np.clip((tradable["p_model"] * tradable["dec_odds"] - 1.0) / np.maximum(tradable["dec_odds"] - 1.0, 0.05), 0.0, 0.20)
    tradable["qk_stake"] = 0.25 * kf
    tradable["qk_pnl"] = tradable["qk_stake"] * tradable["flat_pnl"]
    cap8 = tradable[(tradable["p_mkt_raw"] >= 0.125) & (tradable["edge"] >= 0.03)]

    return {
        "n_races": int(len(race_ll)),
        "n_runners": int(len(adf)),
        "model_ll": round(float(adf["ll_model"].mean()), 5),
        "market_ll": round(float(adf["ll_mkt"].mean()), 5),
        "delta_ll": round(float(adf["ll_model"].mean() - adf["ll_mkt"].mean()), 5),
        "ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "p_val": round(p_val, 4),
        "blend50_delta": round(float(adf["ll_b50"].mean() - adf["ll_mkt"].mean()), 5),
        "blend50_p": round(b_p, 4),
        "roi_cap8_pct": round(float(cap8["flat_pnl"].mean() * 100.0), 2) if len(cap8) else None,
        "qk_cap8_pct": round(float(cap8["qk_pnl"].sum() / max(cap8["qk_stake"].sum(), 1e-6) * 100.0), 2) if len(cap8) else None,
        "n_bets_cap8": int(len(cap8)),
    }


def score_h2h_market(
    pred_df: pd.DataFrame,
    h2h_by_race: dict[tuple[int, int], pd.DataFrame],
    market_df: pd.DataFrame,
    price_col: str = "p_pre_race",
) -> dict[str, Any]:
    mkt = market_df[market_df["market_type"] == "h2h"].copy()
    fair_col = f"{price_col}_fair"
    ov_col = f"{price_col}_overround"
    mkt = mkt[mkt[price_col].notna() & mkt[fair_col].notna() & mkt["settled_yes"].notna()].copy()
    mkt = mkt[(mkt[ov_col] >= 0.85) & (mkt[ov_col] <= 1.20)]

    aligned = []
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
            if not da or not db or da == db or da not in h2h_mat.index or db not in h2h_mat.columns:
                continue
            if da not in pos_map or db not in pos_map or pos_map[da] == pos_map[db]:
                continue
            p_mod = float(h2h_mat.loc[da, db])
            p_fair = float(mrow[fair_col])
            p_raw = float(mrow[price_col])
            y_pos = 1 if pos_map[da] < pos_map[db] else 0
            settled = int(round(float(mrow["settled_yes"])))
            pair_key = f"{min(da, db)}__{max(da, db)}"
            if da < db:
                aligned.append({
                    "season": s_i, "round": r_i, "source": src, "pair_key": pair_key,
                    "p_model": p_mod, "p_mkt_fair": p_fair,
                    "p_raw_a": p_raw, "p_raw_b": 1.0 - p_raw if src == "polymarket" else np.nan,
                    "y": y_pos, "disagree": int(settled != y_pos),
                })
            else:
                aligned.append({
                    "season": s_i, "round": r_i, "source": src, "pair_key": pair_key,
                    "p_model": 1.0 - p_mod, "p_mkt_fair": 1.0 - p_fair,
                    "p_raw_a": 1.0 - p_raw if src == "polymarket" else np.nan, "p_raw_b": p_raw,
                    "y": 1 - y_pos, "disagree": int(settled != y_pos),
                })
    if not aligned:
        return {"n_races": 0, "n_matchups": 0}
    adf = pd.DataFrame(aligned).groupby(["season", "round", "source", "pair_key"], as_index=False).agg(
        p_model=("p_model", "mean"), p_mkt_fair=("p_mkt_fair", "mean"),
        p_raw_a=("p_raw_a", "mean"), p_raw_b=("p_raw_b", "mean"),
        y=("y", "first"), disagree=("disagree", "max"),
    )
    adf["p_raw_a"] = adf["p_raw_a"].fillna(adf["p_mkt_fair"])
    adf["p_raw_b"] = adf["p_raw_b"].fillna(1.0 - adf["p_mkt_fair"])
    vdf = adf[adf["disagree"] == 0].copy()
    if vdf.empty:
        return {"n_races": 0, "n_matchups": 0}

    vdf["ll_model"] = _binary_logloss(vdf["y"].to_numpy(), vdf["p_model"].to_numpy())
    vdf["ll_mkt"] = _binary_logloss(vdf["y"].to_numpy(), vdf["p_mkt_fair"].to_numpy())
    vdf["ll_b50"] = _binary_logloss(vdf["y"].to_numpy(), 0.5 * (vdf["p_model"] + vdf["p_mkt_fair"]).to_numpy())
    race_ll = vdf.groupby(["season", "round", "source"]).agg(
        ll_mod=("ll_model", "mean"), ll_mkt=("ll_mkt", "mean"), ll_b50=("ll_b50", "mean"),
    )
    diff_mod = (race_ll["ll_mod"] - race_ll["ll_mkt"]).to_numpy()
    diff_b50 = (race_ll["ll_b50"] - race_ll["ll_mkt"]).to_numpy()
    ci_lo, ci_hi, p_val = _bootstrap_ci_and_p(diff_mod)
    _, _, b_p = _bootstrap_ci_and_p(diff_b50)

    bet_rows = []
    for _, row in vdf.iterrows():
        ea = row["p_model"] - row["p_raw_a"]
        eb = (1.0 - row["p_model"]) - row["p_raw_b"]
        p_m, p_r, y_b = (row["p_model"], row["p_raw_a"], row["y"]) if ea >= eb else (1.0 - row["p_model"], row["p_raw_b"], 1 - row["y"])
        if 0.125 <= p_r <= 0.92:
            dec = 1.0 / p_r
            pnl = (dec - 1.0) if y_b == 1 else -1.0
            kf = float(np.clip((p_m * dec - 1.0) / max(dec - 1.0, 0.05), 0.0, 0.20))
            bet_rows.append({"edge": p_m - p_r, "flat_pnl": pnl, "qk_stake": 0.25 * kf, "qk_pnl": 0.25 * kf * pnl})
    bdf = pd.DataFrame(bet_rows)
    cap8 = bdf[bdf["edge"] >= 0.03] if not bdf.empty else pd.DataFrame()
    return {
        "n_races": int(len(race_ll)),
        "n_matchups": int(len(vdf)),
        "acc_model": round(float(((vdf["p_model"] >= 0.5).astype(int) == vdf["y"]).mean()), 4),
        "acc_mkt": round(float(((vdf["p_mkt_fair"] >= 0.5).astype(int) == vdf["y"]).mean()), 4),
        "model_ll": round(float(vdf["ll_model"].mean()), 5),
        "market_ll": round(float(vdf["ll_mkt"].mean()), 5),
        "delta_ll": round(float(vdf["ll_model"].mean() - vdf["ll_mkt"].mean()), 5),
        "ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "p_val": round(p_val, 4),
        "blend50_delta": round(float(vdf["ll_b50"].mean() - vdf["ll_mkt"].mean()), 5),
        "blend50_p": round(b_p, 4),
        "roi_cap8_pct": round(float(cap8["flat_pnl"].mean() * 100.0), 2) if len(cap8) else None,
        "qk_cap8_pct": round(float(cap8["qk_pnl"].sum() / max(cap8["qk_stake"].sum(), 1e-6) * 100.0), 2) if len(cap8) else None,
        "n_bets_cap8": int(len(cap8)),
    }


def apply_prerace_rain_damping(
    pred_df: pd.DataFrame,
    rw_df: pd.DataFrame,
    u_coeff: float = 0.35,
    dnf_coeff: float = 0.45,
    n_sims: int = 5000,
) -> tuple[pd.DataFrame, dict[tuple[int, int], pd.DataFrame]]:
    """Apply strictly causal T-30m pre-race rain fraction damping & re-simulate coherently."""
    pm = pred_df.merge(
        rw_df[["season", "round", "pre30_rain_frac"]].drop_duplicates(["season", "round"]),
        on=["season", "round"],
        how="left",
    )
    parts = []
    h2h_map: dict[tuple[int, int], pd.DataFrame] = {}
    for (s, r), grp in pm.groupby(["season", "round"]):
        s_i, r_i = int(s), int(r)
        rf = float(grp["pre30_rain_frac"].iloc[0]) if pd.notna(grp["pre30_rain_frac"].iloc[0]) else 0.0
        u = grp["u_model"].to_numpy(dtype=float).copy()
        dnf = grp["est_dnf_prob"].to_numpy(dtype=float).copy()
        if rf > 0.0:
            u = u * (1.0 - u_coeff * rf)
            dnf = np.clip(dnf * (1.0 + dnf_coeff * rf), 0.01, 0.50)
        us = u - u.max()
        p_win = np.exp(us) / np.exp(us).sum()
        sim, h2h = simulate_race_markets(
            grp, utilities=u, dnf_probs=dnf, epistemic_sd=grp["comb_r_sd"].to_numpy(),
            n_sims=n_sims, gumbel_scale=1.18, seed=1000 * s_i + r_i, return_h2h=True,
        )
        g2 = grp.copy()
        g2["u_model"] = u
        g2["p_model"] = p_win
        for c in ("sim_p_win", "sim_p_podium", "sim_p_top5", "sim_p_top6", "sim_p_top10", "sim_exp_pts", "sim_p_top_constructor"):
            g2[c] = sim[c].to_numpy()
        parts.append(g2)
        h2h_map[(s_i, r_i)] = h2h
    return pd.concat(parts, ignore_index=True), h2h_map


def build_variant_features(
    base_feat: pd.DataFrame,
    races: pd.DataFrame,
    use_testing_prior: bool = False,
    use_fp2_lr_deg: bool = False,
) -> pd.DataFrame:
    df = base_feat.copy()

    if use_testing_prior:
        test_df = pd.read_parquet(RAW / "openf1_preseason_testing.parquet")
        priors = build_testing_priors(test_df)
        res_df = pd.read_parquet(RAW / "f1_results.parquet")
        quali_df = pd.read_parquet(RAW / "f1_qualifying.parquet")
        grid_df = pd.read_parquet(RAW / "f1_starting_grid.parquet")[
            ["season", "round", "driver_id", "grid_pos", "grid_penalty_pos"]
        ].drop_duplicates(["season", "round", "driver_id"])
        raw_df = res_df.merge(
            quali_df[["season", "round", "driver_id", "quali_pos", "best_q_sec", "quali_gap_pct"]].drop_duplicates(["season", "round", "driver_id"]),
            on=["season", "round", "driver_id"], how="left",
        ).merge(grid_df, on=["season", "round", "driver_id"], how="left")
        raw_df["grid"] = raw_df["grid"].where(raw_df["grid"] > 0, raw_df["grid_pos"].fillna(20)).astype(int)

        kdf = TestingKalmanEngine(testing_priors=priors, r_test_q=0.50, r_test_r=0.50).run_history(raw_df)
        k_cols = [
            c for c in df.columns
            if c.startswith(("car_", "drv_", "comb_", "est_dnf", "circ_", "is_wet"))
            and c in kdf.columns
        ]
        keep_non_k = [c for c in df.columns if c not in k_cols]
        df = df[keep_non_k].merge(
            kdf[["season", "round", "driver_id"] + k_cols],
            on=["season", "round", "driver_id"], how="left",
        )
        df["fp_vs_prior_surprise"] = df["fp_wavg_z"] - df["comb_q_mu_rel_mean"]
        df["quali_vs_prior_surprise"] = df["quali_pace_z"] - df["comb_q_mu_rel_mean"]

    if use_fp2_lr_deg:
        fp2_lr = _align_openf1_to_races(pd.read_parquet(RAW / "openf1_fp2_longrun_deg.parquet"), races)
        eff = fp2_lr["lr_fuel_comp_gap_pct"] + 6.0 * fp2_lr["lr_deg_slope_pct"].fillna(0.0)
        med_e = eff.groupby([fp2_lr["season"], fp2_lr["round"]]).transform("median")
        sd_e = eff.groupby([fp2_lr["season"], fp2_lr["round"]]).transform("std").clip(lower=0.35)
        fp2_lr["_z_lr_eff6"] = ((med_e - eff) / sd_e).clip(-3.0, 3.0)
        lr_agg = fp2_lr.groupby(["season", "round", "driver_code"], as_index=False)["_z_lr_eff6"].mean()
        df = df.merge(lr_agg, on=["season", "round", "driver_code"], how="left")
        df["fp_longrun_z"] = df["_z_lr_eff6"].combine_first(df["fp_longrun_z"])
        df.drop(columns=["_z_lr_eff6"], inplace=True)

    return df


def main() -> None:
    base_feat = pd.read_parquet(PROCESSED / "f1_features.parquet")
    races = pd.read_parquet(RAW / "f1_races.parquet")
    mkt_df = load_all_markets()
    wx = _align_openf1_to_races(pd.read_parquet(RAW / "openf1_prerace_weather.parquet"), races)
    rw_df = wx[wx["session_name"] == "Race"].copy()

    # Audit 2026 wet races (strictly for reporting after configs were locked on 2023-2025)
    rw26 = rw_df[rw_df["season"] == 2026]
    print(f"[Audit] 2026 T-30m pre-race rain events: {int((rw26['pre30_rain_any'] > 0).sum())}/{len(rw26)} races", flush=True)

    variants = [
        ("V0_Baseline",          dict(use_test=False, use_fp2=False, use_rain=False, pq_l2=6.0)),
        ("V1_ExpA1_FP2_LR_Deg",  dict(use_test=False, use_fp2=True,  use_rain=False, pq_l2=6.0)),
        ("V2_ExpA2_Pre30_Rain",  dict(use_test=False, use_fp2=False, use_rain=True,  pq_l2=6.0)),
        ("V3_ExpA3_Rain_L2_12",  dict(use_test=False, use_fp2=False, use_rain=True,  pq_l2=12.0)),
        ("V4_ExpB_TestingPrior", dict(use_test=True,  use_fp2=False, use_rain=False, pq_l2=6.0)),
        ("V5_Comb_Test_Rain_L12",dict(use_test=True,  use_fp2=False, use_rain=True,  pq_l2=12.0)),
        ("V6_Comb_All_with_FP2", dict(use_test=True,  use_fp2=True,  use_rain=True,  pq_l2=12.0)),
    ]

    splits = [
        ("ALL_24_26", lambda d: d["season"].isin([2024, 2025, 2026])),
        ("HOLD_2026", lambda d: d["season"] == 2026),
        ("2026_R1_5", lambda d: (d["season"] == 2026) & (d["round"] <= 5)),
        ("2026_R6+",  lambda d: (d["season"] == 2026) & (d["round"] >= 6)),
        ("DEV_24_25", lambda d: d["season"].isin([2024, 2025])),
    ]

    report: dict[str, Any] = {}
    feat_cache: dict[tuple[bool, bool], pd.DataFrame] = {}

    for vname, cfg in variants:
        fkey = (cfg["use_test"], cfg["use_fp2"])
        if fkey not in feat_cache:
            feat_cache[fkey] = build_variant_features(
                base_feat, races, use_testing_prior=cfg["use_test"], use_fp2_lr_deg=cfg["use_fp2"]
            )
        fdf = feat_cache[fkey]
        print(f"\n==================== {vname} ====================", flush=True)

        p_pre = walk_forward_predict(
            fdf, stage="pre_weekend", target="race_winner", eval_seasons=(2024, 2025, 2026),
            l2_reg=6.0, pl_top_k=5, xgb_weight=0.0, n_sims=5000, retrain_every_rounds=3,
        )
        p_pq, h2h_pq = walk_forward_predict(
            fdf, stage="post_quali", target="race_winner", eval_seasons=(2024, 2025, 2026),
            l2_reg=cfg["pq_l2"], pl_top_k=5, xgb_weight=0.0, n_sims=5000, retrain_every_rounds=3,
            return_h2h=True,
        )
        if cfg["use_rain"]:
            p_pq, h2h_pq = apply_prerace_rain_damping(p_pq, rw_df, u_coeff=0.35, dnf_coeff=0.45, n_sims=5000)

        v_res: dict[str, Any] = {}
        for sname, sfn in splits:
            sm = mkt_df[sfn(mkt_df)]
            sr: dict[str, Any] = {
                "pre_weekend_win": score_runner_market(p_pre, sm, "race_winner", "p_pre_wknd", "p_model"),
                "post_quali_win":  score_runner_market(p_pq,  sm, "race_winner", "p_pre_race", "p_model"),
                "podium":          score_runner_market(p_pq,  sm, "podium",      "p_pre_race", "sim_p_podium"),
                "top5":            score_runner_market(p_pq,  sm, "top5",        "p_pre_race", "sim_p_top5"),
                "top10":           score_runner_market(p_pq,  sm, "top10",       "p_pre_race", "sim_p_top10"),
                "h2h":             score_h2h_market(p_pq, h2h_pq, sm, price_col="p_pre_race"),
            }
            v_res[sname] = sr

        report[vname] = v_res
        for sname in ("ALL_24_26", "HOLD_2026", "2026_R1_5"):
            print(f"  [{sname}]", flush=True)
            for mk, r in v_res[sname].items():
                if r.get("n_races", 0) == 0:
                    continue
                n_obs = r.get("n_runners", r.get("n_matchups", 0))
                ci = r.get("ci95", [None, None])
                print(
                    f"    {mk:16s}: r={r['n_races']:2d} n={n_obs:3d} mod={r['model_ll']:.5f} mkt={r['market_ll']:.5f} "
                    f"dLL={r['delta_ll']:+.5f} CI=[{ci[0]:+.4f},{ci[1]:+.4f}] p={r['p_val']:.3f} "
                    f"cap8={r.get('roi_cap8_pct')}% (nb={r.get('n_bets_cap8')})",
                    flush=True,
                )

    out_path = PROCESSED / "oos_experiments_ab_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full OOS experiment report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
