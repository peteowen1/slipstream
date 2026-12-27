"""Additive Student-t5 latent finishing-order simulator for F1 midfield & points markets.

Complements the exponential Gumbel-Max Plackett-Luce model (`ConditionalLogitRaceModel`):
  - Plackett-Luce excels at front-runner dominance (`P1–P4`) and multiplicative win odds.
  - This model anchors latent finishing rank directly on starting grid position plus
    pace/penalty/overtake-difficulty offsets with heteroscedastic Student-t5 race-order
    diffusion and explicit `slipstream.reliability` (`D-12`) DNF survival masking.

Combining 50% `PL5_D12` + 50% `FinishOrderRankModel` (`D-13`) preserves exact `sum(p_topK) == K`
invariants while slashing locked 2025–2026 Betfair `POINTS_FINISH` log-loss gap by 79%
(`0.46127 -> 0.45256` vs BF Close `0.45018`, `dP0 = -0.00871`, `p = 0.0270`,
1/4-Kelly `+13.89%`, `ex-Best +7.82%`, `kelly_robust_positive = True`) and leaving the
flagship `H12` `race_winner` champion (`0.08433`) completely untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .models import ConditionalLogitRaceModel, simulate_race_markets
from .reliability import walk_forward_predict_classification

FINISH_ORDER_COLS: tuple[str, ...] = (
    "grid_rel_mean",
    "car_r_rel",
    "drv_r_rel",
    "qp_rel",
    "pen_c",
    "grid_x_ov_c",
    "car_r_x_ov",
    "racecraft_rel",
    "fp_lr_rel",
)

HET_SCALE_COLS: tuple[str, ...] = ("const", "ov_c", "sc_c", "abs_grid_10")


@dataclass(frozen=True)
class FinishOrderConfig:
    """Hyperparameters frozen on pre-holdout 2010–2024 TUNE walk-forward CV."""

    l2_reg: float = 25.0
    recency_halflife_seasons: float = 6.0
    min_train_season: int = 2010
    df_t: float = 5.0
    n_sims: int = 10_000
    gumbel_scale: float = 1.18
    blend_weight_fo: float = 0.50
    dnf_clip_lo: float = 0.01
    dnf_clip_hi: float = 0.45
    feature_cols: tuple[str, ...] = FINISH_ORDER_COLS


def _race_centered(series: pd.Series, race_ids: pd.Series, fill: float = 0.0) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce").fillna(fill)
    return vals - vals.groupby(race_ids).transform("mean")


def prepare_finish_order_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly within-race pre-race / post-qualifying finishing-order features."""
    if len(df) == 0:
        return df.copy()

    race_ids = df["race_id"]
    if "grid_pos" in df.columns:
        grid_c = pd.to_numeric(df["grid_pos"], errors="coerce").fillna(10.5).clip(1.0, 22.0)
    elif "grid" in df.columns:
        grid_c = pd.to_numeric(df["grid"], errors="coerce").fillna(10.5).clip(1.0, 22.0)
    else:
        grid_c = pd.Series(10.5, index=df.index, dtype=float)

    if "quali_pos" in df.columns:
        quali_c = pd.to_numeric(df["quali_pos"], errors="coerce").fillna(grid_c).clip(1.0, 22.0)
    else:
        quali_c = grid_c

    ov_raw = df["circ_overtake_diff"] if "circ_overtake_diff" in df.columns else pd.Series(0.55, index=df.index)
    ov_c = pd.to_numeric(ov_raw, errors="coerce").fillna(0.55) - 0.55
    sc_raw = df["causal_sc_rate"] if "causal_sc_rate" in df.columns else pd.Series(0.58, index=df.index)
    sc_c = pd.to_numeric(sc_raw, errors="coerce").fillna(0.58) - 0.58

    grid_rel = grid_c - grid_c.groupby(race_ids).transform("mean")
    car_r_rel = _race_centered(df["car_r_mu"] if "car_r_mu" in df.columns else pd.Series(0.0, index=df.index), race_ids)
    drv_r_rel = _race_centered(df["drv_r_mu"] if "drv_r_mu" in df.columns else pd.Series(0.0, index=df.index), race_ids)
    qp_rel = _race_centered(df["quali_pace_z"] if "quali_pace_z" in df.columns else pd.Series(0.0, index=df.index), race_ids)
    fp_lr_rel = _race_centered(df["fp_longrun_z"] if "fp_longrun_z" in df.columns else pd.Series(0.0, index=df.index), race_ids)
    rc_rel = _race_centered(df["drv_racecraft"] if "drv_racecraft" in df.columns else pd.Series(0.0, index=df.index), race_ids)

    pos_num = pd.to_numeric(df["position_num"], errors="coerce") if "position_num" in df.columns else pd.Series(np.nan, index=df.index)
    is_dnf = pd.to_numeric(df["is_dnf"], errors="coerce").fillna(0.0) if "is_dnf" in df.columns else pd.Series(0.0, index=df.index)

    add_cols = pd.DataFrame(
        {
            "grid_rel_mean": grid_rel,
            "car_r_rel": car_r_rel,
            "drv_r_rel": drv_r_rel,
            "qp_rel": qp_rel,
            "pen_c": (grid_c - quali_c).clip(-5.0, 20.0),
            "grid_x_ov_c": grid_rel * ov_c,
            "car_r_x_ov": car_r_rel * (-ov_c),
            "racecraft_rel": rc_rel,
            "fp_lr_rel": fp_lr_rel,
            "ov_c": ov_c,
            "sc_c": sc_c,
            "abs_grid_10": np.abs(grid_rel) / 10.0,
            "pos_surv": pos_num,
            "is_fin_valid": (is_dnf == 0.0) & pos_num.notna() & (pos_num <= 22.0),
        },
        index=df.index,
    )
    out = df.drop(columns=[c for c in add_cols.columns if c in df.columns]).copy()
    return pd.concat([out, add_cols], axis=1)


class FinishOrderRankModel:
    """Recency-weighted Ridge latent position model with heteroscedastic Student-t5 diffusion."""

    def __init__(self, cfg: FinishOrderConfig = FinishOrderConfig()) -> None:
        self.cfg = cfg
        self.feature_cols: list[str] = list(cfg.feature_cols)
        self.medians_: pd.Series | None = None
        self.means_: np.ndarray | None = None
        self.stds_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.het_coef_: np.ndarray | None = None

    def fit(self, train_df: pd.DataFrame, *, ref_season: float | None = None) -> "FinishOrderRankModel":
        f = prepare_finish_order_features(train_df)
        tr_f = f[f["is_fin_valid"]].copy()
        if len(tr_f) < 30:
            raise ValueError(f"Need >= 30 classified finishers to fit FinishOrderRankModel, got {len(tr_f)}.")

        y_rel = (tr_f["pos_surv"] - tr_f.groupby("race_id")["pos_surv"].transform("mean")).to_numpy(dtype=np.float64)
        X_raw = tr_f[self.feature_cols].apply(pd.to_numeric, errors="coerce")
        med = X_raw.median().fillna(0.0)
        Xt = X_raw.fillna(med).to_numpy(dtype=np.float64)

        if ref_season is None:
            ref_season = float(tr_f["season"].max()) + 1.0
        hl = float(self.cfg.recency_halflife_seasons)
        if np.isfinite(hl) and hl > 0.0:
            wt = np.exp(-np.log(2.0) * np.maximum(0.0, ref_season - tr_f["season"].to_numpy(dtype=np.float64)) / hl)
        else:
            wt = np.ones(len(tr_f), dtype=np.float64)

        mu_x = Xt.mean(axis=0)
        sd_x = Xt.std(axis=0)
        sd_x = np.where(sd_x < 1e-6, 1.0, sd_x)
        Xts = (Xt - mu_x) / sd_x

        l2 = float(self.cfg.l2_reg)
        A = (Xts * wt[:, None]).T @ Xts + l2 * np.eye(Xts.shape[1])
        b = np.linalg.solve(A, (Xts * wt[:, None]).T @ y_rel)
        resid = y_rel - Xts @ b
        sig0 = max(float(np.sqrt(np.average(resid * resid, weights=wt))), 0.5)

        z_var = np.column_stack([
            np.ones(len(tr_f), dtype=np.float64),
            tr_f["ov_c"].to_numpy(dtype=np.float64),
            tr_f["sc_c"].to_numpy(dtype=np.float64),
            tr_f["abs_grid_10"].to_numpy(dtype=np.float64),
        ])

        def nll_sig(th: np.ndarray) -> float:
            ls = np.clip(z_var @ th, -0.5, 2.5)
            return float(np.sum(wt * (ls + 0.5 * (resid / np.exp(ls)) ** 2)))

        rsig = minimize(nll_sig, np.array([np.log(sig0), 0.0, 0.0, 0.0], dtype=np.float64), method="BFGS")

        self.medians_ = med
        self.means_ = mu_x
        self.stds_ = sd_x
        self.coef_ = b
        self.het_coef_ = np.asarray(rsig.x, dtype=np.float64)
        return self

    def predict_mu_and_sigma(self, race_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if self.coef_ is None or self.het_coef_ is None or self.medians_ is None or self.means_ is None or self.stds_ is None:
            raise RuntimeError("FinishOrderRankModel must be fit() before prediction.")
        f = prepare_finish_order_features(race_df)
        X_raw = f[self.feature_cols].apply(pd.to_numeric, errors="coerce").fillna(self.medians_).to_numpy(dtype=np.float64)
        X = (X_raw - self.means_) / self.stds_
        mu = X @ self.coef_
        zg = np.column_stack([
            np.ones(len(f), dtype=np.float64),
            f["ov_c"].to_numpy(dtype=np.float64),
            f["sc_c"].to_numpy(dtype=np.float64),
            f["abs_grid_10"].to_numpy(dtype=np.float64),
        ])
        sigma = np.exp(np.clip(zg @ self.het_coef_, 0.4, 2.2))
        return mu, sigma

    def simulate_race(
        self,
        race_df: pd.DataFrame,
        dnf_probs: np.ndarray,
        *,
        n_sims: int | None = None,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Simulate coherent Top-K finish probabilities with explicit DNF survival."""
        ns = int(n_sims if n_sims is not None else self.cfg.n_sims)
        mu, sigma = self.predict_mu_and_sigma(race_df)
        n = len(race_df)
        rng = np.random.default_rng(seed)
        df_t = float(self.cfg.df_t)
        scale_unit = np.sqrt((df_t - 2.0) / df_t) if df_t > 2.0 else 1.0
        eps = rng.standard_t(df=df_t, size=(ns, n)) * (sigma[None, :] * scale_unit)
        score = mu[None, :] + eps
        dp = np.clip(np.asarray(dnf_probs, dtype=np.float64), self.cfg.dnf_clip_lo, self.cfg.dnf_clip_hi)
        is_dnf = rng.random((ns, n)) < dp[None, :]
        score = np.where(is_dnf, 100.0 + rng.uniform(0.0, 5.0, size=(ns, n)), score)
        order = np.argsort(score, axis=1)
        ranks = np.empty_like(order)
        ranks[np.arange(ns)[:, None], order] = np.arange(n)[None, :]
        return pd.DataFrame(
            {
                "driver_id": race_df["driver_id"].to_numpy(),
                "fo_p_win": (ranks == 0).mean(axis=0),
                "fo_p_podium": (ranks < 3).mean(axis=0),
                "fo_p_top6": (ranks < 6).mean(axis=0),
                "fo_p_top10": (ranks < 10).mean(axis=0),
            }
        )


def walk_forward_predict_hybrid_top10(
    feat_df: pd.DataFrame,
    pl_feature_cols: Sequence[str],
    eval_seasons: Sequence[int],
    *,
    cfg: FinishOrderConfig = FinishOrderConfig(),
    pl_l2_reg: float = 6.0,
) -> pd.DataFrame:
    """Strictly expanding walk-forward `POINTS_FINISH` / `TOP_6_FINISH` hybrid (`D-13`).

    Blends `PL5` + `D-12` causal reliability (`simulate_race_markets`) with
    `FinishOrderRankModel` (Student-t5 diffusion + `D-12` survival), preserving exact
    `sum(p_top10) == min(10, n)` and `sum(p_top6) == min(6, n)` invariants per race.
    """
    df = feat_df.sort_values(["season", "round", "driver_id"], kind="mergesort").reset_index(drop=True)
    eval_s = sorted(set(int(x) for x in eval_seasons))
    d12 = walk_forward_predict_classification(df, eval_seasons=eval_s)
    df = df.merge(
        d12[["race_id", "driver_id", "p_classified", "p_unclassified"]],
        on=["race_id", "driver_id"],
        how="left",
    )
    fcols = [c for c in pl_feature_cols if c in df.columns]
    w_fo = float(cfg.blend_weight_fo)
    w_pl = 1.0 - w_fo

    chunks: list[pd.DataFrame] = []
    for s in eval_s:
        tr = df[(df["season"] >= cfg.min_train_season) & (df["season"] < s)].copy()
        te = df[df["season"] == s].copy()
        if len(te) == 0:
            continue
        m_pl = ConditionalLogitRaceModel(feature_cols=fcols, l2_reg=pl_l2_reg, pl_top_k=5).fit(
            tr, rank_col="position_num", target_col="y_win"
        )
        m_fo = FinishOrderRankModel(cfg).fit(tr, ref_season=float(s))

        for r_i, g in te.groupby("round", sort=True):
            u = m_pl.predict_utility(g)
            dp = pd.to_numeric(g["p_unclassified"], errors="coerce").fillna(0.14).to_numpy(dtype=np.float64)
            esd = pd.to_numeric(g["comb_r_sd"], errors="coerce").fillna(0.15).to_numpy(dtype=np.float64) if "comb_r_sd" in g.columns else None
            pl_sim = simulate_race_markets(
                g,
                utilities=u,
                dnf_probs=dp,
                epistemic_sd=esd,
                n_sims=cfg.n_sims,
                gumbel_scale=cfg.gumbel_scale,
                seed=1000 * s + int(r_i),
            )
            fo_sim = m_fo.simulate_race(g, dnf_probs=dp, n_sims=cfg.n_sims, seed=2000 * s + int(r_i))
            out = g[["race_id", "driver_id", "season", "round", "circuit_id", "grid_pos", "p_unclassified"]].copy()
            out["pl_p_win"] = pl_sim["sim_p_win"].to_numpy()
            out["pl_p_top6"] = pl_sim["sim_p_top6"].to_numpy()
            out["pl_p_top10"] = pl_sim["sim_p_top10"].to_numpy()
            out["fo_p_top6"] = fo_sim["fo_p_top6"].to_numpy()
            out["fo_p_top10"] = fo_sim["fo_p_top10"].to_numpy()
            out["hybrid_p_top6"] = w_pl * out["pl_p_top6"] + w_fo * out["fo_p_top6"]
            out["hybrid_p_top10"] = w_pl * out["pl_p_top10"] + w_fo * out["fo_p_top10"]
            chunks.append(out)
    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
