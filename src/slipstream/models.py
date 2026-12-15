"""Multi-stage F1 forecasting models: Conditional-Logit + Shallow Residual GBDT + Plackett-Luce MC Simulator.

Architecture directly transfers our highest-ROI cross-domain wins:
1. Within-Race Conditional-Logit (Softmax) Base (from awards & brownlow):
   Maximizes exact within-race log-likelihood:
       P(winner = i | race r) = exp(w^T x_{r,i}) / sum_{j in r} exp(w^T x_{r,j})
   with L2 regularization. Guarantees exact sum-to-1 field normalization, handles
   changing field sizes (20 vs 22 cars in 2026+ with Cadillac), and never suffers
   from binary:logistic field-strength distortion.

2. Offset-Linear + Shallow Residual GBDT (from Darts v6, Panna v7, Tennis v7.2, Cricket v13):
   Trains a shallow, strongly regularized XGBoost residual model using the
   Conditional-Logit linear utility as `base_margin` (or convex log-linear blend),
   capturing non-linear interactions (e.g. front-row × Monaco, rookie × rain)
   without overfitting 20-driver small-sample race counts.

3. Coherent Plackett-Luce / Gumbel-Max Monte Carlo Race Simulator:
   Converts latent driver utilities + constructor/driver DNF hazards into exact,
   mutually consistent probabilities for Race Win, Winning Constructor, Podium,
   Top 6, Top 10, and pairwise H2H.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from .features import STAGE_FEATURES


def _softmax_groups(scores: np.ndarray, group_ids: np.ndarray) -> np.ndarray:
    """Compute within-group softmax probabilities stably in O(N log N)."""
    n = len(scores)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    _, inv = np.unique(group_ids, return_inverse=True)
    order = np.argsort(inv, kind="mergesort")
    inv_s = inv[order]
    s_sorted = np.asarray(scores, dtype=np.float64)[order]

    change = np.flatnonzero(inv_s[1:] != inv_s[:-1]) + 1
    starts = np.concatenate(([0], change))
    counts = np.diff(np.concatenate((starts, [n])))

    g_max = np.maximum.reduceat(s_sorted, starts)
    exp_s = np.exp(s_sorted - np.repeat(g_max, counts))
    g_sum = np.add.reduceat(exp_s, starts)
    p_sorted = exp_s / np.repeat(g_sum, counts)

    probs = np.empty(n, dtype=np.float64)
    probs[order] = p_sorted
    return probs


class ConditionalLogitRaceModel:
    """L2-regularized Within-Race Conditional-Logit (Softmax) + Optional Plackett-Luce Top-K loss.

    Wait: Why include a weighted Top-3 / Finish-Order Plackett-Luce likelihood
    alongside Winner-only likelihood?
    In F1, there are only ~22-24 races per season (~380 races from 2010-2026).
    Winner-only conditional logit learns from just 1 bit per race (who won),
    throwing away P2, P3, P4, P5 ordering! A weighted Plackett-Luce log-likelihood
    across P1..P5 (with exponentially decaying weights e.g. [1.0, 0.55, 0.35, 0.20, 0.12])
    extracts ~4x more effective sample size per season while keeping the exact
    same softmax utility scale (calibrated by a 1-parameter temperature `tau` on
    the Winner / Pole log-loss!).
    """

    def __init__(
        self,
        feature_cols: list[str],
        l2_reg: float = 2.0,
        pl_top_k: int = 5,
        pl_weights: tuple[float, ...] = (1.0, 0.50, 0.30, 0.18, 0.10),
        recency_half_life_years: float = 8.0,
    ):
        self.feature_cols = list(feature_cols)
        self.l2_reg = float(l2_reg)
        self.pl_top_k = int(pl_top_k)
        self.pl_weights = pl_weights
        self.recency_half_life_years = float(recency_half_life_years)
        self.scaler = StandardScaler()
        self.coef_: np.ndarray | None = None
        self.temp_: float = 1.0
        self.sc_gamma_: float = 0.0
        self.target_col_: str = "y_win"

    def _prep_X(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        X = df[self.feature_cols].astype(float).fillna(0.0).to_numpy(copy=True)
        if fit:
            return self.scaler.fit_transform(X)
        return self.scaler.transform(X)

    def fit(
        self,
        df: pd.DataFrame,
        rank_col: str = "position",
        target_col: str = "y_win",
    ) -> "ConditionalLogitRaceModel":
        X = self._prep_X(df, fit=True)
        n_feat = X.shape[1]
        max_season = float(df["season"].max())

        # Pre-pack races into a padded 3D tensor (R, M, F) for vectorized L-BFGS-B!
        seasons_arr = df["season"].to_numpy(dtype=np.int64)
        rounds_arr = df["round"].to_numpy(dtype=np.int64)
        ranks_all = pd.to_numeric(df[rank_col], errors="coerce").fillna(99).to_numpy(dtype=np.float64)
        y_all = df[target_col].to_numpy(dtype=np.int64)

        keys = seasons_arr * 1000 + rounds_arr
        g_order = np.argsort(keys, kind="mergesort")
        keys_s = keys[g_order]
        change = np.flatnonzero(keys_s[1:] != keys_s[:-1]) + 1
        starts = np.concatenate(([0], change))
        ends = np.concatenate((change, [len(keys_s)]))

        R = len(starts)
        max_m = int((ends - starts).max()) if R > 0 else 0
        X_pad = np.zeros((R, max_m, n_feat), dtype=np.float64)
        valid_mask = np.zeros((R, max_m), dtype=bool)
        ranks_pad = np.full((R, max_m), 99.0, dtype=np.float64)
        r_weights = np.zeros(R, dtype=np.float64)
        win_indices = np.full(R, -1, dtype=int)

        for ri in range(R):
            idx_g = g_order[starts[ri] : ends[ri]]
            r_g = ranks_all[idx_g]
            order = np.argsort(r_g, kind="mergesort")
            idx_ord = idx_g[order]
            m = len(idx_ord)
            X_pad[ri, :m, :] = X[idx_ord]
            valid_mask[ri, :m] = True
            ranks_pad[ri, :m] = r_g[order]
            age_yrs = max(0.0, max_season - float(seasons_arr[idx_ord[0]]))
            r_weights[ri] = float(0.5 ** (age_yrs / self.recency_half_life_years))
            win_pos = np.flatnonzero(y_all[idx_ord] == 1)
            win_indices[ri] = int(win_pos[0]) if len(win_pos) == 1 else -1

        pl_k = min(self.pl_top_k, len(self.pl_weights), max_m - 1)
        weights_k = self.pl_weights[:pl_k]

        # Precompute per-slot masks & total weight
        slot_data = []
        total_w = 0.0
        for j in range(pl_k):
            active_r = valid_mask[:, j] & valid_mask[:, j + 1] & (ranks_pad[:, j] <= pl_k + 2)
            if not active_r.any():
                continue
            wk = r_weights[active_r] * weights_k[j]
            rem_mask = valid_mask[active_r, j:]  # (Ra, max_m - j)
            slot_data.append((j, active_r, wk, rem_mask))
            total_w += float(wk.sum())
        inv_tw = 1.0 / max(total_w, 1.0)

        def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            U = np.einsum("rmf,f->rm", X_pad, w)
            loss = 0.5 * self.l2_reg * float(np.dot(w, w))
            grad = self.l2_reg * w
            dU = np.zeros_like(U)

            for j, active_r, wk, rem_mask in slot_data:
                u_rem = np.where(rem_mask, U[active_r, j:], -1e30)
                u_max = u_rem.max(axis=1, keepdims=True)
                ex = np.where(rem_mask, np.exp(u_rem - u_max), 0.0)
                s = ex.sum(axis=1, keepdims=True)
                lse = u_max[:, 0] + np.log(s[:, 0])
                loss -= float(np.dot(wk, u_rem[:, 0] - lse))
                p_rem = ex / s
                p_rem[:, 0] -= 1.0
                dU[active_r, j:] += wk[:, None] * p_rem

            grad = grad + np.einsum("rm,rmf->f", dU, X_pad)
            return loss * inv_tw, grad * inv_tw

        res = minimize(
            loss_and_grad,
            x0=np.zeros(n_feat, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 250, "ftol": 1e-9},
        )
        self.coef_ = res.x
        self.target_col_ = target_col
        self.sc_gamma_ = 0.0

        # Calibrate 1-parameter temperature `tau` (+ causal SC heteroscedastic Gumbel scale for y_win)
        has_win = win_indices >= 0
        if has_win.any():
            U_raw = np.einsum("rmf,f->rm", X_pad[has_win], self.coef_)
            vm_w = valid_mask[has_win]
            wi_w = win_indices[has_win]
            rw_w = r_weights[has_win]
            row_ar = np.arange(len(wi_w))
            tw = float(rw_w.sum())

            use_sc_scale = (target_col == "y_win") and ("causal_sc_rate" in df.columns)
            if use_sc_scale:
                sc_all = pd.to_numeric(df["causal_sc_rate"], errors="coerce").fillna(0.58).to_numpy(dtype=np.float64)
                sc_race = np.full(R, 0.58, dtype=np.float64)
                for ri in range(R):
                    sc_race[ri] = float(sc_all[g_order[starts[ri]]])
                sc_delta = sc_race[has_win] - 0.58

                def temp_sc_nll(params: np.ndarray) -> float:
                    tau = float(np.exp(np.clip(params[0], -2.0, 2.0)))
                    gam = float(np.clip(params[1], -0.6, 0.8))
                    inv_sig = np.exp(-gam * sc_delta)[:, None]
                    u_s = np.where(vm_w, U_raw * (tau * inv_sig), -1e30)
                    u_m = u_s.max(axis=1, keepdims=True)
                    lse = u_m[:, 0] + np.log(np.where(vm_w, np.exp(u_s - u_m), 0.0).sum(axis=1))
                    nll = float(-np.dot(rw_w, u_s[row_ar, wi_w] - lse) / max(tw, 1.0))
                    return nll + 0.015 * (gam * gam)

                tres = minimize(temp_sc_nll, x0=np.array([0.0, 0.0]), method="Nelder-Mead")
                self.temp_ = float(np.exp(np.clip(tres.x[0], -2.0, 2.0)))
                self.sc_gamma_ = float(np.clip(tres.x[1], -0.6, 0.8))
            else:
                def temp_nll(log_tau: np.ndarray) -> float:
                    tau = float(np.exp(np.clip(log_tau[0], -2.0, 2.0)))
                    u_s = np.where(vm_w, U_raw * tau, -1e30)
                    u_m = u_s.max(axis=1, keepdims=True)
                    lse = u_m[:, 0] + np.log(np.where(vm_w, np.exp(u_s - u_m), 0.0).sum(axis=1))
                    return float(-np.dot(rw_w, u_s[row_ar, wi_w] - lse) / max(tw, 1.0))

                tres = minimize(temp_nll, x0=np.array([0.0]), method="Nelder-Mead")
                self.temp_ = float(np.exp(np.clip(tres.x[0], -2.0, 2.0)))

        return self

    def predict_raw_utility(self, df: pd.DataFrame) -> np.ndarray:
        assert self.coef_ is not None, "Model must be fitted first"
        X = self._prep_X(df, fit=False)
        return X @ self.coef_

    def calibrate_temperature_oof(
        self,
        df: pd.DataFrame,
        rank_col: str = "quali_pos",
        target_col: str = "y_pole",
        n_cal_seasons: int = 4,
    ) -> float:
        """Calibrate softmax temperature strictly out-of-fold across the most recent training seasons.

        Eliminates in-sample over-sharpening (favorite overconfidence) without ever touching
        held-out test seasons or market prices!
        """
        seasons = sorted(int(s) for s in df["season"].unique())
        cal_seasons = seasons[-n_cal_seasons:] if len(seasons) > n_cal_seasons else seasons[1:]
        oof_u: list[np.ndarray] = []
        oof_y: list[np.ndarray] = []
        oof_g: list[np.ndarray] = []

        for cs in cal_seasons:
            ctr = df[df["season"] < cs]
            cte = df[df["season"] == cs]
            if len(ctr) < 300 or cte.empty:
                continue
            cm = ConditionalLogitRaceModel(
                feature_cols=self.feature_cols,
                l2_reg=self.l2_reg,
                pl_top_k=self.pl_top_k,
                pl_weights=self.pl_weights,
                recency_half_life_years=self.recency_half_life_years,
            ).fit(ctr, rank_col=rank_col, target_col=target_col)
            oof_u.append(cm.predict_raw_utility(cte))
            oof_y.append(cte[target_col].to_numpy(dtype=int))
            oof_g.append(cte["season"].to_numpy(dtype=np.int64) * 1000 + cte["round"].to_numpy(dtype=np.int64))

        if not oof_u:
            return self.temp_

        u_all = np.concatenate(oof_u)
        y_all = np.concatenate(oof_y)
        g_all = np.concatenate(oof_g)

        # Pack into padded 2D (G, max_m) matrix so every Nelder-Mead step is fully vectorized
        g_order = np.argsort(g_all, kind="mergesort")
        g_s = g_all[g_order]
        change = np.flatnonzero(g_s[1:] != g_s[:-1]) + 1
        starts = np.concatenate(([0], change))
        ends = np.concatenate((change, [len(g_s)]))
        G = len(starts)
        max_m = int((ends - starts).max())
        u_pad = np.zeros((G, max_m), dtype=np.float64)
        y_pad = np.zeros((G, max_m), dtype=np.float64)
        v_mask = np.zeros((G, max_m), dtype=bool)
        for gi in range(G):
            idx_g = g_order[starts[gi] : ends[gi]]
            m = len(idx_g)
            u_pad[gi, :m] = u_all[idx_g]
            y_pad[gi, :m] = y_all[idx_g]
            v_mask[gi, :m] = True
        y_valid = y_pad[v_mask]

        def oof_nll(log_tau: np.ndarray) -> float:
            tau = float(np.exp(np.clip(log_tau[0], -2.0, 2.0)))
            su = np.where(v_mask, u_pad * tau, -1e30)
            u_m = su.max(axis=1, keepdims=True)
            ex = np.where(v_mask, np.exp(su - u_m), 0.0)
            p_mat = ex / ex.sum(axis=1, keepdims=True)
            p_c = np.clip(p_mat[v_mask], 1e-4, 1.0 - 1e-4)
            return float(-(y_valid * np.log(p_c) + (1.0 - y_valid) * np.log(1.0 - p_c)).mean())

        res_t = minimize(oof_nll, x0=np.array([0.0]), method="Nelder-Mead")
        self.temp_ = float(np.exp(np.clip(res_t.x[0], -2.0, 2.0)))
        return self.temp_

    def predict_utility(self, df: pd.DataFrame) -> np.ndarray:
        u = self.predict_raw_utility(df) * self.temp_
        if self.target_col_ == "y_win" and self.sc_gamma_ != 0.0 and "causal_sc_rate" in df.columns:
            sc_v = pd.to_numeric(df["causal_sc_rate"], errors="coerce").fillna(0.58).to_numpy(dtype=np.float64)
            u = u * np.exp(-self.sc_gamma_ * (sc_v - 0.58))
        return u

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        u = self.predict_utility(df)
        gids = df["season"].to_numpy(dtype=np.int64) * 1000 + df["round"].to_numpy(dtype=np.int64)
        return _softmax_groups(u, gids)

    def feature_weights(self) -> pd.Series:
        assert self.coef_ is not None
        return pd.Series(self.coef_ * self.temp_, index=self.feature_cols).sort_values(ascending=False)


class ResidualXGBRaceModel:
    """Offset-Linear Physics + Shallow Residual XGBoost Ranking/Softmax Model.

    Uses the Conditional-Logit utility as an exact offset (`base_margin`) and fits
    a shallow (max_depth=2), heavily regularized residual tree ensemble to learn
    only true non-linear interactions that survive out-of-sample.
    """

    def __init__(
        self,
        feature_cols: list[str],
        base_model: ConditionalLogitRaceModel,
        xgb_weight: float = 0.35,
        n_estimators: int = 80,
        max_depth: int = 2,
        learning_rate: float = 0.04,
        reg_lambda: float = 12.0,
        reg_alpha: float = 2.0,
        subsample: float = 0.8,
        colsample_bytree: float = 0.7,
        seed: int = 42,
    ):
        self.feature_cols = list(feature_cols)
        self.base_model = base_model
        self.xgb_weight = float(xgb_weight)
        self.params = dict(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            reg_lambda=reg_lambda,
            reg_alpha=reg_alpha,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            min_child_weight=15,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=4,
        )
        self.booster: xgb.XGBClassifier | None = None
        self.temp_: float = 1.0

    def fit(self, df: pd.DataFrame, target_col: str = "y_win") -> "ResidualXGBRaceModel":
        X = df[self.feature_cols].astype(float).fillna(0.0).to_numpy()
        y = df[target_col].to_numpy(dtype=int)
        base_u = self.base_model.predict_utility(df)
        # Convert base softmax prob to log-odds margin for binary:logistic residual learning
        gids = (df["season"].astype(str) + "_" + df["round"].astype(str)).to_numpy()
        p_base = np.clip(_softmax_groups(base_u, gids), 1e-4, 1.0 - 1e-4)
        base_margin = np.log(p_base / (1.0 - p_base))

        max_s = float(df["season"].max())
        sw = 0.5 ** ((max_s - df["season"].to_numpy(dtype=float)) / 8.0)

        self.booster = xgb.XGBClassifier(**self.params)
        self.booster.fit(X, y, base_margin=base_margin, sample_weight=sw, verbose=False)
        return self

    def predict_utility(self, df: pd.DataFrame) -> np.ndarray:
        base_u = self.base_model.predict_utility(df)
        if self.booster is None or self.xgb_weight <= 0:
            return base_u
        X = df[self.feature_cols].astype(float).fillna(0.0).to_numpy()
        gids = (df["season"].astype(str) + "_" + df["round"].astype(str)).to_numpy()
        p_base = np.clip(_softmax_groups(base_u, gids), 1e-4, 1.0 - 1e-4)
        base_margin = np.log(p_base / (1.0 - p_base))
        # Raw residual tree delta (margin - base_margin)
        raw_pred = self.booster.predict(X, base_margin=base_margin, output_margin=True)
        delta = raw_pred - base_margin
        return base_u + self.xgb_weight * delta

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        u = self.predict_utility(df)
        gids = (df["season"].astype(str) + "_" + df["round"].astype(str)).to_numpy()
        return _softmax_groups(u, gids)


def simulate_race_markets(
    race_df: pd.DataFrame,
    utilities: np.ndarray,
    dnf_probs: np.ndarray | None = None,
    epistemic_sd: np.ndarray | None = None,
    n_sims: int = 10_000,
    gumbel_scale: float = 1.0,
    seed: int = 42,
    return_h2h: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Coherent Plackett-Luce / Gumbel-Max Monte Carlo race simulator.

    Because the top-1 winner of `argmax_i (u_i + Gumbel(0, 1))` has exact
    probability `softmax(u)_i`, simulating with Gumbel noise + explicit DNF
    survival + optional epistemic uncertainty produces:
      - Exact `sum(p_win) == 1.0`
      - Exact `sum(p_podium) == 3.0`
      - Exact `sum(p_top5) == 5.0`
      - Exact `sum(p_top6) == 6.0`
      - Exact `sum(p_top10) == 10.0`
      - Exact constructor win prob = sum of teammates' `p_win`!
      - Realistic DNF drag on high-failure cars & backmarker podium tails!
      - Exact pairwise H2H matrix `P(driver_i finishes ahead of driver_j)` when `return_h2h=True`.
    """
    rng = np.random.default_rng(seed)
    n = len(race_df)
    u = np.asarray(utilities, dtype=np.float64).copy()

    # DNF adjustment: in Gumbel-Max, conditioning on survival multiplies odds by (1 - p_dnf).
    # When simulating DNFs explicitly, subtract log(1 - p_dnf) from u so that the
    # marginal win probability stays anchored to the calibrated win model while
    # DNFs naturally create realistic podium/points upsets!
    if dnf_probs is not None:
        p_dnf = np.clip(np.asarray(dnf_probs, dtype=np.float64), 0.01, 0.45)
        u_surv = u - np.log(1.0 - p_dnf)
    else:
        p_dnf = np.full(n, 0.10)
        u_surv = u

    # Draw (n_sims, n) Gumbel(0, gumbel_scale) shocks
    eps = rng.gumbel(loc=0.0, scale=gumbel_scale, size=(n_sims, n))
    if epistemic_sd is not None:
        esd = np.clip(np.asarray(epistemic_sd, dtype=np.float64), 0.0, 0.6)
        eps += rng.normal(loc=0.0, scale=0.35 * esd, size=(n_sims, n))

    perf = u_surv[None, :] + eps
    # Apply explicit mechanical/crash DNF mask
    is_dnf = rng.random((n_sims, n)) < p_dnf[None, :]
    # DNF cars finish behind all finishers (ordered randomly by lap of retirement)
    dnf_score = -100.0 + rng.uniform(-5.0, 0.0, size=(n_sims, n))
    perf = np.where(is_dnf, dnf_score, perf)

    # Rank descending (0 = P1, 1 = P2, ...)
    order = np.argsort(-perf, axis=1)
    ranks = np.empty_like(order)
    rows_idx = np.arange(n_sims)[:, None]
    ranks[rows_idx, order] = np.arange(n)[None, :]

    out = race_df[["driver_id", "driver_name", "driver_code", "constructor_lineage", "constructor_name"]].copy()
    out["sim_p_win"] = (ranks == 0).mean(axis=0)
    out["sim_p_podium"] = (ranks < 3).mean(axis=0)
    out["sim_p_top5"] = (ranks < 5).mean(axis=0)
    out["sim_p_top6"] = (ranks < 6).mean(axis=0)
    out["sim_p_top10"] = (ranks < 10).mean(axis=0)
    out["sim_exp_pos"] = (ranks + 1).mean(axis=0)
    # Expected FIA race points (25,18,15,12,10,8,6,4,2,1)
    pts_table = np.zeros(max(n, 24), dtype=np.float64)
    pts_table[:10] = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]
    sim_pts = pts_table[ranks]
    out["sim_exp_pts"] = sim_pts.mean(axis=0)

    # Exact Top-Scoring Constructor probability (sum of both teammates' FIA points per draw,
    # tiebreak by best driver finishing position in that draw — exact Polymarket/Kalshi settlement!)
    cars = race_df["constructor_lineage"].astype(str).to_numpy()
    uniq_cars = sorted(set(cars))
    car_pts = np.zeros((n_sims, len(uniq_cars)), dtype=np.float64)
    car_best_rank = np.full((n_sims, len(uniq_cars)), 99, dtype=np.float64)
    for ci, cid in enumerate(uniq_cars):
        m = cars == cid
        car_pts[:, ci] = sim_pts[:, m].sum(axis=1)
        car_best_rank[:, ci] = ranks[:, m].min(axis=1)
    # Higher points wins; ties broken by lower best_rank (e.g. P1 beats P2)
    tie_score = car_pts - 1e-3 * car_best_rank + rng.uniform(0, 1e-6, size=car_pts.shape)
    top_car_idx = np.argmax(tie_score, axis=1)
    car_top_prob = {cid: float((top_car_idx == ci).mean()) for ci, cid in enumerate(uniq_cars)}
    out["sim_p_top_constructor"] = [car_top_prob[c] for c in cars]

    if return_h2h:
        # Exact coherent pairwise finish-ahead matrix: h2h[i, j] = P(rank_i < rank_j)
        dids = race_df["driver_id"].astype(str).tolist()
        h2h_mat = (ranks[:, :, None] < ranks[:, None, :]).mean(axis=0)
        h2h_df = pd.DataFrame(h2h_mat, index=dids, columns=dids)
        return out, h2h_df
    return out
