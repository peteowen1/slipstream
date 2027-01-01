"""Strictly causal Formula 1 race classification (`TO_BE_CLASSIFIED`) hazard model.

Models the FIA 90%-distance classification probability (`laps >= floor(0.90 * winner_laps)`
and not DSQ/DNS/DNQ) strictly from pre-race observable history and Saturday qualifying/grid:
  - Causal global EWMA era reliability baseline (tracks hybrid -> modern durability drift)
  - Constructor-lineage mechanical non-classification hazard (reg-reset extra decay)
  - Engine-manufacturer (PU) mechanical non-classification hazard (shared across customers)
  - Driver non-mechanical / crash hazard and career experience (`log1p(starts)`)
  - Starting grid position (`grid_lin`) + qualifying tier (`log(quali_pos)`), separating
    Lap-1 midfield traffic risk from true backmarker fragility when a fast car takes a penalty
  - Causal circuit attrition deviation shrunk toward physical street/walled vs permanent prior
  - Technical regulation-reset year indicator (`2009, 2014, 2017, 2022, 2026`)

Zero market odds and zero future race outcomes ever enter features or fitting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from .circuits import MAJOR_REG_RESET_YEARS, canonical_circuit, canonical_constructor, classify_dnf_status

# Pre-race physical track typology (walled/street circuits carry higher baseline attrition).
# Deliberately excludes any historical Safety Car outcome rates to guarantee zero lookahead.
STREET_WALLED_CIRCUITS: frozenset[str] = frozenset({
    "monaco", "marina_bay", "baku", "jeddah", "miami", "vegas", "las_vegas",
    "albert_park", "villeneuve", "sochi", "valencia", "adelaide", "madrid",
})

# Historical major regulation-reset years (includes 2009 pre-dating MAJOR_REG_RESET_YEARS).
REG_RESET_YEARS: frozenset[int] = frozenset(MAJOR_REG_RESET_YEARS.keys()) | {2009}

NON_CLASSIFIED_CODES: frozenset[str] = frozenset({
    "DSQ", "DQ", "D", "EX", "DNS", "DNQ", "DNP", "DNPQ", "WD",
})

DEFAULT_FEATURE_COLS: tuple[str, ...] = (
    "c_car_m",
    "c_eng_m",
    "grid_lin",
    "quali_pos_c",
    "c_circ_cls",
    "is_street_walled",
    "is_rr_yr",
    "log_starts",
)


@dataclass(frozen=True)
class ClassificationHazardConfig:
    """Hyperparameters frozen on pre-holdout 2010–2024 TUNE walk-forward CV."""

    k_car: float = 18.0
    k_eng: float = 25.0
    k_drv: float = 22.0
    k_circ: float = 40.0
    g_decay: float = 0.985
    circ_decay: float = 0.90
    car_offseason_decay: float = 0.65
    car_reset_decay: float = 0.40
    eng_offseason_decay: float = 0.65
    eng_reset_decay: float = 0.35
    drv_offseason_decay: float = 0.80
    street_prior_shift: float = 0.035
    mech_share_prior: float = 0.55
    global_init_n: float = 10.0
    global_init_cls: float = 8.4
    l2_reg: float = 100.0
    recency_halflife_seasons: float = 6.0
    min_train_season: int = 2010
    feature_cols: tuple[str, ...] = DEFAULT_FEATURE_COLS


def _safe_float(val: object, default: float) -> float:
    try:
        fv = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return fv if np.isfinite(fv) else default


def compute_fia_classified(df: pd.DataFrame) -> pd.Series:
    """Return 1/0 Series marking FIA 90%-distance classification per race."""
    if len(df) == 0:
        return pd.Series([], dtype=int, index=df.index)
    laps = pd.to_numeric(df["laps"], errors="coerce").fillna(0.0)
    max_laps = laps.groupby(df["race_id"]).transform("max")
    pos_txt = df["position_text"].fillna("").astype(str).str.upper().str.strip()
    is_cls = (laps >= np.floor(0.90 * max_laps)) & (~pos_txt.isin(NON_CLASSIFIED_CODES))
    return is_cls.astype(int)


def _ensure_mech_flag(df: pd.DataFrame) -> np.ndarray:
    if "is_mech_dnf" in df.columns:
        mech = pd.to_numeric(df["is_mech_dnf"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    elif "reason_retired" in df.columns:
        mech = np.array([float(classify_dnf_status(s)[1]) for s in df["reason_retired"].fillna("")], dtype=float)
    else:
        mech = np.zeros(len(df), dtype=float)
    # Disqualifications (skid-block wear, underweight, fuel sample, etc.) are technical
    # exclusions, NEVER mechanical reliability failures -> exclude from car/engine mech hazard.
    is_dsq = np.zeros(len(df), dtype=bool)
    if "is_dsq" in df.columns:
        is_dsq |= pd.to_numeric(df["is_dsq"], errors="coerce").fillna(0.0).to_numpy(dtype=float) > 0.5
    if "position_text" in df.columns:
        pt = df["position_text"].fillna("").astype(str).str.upper().str.strip()
        is_dsq |= pt.isin({"DSQ", "DQ", "D"}).to_numpy()
    for col in ("reason_retired", "status"):
        if col in df.columns:
            is_dsq |= df[col].fillna("").astype(str).str.lower().str.contains("disqualified", regex=False).to_numpy()
    return np.where(is_dsq, 0.0, mech)


def compute_causal_classification_features(
    results_df: pd.DataFrame,
    cfg: ClassificationHazardConfig = ClassificationHazardConfig(),
) -> pd.DataFrame:
    """Compute strictly causal expanding pre-race classification hazard features.

    Rows within the same `(season, round, race_id)` are snapshotted *before* any
    outcome from that race updates state dicts, guaranteeing zero same-race or
    future-race leakage and exact permutation invariance within each race.
    """
    if len(results_df) == 0:
        return results_df.copy()

    d = results_df.copy()
    if "constructor_lineage" not in d.columns:
        d["constructor_lineage"] = d["constructor_id"].fillna("unknown").astype(str).map(canonical_constructor)
    if "engine_id" not in d.columns:
        d["engine_id"] = "unknown"
    d["_orig_idx"] = np.arange(len(d))
    d = d.sort_values(["season", "round", "race_id", "driver_id"], kind="mergesort").reset_index(drop=True)

    d["fia_classified"] = compute_fia_classified(d)
    mech_flag = _ensure_mech_flag(d)
    uncls = (1 - d["fia_classified"].to_numpy(dtype=int)).astype(float)
    is_mech_u = np.where((uncls > 0.5) & (mech_flag > 0.5), 1.0, 0.0)
    is_nonmech_u = np.where((uncls > 0.5) & (mech_flag <= 0.5), 1.0, 0.0)
    d["is_mech_unclass"] = is_mech_u
    d["is_nonmech_unclass"] = is_nonmech_u

    circ_canon = d["circuit_id"].fillna("unknown").astype(str).map(canonical_circuit)
    is_street = circ_canon.isin(STREET_WALLED_CIRCUITS).to_numpy(dtype=float)
    d["is_street_walled"] = is_street

    g_n = float(cfg.global_init_n)
    g_c = float(cfg.global_init_cls)
    car_n: dict[str, float] = {}
    car_d: dict[str, float] = {}
    eng_n: dict[str, float] = {}
    eng_d: dict[str, float] = {}
    drv_n: dict[str, float] = {}
    drv_d: dict[str, float] = {}
    drv_st: dict[str, int] = {}
    circ_n: dict[str, float] = {}
    circ_d: dict[str, float] = {}

    n = len(d)
    out_g = np.zeros(n, dtype=float)
    out_car = np.zeros(n, dtype=float)
    out_eng = np.zeros(n, dtype=float)
    out_drv = np.zeros(n, dtype=float)
    out_circ = np.zeros(n, dtype=float)
    out_starts = np.zeros(n, dtype=float)

    cids = d["constructor_lineage"].fillna("unknown").astype(str).tolist()
    eids = d["engine_id"].fillna("unknown").astype(str).tolist()
    dids = d["driver_id"].fillna("unknown").astype(str).tolist()
    circs = circ_canon.tolist()
    y_arr = d["fia_classified"].to_numpy(dtype=float)

    last_season: int | None = None
    groups = d.groupby(["season", "round", "race_id"], sort=True).indices
    for (szn_raw, _rnd, _rid), idxs in groups.items():
        szn = int(szn_raw)
        if last_season is not None and szn != last_season:
            is_rr = szn in REG_RESET_YEARS
            dc = cfg.car_reset_decay if is_rr else cfg.car_offseason_decay
            de = cfg.eng_reset_decay if is_rr else cfg.eng_offseason_decay
            for mp in (car_n, car_d):
                for k in list(mp):
                    mp[k] *= dc
            for mp in (eng_n, eng_d):
                for k in list(mp):
                    mp[k] *= de
            for mp in (drv_n, drv_d):
                for k in list(mp):
                    mp[k] *= cfg.drv_offseason_decay
            for mp in (circ_n, circ_d):
                for k in list(mp):
                    mp[k] *= cfg.circ_decay
        last_season = szn

        gr = g_c / max(g_n, 1e-9)
        gu = 1.0 - gr
        pm0 = cfg.mech_share_prior * gu
        pnm0 = (1.0 - cfg.mech_share_prior) * gu

        # 1. Pre-race snapshot (strictly before any outcome in this race)
        for i in idxs:
            cid = cids[i]
            eid = eids[i]
            did = dids[i]
            circ = circs[i]
            out_g[i] = gr
            out_car[i] = (car_n.get(cid, 0.0) + cfg.k_car * pm0) / (car_d.get(cid, 0.0) + cfg.k_car) - pm0
            out_eng[i] = (eng_n.get(eid, 0.0) + cfg.k_eng * pm0) / (eng_d.get(eid, 0.0) + cfg.k_eng) - pm0
            out_drv[i] = (drv_n.get(did, 0.0) + cfg.k_drv * pnm0) / (drv_d.get(did, 0.0) + cfg.k_drv) - pnm0
            out_starts[i] = float(drv_st.get(did, 0))
            cp = gr - (cfg.street_prior_shift if is_street[i] > 0.5 else -0.5 * cfg.street_prior_shift)
            cn = circ_d.get(circ, 0.0)
            out_circ[i] = (circ_n.get(circ, 0.0) + cfg.k_circ * cp) / (cn + cfg.k_circ) - gr

        # 2. Post-race update (strictly after snapshot)
        g_n = g_n * cfg.g_decay + float(len(idxs))
        g_c = g_c * cfg.g_decay + float(np.sum(y_arr[idxs]))
        for i in idxs:
            cid = cids[i]
            eid = eids[i]
            did = dids[i]
            circ = circs[i]
            car_n[cid] = car_n.get(cid, 0.0) + is_mech_u[i]
            car_d[cid] = car_d.get(cid, 0.0) + 1.0
            eng_n[eid] = eng_n.get(eid, 0.0) + is_mech_u[i]
            eng_d[eid] = eng_d.get(eid, 0.0) + 1.0
            drv_n[did] = drv_n.get(did, 0.0) + is_nonmech_u[i]
            drv_d[did] = drv_d.get(did, 0.0) + 1.0
            drv_st[did] = drv_st.get(did, 0) + 1
            circ_n[circ] = circ_n.get(circ, 0.0) + y_arr[i]
            circ_d[circ] = circ_d.get(circ, 0.0) + 1.0

    d["c_g_cls"] = out_g
    d["c_car_m"] = out_car
    d["c_eng_m"] = out_eng
    d["c_drv_nm"] = out_drv
    d["c_circ_cls"] = out_circ
    d["c_drv_starts"] = out_starts
    d["l_g_cls"] = logit(np.clip(out_g, 0.05, 0.99))

    grid_raw = pd.to_numeric(d["grid_pos"] if "grid_pos" in d.columns else d.get("grid"), errors="coerce")
    grid_clip = grid_raw.fillna(10.0).clip(1.0, 25.0)
    d["grid_lin"] = grid_clip
    if "quali_pos" in d.columns:
        qp_raw = pd.to_numeric(d["quali_pos"], errors="coerce")
    else:
        qp_raw = grid_raw
    d["quali_pos_c"] = np.log(qp_raw.fillna(grid_clip).clip(1.0, 25.0))
    d["log_starts"] = np.log1p(d["c_drv_starts"])
    d["is_rr_yr"] = d["season"].astype(int).isin(REG_RESET_YEARS).astype(float)

    d = d.sort_values("_orig_idx", kind="mergesort").drop(columns=["_orig_idx"]).reset_index(drop=True)
    return d


class ClassificationHazardModel:
    """Recency-weighted L2-regularized offset-logistic model for `P(FIA classified)`."""

    def __init__(self, cfg: ClassificationHazardConfig = ClassificationHazardConfig()) -> None:
        self.cfg = cfg
        self.feature_cols: list[str] = list(cfg.feature_cols)
        self.medians_: pd.Series | None = None
        self.means_: pd.Series | None = None
        self.stds_: pd.Series | None = None
        self.intercept_: float = 0.0
        self.coef_: np.ndarray | None = None

    def fit(self, train_df: pd.DataFrame, *, ref_season: float | None = None) -> "ClassificationHazardModel":
        cols = self.feature_cols
        X_raw = train_df[cols].apply(pd.to_numeric, errors="coerce")
        med = X_raw.median().fillna(0.0)
        X_fill = X_raw.fillna(med)
        mu = X_fill.mean()
        sd = X_fill.std().replace(0.0, 1.0).fillna(1.0)
        X = ((X_fill - mu) / sd).to_numpy(dtype=np.float64)
        y = train_df["fia_classified"].to_numpy(dtype=np.float64)
        offset = train_df["l_g_cls"].to_numpy(dtype=np.float64)

        if ref_season is None:
            ref_season = float(train_df["season"].max()) + 1.0
        hl = float(self.cfg.recency_halflife_seasons)
        if np.isfinite(hl) and hl > 0.0:
            w = np.exp(-np.log(2.0) * np.maximum(0.0, ref_season - train_df["season"].to_numpy(dtype=np.float64)) / hl)
        else:
            w = np.ones(len(y), dtype=np.float64)

        l2 = float(self.cfg.l2_reg)

        def obj(theta: np.ndarray) -> tuple[float, np.ndarray]:
            b0 = theta[0]
            b = theta[1:]
            z = offset + b0 + X @ b
            loss = float(np.sum(w * (np.logaddexp(0.0, z) - y * z)) + 0.5 * l2 * np.sum(b * b))
            g = w * (expit(z) - y)
            grad = np.empty_like(theta)
            grad[0] = np.sum(g)
            grad[1:] = X.T @ g + l2 * b
            return loss, grad

        res = minimize(obj, np.zeros(X.shape[1] + 1, dtype=np.float64), jac=True, method="L-BFGS-B")
        self.medians_ = med
        self.means_ = mu
        self.stds_ = sd
        self.intercept_ = float(res.x[0])
        self.coef_ = res.x[1:].copy()
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if self.coef_ is None or self.medians_ is None or self.means_ is None or self.stds_ is None:
            raise RuntimeError("ClassificationHazardModel must be fit() before predict_proba().")
        X_raw = df[self.feature_cols].apply(pd.to_numeric, errors="coerce")
        X = ((X_raw.fillna(self.medians_) - self.means_) / self.stds_).to_numpy(dtype=np.float64)
        offset = df["l_g_cls"].to_numpy(dtype=np.float64)
        p = expit(offset + self.intercept_ + X @ self.coef_)
        return np.clip(p, 1e-4, 1.0 - 1e-4)


def walk_forward_predict_classification(
    results_df: pd.DataFrame,
    eval_seasons: Sequence[int],
    cfg: ClassificationHazardConfig = ClassificationHazardConfig(),
) -> pd.DataFrame:
    """Strictly expanding season-by-season walk-forward predictions for `TO_BE_CLASSIFIED`."""
    feat = compute_causal_classification_features(results_df, cfg=cfg)
    chunks: list[pd.DataFrame] = []
    for s in sorted(set(int(x) for x in eval_seasons)):
        tr = feat[(feat["season"] >= cfg.min_train_season) & (feat["season"] < s)]
        te = feat[feat["season"] == s].copy()
        if len(te) == 0:
            continue
        if len(tr) < 50:
            te["p_classified"] = np.clip(expit(te["l_g_cls"].to_numpy(dtype=float)), 1e-4, 1.0 - 1e-4)
        else:
            mdl = ClassificationHazardModel(cfg).fit(tr, ref_season=float(s))
            te["p_classified"] = mdl.predict_proba(te)
        te["p_unclassified"] = 1.0 - te["p_classified"]
        chunks.append(te)
    if not chunks:
        return pd.DataFrame()
    return pd.concat(chunks, ignore_index=True)
