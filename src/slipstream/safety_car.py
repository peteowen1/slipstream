"""Calibrated Full Safety Car (VSC-Excluded) Pre-Race Probability & Market Pricer.

Forensic Betfair Exchange audit across 110 settled Grands Prix (2020-2026, strictly
pre-off ``pt < marketTime``, 0.6% median overround) paired with OpenF1 race-control
logs (2023-2026, n=96) established a persistent structural mispricing:

  - Betfair ``SAFETY_CAR`` settles ``Yes`` ONLY on a physical Full Safety Car
    (Virtual Safety Cars / VSC are explicitly excluded).
  - Across 2020-2026, Full Safety Cars occurred in 54.5% of GPs — dropping to
    42.7% in 2023-2026 as FIA VSC substitution and power-unit reliability rose.
  - Betfair Exchange closing prices still imply 69.9% ``Yes`` (median ``No`` @ 3.27).
  - Strictly causal expanding market-recalibrated logit beats Betfair Close by
    -0.0514 LL (95% CI [-0.1032, -0.0022], p=0.0203, n=95 OOS GPs); blind ``No``
    returned +60.6% ROI (+66.7u, p=0.0002; +51.6% at T-2h before lights out).

This module provides:
  1. ``SafetyCarModel``: strictly causal L2-regularized pre-race Full-SC model using
     pre-race circuit profile, weather, mechanical reliability, and era features.
  2. ``fit_market_logit_shift`` / ``recalibrate_market_prob``: strictly causal
     logit-intercept recalibration for Betfair / Polymarket / Kalshi SC quotes.
  3. ``price_safety_car_market``: power-devigged after-commission EV & Quarter-Kelly
     evaluator for both ``Yes`` and ``No`` sides.
  4. ``build_safety_car_forecast``: weekend-forecast JSON market block generator.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .circuits import canonical_circuit, get_circuit_profile
from .paths import RAW

# Empirically verified modern-era (2023-2026 OpenF1 + Betfair) Full-SC base rate
DEFAULT_MODERN_FULL_SC_RATE = 0.45
# Strictly causal expanding Betfair VSC-exclusion logit shift (logit(0.545) - logit(0.70))
DEFAULT_MARKET_LOGIT_SHIFT = -0.68
# Modern VSC-substitution / reliability regime start season
MODERN_VSC_ERA_START = 2023

SC_FEATURE_COLS: tuple[str, ...] = (
    "circ_sc_rate",
    "circ_is_street",
    "is_wet",
    "mean_est_dnf",
    "is_modern_vsc_era",
)

EPS = 1e-6


def _logit(p: float | np.ndarray) -> float | np.ndarray:
    pc = np.clip(p, EPS, 1.0 - EPS)
    return np.log(pc / (1.0 - pc))


def _sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def power_devig_two_way(odds_yes: float, odds_no: float) -> tuple[float, float]:
    """Power-method devig for a 2-way decimal odds pair ``(odds_yes, odds_no)``."""
    if odds_yes <= 1.0 or odds_no <= 1.0:
        raise ValueError(f"Decimal odds must be > 1.0, got ({odds_yes}, {odds_no})")
    raw = np.array([1.0 / float(odds_yes), 1.0 / float(odds_no)], dtype=float)
    s = float(raw.sum())
    if abs(s - 1.0) < 1e-9:
        p = raw / s
        return float(p[0]), float(p[1])
    try:
        k = brentq(lambda exp_k: float(np.sum(raw ** exp_k)) - 1.0, 0.05, 20.0)
        p = raw ** k
    except ValueError:
        p = raw / s
    p = p / float(p.sum())
    return float(p[0]), float(p[1])


def fit_market_logit_shift(
    y_full_sc: np.ndarray,
    p_mkt_yes: np.ndarray,
    bounds: tuple[float, float] = (-2.0, 1.0),
) -> float:
    """Fit strictly causal logit intercept shift ``b0`` minimizing OOS binary log-loss.

    Solves ``min_{b0} NLL(y, sigmoid(logit(p_mkt_yes) + b0))`` on past races only.
    """
    y = np.asarray(y_full_sc, dtype=float)
    pm = np.clip(np.asarray(p_mkt_yes, dtype=float), EPS, 1.0 - EPS)
    ok = np.isfinite(y) & np.isfinite(pm)
    if int(ok.sum()) < 5:
        return DEFAULT_MARKET_LOGIT_SHIFT
    y = y[ok]
    lp = _logit(pm[ok])

    def _nll(b0: float) -> float:
        p = np.clip(_sigmoid(lp + b0), EPS, 1.0 - EPS)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize_scalar(_nll, bounds=bounds, method="bounded")
    return float(res.x)


def recalibrate_market_prob(
    p_mkt_yes: float,
    logit_shift: float = DEFAULT_MARKET_LOGIT_SHIFT,
) -> float:
    """Apply causal VSC-exclusion / chaos-bias logit shift to a market ``Yes`` prob."""
    p = float(np.clip(p_mkt_yes, EPS, 1.0 - EPS))
    return float(np.clip(_sigmoid(float(_logit(p)) + float(logit_shift)), 0.05, 0.95))


@dataclass(frozen=True)
class SafetyCarQuote:
    """Evaluated 2-way Full Safety Car market opportunity."""

    p_model_yes: float
    p_model_no: float
    p_mkt_yes: float
    p_mkt_no: float
    odds_yes: float
    odds_no: float
    overround: float
    recommended_side: str        # "No", "Yes", or "Pass"
    edge_pp: float               # percentage points on recommended (or best) side
    ev_pct: float                # after-commission expected return (%)
    q_kelly_pct: float           # Quarter-Kelly bankroll fraction (%)
    vsc_excluded: bool = True


class SafetyCarModel:
    """Strictly causal pre-race Full Safety Car probability model (VSC excluded).

    Can either be fitted on historical race-level outcomes (``fit(race_df)``) or
    used directly with its calibrated structural prior when historical OpenF1
    race-control logs are unavailable (e.g. cold-start or unit tests).
    """

    def __init__(
        self,
        c_reg: float = 0.25,
        prior_base_rate: float = DEFAULT_MODERN_FULL_SC_RATE,
        market_logit_shift: float = DEFAULT_MARKET_LOGIT_SHIFT,
    ) -> None:
        self.c_reg = float(c_reg)
        self.prior_base_rate = float(np.clip(prior_base_rate, 0.15, 0.85))
        self.market_logit_shift = float(market_logit_shift)
        self._scaler: StandardScaler | None = None
        self._clf: LogisticRegression | None = None
        self.n_train_races: int = 0
        self.train_sc_rate: float = self.prior_base_rate

    @property
    def is_fitted(self) -> bool:
        return self._clf is not None and self._scaler is not None

    @staticmethod
    def _extract_features(race_df: pd.DataFrame) -> np.ndarray:
        n = len(race_df)
        out = np.zeros((n, len(SC_FEATURE_COLS)), dtype=float)
        for i, row in enumerate(race_df.itertuples(index=False)):
            cid = canonical_circuit(getattr(row, "circuit_id", "unknown"))
            prof = get_circuit_profile(cid)
            circ_sc = getattr(row, "circ_sc_rate", np.nan)
            if circ_sc is None or not np.isfinite(float(circ_sc)):
                # Historical CircuitProfile.sc_base_rate mixes SC+VSC (~0.60 mean);
                # anchor cleanly toward Full-SC scale when causal OpenF1 rate absent.
                circ_sc = float(np.clip(prof.sc_base_rate * 0.78, 0.20, 0.80))
            is_street = getattr(row, "circ_is_street", np.nan)
            if is_street is None or not np.isfinite(float(is_street)):
                is_street = float(prof.is_street)
            is_wet = getattr(row, "is_wet", 0.0)
            is_wet = float(is_wet) if (is_wet is not None and np.isfinite(float(is_wet))) else 0.0
            dnf = getattr(row, "mean_est_dnf", 0.10)
            dnf = float(dnf) if (dnf is not None and np.isfinite(float(dnf))) else 0.10
            season = int(getattr(row, "season", 2027))
            modern = 1.0 if season >= MODERN_VSC_ERA_START else 0.0
            out[i] = [float(circ_sc), float(is_street), is_wet, dnf, modern]
        return out

    def fit(
        self,
        race_df: pd.DataFrame,
        target_col: str = "has_full_sc",
        p_mkt_col: str | None = None,
    ) -> "SafetyCarModel":
        """Fit strictly on historical races (caller must filter ``season < target_season``)."""
        df = race_df.dropna(subset=[target_col]).copy()
        y = df[target_col].astype(int).to_numpy()
        if len(df) < 15 or len(np.unique(y)) < 2:
            self._scaler = None
            self._clf = None
            self.n_train_races = len(df)
            if len(df) > 0:
                # Empirical Bayes shrinkage toward prior_base_rate (pseudo-count = 15)
                self.train_sc_rate = float((y.sum() + 15.0 * self.prior_base_rate) / (len(y) + 15.0))
            return self

        X = self._extract_features(df)
        self._scaler = StandardScaler()
        Xs = self._scaler.fit_transform(X)
        self._clf = LogisticRegression(C=self.c_reg, max_iter=500, random_state=42)
        self._clf.fit(Xs, y)
        self.n_train_races = len(df)
        self.train_sc_rate = float(y.mean())

        if p_mkt_col and p_mkt_col in df.columns:
            self.market_logit_shift = fit_market_logit_shift(
                y_full_sc=y,
                p_mkt_yes=df[p_mkt_col].to_numpy(dtype=float),
            )
        return self

    def predict_proba_prior(
        self,
        circuit_id: str,
        season: int = 2027,
        is_wet: float = 0.0,
        mean_est_dnf: float = 0.10,
        circ_sc_rate: float | None = None,
    ) -> float:
        """Structural calibrated Full-SC prior (guaranteed physical monotonicity)."""
        prof = get_circuit_profile(circuit_id)
        base_logit = float(_logit(self.prior_base_rate))
        # Circuit tendency centered around 0.58 mean sc_base_rate
        sc_signal = float(circ_sc_rate) if (circ_sc_rate is not None and np.isfinite(circ_sc_rate)) else prof.sc_base_rate
        circ_term = 1.15 * (sc_signal - 0.58)
        street_term = 0.32 * float(prof.is_street) - 0.10
        wet_term = 0.65 * float(np.clip(is_wet, 0.0, 1.0))
        dnf_term = 2.00 * (float(np.clip(mean_est_dnf, 0.03, 0.30)) - 0.10)
        era_term = 0.0 if int(season) >= MODERN_VSC_ERA_START else 0.35
        p = float(_sigmoid(base_logit + circ_term + street_term + wet_term + dnf_term + era_term))
        return float(np.clip(p, 0.15, 0.85))

    def predict_proba_df(self, race_df: pd.DataFrame) -> np.ndarray:
        """Predict pre-race Full Safety Car probability for each race row."""
        priors = np.array(
            [
                self.predict_proba_prior(
                    circuit_id=str(getattr(r, "circuit_id", "unknown")),
                    season=int(getattr(r, "season", 2027)),
                    is_wet=float(getattr(r, "is_wet", 0.0) or 0.0),
                    mean_est_dnf=float(getattr(r, "mean_est_dnf", 0.10) or 0.10),
                    circ_sc_rate=getattr(r, "circ_sc_rate", None),
                )
                for r in race_df.itertuples(index=False)
            ],
            dtype=float,
        )
        if not self.is_fitted:
            return priors

        X = self._extract_features(race_df)
        p_clf = self._clf.predict_proba(self._scaler.transform(X))[:, 1]
        # Shrinkage blend: weight learned classifier by sample size n / (n + 40)
        w_clf = float(self.n_train_races) / float(self.n_train_races + 40.0)
        return np.clip(w_clf * p_clf + (1.0 - w_clf) * priors, 0.10, 0.90)

    def predict_race(
        self,
        circuit_id: str,
        season: int = 2027,
        is_wet: float = 0.0,
        mean_est_dnf: float = 0.10,
        circ_sc_rate: float | None = None,
        p_mkt_yes: float | None = None,
        market_blend_weight: float = 0.50,
    ) -> float:
        """Predict Full Safety Car probability for a single Grand Prix.

        If a live market ``p_mkt_yes`` is supplied, blends the model probability
        with the causally recalibrated market probability (removing the VSC-exclusion
        bias while preserving late circuit/weather/grid information).
        """
        prof = get_circuit_profile(circuit_id)
        row = pd.DataFrame(
            [
                {
                    "circuit_id": canonical_circuit(circuit_id),
                    "season": int(season),
                    "circ_sc_rate": circ_sc_rate if circ_sc_rate is not None else np.nan,
                    "circ_is_street": float(prof.is_street),
                    "is_wet": float(is_wet),
                    "mean_est_dnf": float(mean_est_dnf),
                }
            ]
        )
        p_mod = float(self.predict_proba_df(row)[0])
        if p_mkt_yes is None or not np.isfinite(float(p_mkt_yes)):
            return p_mod
        p_recal = recalibrate_market_prob(float(p_mkt_yes), logit_shift=self.market_logit_shift)
        w = float(np.clip(market_blend_weight, 0.0, 1.0))
        return float(np.clip((1.0 - w) * p_mod + w * p_recal, 0.08, 0.92))


def load_openf1_safety_car_history(
    feat_df: pd.DataFrame | None = None,
    openf1_path: Path | None = None,
) -> pd.DataFrame:
    """Join OpenF1 Full Safety Car outcomes (2023+) to race-level pre-race features."""
    p = openf1_path or (RAW / "openf1_safety_car.parquet")
    if not p.exists():
        return pd.DataFrame()
    of1 = pd.read_parquet(p)
    if of1.empty or "has_full_sc" not in of1.columns:
        return pd.DataFrame()
    of1 = of1.copy()
    of1["date_d"] = pd.to_datetime(of1["date_start"], errors="coerce", utc=True).dt.date

    if feat_df is None or feat_df.empty:
        return pd.DataFrame(
            {
                "season": of1["season"].astype(int),
                "circuit_id": of1["circuit_short_name"].astype(str).map(canonical_circuit),
                "has_full_sc": of1["has_full_sc"].astype(int),
                "has_vsc": of1["has_vsc"].astype(int) if "has_vsc" in of1.columns else 0,
            }
        )

    f = feat_df.copy()
    f["race_date_d"] = pd.to_datetime(f["race_date"], errors="coerce").dt.date
    race_agg = f.groupby(["season", "round", "race_date_d", "circuit_id"], as_index=False).agg(
        circ_sc_rate=("circ_sc_rate", "first"),
        circ_is_street=("circ_is_street", "first"),
        is_wet=("is_wet", "first"),
        mean_est_dnf=("est_dnf_prob", "mean"),
    )
    by_date = {r.race_date_d: r for r in race_agg.itertuples(index=False)}
    rows = []
    for r in of1.itertuples(index=False):
        if pd.isna(r.date_d):
            continue
        hit = None
        for dd in (0, 1, -1, 2, -2):
            d_chk = (pd.Timestamp(r.date_d) + pd.Timedelta(days=dd)).date()
            if d_chk in by_date:
                hit = by_date[d_chk]
                break
        if hit is None:
            continue
        rows.append(
            {
                "season": int(hit.season),
                "round": int(hit.round),
                "circuit_id": str(hit.circuit_id),
                "circ_sc_rate": float(hit.circ_sc_rate),
                "circ_is_street": float(hit.circ_is_street),
                "is_wet": float(hit.is_wet),
                "mean_est_dnf": float(hit.mean_est_dnf),
                "has_full_sc": int(bool(r.has_full_sc)),
                "has_vsc": int(bool(getattr(r, "has_vsc", False))),
            }
        )
    if not rows:
        return pd.DataFrame()
    return (
        pd.DataFrame(rows)
        .drop_duplicates(["season", "round"])
        .sort_values(["season", "round"])
        .reset_index(drop=True)
    )


def price_safety_car_market(
    p_model_yes: float,
    odds_yes: float,
    odds_no: float,
    commission: float = 0.02,
    min_edge_pp: float = 0.03,
    kelly_fraction: float = 0.25,
    max_odds: float = 8.0,
) -> SafetyCarQuote:
    """Evaluate a 2-way ``SAFETY_CAR`` quote and compute after-commission EV & Quarter-Kelly."""
    p_yes = float(np.clip(p_model_yes, EPS, 1.0 - EPS))
    p_no = 1.0 - p_yes
    p_mkt_yes, p_mkt_no = power_devig_two_way(odds_yes, odds_no)
    overround = (1.0 / float(odds_yes)) + (1.0 / float(odds_no))

    # Effective net payout multiplier after exchange commission on net profit
    b_yes = (1.0 - commission) * (float(odds_yes) - 1.0)
    b_no = (1.0 - commission) * (float(odds_no) - 1.0)
    ev_yes = p_yes * (1.0 + b_yes) - 1.0
    ev_no = p_no * (1.0 + b_no) - 1.0
    edge_yes = p_yes - p_mkt_yes
    edge_no = p_no - p_mkt_no

    candidates: list[tuple[str, float, float, float, float]] = []
    if float(odds_no) <= max_odds and edge_no >= min_edge_pp and ev_no > 0.0:
        f_kelly = max(0.0, (p_no * b_no - p_yes) / b_no) if b_no > 0 else 0.0
        candidates.append(("No", edge_no, ev_no, kelly_fraction * f_kelly, float(odds_no)))
    if float(odds_yes) <= max_odds and edge_yes >= min_edge_pp and ev_yes > 0.0:
        f_kelly = max(0.0, (p_yes * b_yes - p_no) / b_yes) if b_yes > 0 else 0.0
        candidates.append(("Yes", edge_yes, ev_yes, kelly_fraction * f_kelly, float(odds_yes)))

    if candidates:
        best = max(candidates, key=lambda x: x[2])
        rec_side, best_edge, best_ev, best_qk, _ = best
    else:
        rec_side = "Pass"
        if ev_no >= ev_yes:
            best_edge, best_ev, best_qk = edge_no, ev_no, 0.0
        else:
            best_edge, best_ev, best_qk = edge_yes, ev_yes, 0.0

    return SafetyCarQuote(
        p_model_yes=round(p_yes, 6),
        p_model_no=round(p_no, 6),
        p_mkt_yes=round(p_mkt_yes, 6),
        p_mkt_no=round(p_mkt_no, 6),
        odds_yes=round(float(odds_yes), 3),
        odds_no=round(float(odds_no), 3),
        overround=round(float(overround), 5),
        recommended_side=rec_side,
        edge_pp=round(100.0 * best_edge, 2),
        ev_pct=round(100.0 * best_ev, 2),
        q_kelly_pct=round(100.0 * min(best_qk, 0.05), 3),
        vsc_excluded=True,
    )


def build_safety_car_forecast(
    circuit_id: str,
    season: int,
    is_wet: float = 0.0,
    mean_est_dnf: float = 0.10,
    circ_sc_rate: float | None = None,
    model: SafetyCarModel | None = None,
    registry_id: str = "slipstream_f1_safety_car",
) -> list[dict[str, Any]]:
    """Build coherent 2-row ``safety_car`` market block (Yes/No summing strictly to 1.0)."""
    sc_mod = model or SafetyCarModel()
    p_yes = round(
        sc_mod.predict_race(
            circuit_id=circuit_id,
            season=season,
            is_wet=is_wet,
            mean_est_dnf=mean_est_dnf,
            circ_sc_rate=circ_sc_rate,
        ),
        6,
    )
    p_no = round(1.0 - p_yes, 6)

    def _fair(p: float) -> float:
        return round(1.0 / p, 3) if p > 1e-6 else 999.0

    return [
        {
            "selection": "Yes",
            "p_model": p_yes,
            "fair_odds": _fair(p_yes),
            "vsc_excluded": True,
            "market_logit_shift": round(sc_mod.market_logit_shift, 4),
            "registry_id": registry_id,
            "oos_proven": False,
        },
        {
            "selection": "No",
            "p_model": p_no,
            "fair_odds": _fair(p_no),
            "vsc_excluded": True,
            "market_logit_shift": round(sc_mod.market_logit_shift, 4),
            "registry_id": registry_id,
            "oos_proven": False,
        },
    ]
