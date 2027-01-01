"""Joint Constructor + Driver Online Adaptive Kalman Rating Engine for Formula 1.

Cross-domain learnings encoded directly from our winning sports repos:
1. Joint Constructor + Driver Decomposition (F1-specific physics):
   ~80% of F1 lap-time variance is the car (constructor), ~20% is the driver.
   We update BOTH latent states jointly after every session using a coupled
   2-state Kalman update where the observation is:
       y_{i,t} = theta_constructor(c_i) + theta_driver(d_i) + eps
   AND an explicit within-team teammate H2H update:
       y_{i,t} - y_{teammate,t} = theta_driver(d_i) - theta_driver(d_mate) + eps_h2h
   Because the car cancels out identically in the teammate difference, driver
   skill is cleanly identified even for drivers stuck in backmarker cars
   (e.g. Russell at Williams, Leclerc at Sauber, Alonso at Aston Martin)!

2. Dual Continuous Pace Targets (from citiusverse & dropshotverse):
   - Qualifying Pace Deficit (`quali_score = -quali_gap_pct`, centered per race):
     far lower noise than finish position and uncorrupted by DNFs/pit luck.
   - Race Pace & Finish Score (`race_score`: percentile finish + grid-adjusted
     racecraft gain, downweighting mechanical DNFs!).
   Separating qualifying pace from racecraft delta (`race_score - quali_score`)
   captures drivers/cars who qualify strong vs. manage tyres better on Sundays!

3. Adaptive Process Noise Q_t (from bouncer v14, panna Kalman, dropshot v7.2):
   - Off-season winter development shock: large Q_car, tiny Q_driver.
   - Major FIA regulation resets (2014, 2017, 2022, 2026): extra constructor Q
     inflation + mean reversion so previous-era dominance decays cleanly.
   - Mid-season upgrade shock (innovation-adaptive Q_t): when BOTH cars from a
     constructor simultaneously outperform their prior by > 1.5 sigma (e.g.
     McLaren Austria 2023 / Miami 2024 upgrades!), constructor uncertainty P_car
     inflates adaptively so the filter locks onto the upgraded car in 2-3 races
     instead of lagging for half a season!

4. 2-Horizon Decay + Circuit-Archetype Affinity + Wet-Weather Sensitivity:
   - Fast-horizon (3-race EWMA) vs slow-horizon (12-race Kalman) constructor
     momentum captures in-season upgrade trajectories (just like 60d/240d in
     Darts v6, Panna v7, Tennis v7.2).
   - Constructor downforce/power/street affinity (shrunk Ridge/Bayes residual).
   - Driver wet-weather skill & street-circuit skill interaction.
   - Separate Constructor Mechanical DNF Hazard vs Driver Crash DNF Hazard.

STRICT ZERO-LEAKAGE GUARANTEE:
All rating snapshots for race (season, round) are recorded BEFORE observing any
session result from (season, round).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date as _dt_date
from functools import lru_cache
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from .circuits import (
    MAJOR_REG_RESET_YEARS,
    canonical_constructor,
    get_circuit_profile,
    is_dsq_status,
    is_medical_retirement,
)

_EPOCH_ORDINAL: int = _dt_date(1970, 1, 1).toordinal()

# Empirical within-driver longitudinal fixed-effects concave F1 age curve
# fitted strictly on F1DB Tune seasons (1980-2018; n=7,708 teammate pairs, 257 drivers).
# Peak = 27.0 (0.000), age 33 = -0.134, age 36 = -0.279, age 39 = -0.522,
# post-38 slope = -0.102 quali-SD/yr (terminal slope -0.106/yr past 43).
F1_AGE_CURVE_PEAK: float = 27.0
F1_AGE_CURVE_KNOTS: np.ndarray = np.array(
    [19.0, 22.0, 25.0, 28.0, 31.0, 34.0, 37.0, 40.0, 43.0], dtype=np.float64
)
F1_AGE_CURVE_SLOPES: np.ndarray = np.array(
    [0.118526, 0.073102, 0.032305, -0.015123, -0.027029, -0.041135, -0.077519, -0.101611, -0.106176],
    dtype=np.float64,
)
F1_AGE_CURVE_VALS: np.ndarray = np.array(
    [-0.478542, -0.191101, -0.032991, -0.007219, -0.070447, -0.172694, -0.350675, -0.619369, -0.931048],
    dtype=np.float64,
)
F1_AGE_POST38_SLOPE: float = -0.101611


@dataclass
class KalmanConfig:
    # Prior uncertainties
    p0_car: float = 0.90
    p0_drv: float = 0.28
    # Observation noise variances
    r_quali_obs: float = 0.18        # individual quali gap % noise
    r_race_obs: float = 0.40         # race finish score noise
    r_teammate_obs: float = 0.24     # within-team H2H quali gap noise (bounded to prevent single-race noise spikes!)
    # Per-race process noise Q (car evolves much faster than driver!)
    q_car_race: float = 0.042
    q_drv_race: float = 0.0020
    # Off-season Q & mean reversion (between seasons)
    q_car_offseason: float = 0.42
    q_drv_offseason: float = 0.010
    car_offseason_shrink: float = 0.68
    drv_offseason_shrink: float = 0.95
    # Missed-season inactivity decay & guarded M7b_BayesPrior_Age sample-weight shrinkage
    # (OOS-validated 2019-2026: beats Prod across All Quali/Race, Comeback Quali/Race,
    # CB5 Race, and Age 36+ RMSE/Bias while guarding CB5 returning champions & rookies!)
    drv_inactive_shrink: float = 0.88
    q_drv_inactive: float = 0.050
    use_m7b_shrinkage: bool = True
    bayes_tau_w: float = 1.50            # effective sample-weight decay constant (years)
    bayes_k_prior: float = 30.0          # prior sample weight k in w_eff / (w_eff + k)
    bayes_mu_repl: float = -0.20         # replacement prior mean aligned with rookie_drv_prior
    bayes_w_init: float = 0.0            # zero initial pseudo-count (zero rookie inflation/crash)
    age_curve_alpha: float = 1.20        # empirical longitudinal concave age curve scale
    comeback_max_dt_w_yr: float = 0.25   # Comeback guard: cap single-gap dt in w_eff decay (years)
    comeback_layoff_damp: float = 0.88   # Comeback guard: per-missed-season latent damping toward mu_repl
    veteran_age_max_penalty: float = -1.50
    # Major regulation reset extra shock multiplier (2014, 2022, 2026: car resets almost to zero!)
    reg_reset_q_boost: float = 0.85
    reg_reset_shrink_extra: float = 0.82
    # Adaptive innovation shock (both cars beat prior -> upgrade detected!)
    adaptive_z_thresh: float = 1.15
    adaptive_q_scale: float = 0.14
    # Rookie prior (slightly below F1 grid average until proven)
    rookie_drv_prior: float = -0.15
    new_team_car_prior: float = -0.75
    # 2-horizon fast EWMA decay for constructor momentum (3-race window!)
    fast_alpha_car: float = 0.55
    fast_alpha_drv: float = 0.22
    # DNF hazard Empirical-Bayes priors
    mech_dnf_prior_rate: float = 0.065
    mech_dnf_prior_n: float = 18.0
    crash_dnf_prior_rate: float = 0.055
    crash_dnf_prior_n: float = 20.0
    # Smooth probit grid-penalty pace & racecraft de-biasing slope (Arm C2):
    # fitted strictly on <= 2022 Tune seasons (n=5,472) via ridge regression of
    # r_score ~ q_score + beta * (probit(grid) - probit(quali_pos)). Prevents
    # back-of-grid engine penalties from falsely deflating car/driver pace & racecraft.
    pace_grid_pen_beta: float = 0.1567
    # Circuit affinity shrinkage (EB-shrunk orthogonalized 2-axis ridge: street & downforce-power;
    # tuned strictly on <= 2018, OOS-validated on 2019-2026: 8/8 seasons Q RMSE p=0.0007,
    # 7/8 seasons R RMSE p=0.0033, and 10/10 real 2024-2026 Polymarket/Kalshi markets!)
    affinity_lr: float = 0.14
    affinity_decay: float = 0.96
    use_eb_track_affinity: bool = True
    track_aff_k_car: float = 12.0
    track_aff_k_drv: float = 60.0
    track_aff_car_race_decay: float = 0.96
    track_aff_car_offseason_decay: float = 0.65
    track_aff_car_reg_decay: float = 0.10
    track_aff_drv_race_decay: float = 0.99
    track_aff_drv_offseason_decay: float = 0.92
    track_aff_drv_weight: float = 0.50
    track_aff_clip_resid: float = 1.80


@dataclass
class EntityState:
    # Quali-pace latent ability (higher = faster, in ~% lap time units)
    q_mu: float = 0.0
    q_var: float = 0.5
    # Race-pace latent ability (higher = stronger Sunday finish score)
    r_mu: float = 0.0
    r_var: float = 0.6
    # Fast-horizon EWMA (for momentum / upgrade detection)
    q_fast: float = 0.0
    r_fast: float = 0.0
    last_team_z: float = 0.0
    # Circuit-axis affinities (downforce, power, street, wet) & EB 2-axis ridge accumulators
    aff_downforce: float = 0.0
    aff_power: float = 0.0
    aff_street: float = 0.0
    aff_wet: float = 0.0
    aff_st_xx: float = 0.0
    aff_st_xy: float = 0.0
    aff_dfpw_xx: float = 0.0
    aff_dfpw_xy: float = 0.0
    # Racecraft delta (race residual vs quali expectation)
    racecraft_mu: float = 0.0
    # Un-shrunk latent skill & effective sample weight for guarded M7b_BayesPrior_Age
    q_raw: float = 0.0
    r_raw: float = 0.0
    w_eff: float = 0.0
    # Counts & hazard accumulators
    starts: int = 0
    last_season: int = 0
    last_race_days: int = -1
    last_age: float = np.nan
    layoff_seasons_applied: int = 0
    _last_trans_days: int = -1
    dnf_num: float = 0.0
    dnf_den: float = 0.0
    # Career peaks / recent streak
    season_pts: float = 0.0
    season_starts: int = 0
    recent_wins: float = 0.0
    recent_podiums: float = 0.0
    # Driver DOB (for longitudinal concave age curve)
    dob_year: float = np.nan
    dob_days: float = np.nan


def f1_age_curve_mu(age: float) -> float:
    """Evaluate empirical within-driver FE concave F1 age curve (peak=27.0, 0.0 at peak).

    Smooth piecewise-quadratic integral of non-increasing knot slopes fitted strictly
    on F1DB Tune seasons (1980-2018). Returns 0.0 gracefully when age is non-finite.
    """
    if age is None or not np.isfinite(age):
        return 0.0
    a = float(age)
    k = F1_AGE_CURVE_KNOTS
    s = F1_AGE_CURVE_SLOPES
    v = F1_AGE_CURVE_VALS
    if a <= k[0]:
        return float(v[0] + s[0] * (a - k[0]))
    if a >= k[-1]:
        s_end = min(0.0, float(s[-1]))
        return float(v[-1] + s_end * (a - k[-1]))
    idx = int(np.searchsorted(k, a) - 1)
    idx = max(0, min(idx, len(k) - 2))
    dx = a - float(k[idx])
    seg_len = float(k[idx + 1] - k[idx])
    s_at_a = float(s[idx]) + float(s[idx + 1] - s[idx]) * (dx / seg_len)
    return float(v[idx] + 0.5 * (float(s[idx]) + s_at_a) * dx)


def f1_age_curve_delta(
    age_now: float,
    age_ref: float,
    alpha_age: float = 1.0,
    max_penalty: float = -1.50,
    max_boost: float = 0.50,
) -> float:
    """Additive longitudinal F1 age delta alpha_age * (mu(age_now) - mu(age_ref)).

    Returns 0.0 gracefully when either age is missing/non-finite or age_now <= age_ref.
    """
    if (
        age_now is None
        or age_ref is None
        or not np.isfinite(age_now)
        or not np.isfinite(age_ref)
        or float(age_now) <= float(age_ref)
    ):
        return 0.0
    delta = float(alpha_age) * (f1_age_curve_mu(float(age_now)) - f1_age_curve_mu(float(age_ref)))
    return float(np.clip(delta, float(max_penalty), float(max_boost)))


def veteran_age_drift(
    age_now: float,
    age_ref: float | None = None,
    onset_age: float = F1_AGE_CURVE_PEAK,
    drift_per_yr: float | None = None,
    max_penalty: float = -1.50,
) -> float:
    """Empirical within-driver FE concave age decline for veteran & comeback projections.

    Replaces the legacy ad-hoc post-38 linear cliff (-0.025/yr) with the OOS-validated
    concave longitudinal F1 age curve (peak=27.0, -0.134 at 33, -0.279 at 36, -0.522 at 39,
    post-38 slope -0.102 quali-SD/yr). Only non-positive post-peak aging over unobserved
    years ``(age_ref -> age_now)`` is returned so inactive younger drivers never gain
    phantom skill during layoffs and active veterans are not double-penalized.
    """
    if age_now is None or not np.isfinite(age_now):
        return 0.0
    a_now = float(age_now)
    # Optional explicit custom linear override (only if caller explicitly passes drift_per_yr)
    if drift_per_yr is not None:
        if a_now <= float(onset_age):
            return 0.0
        base_age = max(float(onset_age), float(age_ref)) if (age_ref is not None and np.isfinite(age_ref)) else float(onset_age)
        unobs = max(0.0, a_now - base_age)
        return float(max(float(max_penalty), float(drift_per_yr) * unobs)) if unobs > 0.0 else 0.0

    if age_ref is not None and np.isfinite(age_ref):
        a_ref = float(age_ref)
        if a_now <= a_ref:
            return 0.0
        raw = f1_age_curve_mu(a_now) - f1_age_curve_mu(a_ref)
        return float(max(float(max_penalty), min(0.0, raw)))

    if a_now <= F1_AGE_CURVE_PEAK:
        return 0.0
    return float(max(float(max_penalty), min(0.0, f1_age_curve_mu(a_now))))


@lru_cache(maxsize=4096)
def _parse_date_str_to_epoch_days(s: str) -> float:
    if not s:
        return np.nan
    sl = s.lower()
    if sl == "nan" or sl == "nat":
        return np.nan
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        try:
            return float(_dt_date.fromisoformat(s).toordinal() - _EPOCH_ORDINAL)
        except ValueError:
            pass
    ts = pd.to_datetime(s, errors="coerce")
    if pd.isna(ts):
        return np.nan
    return float((ts - pd.Timestamp("1970-01-01")).days)


def _parse_date_to_epoch_days(val: Any) -> float:
    """Parse ISO date string / Timestamp to days since 1970-01-01, or NaN."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return np.nan
    if isinstance(val, str):
        return _parse_date_str_to_epoch_days(val.strip())
    if isinstance(val, _dt_date):
        return float(val.toordinal() - _EPOCH_ORDINAL)
    return _parse_date_str_to_epoch_days(str(val).strip())


@lru_cache(maxsize=2048)
def _approx_race_days(season: int, rnd: int) -> int:
    """Deterministic fallback calendar date (days since 1970-01-01) when race_date is absent."""
    base_ord = _dt_date(int(season), 3, 15).toordinal()
    return int(base_ord - _EPOCH_ORDINAL) + (max(1, int(rnd)) - 1) * 14


def _probit_pos(pos_arr: np.ndarray, n: int) -> np.ndarray:
    """Blom normal-quantile (probit) transform of 1..n rank positions."""
    if n <= 1:
        return np.zeros(len(pos_arr), dtype=np.float64)
    pos = np.clip(pos_arr.astype(np.float64, copy=False), 1.0, float(n))
    u = np.clip((n - pos + 0.625) / (n + 0.25), 0.01, 0.99)
    return norm.ppf(u)


def reconstruct_pre_penalty_positions(
    pos_arr: np.ndarray,
    is_dnf_arr: np.ndarray | None = None,
    laps_arr: np.ndarray | None = None,
    race_time_ms_arr: np.ndarray | None = None,
    time_pen_ms_arr: np.ndarray | None = None,
    is_dsq_arr: np.ndarray | None = None,
) -> np.ndarray:
    """Reconstruct pre-penalty on-track finishing order for a single race (Arm D1).

    For classified finishers with finite ``race_time_ms``, subtracts F1DB
    ``time_penalty_ms`` and re-ranks within same-lap finishers across their
    original finish slots. Official ``pos_arr`` is never mutated and remains
    untouched for match targets (``y_win``, ``y_podium``, ``points``).
    Gracefully returns ``pos_arr.copy()`` when timing or penalty columns are
    absent (synthetic test frames or Jolpica fallback).
    """
    pre_pos = pos_arr.astype(np.float64, copy=True)
    n = len(pre_pos)
    if n < 2 or race_time_ms_arr is None or time_pen_ms_arr is None:
        return pre_pos

    rt = np.asarray(race_time_ms_arr, dtype=np.float64)
    tp_raw = np.asarray(time_pen_ms_arr, dtype=np.float64)
    tp = np.where(np.isfinite(tp_raw) & (tp_raw > 0.0), tp_raw, 0.0)

    eligible = np.isfinite(rt)
    if is_dnf_arr is not None:
        eligible &= np.asarray(is_dnf_arr, dtype=np.int64) == 0
    if is_dsq_arr is not None:
        eligible &= ~np.asarray(is_dsq_arr, dtype=bool)

    idx = np.flatnonzero(eligible)
    if len(idx) < 2 or not np.any(tp[idx] > 0.0):
        return pre_pos

    pre_time = rt[idx] - tp[idx]
    laps_sub = (
        np.asarray(laps_arr, dtype=np.float64)[idx]
        if laps_arr is not None
        else np.zeros(len(idx), dtype=np.float64)
    )
    laps_sub = np.where(np.isfinite(laps_sub), laps_sub, 0.0)
    orig_pos_sub = pre_pos[idx]
    # Primary key: highest laps first (-laps), secondary: lowest pre-penalty time, tertiary: official pos
    order = np.lexsort((orig_pos_sub, pre_time, -laps_sub))
    orig_slots = np.sort(orig_pos_sub)
    pre_pos[idx[order]] = orig_slots
    return pre_pos


def _extract_race_hygiene_arrays(
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Derive clean (pace_mask, haz_mech, haz_crash, is_dsq, is_dnf_eff) hygiene flags (Arm B1).

    Ensures:
      - Disqualifications (F1DB ``is_dsq`` / ``position_text='DSQ'`` or Jolpica
        ``position_text='D'`` / ``status='Disqualified'``) are masked from pace ratings
        AND excluded from both constructor mechanical and driver crash hazards.
      - Medical withdrawals (``Unwell``, ``Injury``, ``Illness``) are masked from pace
        and excluded from both mechanical and crash hazards.
      - Formation-lap accidents and ``Spin`` retirements are treated as non-mechanical
        driver crash DNFs even on un-refreshed Parquet caches.
    """
    n = len(df)
    is_dnf = (
        pd.to_numeric(df["is_dnf"], errors="coerce").fillna(0).to_numpy(dtype=np.int64).copy()
        if "is_dnf" in df.columns
        else np.zeros(n, dtype=np.int64)
    )
    is_mech = (
        pd.to_numeric(df["is_mech_dnf"], errors="coerce").fillna(0).to_numpy(dtype=np.int64).copy()
        if "is_mech_dnf" in df.columns
        else np.zeros(n, dtype=np.int64)
    )

    is_dsq = np.zeros(n, dtype=bool)
    if "is_dsq" in df.columns:
        is_dsq |= pd.to_numeric(df["is_dsq"], errors="coerce").fillna(0).to_numpy(dtype=np.int64) > 0

    pt_vals = (
        df["position_text"].fillna("").astype(str).tolist()
        if "position_text" in df.columns
        else None
    )
    rr_vals = (
        df["reason_retired"].fillna("").astype(str).tolist()
        if "reason_retired" in df.columns
        else (df["status"].fillna("").astype(str).tolist() if "status" in df.columns else None)
    )

    is_medical = np.zeros(n, dtype=bool)
    if pt_vals is not None or rr_vals is not None:
        for i in range(n):
            pt = pt_vals[i] if pt_vals is not None else ""
            rr = rr_vals[i] if rr_vals is not None else ""
            if is_dsq_status(pt, rr):
                is_dsq[i] = True
            if rr:
                rl = rr.strip().lower()
                if is_medical_retirement(rl):
                    is_medical[i] = True
                elif "formation lap" in rl:
                    is_dnf[i] = 1
                    is_mech[i] = 0
                elif rl == "spin":
                    is_dnf[i] = 1
                    is_mech[i] = 0

    haz_mech = np.where(is_dsq | is_medical, 0, is_mech).astype(np.int64)
    haz_crash = np.where(is_dsq | is_medical, 0, ((is_dnf == 1) & (haz_mech == 0))).astype(np.int64)
    pace_mask = (haz_mech == 1) | is_dsq | is_medical
    return pace_mask, haz_mech, haz_crash, is_dsq, is_dnf


def _normalize_race_finish_arr(
    pos_arr: np.ndarray,
    pace_mask_arr: np.ndarray,
    qpos_arr: np.ndarray | None = None,
    grid_arr: np.ndarray | None = None,
    pace_grid_pen_beta: float = 0.0,
) -> np.ndarray:
    """Fast array version of probit race finish score with optional smooth C2 grid-penalty de-biasing."""
    n = len(pos_arr)
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    score = _probit_pos(pos_arr, n)
    mask = np.asarray(pace_mask_arr, dtype=bool)
    r_scores = np.where(~mask, score, np.nan)
    if pace_grid_pen_beta != 0.0 and qpos_arr is not None and grid_arr is not None:
        gr = np.asarray(grid_arr, dtype=np.float64)
        gr_cl = np.where(np.isfinite(gr) & (gr > 0.0), gr, float(n))
        qp = np.asarray(qpos_arr, dtype=np.float64)
        qp_cl = np.where(np.isfinite(qp) & (qp > 0.0), qp, gr_cl)
        grid_shift_z = _probit_pos(gr_cl, n) - _probit_pos(qp_cl, n)
        r_scores = np.clip(r_scores - float(pace_grid_pen_beta) * grid_shift_z, -3.0, 3.0)
    return r_scores


def _normalize_race_finish_score(df_race: pd.DataFrame) -> pd.Series:
    """Convert race finish positions into a z-like continuous score centered at 0.

    Uses normal-quantile (probit / Blom) transform of finishing rank so P1 vs P2
    is weighted much more heavily than P14 vs P15 (critical for podium/win
    accuracy!). Mechanical DNFs, DSQs, and medical withdrawals are returned as
    NaN so they don't corrupt car or driver pace ratings.
    """
    pace_mask, _, _, is_dsq, is_dnf = _extract_race_hygiene_arrays(df_race)
    pos_raw = df_race["position"].to_numpy(dtype=np.float64)
    laps_arr = pd.to_numeric(df_race["laps"], errors="coerce").to_numpy(dtype=np.float64) if "laps" in df_race.columns else None
    rt_arr = pd.to_numeric(df_race["race_time_ms"], errors="coerce").to_numpy(dtype=np.float64) if "race_time_ms" in df_race.columns else None
    tp_arr = pd.to_numeric(df_race["time_penalty_ms"], errors="coerce").to_numpy(dtype=np.float64) if "time_penalty_ms" in df_race.columns else None
    pos_pace = reconstruct_pre_penalty_positions(pos_raw, is_dnf, laps_arr, rt_arr, tp_arr, is_dsq)
    score = _normalize_race_finish_arr(pos_pace, pace_mask)
    return pd.Series(score, index=df_race.index)


def _normalize_quali_pace_arr(
    gap_arr: np.ndarray | None,
    qpos_arr: np.ndarray | None,
    grid_arr: np.ndarray,
) -> np.ndarray:
    """Fast array version of field-median-centered qualifying pace score."""
    n = len(grid_arr)
    if gap_arr is not None:
        valid = gap_arr[np.isfinite(gap_arr)]
        if len(valid) >= 6:
            med = float(np.median(valid))
            q75, q25 = np.quantile(valid, [0.75, 0.25])
            scale = max(float(q75 - q25) / 1.349, 0.35)
            return np.clip((med - gap_arr) / scale, -3.0, 3.0)
    if qpos_arr is not None:
        qpos = np.where(np.isfinite(qpos_arr), qpos_arr, grid_arr)
    else:
        qpos = grid_arr.astype(np.float64, copy=False)
    qpos = np.clip(np.where(qpos > 0, qpos, float(n)), 1.0, float(n))
    u = np.clip((n - qpos + 0.625) / (n + 0.25), 0.01, 0.99)
    return norm.ppf(u)


def _normalize_quali_pace_score(df_race: pd.DataFrame) -> pd.Series:
    """Convert quali_gap_pct into a higher-is-better centered pace score.

    Centered by field median so a wet/red-flagged session with wider absolute
    gaps doesn't inject a level shift into the whole grid (citiusverse rule!).
    """
    gap_arr = (
        pd.to_numeric(df_race["quali_gap_pct"], errors="coerce").to_numpy(dtype=np.float64)
        if "quali_gap_pct" in df_race.columns
        else None
    )
    qpos_arr = (
        pd.to_numeric(df_race["quali_pos"], errors="coerce").to_numpy(dtype=np.float64)
        if "quali_pos" in df_race.columns
        else None
    )
    grid_arr = df_race["grid"].to_numpy(dtype=np.float64)
    return pd.Series(_normalize_quali_pace_arr(gap_arr, qpos_arr, grid_arr), index=df_race.index)


class F1KalmanEngine:
    """Sequential online adaptive Kalman filter separating Constructor & Driver skill."""

    def __init__(self, cfg: KalmanConfig | None = None):
        self.cfg = cfg or KalmanConfig()
        self.cars: dict[str, EntityState] = {}
        self.drivers: dict[str, EntityState] = {}
        self.current_season: int | None = None

    def _get_car(self, cid: str, season: int) -> EntityState:
        cid = canonical_constructor(cid)
        if cid not in self.cars:
            # Brand new team starts below midfield (e.g. Haas 2016, Cadillac 2026)
            prior = 0.0 if len(self.cars) < 12 and season <= 2010 else self.cfg.new_team_car_prior
            self.cars[cid] = EntityState(
                q_mu=prior,
                q_var=self.cfg.p0_car,
                r_mu=prior,
                r_var=self.cfg.p0_car,
                q_fast=prior,
                r_fast=prior,
                last_season=season,
                dnf_num=self.cfg.mech_dnf_prior_rate * self.cfg.mech_dnf_prior_n,
                dnf_den=self.cfg.mech_dnf_prior_n,
            )
        return self.cars[cid]

    def _get_driver(self, did: str, season: int, dob: str = "") -> EntityState:
        if did not in self.drivers:
            prior = 0.0 if len(self.drivers) < 24 and season <= 2010 else self.cfg.rookie_drv_prior
            dob_yr = np.nan
            dob_days = _parse_date_to_epoch_days(dob)
            if dob and len(str(dob)) >= 4:
                try:
                    dob_yr = float(str(dob)[:4])
                except ValueError:
                    pass
            w0 = float(self.cfg.bayes_w_init) if self.cfg.use_m7b_shrinkage else 0.0
            if self.cfg.use_m7b_shrinkage and w0 > 0.0:
                s0 = w0 / (w0 + self.cfg.bayes_k_prior)
                raw_init = self.cfg.bayes_mu_repl + (prior - self.cfg.bayes_mu_repl) / max(s0, 1e-4)
            else:
                raw_init = prior
            self.drivers[did] = EntityState(
                q_mu=prior,
                q_var=self.cfg.p0_drv,
                r_mu=prior,
                r_var=self.cfg.p0_drv,
                q_fast=prior,
                r_fast=prior,
                q_raw=raw_init,
                r_raw=raw_init,
                w_eff=w0,
                last_season=season,
                dnf_num=self.cfg.crash_dnf_prior_rate * self.cfg.crash_dnf_prior_n,
                dnf_den=self.cfg.crash_dnf_prior_n,
                dob_year=dob_yr,
                dob_days=dob_days,
            )
        else:
            d = self.drivers[did]
            if np.isnan(d.dob_year) and dob and len(str(dob)) >= 4:
                try:
                    d.dob_year = float(str(dob)[:4])
                except ValueError:
                    pass
            if np.isnan(d.dob_days) and dob:
                d.dob_days = _parse_date_to_epoch_days(dob)
        return self.drivers[did]

    def _compute_driver_age(self, d: EntityState, season: int, race_days: int | None = None) -> float:
        if race_days is not None and np.isfinite(d.dob_days):
            return float((float(race_days) - float(d.dob_days)) / 365.25)
        if np.isfinite(d.dob_year):
            return float(season) - float(d.dob_year)
        return np.nan

    def _apply_driver_pre_race_transition(
        self,
        d: EntityState,
        season: int,
        race_days: int,
        age: float,
    ) -> None:
        """Apply strictly causal pre-race guarded M7b_BayesPrior_Age + variance transition."""
        if d.starts <= 0 or d.last_race_days < 0 or race_days <= d.last_race_days:
            return
        if d._last_trans_days == race_days:
            return
        d._last_trans_days = race_days

        dt_days = max(0, int(race_days) - int(d.last_race_days))
        dt_yr = dt_days / 365.25
        missed_seasons = max(0, int(season) - int(d.last_season) - 1)
        is_new_season = int(season) > int(d.last_season)

        rem_missed = max(0, missed_seasons - int(d.layoff_seasons_applied))
        if rem_missed > 0:
            var_add = (self.cfg.q_drv_offseason if is_new_season else 0.0) + rem_missed * self.cfg.q_drv_inactive
        elif is_new_season:
            var_add = self.cfg.q_drv_offseason
        else:
            var_add = 0.0
        if var_add > 0.0:
            d.q_var = min(d.q_var + var_add, 0.70)
            d.r_var = min(d.r_var + var_add, 0.70)

        age_delta = f1_age_curve_delta(
            age_now=age,
            age_ref=d.last_age,
            alpha_age=self.cfg.age_curve_alpha,
            max_penalty=self.cfg.veteran_age_max_penalty,
        )

        if self.cfg.use_m7b_shrinkage:
            # Comeback adaptation guard: cap single-gap dt in w_eff decay so returning champions
            # do not suffer total sample-weight collapse across multi-year layoffs, while applying
            # clean per-missed-season latent damping toward mu_repl!
            dt_w = min(dt_yr, self.cfg.comeback_max_dt_w_yr)
            w_pre = d.w_eff * math.exp(-dt_w / max(self.cfg.bayes_tau_w, 1e-4))
            shrink = w_pre / (w_pre + self.cfg.bayes_k_prior)
            d.q_raw += age_delta
            d.r_raw += age_delta
            if rem_missed > 0 and self.cfg.comeback_layoff_damp < 1.0:
                damp = self.cfg.comeback_layoff_damp ** rem_missed
                d.q_raw = self.cfg.bayes_mu_repl + damp * (d.q_raw - self.cfg.bayes_mu_repl)
                d.r_raw = self.cfg.bayes_mu_repl + damp * (d.r_raw - self.cfg.bayes_mu_repl)
            d.q_mu = self.cfg.bayes_mu_repl + shrink * (d.q_raw - self.cfg.bayes_mu_repl)
            d.r_mu = self.cfg.bayes_mu_repl + shrink * (d.r_raw - self.cfg.bayes_mu_repl)
            d.q_fast = d.q_mu if is_new_season else d.q_fast
            d.r_fast = d.r_mu if is_new_season else d.r_fast
            d.w_eff = w_pre
        else:
            if is_new_season:
                sh = self.cfg.drv_offseason_shrink * (self.cfg.drv_inactive_shrink ** rem_missed)
                d.q_mu = d.q_mu * sh + age_delta
                d.r_mu = d.r_mu * sh + age_delta
                d.q_fast = d.q_mu
                d.r_fast = d.r_mu
            elif age_delta != 0.0:
                d.q_mu += age_delta
                d.r_mu += age_delta

        d.layoff_seasons_applied = missed_seasons

    def _apply_offseason_transition(self, new_season: int) -> None:
        """Apply winter development shock + regulation-reset variance inflation."""
        reg_mag = MAJOR_REG_RESET_YEARS.get(new_season, 0.0)
        car_shrink = self.cfg.car_offseason_shrink * (1.0 - reg_mag * self.cfg.reg_reset_shrink_extra)
        car_q = self.cfg.q_car_offseason + reg_mag * self.cfg.reg_reset_q_boost

        c_aff_dec = (
            self.cfg.track_aff_car_reg_decay
            if reg_mag >= 0.8
            else self.cfg.track_aff_car_offseason_decay
        )
        for c in self.cars.values():
            c.q_mu *= car_shrink
            c.r_mu *= car_shrink
            c.q_fast = c.q_mu
            c.r_fast = c.r_mu
            c.q_var = min(c.q_var + car_q, 1.40)
            c.r_var = min(c.r_var + car_q, 1.40)
            if self.cfg.use_eb_track_affinity:
                c.aff_st_xx *= c_aff_dec
                c.aff_st_xy *= c_aff_dec
                c.aff_dfpw_xx *= c_aff_dec
                c.aff_dfpw_xy *= c_aff_dec
                c.aff_street = c.aff_st_xy / (c.aff_st_xx + self.cfg.track_aff_k_car)
                c.aff_downforce = c.aff_dfpw_xy / (c.aff_dfpw_xx + self.cfg.track_aff_k_car)
                c.aff_power = -c.aff_downforce
            else:
                c.aff_downforce *= 0.65
                c.aff_power *= 0.65
                c.aff_street *= 0.65
            c.season_pts = 0.0
            c.season_starts = 0
            c.last_team_z = 0.0
            # Lightly decay DNF counts across seasons so reliability tracks current PU/chassis
            c.dnf_num = c.dnf_num * 0.65 + self.cfg.mech_dnf_prior_rate * self.cfg.mech_dnf_prior_n * 0.35
            c.dnf_den = c.dnf_den * 0.65 + self.cfg.mech_dnf_prior_n * 0.35

        prev_season = self.current_season if self.current_season is not None else (new_season - 1)
        step_years = max(1, int(new_season) - int(prev_season))

        for d in self.drivers.values():
            if d.last_season > 0:
                n_active = 1 if (prev_season <= d.last_season and new_season >= d.last_season + 1) else 0
                n_inactive = max(0, step_years - n_active)
            else:
                n_active = step_years
                n_inactive = 0

            if self.cfg.use_m7b_shrinkage and d.starts > 0 and d.last_race_days >= 0:
                # Active drivers receive exact calendar-day M7b + concave age transition in
                # _apply_driver_pre_race_transition(). For drivers sitting out missed seasons,
                # advance layoff damping & variance here (recorded in layoff_seasons_applied
                # so returning drivers are never double-counted).
                if n_inactive > 0:
                    damp = self.cfg.comeback_layoff_damp ** n_inactive
                    d.q_raw = self.cfg.bayes_mu_repl + damp * (d.q_raw - self.cfg.bayes_mu_repl)
                    d.r_raw = self.cfg.bayes_mu_repl + damp * (d.r_raw - self.cfg.bayes_mu_repl)
                    w_proj = d.w_eff * math.exp(-self.cfg.comeback_max_dt_w_yr / max(self.cfg.bayes_tau_w, 1e-4))
                    sh_proj = w_proj / (w_proj + self.cfg.bayes_k_prior)
                    d.q_mu = self.cfg.bayes_mu_repl + sh_proj * (d.q_raw - self.cfg.bayes_mu_repl)
                    d.r_mu = self.cfg.bayes_mu_repl + sh_proj * (d.r_raw - self.cfg.bayes_mu_repl)
                    d.q_fast = d.q_mu
                    d.r_fast = d.r_mu
                    d.q_var = min(d.q_var + n_inactive * self.cfg.q_drv_inactive, 0.70)
                    d.r_var = min(d.r_var + n_inactive * self.cfg.q_drv_inactive, 0.70)
                    d.layoff_seasons_applied += n_inactive
            else:
                # Direct/synthetic EntityState path (no run_history race_days)
                drv_shrink = (self.cfg.drv_offseason_shrink ** n_active) * (self.cfg.drv_inactive_shrink ** n_inactive)
                drv_q = n_active * self.cfg.q_drv_offseason + n_inactive * self.cfg.q_drv_inactive
                d.q_mu *= drv_shrink
                d.r_mu *= drv_shrink
                d.q_fast = d.q_mu
                d.r_fast = d.r_mu
                d.q_var = min(d.q_var + drv_q, 0.60)
                d.r_var = min(d.r_var + drv_q, 0.60)

            if self.cfg.use_eb_track_affinity:
                d_dec = self.cfg.track_aff_drv_offseason_decay ** step_years
                d.aff_st_xx *= d_dec
                d.aff_st_xy *= d_dec
                d.aff_dfpw_xx *= d_dec
                d.aff_dfpw_xy *= d_dec
                d.aff_street = d.aff_st_xy / (d.aff_st_xx + self.cfg.track_aff_k_drv)
                d.aff_downforce = d.aff_dfpw_xy / (d.aff_dfpw_xx + self.cfg.track_aff_k_drv)
                d.aff_power = -d.aff_downforce
            d.season_pts = 0.0
            d.season_starts = 0
            d.dnf_num = d.dnf_num * 0.80 + self.cfg.crash_dnf_prior_rate * self.cfg.crash_dnf_prior_n * 0.20
            d.dnf_den = d.dnf_den * 0.80 + self.cfg.crash_dnf_prior_n * 0.20

    def _apply_race_process_noise(self, active_cars: set[str], active_drvs: set[str]) -> None:
        for cid in active_cars:
            c = self.cars[cid]
            c.q_var = min(c.q_var + self.cfg.q_car_race, 1.40)
            c.r_var = min(c.r_var + self.cfg.q_car_race, 1.40)
        for did in active_drvs:
            d = self.drivers[did]
            d.q_var = min(d.q_var + self.cfg.q_drv_race, 0.60)
            d.r_var = min(d.r_var + self.cfg.q_drv_race, 0.60)

    def snapshot_entry(
        self,
        driver_id: str,
        constructor_id: str,
        circuit_id: str,
        season: int,
        is_wet: float = 0.0,
        dob: str = "",
        race_days: int | None = None,
    ) -> dict[str, float]:
        """Extract strictly pre-race rating features for a (driver, constructor, circuit)."""
        cid = canonical_constructor(constructor_id)
        c = self._get_car(cid, season)
        d = self._get_driver(driver_id, season, dob=dob)
        prof = get_circuit_profile(circuit_id)

        raw_age = self._compute_driver_age(d, season, race_days=race_days)
        if race_days is not None:
            self._apply_driver_pre_race_transition(d, season=season, race_days=race_days, age=raw_age)

        # Circuit interaction terms (reorders grid — not a shared constant!)
        if self.cfg.use_eb_track_affinity:
            x0 = float(prof.is_street) - 0.30
            x1 = float(prof.downforce) - float(prof.power_sens)
            b0_c = c.aff_st_xy / (c.aff_st_xx + self.cfg.track_aff_k_car)
            b1_c = c.aff_dfpw_xy / (c.aff_dfpw_xx + self.cfg.track_aff_k_car)
            car_circ_aff = b0_c * x0 + b1_c * x1
            b0_d = d.aff_st_xy / (d.aff_st_xx + self.cfg.track_aff_k_drv)
            b1_d = d.aff_dfpw_xy / (d.aff_dfpw_xx + self.cfg.track_aff_k_drv)
            drv_circ_aff = self.cfg.track_aff_drv_weight * (b0_d * x0 + b1_d * x1) + d.aff_wet * float(is_wet)
            comb_q = c.q_mu + d.q_mu + car_circ_aff + drv_circ_aff
            comb_r = c.r_mu + d.r_mu + car_circ_aff + drv_circ_aff
        else:
            car_circ_aff = (
                c.aff_downforce * (prof.downforce - 0.60)
                + c.aff_power * (prof.power_sens - 0.65)
                + c.aff_street * (prof.is_street - 0.30)
            )
            drv_circ_aff = (
                d.aff_street * (prof.is_street - 0.30)
                + d.aff_wet * float(is_wet)
            )
            comb_q = c.q_mu + d.q_mu + car_circ_aff + drv_circ_aff
            comb_r = c.r_mu + d.r_mu + 0.7 * car_circ_aff + drv_circ_aff
        age = float(raw_age) if np.isfinite(raw_age) else F1_AGE_CURVE_PEAK
        # Empirical F1 driver age curve: peak = 27.0
        age_peak_dev = abs(age - F1_AGE_CURVE_PEAK)
        comb_var_q = c.q_var + d.q_var
        comb_var_r = c.r_var + d.r_var

        mech_dnf = c.dnf_num / max(c.dnf_den, 1.0)
        crash_dnf = d.dnf_num / max(d.dnf_den, 1.0)
        total_dnf = 1.0 - (1.0 - mech_dnf) * (1.0 - crash_dnf)

        return {
            "car_q_mu": c.q_mu,
            "car_q_var": c.q_var,
            "car_r_mu": c.r_mu,
            "car_r_var": c.r_var,
            "car_q_fast": c.q_fast,
            "car_r_fast": c.r_fast,
            "car_q_mom": c.q_fast - c.q_mu,
            "car_r_mom": c.r_fast - c.r_mu,
            "drv_q_mu": d.q_mu,
            "drv_q_var": d.q_var,
            "drv_r_mu": d.r_mu,
            "drv_r_var": d.r_var,
            "drv_q_mom": d.q_fast - d.q_mu,
            "drv_r_mom": d.r_fast - d.r_mu,
            "drv_racecraft": d.racecraft_mu,
            "comb_q_mu": comb_q,
            "comb_r_mu": comb_r,
            "comb_fast_mu": 0.5 * (c.q_fast + c.r_fast) + 0.5 * (d.q_mu + d.r_mu),
            "comb_q_sd": float(np.sqrt(max(comb_var_q, 1e-6))),
            "comb_r_sd": float(np.sqrt(max(comb_var_r, 1e-6))),
            "car_circ_aff": car_circ_aff,
            "drv_circ_aff": drv_circ_aff,
            "car_mech_dnf_rate": mech_dnf,
            "drv_crash_dnf_rate": crash_dnf,
            "est_dnf_prob": total_dnf,
            "drv_starts": float(d.starts),
            "drv_is_rookie": 1.0 if d.starts < 8 else 0.0,
            "drv_age": age,
            "drv_age_peak_dev": age_peak_dev,
            "drv_season_pts": d.season_pts,
            "car_season_pts": c.season_pts,
            "drv_recent_wins": d.recent_wins,
            "drv_recent_podiums": d.recent_podiums,
            "circ_overtake_diff": prof.overtake_diff,
            "circ_downforce": prof.downforce,
            "circ_power": prof.power_sens,
            "circ_is_street": float(prof.is_street),
            "circ_tyre_deg": prof.tyre_deg,
            "circ_sc_rate": prof.sc_base_rate,
        }

    def _update_race_arrays(
        self,
        season: int,
        race_days: int,
        circuit_id: str,
        cids_raw: list[str],
        dids: list[str],
        dobs: list[str],
        q_scores: np.ndarray,
        r_scores: np.ndarray,
        is_dnf_arr: np.ndarray,
        is_mech_arr: np.ndarray,
        pos_arr: np.ndarray,
        pts_arr: np.ndarray,
        is_wet: float = 0.0,
    ) -> None:
        """Fast array-backed Kalman update after a race completes."""
        n = len(dids)
        if n == 0:
            return
        prof = get_circuit_profile(circuit_id)
        cfg = self.cfg
        cars = self.cars
        drivers = self.drivers
        cids = [canonical_constructor(c) for c in cids_raw]

        active_cars: set[str] = set()
        active_drvs: set[str] = set()
        for i in range(n):
            cid = cids[i]
            did = dids[i]
            self._get_car(cid, season)
            d = self._get_driver(did, season, dob=dobs[i])
            raw_age = self._compute_driver_age(d, season, race_days=race_days)
            self._apply_driver_pre_race_transition(d, season=season, race_days=race_days, age=raw_age)
            active_cars.add(cid)
            active_drvs.add(did)

        self._apply_race_process_noise(active_cars, active_drvs)

        # Step A: Detect constructor-wide upgrade shock (both teammates beat prior in same direction!)
        by_car_q_innov: dict[str, list[float]] = {}
        r_quali_obs = cfg.r_quali_obs
        for i in range(n):
            qy = float(q_scores[i])
            if not math.isnan(qy):
                cid = cids[i]
                c = cars[cid]
                d = drivers[dids[i]]
                pred = c.q_mu + d.q_mu
                sd = math.sqrt(c.q_var + d.q_var + r_quali_obs)
                by_car_q_innov.setdefault(cid, []).append((qy - pred) / sd)

        z_thresh = cfg.adaptive_z_thresh
        q_scale = cfg.adaptive_q_scale
        is_st_track = (prof.is_street == 1)
        for cid, zs in by_car_q_innov.items():
            c = cars[cid]
            if len(zs) >= 2 and ((zs[0] > 0.0 and zs[1] > 0.0) or (zs[0] < 0.0 and zs[1] < 0.0)):
                mean_z = sum(zs) / len(zs)
                boost = 0.0
                if mean_z > 0.0:
                    # Confirmed 2-race upward upgrade velocity -> rapid adaptation
                    if c.last_team_z > 0.50 and mean_z > 0.85:
                        boost = 0.22 * (mean_z - 0.60)
                    elif mean_z > 1.10:
                        boost = 0.16 * (mean_z - 1.10)
                else:
                    # Downward reaction: guard against single bad street-circuit weekend
                    abs_z = -mean_z
                    if c.last_team_z < -0.50 and abs_z > 0.90:
                        boost = 0.12 * (abs_z - 0.70)
                    elif (not is_st_track) and abs_z > 1.40:
                        boost = 0.08 * (abs_z - 1.40)
                if boost > 0.0:
                    c.q_var = min(c.q_var + boost, 1.40)
                    c.r_var = min(c.r_var + boost, 1.40)
                c.last_team_z = mean_z
            elif zs:
                c.last_team_z = sum(zs) / len(zs)

        # Step B: Joint Kalman update for Qualifying Pace & Race Pace
        lr = cfg.affinity_lr
        aff_dec = cfg.affinity_decay
        df_delta = prof.downforce - 0.60
        pw_delta = prof.power_sens - 0.65
        st_delta = prof.is_street - 0.30
        use_eb_aff = cfg.use_eb_track_affinity
        x0_aff = float(prof.is_street) - 0.30
        x1_aff = float(prof.downforce) - float(prof.power_sens)
        x0_sq = x0_aff * x0_aff
        x1_sq = x1_aff * x1_aff
        aff_clip = cfg.track_aff_clip_resid
        pre_q_preds = [cars[cids[i]].q_mu + drivers[dids[i]].q_mu for i in range(n)] if use_eb_aff else None
        eb_car_rqs: dict[str, list[float]] = {}
        fa_car = cfg.fast_alpha_car
        fa_drv = cfg.fast_alpha_drv
        r_race_obs = cfg.r_race_obs
        use_m7b = cfg.use_m7b_shrinkage
        wet_f = float(is_wet)

        car_rows: dict[str, list[int]] = {}
        for i in range(n):
            cid_raw = cids_raw[i]
            car_rows.setdefault(cid_raw, []).append(i)
            cid = cids[i]
            c = cars[cid]
            d = drivers[dids[i]]

            qy = float(q_scores[i])
            qy_ok = not math.isnan(qy)
            if qy_ok:
                innov_q = qy - (c.q_mu + d.q_mu)
                s_q = c.q_var + d.q_var + r_quali_obs
                k_car = c.q_var / s_q
                k_drv = d.q_var / s_q
                c.q_mu += k_car * innov_q
                d.q_mu += k_drv * innov_q
                if use_m7b:
                    d.q_raw += k_drv * innov_q
                c.q_var = max(0.025, c.q_var * (1.0 - k_car))
                d.q_var = max(0.012, d.q_var * (1.0 - k_drv))
                c.q_fast = (1.0 - fa_car) * c.q_fast + fa_car * (qy - d.q_mu)
                d.q_fast = (1.0 - fa_drv) * d.q_fast + fa_drv * (qy - c.q_mu)
                if use_eb_aff:
                    rq_eb = qy - pre_q_preds[i]
                    if rq_eb < -aff_clip:
                        rq_eb = -aff_clip
                    elif rq_eb > aff_clip:
                        rq_eb = aff_clip
                    eb_car_rqs.setdefault(cid, []).append(rq_eb)
                    d_dec = cfg.track_aff_drv_race_decay
                    d.aff_st_xx = d.aff_st_xx * d_dec + x0_sq
                    d.aff_st_xy = d.aff_st_xy * d_dec + x0_aff * rq_eb
                    d.aff_dfpw_xx = d.aff_dfpw_xx * d_dec + x1_sq
                    d.aff_dfpw_xy = d.aff_dfpw_xy * d_dec + x1_aff * rq_eb
                    d.aff_street = d.aff_st_xy / (d.aff_st_xx + cfg.track_aff_k_drv)
                    d.aff_downforce = d.aff_dfpw_xy / (d.aff_dfpw_xx + cfg.track_aff_k_drv)
                    d.aff_power = -d.aff_downforce
                else:
                    v_df = c.aff_downforce * aff_dec + lr * innov_q * df_delta
                    c.aff_downforce = -0.6 if v_df < -0.6 else (0.6 if v_df > 0.6 else v_df)
                    v_pw = c.aff_power * aff_dec + lr * innov_q * pw_delta
                    c.aff_power = -0.6 if v_pw < -0.6 else (0.6 if v_pw > 0.6 else v_pw)
                    v_st = c.aff_street * aff_dec + lr * innov_q * st_delta
                    c.aff_street = -0.6 if v_st < -0.6 else (0.6 if v_st > 0.6 else v_st)
                    v_ds = d.aff_street * 0.98 + 0.08 * innov_q * st_delta
                    d.aff_street = -0.4 if v_ds < -0.4 else (0.4 if v_ds > 0.4 else v_ds)

            ry = float(r_scores[i])
            if not math.isnan(ry):
                innov_r = ry - (c.r_mu + d.r_mu)
                s_r = c.r_var + d.r_var + r_race_obs
                k_car_r = c.r_var / s_r
                k_drv_r = d.r_var / s_r
                c.r_mu += k_car_r * innov_r
                d.r_mu += k_drv_r * innov_r
                if use_m7b:
                    d.r_raw += k_drv_r * innov_r
                c.r_var = max(0.030, c.r_var * (1.0 - k_car_r))
                d.r_var = max(0.015, d.r_var * (1.0 - k_drv_r))
                c.r_fast = (1.0 - fa_car) * c.r_fast + fa_car * (ry - d.r_mu)
                d.r_fast = (1.0 - fa_drv) * d.r_fast + fa_drv * (ry - c.r_mu)
                if qy_ok:
                    rc_d = ry - qy
                    if rc_d < -2.5:
                        rc_d = -2.5
                    elif rc_d > 2.5:
                        rc_d = 2.5
                    d.racecraft_mu = 0.88 * d.racecraft_mu + 0.12 * rc_d
                if wet_f > 0.2:
                    v_w = d.aff_wet * 0.96 + 0.14 * innov_r * wet_f
                    d.aff_wet = -0.5 if v_w < -0.5 else (0.5 if v_w > 0.5 else v_w)

            mech_i = int(is_mech_arr[i])
            dnf_i = int(is_dnf_arr[i])
            c.dnf_num += float(mech_i)
            c.dnf_den += 1.0
            d.dnf_num += 1.0 if (dnf_i == 1 and mech_i == 0) else 0.0
            d.dnf_den += 1.0

            pos = int(pos_arr[i])
            pts = float(pts_arr[i])
            d.starts += 1
            d.w_eff += 1.0
            d.season_starts += 1
            d.season_pts += pts
            c.starts += 1
            c.season_starts += 1
            c.season_pts += pts
            d.recent_wins = 0.85 * d.recent_wins + (0.15 if pos == 1 else 0.0)
            d.recent_podiums = 0.85 * d.recent_podiums + (0.15 if pos <= 3 else 0.0)
            c.last_season = season
            d.last_season = season
            d.last_race_days = race_days
            d.layoff_seasons_applied = 0
            cur_age = self._compute_driver_age(d, season, race_days=race_days)
            if math.isfinite(cur_age):
                d.last_age = cur_age

        # Step B2: Constructor EB-shrunk 2-axis track-type affinity update (1 team-mean obs per race)
        if use_eb_aff and eb_car_rqs:
            c_dec = cfg.track_aff_car_race_decay
            k_c = cfg.track_aff_k_car
            for cid, rqs in eb_car_rqs.items():
                c = cars[cid]
                mq = sum(rqs) / len(rqs)
                c.aff_st_xx = c.aff_st_xx * c_dec + x0_sq
                c.aff_st_xy = c.aff_st_xy * c_dec + x0_aff * mq
                c.aff_dfpw_xx = c.aff_dfpw_xx * c_dec + x1_sq
                c.aff_dfpw_xy = c.aff_dfpw_xy * c_dec + x1_aff * mq
                c.aff_street = c.aff_st_xy / (c.aff_st_xx + k_c)
                c.aff_downforce = c.aff_dfpw_xy / (c.aff_dfpw_xx + k_c)
                c.aff_power = -c.aff_downforce

        # Step C: Explicit Teammate H2H Quali + Race Update (car cancels out identically!)
        r_tm = cfg.r_teammate_obs
        for idxs in car_rows.values():
            if len(idxs) != 2:
                continue
            i0, i1 = idxs[0], idxs[1]
            d0 = drivers[dids[i0]]
            d1 = drivers[dids[i1]]
            q0, q1 = float(q_scores[i0]), float(q_scores[i1])
            if not math.isnan(q0) and not math.isnan(q1):
                diff_obs = q0 - q1
                if diff_obs < -1.8:
                    diff_obs = -1.8
                elif diff_obs > 1.8:
                    diff_obs = 1.8
                innov = diff_obs - (d0.q_mu - d1.q_mu)
                s_h2h = d0.q_var + d1.q_var + r_tm
                k0 = d0.q_var / s_h2h
                k1 = d1.q_var / s_h2h
                d0.q_mu += 0.45 * k0 * innov
                d1.q_mu -= 0.45 * k1 * innov
                if use_m7b:
                    d0.q_raw += 0.45 * k0 * innov
                    d1.q_raw -= 0.45 * k1 * innov
                d0.q_var = max(0.012, d0.q_var * (1.0 - 0.35 * k0))
                d1.q_var = max(0.012, d1.q_var * (1.0 - 0.35 * k1))
            r0, r1 = float(r_scores[i0]), float(r_scores[i1])
            if not math.isnan(r0) and not math.isnan(r1):
                diff_r = r0 - r1
                if diff_r < -2.0:
                    diff_r = -2.0
                elif diff_r > 2.0:
                    diff_r = 2.0
                innov_r = diff_r - (d0.r_mu - d1.r_mu)
                s_h2h_r = d0.r_var + d1.r_var + 0.35
                kr0 = d0.r_var / s_h2h_r
                kr1 = d1.r_var / s_h2h_r
                d0.r_mu += 0.45 * kr0 * innov_r
                d1.r_mu -= 0.45 * kr1 * innov_r
                if use_m7b:
                    d0.r_raw += 0.45 * kr0 * innov_r
                    d1.r_raw -= 0.45 * kr1 * innov_r
                d0.r_var = max(0.015, d0.r_var * (1.0 - 0.30 * kr0))
                d1.r_var = max(0.015, d1.r_var * (1.0 - 0.30 * kr1))

        # Step D: Soft zero-center ONLY constructor & driver ratings (keeps car+driver identifiable)
        if active_cars:
            n_ac = len(active_cars)
            mean_cq = sum(cars[c].q_mu for c in active_cars) / n_ac
            mean_cr = sum(cars[c].r_mu for c in active_cars) / n_ac
            for cid in active_cars:
                c = cars[cid]
                c.q_mu -= 0.30 * mean_cq
                c.r_mu -= 0.30 * mean_cr
        if active_drvs:
            n_ad = len(active_drvs)
            mean_dq = sum(drivers[d].q_mu for d in active_drvs) / n_ad
            mean_dr = sum(drivers[d].r_mu for d in active_drvs) / n_ad
            for did in active_drvs:
                d = drivers[did]
                d.q_mu -= 0.15 * mean_dq
                d.r_mu -= 0.15 * mean_dr
                if use_m7b:
                    d.q_raw -= 0.15 * mean_dq
                    d.r_raw -= 0.15 * mean_dr

    def update_race(
        self,
        df_race: pd.DataFrame,
        is_wet: float = 0.0,
        race_days: int | None = None,
    ) -> None:
        """Update Constructor & Driver Kalman states AFTER a race completes."""
        if df_race.empty:
            return
        season = int(df_race["season"].iloc[0])
        rnd = int(df_race["round"].iloc[0]) if "round" in df_race.columns else 1
        if race_days is None:
            rd_val = _parse_date_to_epoch_days(df_race["race_date"].iloc[0]) if "race_date" in df_race.columns else np.nan
            race_days = int(rd_val) if math.isfinite(rd_val) else _approx_race_days(season, rnd)
        circuit_id = str(df_race["circuit_id"].iloc[0])

        n = len(df_race)
        gap_arr = (
            pd.to_numeric(df_race["quali_gap_pct"], errors="coerce").to_numpy(dtype=np.float64)
            if "quali_gap_pct" in df_race.columns
            else None
        )
        qpos_arr = (
            pd.to_numeric(df_race["quali_pos"], errors="coerce").to_numpy(dtype=np.float64)
            if "quali_pos" in df_race.columns
            else None
        )
        grid_arr = df_race["grid"].to_numpy(dtype=np.float64)
        pos_arr = df_race["position"].to_numpy(dtype=np.float64) if "position" in df_race.columns else np.full(n, 20.0)
        pts_arr = df_race["points"].to_numpy(dtype=np.float64) if "points" in df_race.columns else np.zeros(n, dtype=np.float64)
        laps_arr = pd.to_numeric(df_race["laps"], errors="coerce").to_numpy(dtype=np.float64) if "laps" in df_race.columns else None
        rt_arr = pd.to_numeric(df_race["race_time_ms"], errors="coerce").to_numpy(dtype=np.float64) if "race_time_ms" in df_race.columns else None
        tp_arr = pd.to_numeric(df_race["time_penalty_ms"], errors="coerce").to_numpy(dtype=np.float64) if "time_penalty_ms" in df_race.columns else None

        pace_mask, haz_mech, haz_crash, is_dsq_arr, is_dnf_eff = _extract_race_hygiene_arrays(df_race)
        pos_for_pace = reconstruct_pre_penalty_positions(
            pos_arr, is_dnf_eff, laps_arr, rt_arr, tp_arr, is_dsq_arr
        )
        eff_dnf = ((haz_mech == 1) | (haz_crash == 1)).astype(np.int64)

        q_scores = _normalize_quali_pace_arr(gap_arr, qpos_arr, grid_arr)
        r_scores = _normalize_race_finish_arr(
            pos_for_pace,
            pace_mask,
            qpos_arr=qpos_arr,
            grid_arr=grid_arr,
            pace_grid_pen_beta=self.cfg.pace_grid_pen_beta,
        )
        cids_raw = [str(v) for v in df_race["constructor_lineage"].tolist()]
        dids = [str(v) for v in df_race["driver_id"].tolist()]
        dobs = [str(v) if pd.notna(v) else "" for v in df_race["driver_dob"].tolist()] if "driver_dob" in df_race.columns else [""] * n

        self._update_race_arrays(
            season=season,
            race_days=race_days,
            circuit_id=circuit_id,
            cids_raw=cids_raw,
            dids=dids,
            dobs=dobs,
            q_scores=q_scores,
            r_scores=r_scores,
            is_dnf_arr=eff_dnf,
            is_mech_arr=haz_mech,
            pos_arr=pos_arr,
            pts_arr=pts_arr,
            is_wet=is_wet,
        )

    def run_history(
        self,
        df: pd.DataFrame,
        weather_by_race: dict[tuple[int, int], float] | None = None,
    ) -> pd.DataFrame:
        """Replay chronological F1 history and attach strictly pre-race Kalman features."""
        weather_by_race = weather_by_race or {}
        df_sorted = df.sort_values(["season", "round", "grid", "driver_id"]).reset_index(drop=True)
        n_total = len(df_sorted)
        if n_total == 0:
            return df_sorted

        seasons_arr = df_sorted["season"].to_numpy(dtype=np.int64)
        rounds_arr = df_sorted["round"].to_numpy(dtype=np.int64)
        dids_all = [str(v) for v in df_sorted["driver_id"].tolist()]
        cids_all = [str(v) for v in df_sorted["constructor_lineage"].tolist()]
        circs_all = [str(v) for v in df_sorted["circuit_id"].tolist()]
        dobs_all = (
            [str(v) if pd.notna(v) else "" for v in df_sorted["driver_dob"].tolist()]
            if "driver_dob" in df_sorted.columns
            else [""] * n_total
        )
        rdates_all = df_sorted["race_date"].tolist() if "race_date" in df_sorted.columns else None

        gap_all = (
            pd.to_numeric(df_sorted["quali_gap_pct"], errors="coerce").to_numpy(dtype=np.float64)
            if "quali_gap_pct" in df_sorted.columns
            else None
        )
        qpos_all = (
            pd.to_numeric(df_sorted["quali_pos"], errors="coerce").to_numpy(dtype=np.float64)
            if "quali_pos" in df_sorted.columns
            else None
        )
        grid_all = df_sorted["grid"].to_numpy(dtype=np.float64)
        pos_all = df_sorted["position"].to_numpy(dtype=np.float64) if "position" in df_sorted.columns else np.full(n_total, 20.0)
        pts_all = df_sorted["points"].to_numpy(dtype=np.float64) if "points" in df_sorted.columns else np.zeros(n_total, dtype=np.float64)
        laps_all = pd.to_numeric(df_sorted["laps"], errors="coerce").to_numpy(dtype=np.float64) if "laps" in df_sorted.columns else None
        rt_all = pd.to_numeric(df_sorted["race_time_ms"], errors="coerce").to_numpy(dtype=np.float64) if "race_time_ms" in df_sorted.columns else None
        tp_all = pd.to_numeric(df_sorted["time_penalty_ms"], errors="coerce").to_numpy(dtype=np.float64) if "time_penalty_ms" in df_sorted.columns else None
        pace_mask_all, haz_mech_all, haz_crash_all, is_dsq_all, is_dnf_eff_all = _extract_race_hygiene_arrays(df_sorted)
        eff_dnf_all = ((haz_mech_all == 1) | (haz_crash_all == 1)).astype(np.int64)

        # Find contiguous (season, round) slice boundaries in one vectorized pass
        race_keys = seasons_arr * 1000 + rounds_arr
        change_idx = np.flatnonzero(race_keys[1:] != race_keys[:-1]) + 1
        starts = np.concatenate(([0], change_idx))
        ends = np.concatenate((change_idx, [n_total]))

        feat_cols = (
            "car_q_mu", "car_q_var", "car_r_mu", "car_r_var", "car_q_fast", "car_r_fast",
            "car_q_mom", "car_r_mom", "drv_q_mu", "drv_q_var", "drv_r_mu", "drv_r_var",
            "drv_q_mom", "drv_r_mom", "drv_racecraft", "comb_q_mu", "comb_r_mu",
            "comb_fast_mu", "comb_q_sd", "comb_r_sd", "car_circ_aff", "drv_circ_aff",
            "car_mech_dnf_rate", "drv_crash_dnf_rate", "est_dnf_prob", "drv_starts",
            "drv_is_rookie", "drv_age", "drv_age_peak_dev", "drv_season_pts",
            "car_season_pts", "drv_recent_wins", "drv_recent_podiums",
            "circ_overtake_diff", "circ_downforce", "circ_power", "circ_is_street",
            "circ_tyre_deg", "circ_sc_rate", "is_wet",
        )
        bufs = {col: np.empty(n_total, dtype=np.float64) for col in feat_cols}

        for s_idx, e_idx in zip(starts, ends):
            s_i = int(seasons_arr[s_idx])
            r_i = int(rounds_arr[s_idx])
            if self.current_season is not None and s_i > self.current_season:
                self._apply_offseason_transition(s_i)
            self.current_season = s_i

            is_wet = float(weather_by_race.get((s_i, r_i), 0.0))
            if rdates_all is not None:
                rd_val = _parse_date_to_epoch_days(rdates_all[s_idx])
                race_days = int(rd_val) if math.isfinite(rd_val) else _approx_race_days(s_i, r_i)
            else:
                race_days = _approx_race_days(s_i, r_i)
            circ_id = circs_all[s_idx]

            # 1. Record strictly pre-race features BEFORE updating with this race!
            for idx in range(s_idx, e_idx):
                snap = self.snapshot_entry(
                    driver_id=dids_all[idx],
                    constructor_id=cids_all[idx],
                    circuit_id=circs_all[idx],
                    season=s_i,
                    is_wet=is_wet,
                    dob=dobs_all[idx],
                    race_days=race_days,
                )
                for col in feat_cols[:-1]:
                    bufs[col][idx] = snap[col]
                bufs["is_wet"][idx] = is_wet

            # 2. Update ratings with the completed race (B1 hygiene + D1 pre-penalty order + C2 grid de-bias)
            q_sl = qpos_all[s_idx:e_idx] if qpos_all is not None else None
            g_sl = grid_all[s_idx:e_idx]
            q_scores = _normalize_quali_pace_arr(
                gap_all[s_idx:e_idx] if gap_all is not None else None,
                q_sl,
                g_sl,
            )
            pos_pace_sl = reconstruct_pre_penalty_positions(
                pos_all[s_idx:e_idx],
                is_dnf_eff_all[s_idx:e_idx],
                laps_all[s_idx:e_idx] if laps_all is not None else None,
                rt_all[s_idx:e_idx] if rt_all is not None else None,
                tp_all[s_idx:e_idx] if tp_all is not None else None,
                is_dsq_all[s_idx:e_idx],
            )
            r_scores = _normalize_race_finish_arr(
                pos_pace_sl,
                pace_mask_all[s_idx:e_idx],
                qpos_arr=q_sl,
                grid_arr=g_sl,
                pace_grid_pen_beta=self.cfg.pace_grid_pen_beta,
            )
            self._update_race_arrays(
                season=s_i,
                race_days=race_days,
                circuit_id=circ_id,
                cids_raw=cids_all[s_idx:e_idx],
                dids=dids_all[s_idx:e_idx],
                dobs=dobs_all[s_idx:e_idx],
                q_scores=q_scores,
                r_scores=r_scores,
                is_dnf_arr=eff_dnf_all[s_idx:e_idx],
                is_mech_arr=haz_mech_all[s_idx:e_idx],
                pos_arr=pos_all[s_idx:e_idx],
                pts_arr=pts_all[s_idx:e_idx],
                is_wet=is_wet,
            )

        feat_df = pd.DataFrame(bufs, index=df_sorted.index)
        out = pd.concat([df_sorted, feat_df], axis=1)

        # Within-race relative features (critical for within-race softmax / ranking!)
        for col in ("comb_q_mu", "comb_r_mu", "comb_fast_mu", "car_q_mu", "car_r_mu", "car_q_fast", "car_r_fast", "drv_q_mu", "drv_r_mu"):
            grp_max = out.groupby(["season", "round"])[col].transform("max")
            grp_mean = out.groupby(["season", "round"])[col].transform("mean")
            out[f"{col}_rel_top"] = out[col] - grp_max
            out[f"{col}_rel_mean"] = out[col] - grp_mean
        # Teammate relative driver gap (pre-race!)
        tm_mean = out.groupby(["season", "round", "constructor_lineage"])["drv_q_mu"].transform("mean")
        out["drv_q_vs_teammate"] = 2.0 * (out["drv_q_mu"] - tm_mean)

        return out


def compute_pole_state_features(df_in: pd.DataFrame) -> pd.DataFrame:
    """Strictly pre-race qualifying state-space features (zero leakage by construction).

    Solves two F1-specific qualifying blind spots in standard additive car+driver ratings:
      1. Faster-teammate ceiling (`car_q_peak_mu` / `car_q_peak_fast` / `car_q_peak_phys`):
         A constructor's true 1-lap ceiling is shown by its faster car (~75% max + 25% mean),
         preventing a struggling #2 seat (e.g. Red Bull 2024-2025) from dragging down the #1 car.
      2. Driver-constructor pair state (`pair_q_mu` / `pair_q_fast` / `pair_q_phys`) +
         adaptive fast teammate H2H (`drv_tm_q_fast`, faster alpha for early pairings/rookies) +
         pole/front-row EWMAs & driver-circuit qualifying residual history (`drv_circ_q_hist`).

    Every snapshot for `(season, round)` is recorded STRICTLY BEFORE observing `(season, round)`.
    """
    df = df_in.sort_values(["season", "round", "driver_id"]).reset_index(drop=True)
    n_total = len(df)
    if n_total == 0:
        return df

    seasons_arr = df["season"].to_numpy(dtype=np.int64)
    rounds_arr = df["round"].to_numpy(dtype=np.int64)
    qgap_arr = (
        pd.to_numeric(df["quali_gap_pct"], errors="coerce").to_numpy(dtype=np.float64)
        if "quali_gap_pct" in df.columns
        else np.full(n_total, np.nan, dtype=np.float64)
    )
    grid_arr = df["grid"].to_numpy(dtype=np.float64)
    qpos_raw = (
        pd.to_numeric(df["quali_pos"], errors="coerce").to_numpy(dtype=np.float64)
        if "quali_pos" in df.columns
        else np.full(n_total, np.nan, dtype=np.float64)
    )
    qpos_arr = np.clip(np.where(np.isfinite(qpos_raw), qpos_raw, grid_arr), 1.0, 22.0)

    race_keys = seasons_arr * 1000 + rounds_arr
    change_idx = np.flatnonzero(race_keys[1:] != race_keys[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [n_total]))

    # Compute per-race z_q and phys_q in one vectorized numpy pass (replaces slow groupby-lambdas)
    z_q = np.empty(n_total, dtype=np.float64)
    phys_q = np.empty(n_total, dtype=np.float64)
    for s_idx, e_idx in zip(starts, ends):
        m = e_idx - s_idx
        n_eff = max(m, 2)
        qp = qpos_arr[s_idx:e_idx]
        probit_q = norm.ppf(np.clip((n_eff - qp + 0.625) / (n_eff + 0.25), 0.01, 0.99))

        qg = qgap_arr[s_idx:e_idx]
        valid = qg[np.isfinite(qg)]
        nv = len(valid)
        if nv >= 1:
            sv = np.sort(valid)
            med_q = float(np.median(sv))
            t3_gap = float(np.median(sv[: min(3, nv)])) if nv >= 3 else np.nan
            if nv >= 6:
                q75, q25 = np.quantile(sv, [0.75, 0.25])
                iqr_q = max(float(q75 - q25) / 1.349, 0.35)
            else:
                iqr_q = 0.5
            zq_r = np.clip((med_q - qg) / iqr_q, -3.0, 3.0)
            z_q[s_idx:e_idx] = np.where(np.isfinite(zq_r), zq_r, probit_q)
            if math.isfinite(t3_gap):
                pq_r = np.clip(t3_gap - qg, -3.5, 1.0)
                phys_q[s_idx:e_idx] = np.where(np.isfinite(pq_r), pq_r, probit_q * 0.55 - 0.8)
            else:
                phys_q[s_idx:e_idx] = probit_q * 0.55 - 0.8
        else:
            z_q[s_idx:e_idx] = probit_q
            phys_q[s_idx:e_idx] = probit_q * 0.55 - 0.8

    dids_all = [str(v) for v in df["driver_id"].tolist()]
    cids_all = [str(v) for v in df["constructor_lineage"].tolist()]
    circs_all = [str(v) for v in df["circuit_id"].tolist()]
    comb_q_all = df["comb_q_mu"].to_numpy(dtype=np.float64)
    car_q_all = df["car_q_mu"].to_numpy(dtype=np.float64)
    car_qf_all = df["car_q_fast"].to_numpy(dtype=np.float64)
    drv_q_all = df["drv_q_mu"].to_numpy(dtype=np.float64)
    drv_tm_all = df["drv_q_vs_teammate"].to_numpy(dtype=np.float64)
    car_aff_all = df["car_circ_aff"].to_numpy(dtype=np.float64)
    drv_aff_all = df["drv_circ_aff"].to_numpy(dtype=np.float64)

    pair_q_slow: dict[tuple[str, str], float] = {}
    pair_q_fast: dict[tuple[str, str], float] = {}
    pair_q_phys: dict[tuple[str, str], float] = {}
    pair_starts: dict[tuple[str, str], int] = {}

    car_q_peak_slow: dict[str, float] = {}
    car_q_peak_fast: dict[str, float] = {}
    car_q_peak_phys: dict[str, float] = {}
    car_recent_poles: dict[str, float] = {}
    car_recent_fr: dict[str, float] = {}

    drv_tm_fast: dict[str, float] = {}
    drv_tm_slow: dict[str, float] = {}
    drv_recent_poles: dict[str, float] = {}
    drv_recent_fr: dict[str, float] = {}
    drv_circ_q: dict[tuple[str, str], tuple[float, float]] = {}

    out_cols = (
        "pair_q_mu", "pair_q_fast", "pair_q_phys",
        "car_q_peak_mu", "car_q_peak_fast", "car_q_peak_phys",
        "car_recent_poles", "car_recent_fr",
        "drv_tm_q_fast", "drv_tm_q_slow",
        "drv_recent_poles", "drv_recent_fr",
        "drv_circ_q_hist", "is_reg_reset_early",
        "comb_q_fast_pure", "comb_peak_q",
    )
    bufs = {col: np.empty(n_total, dtype=np.float64) for col in out_cols}
    b_pqs = bufs["pair_q_mu"]
    b_pqf = bufs["pair_q_fast"]
    b_pqp = bufs["pair_q_phys"]
    b_cps = bufs["car_q_peak_mu"]
    b_cpf = bufs["car_q_peak_fast"]
    b_cpp = bufs["car_q_peak_phys"]
    b_crp = bufs["car_recent_poles"]
    b_crf = bufs["car_recent_fr"]
    b_dtf = bufs["drv_tm_q_fast"]
    b_dts = bufs["drv_tm_q_slow"]
    b_drp = bufs["drv_recent_poles"]
    b_drf = bufs["drv_recent_fr"]
    b_dcq = bufs["drv_circ_q_hist"]
    b_reg = bufs["is_reg_reset_early"]
    b_cfp = bufs["comb_q_fast_pure"]
    b_cpk = bufs["comb_peak_q"]

    last_season: int | None = None

    for s_idx, e_idx in zip(starts, ends):
        s_i = int(seasons_arr[s_idx])
        r_i = int(rounds_arr[s_idx])
        if last_season is not None and s_i > last_season:
            reg_mag = MAJOR_REG_RESET_YEARS.get(s_i, 0.0)
            car_keep = 0.68 * (1.0 - reg_mag * 0.82)
            for k in car_q_peak_slow:
                v = car_q_peak_slow[k] * car_keep
                car_q_peak_slow[k] = v
                car_q_peak_fast[k] = v
                car_q_peak_phys[k] *= car_keep
                car_recent_poles[k] *= car_keep
                car_recent_fr[k] *= car_keep
            pk_keep = 0.72 * (1.0 - reg_mag * 0.72)
            for k in pair_q_slow:
                v = pair_q_slow[k] * pk_keep
                pair_q_slow[k] = v
                pair_q_fast[k] = v
                pair_q_phys[k] *= pk_keep
            drv_pole_keep = 0.75 * (1.0 - reg_mag * 0.50)
            for k in drv_tm_fast:
                drv_tm_fast[k] *= 0.90
                drv_tm_slow[k] *= 0.95
                drv_recent_poles[k] *= drv_pole_keep
                drv_recent_fr[k] *= drv_pole_keep
        last_season = s_i
        is_reg_r1 = 1.0 if (MAJOR_REG_RESET_YEARS.get(s_i, 0.0) >= 0.8 and r_i <= 2) else 0.0

        car_rows: dict[str, list[int]] = {}
        # 1. Record strictly pre-race snapshots BEFORE updating with this race!
        for idx in range(s_idx, e_idx):
            did = dids_all[idx]
            cid = cids_all[idx]
            circ = circs_all[idx]
            car_rows.setdefault(cid, []).append(idx)
            pk = (did, cid)
            p_n = pair_starts.get(pk, 0)
            prior_fb = float(comb_q_all[idx])
            alpha_p = p_n / (p_n + 3.0)
            b_pqs[idx] = alpha_p * pair_q_slow.get(pk, prior_fb) + (1.0 - alpha_p) * prior_fb
            b_pqf[idx] = alpha_p * pair_q_fast.get(pk, prior_fb) + (1.0 - alpha_p) * prior_fb
            b_pqp[idx] = pair_q_phys.get(pk, prior_fb * 0.45 - 0.8)

            cq_mu = float(car_q_all[idx])
            cp_s = car_q_peak_slow.get(cid, cq_mu)
            b_cps[idx] = cp_s
            b_cpf[idx] = car_q_peak_fast.get(cid, float(car_qf_all[idx]))
            b_cpp[idx] = car_q_peak_phys.get(cid, cq_mu * 0.45 - 0.8)
            b_crp[idx] = car_recent_poles.get(cid, 0.0)
            b_crf[idx] = car_recent_fr.get(cid, 0.0)

            tm_fb = float(drv_tm_all[idx]) * 0.5
            b_dtf[idx] = drv_tm_fast.get(did, tm_fb)
            b_dts[idx] = drv_tm_slow.get(did, tm_fb)
            b_drp[idx] = drv_recent_poles.get(did, 0.0)
            b_drf[idx] = drv_recent_fr.get(did, 0.0)

            dc_sum, dc_n = drv_circ_q.get((did, circ), (0.0, 0.0))
            b_dcq[idx] = dc_sum / (dc_n + 4.0)
            b_reg[idx] = is_reg_r1
            b_cfp[idx] = float(car_qf_all[idx]) + float(drv_q_all[idx]) + float(car_aff_all[idx]) + float(drv_aff_all[idx])
            b_cpk[idx] = cp_s + drv_tm_fast.get(did, 0.0) * 0.65

        # 2. Update states strictly AFTER race qualifying completes!
        for cid_s, idxs in car_rows.items():
            c_zq = [float(z_q[i]) for i in idxs if math.isfinite(z_q[i])]
            c_pq = [float(phys_q[i]) for i in idxs if math.isfinite(phys_q[i])]
            if c_zq:
                peak_z = 0.75 * max(c_zq) + 0.25 * (sum(c_zq) / len(c_zq))
                peak_p = 0.75 * max(c_pq) + 0.25 * (sum(c_pq) / len(c_pq))
                car_q_peak_slow[cid_s] = 0.72 * car_q_peak_slow.get(cid_s, peak_z) + 0.28 * peak_z
                car_q_peak_fast[cid_s] = 0.42 * car_q_peak_fast.get(cid_s, peak_z) + 0.58 * peak_z
                car_q_peak_phys[cid_s] = 0.68 * car_q_peak_phys.get(cid_s, peak_p) + 0.32 * peak_p
            has_pole = 1.0 if any(qpos_arr[i] <= 1.0 for i in idxs) else 0.0
            has_fr = 1.0 if any(qpos_arr[i] <= 2.0 for i in idxs) else 0.0
            car_recent_poles[cid_s] = 0.80 * car_recent_poles.get(cid_s, 0.0) + 0.20 * has_pole
            car_recent_fr[cid_s] = 0.80 * car_recent_fr.get(cid_s, 0.0) + 0.20 * has_fr

            if len(idxs) == 2:
                i0, i1 = idxs[0], idxs[1]
                d0, d1 = dids_all[i0], dids_all[i1]
                z0, z1 = float(z_q[i0]), float(z_q[i1])
                if math.isfinite(z0) and math.isfinite(z1):
                    diff = z0 - z1
                    if diff < -1.2:
                        diff = -1.2
                    elif diff > 1.2:
                        diff = 1.2
                    n0, n1 = pair_starts.get((d0, cid_s), 0), pair_starts.get((d1, cid_s), 0)
                    a0 = 0.40 if n0 < 12 else 0.26
                    a1 = 0.40 if n1 < 12 else 0.26
                    drv_tm_fast[d0] = (1.0 - a0) * drv_tm_fast.get(d0, 0.0) + a0 * (0.5 * diff)
                    drv_tm_fast[d1] = (1.0 - a1) * drv_tm_fast.get(d1, 0.0) + a1 * (-0.5 * diff)
                    drv_tm_slow[d0] = 0.90 * drv_tm_slow.get(d0, 0.0) + 0.10 * (0.5 * diff)
                    drv_tm_slow[d1] = 0.90 * drv_tm_slow.get(d1, 0.0) + 0.10 * (-0.5 * diff)

        for idx in range(s_idx, e_idx):
            did = dids_all[idx]
            cid_s = cids_all[idx]
            circ = circs_all[idx]
            pk = (did, cid_s)
            zv = float(z_q[idx])
            pv = float(phys_q[idx])
            n_prev = pair_starts.get(pk, 0)
            a_slow = 0.45 if (n_prev < 3 or is_reg_r1 > 0.5) else 0.26
            a_fast = 0.65 if (n_prev < 3 or is_reg_r1 > 0.5) else 0.50
            pair_q_slow[pk] = (1.0 - a_slow) * pair_q_slow.get(pk, zv) + a_slow * zv
            pair_q_fast[pk] = (1.0 - a_fast) * pair_q_fast.get(pk, zv) + a_fast * zv
            pair_q_phys[pk] = (1.0 - a_slow) * pair_q_phys.get(pk, pv) + a_slow * pv
            pair_starts[pk] = n_prev + 1

            qp = float(qpos_arr[idx])
            drv_recent_poles[did] = 0.82 * drv_recent_poles.get(did, 0.0) + (0.18 if qp <= 1.0 else 0.0)
            drv_recent_fr[did] = 0.82 * drv_recent_fr.get(did, 0.0) + (0.18 if qp <= 2.0 else 0.0)
            resid = zv - float(comb_q_all[idx])
            if resid < -1.5:
                resid = -1.5
            elif resid > 1.5:
                resid = 1.5
            s_old, n_old = drv_circ_q.get((did, circ), (0.0, 0.0))
            drv_circ_q[(did, circ)] = (s_old * 0.85 + resid, n_old * 0.85 + 1.0)

    edf = pd.DataFrame(bufs, index=df.index)
    out = pd.concat([df, edf], axis=1)
    for col in ("pair_q_mu", "pair_q_fast", "pair_q_phys", "car_q_peak_mu", "car_q_peak_fast", "comb_peak_q", "comb_q_fast_pure"):
        out[f"{col}_rel_top"] = out[col] - out.groupby(["season", "round"])[col].transform("max")
    return out


def compute_race_peak_state_features(df_in: pd.DataFrame) -> pd.DataFrame:
    """Strictly pre-race faster-teammate race ceiling & driver-constructor pair race states.

    Mirrors ``compute_pole_state_features`` for Sunday race finishing pace (masking mechanical
    DNFs identically to ``F1KalmanEngine``) so an asymmetric #2 seat (e.g. Red Bull 2024-2025)
    cannot drag down the #1 driver's pre-weekend win rating. Every snapshot for
    ``(season, round)`` is recorded STRICTLY BEFORE observing ``(season, round)``.
    """
    df = df_in.sort_values(["season", "round", "driver_id"]).reset_index(drop=True)
    n_total = len(df)
    if n_total == 0:
        return df

    seasons_arr = df["season"].to_numpy(dtype=np.int64)
    rounds_arr = df["round"].to_numpy(dtype=np.int64)
    pos_arr = (
        pd.to_numeric(df["position"], errors="coerce").fillna(20.0).to_numpy(dtype=np.float64)
        if "position" in df.columns
        else np.full(n_total, 20.0, dtype=np.float64)
    )
    pace_mask_arr, _, _, _, _ = _extract_race_hygiene_arrays(df)

    race_keys = seasons_arr * 1000 + rounds_arr
    change_idx = np.flatnonzero(race_keys[1:] != race_keys[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [n_total]))

    z_r = np.full(n_total, np.nan, dtype=np.float64)
    for s_idx, e_idx in zip(starts, ends):
        m = e_idx - s_idx
        if m <= 1:
            continue
        p = np.clip(pos_arr[s_idx:e_idx], 1.0, float(m))
        sc = norm.ppf(np.clip((m - p + 0.625) / (m + 0.25), 0.01, 0.99))
        z_r[s_idx:e_idx] = np.where(~pace_mask_arr[s_idx:e_idx], sc, np.nan)

    dids_all = [str(v) for v in df["driver_id"].tolist()]
    cids_all = [str(v) for v in df["constructor_lineage"].tolist()]
    comb_r_all = df["comb_r_mu"].to_numpy(dtype=np.float64)
    car_r_all = df["car_r_mu"].to_numpy(dtype=np.float64)
    car_rf_all = df["car_r_fast"].to_numpy(dtype=np.float64)

    pair_r_slow: dict[tuple[str, str], float] = {}
    pair_r_fast: dict[tuple[str, str], float] = {}
    pair_r_n: dict[tuple[str, str], int] = {}
    car_r_peak_slow: dict[str, float] = {}
    car_r_peak_fast: dict[str, float] = {}

    b_prs = np.empty(n_total, dtype=np.float64)
    b_prf = np.empty(n_total, dtype=np.float64)
    b_cps = np.empty(n_total, dtype=np.float64)
    b_cpf = np.empty(n_total, dtype=np.float64)
    last_season: int | None = None

    for s_idx, e_idx in zip(starts, ends):
        s_i = int(seasons_arr[s_idx])
        r_i = int(rounds_arr[s_idx])
        if last_season is not None and s_i > last_season:
            reg_mag = MAJOR_REG_RESET_YEARS.get(s_i, 0.0)
            car_keep = 0.68 * (1.0 - reg_mag * 0.82)
            pk_keep = 0.72 * (1.0 - reg_mag * 0.72)
            for k in car_r_peak_slow:
                v = car_r_peak_slow[k] * car_keep
                car_r_peak_slow[k] = v
                car_r_peak_fast[k] = v
            for k in pair_r_slow:
                v = pair_r_slow[k] * pk_keep
                pair_r_slow[k] = v
                pair_r_fast[k] = v
        last_season = s_i
        is_reg_r1 = 1.0 if (MAJOR_REG_RESET_YEARS.get(s_i, 0.0) >= 0.8 and r_i <= 2) else 0.0

        car_rows: dict[str, list[int]] = {}
        # 1. Strictly pre-race snapshots BEFORE updating with this race!
        for idx in range(s_idx, e_idx):
            did = dids_all[idx]
            cid = cids_all[idx]
            car_rows.setdefault(cid, []).append(idx)
            pk = (did, cid)
            p_n = pair_r_n.get(pk, 0)
            fb = float(comb_r_all[idx])
            alpha_p = p_n / (p_n + 3.0)
            b_prs[idx] = alpha_p * pair_r_slow.get(pk, fb) + (1.0 - alpha_p) * fb
            b_prf[idx] = alpha_p * pair_r_fast.get(pk, fb) + (1.0 - alpha_p) * fb
            b_cps[idx] = car_r_peak_slow.get(cid, float(car_r_all[idx]))
            b_cpf[idx] = car_r_peak_fast.get(cid, float(car_rf_all[idx]))

        # 2. Strictly post-race updates
        for cid_s, idxs in car_rows.items():
            vals = [float(z_r[i]) for i in idxs if math.isfinite(z_r[i])]
            if vals:
                peak_z = 0.75 * max(vals) + 0.25 * (sum(vals) / len(vals))
                car_r_peak_slow[cid_s] = 0.72 * car_r_peak_slow.get(cid_s, peak_z) + 0.28 * peak_z
                car_r_peak_fast[cid_s] = 0.42 * car_r_peak_fast.get(cid_s, peak_z) + 0.58 * peak_z

        for idx in range(s_idx, e_idx):
            zv = float(z_r[idx])
            if not math.isfinite(zv):
                continue
            pk = (dids_all[idx], cids_all[idx])
            n_prev = pair_r_n.get(pk, 0)
            a_slow = 0.45 if (n_prev < 3 or is_reg_r1 > 0.5) else 0.26
            a_fast = 0.65 if (n_prev < 3 or is_reg_r1 > 0.5) else 0.50
            pair_r_slow[pk] = (1.0 - a_slow) * pair_r_slow.get(pk, zv) + a_slow * zv
            pair_r_fast[pk] = (1.0 - a_fast) * pair_r_fast.get(pk, zv) + a_fast * zv
            pair_r_n[pk] = n_prev + 1

    edf = pd.DataFrame(
        {
            "pair_r_mu": b_prs,
            "pair_r_fast": b_prf,
            "car_r_peak_mu": b_cps,
            "car_r_peak_fast": b_cpf,
        },
        index=df.index,
    )
    out = pd.concat([df, edf], axis=1)
    for col in ("pair_r_mu", "pair_r_fast", "car_r_peak_mu", "car_r_peak_fast"):
        out[f"{col}_rel_top"] = out[col] - out.groupby(["season", "round"])[col].transform("max")
    return out
