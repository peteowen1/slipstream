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
import math
from typing import Any

import numpy as np
import pandas as pd

from .circuits import MAJOR_REG_RESET_YEARS, canonical_constructor, get_circuit_profile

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
    # Circuit affinity shrinkage
    affinity_lr: float = 0.14
    affinity_decay: float = 0.96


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
    # Circuit-axis affinities (downforce, power, street, wet)
    aff_downforce: float = 0.0
    aff_power: float = 0.0
    aff_street: float = 0.0
    aff_wet: float = 0.0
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


def _parse_date_to_epoch_days(val: Any) -> float:
    """Parse ISO date string / Timestamp to days since 1970-01-01, or NaN."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    s = str(val).strip()
    if not s or s.lower() == "nan" or s.lower() == "nat":
        return np.nan
    ts = pd.to_datetime(s, errors="coerce")
    if pd.isna(ts):
        return np.nan
    return float((ts - pd.Timestamp("1970-01-01")).days)


def _approx_race_days(season: int, rnd: int) -> int:
    """Deterministic fallback calendar date (days since 1970-01-01) when race_date is absent."""
    base = pd.Timestamp(year=int(season), month=3, day=15)
    return int((base - pd.Timestamp("1970-01-01")).days) + (max(1, int(rnd)) - 1) * 14


def _normalize_race_finish_score(df_race: pd.DataFrame) -> pd.Series:
    """Convert race finish positions into a z-like continuous score centered at 0.

    Uses normal-quantile (probit / Blom) transform of finishing rank so P1 vs P2
    is weighted much more heavily than P14 vs P15 (critical for podium/win
    accuracy!). Mechanical DNFs are returned as NaN so they don't corrupt car
    or driver pace ratings (they update the mechanical DNF hazard instead!).
    """
    from scipy.stats import norm

    n = len(df_race)
    if n <= 1:
        return pd.Series(0.0, index=df_race.index)
    pos = df_race["position"].astype(float).clip(1, n)
    # Probit rank: P1 -> highest positive score, Pn -> negative
    u = (n - pos + 0.625) / (n + 0.25)
    score = pd.Series(norm.ppf(u.clip(0.01, 0.99)), index=df_race.index)
    # Mask mechanical DNFs from pace score (they aren't slow, the engine blew!)
    score = score.where(df_race["is_mech_dnf"] == 0, np.nan)
    return score


def _normalize_quali_pace_score(df_race: pd.DataFrame) -> pd.Series:
    """Convert quali_gap_pct into a higher-is-better centered pace score.

    Centered by field median so a wet/red-flagged session with wider absolute
    gaps doesn't inject a level shift into the whole grid (citiusverse rule!).
    """
    gap = pd.to_numeric(df_race.get("quali_gap_pct"), errors="coerce")
    if gap.notna().sum() >= 6:
        med = float(gap.median())
        iqr = float(gap.quantile(0.75) - gap.quantile(0.25))
        scale = max(iqr / 1.349, 0.35)
        # Positive = faster than field median; clip extreme wet/mechanical Q1 outliers
        score = ((med - gap) / scale).clip(-3.0, 3.0)
        return score
    # Fallback to quali_pos probit if lap times unavailable
    from scipy.stats import norm

    qpos = pd.to_numeric(df_race.get("quali_pos"), errors="coerce").fillna(df_race["grid"])
    n = len(df_race)
    qpos = qpos.where(qpos > 0, n).clip(1, n)
    u = (n - qpos + 0.625) / (n + 0.25)
    return pd.Series(norm.ppf(u.clip(0.01, 0.99)), index=df_race.index)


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

        for c in self.cars.values():
            c.q_mu *= car_shrink
            c.r_mu *= car_shrink
            c.q_fast = c.q_mu
            c.r_fast = c.r_mu
            c.q_var = min(c.q_var + car_q, 1.40)
            c.r_var = min(c.r_var + car_q, 1.40)
            c.aff_downforce *= 0.65
            c.aff_power *= 0.65
            c.aff_street *= 0.65
            c.season_pts = 0.0
            c.season_starts = 0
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
        car_circ_aff = (
            c.aff_downforce * (prof.downforce - 0.60)
            + c.aff_power * (prof.power_sens - 0.65)
            + c.aff_street * (prof.is_street - 0.30)
        )
        drv_circ_aff = (
            d.aff_street * (prof.is_street - 0.30)
            + d.aff_wet * float(is_wet)
        )
        age = float(raw_age) if np.isfinite(raw_age) else F1_AGE_CURVE_PEAK
        # Empirical F1 driver age curve: peak = 27.0
        age_peak_dev = abs(age - F1_AGE_CURVE_PEAK)

        comb_q = c.q_mu + d.q_mu + car_circ_aff + drv_circ_aff
        comb_r = c.r_mu + d.r_mu + 0.7 * car_circ_aff + drv_circ_aff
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
            race_days = int(rd_val) if np.isfinite(rd_val) else _approx_race_days(season, rnd)
        circuit_id = str(df_race["circuit_id"].iloc[0])
        prof = get_circuit_profile(circuit_id)

        q_scores = _normalize_quali_pace_score(df_race)
        r_scores = _normalize_race_finish_score(df_race)

        # Ensure entities exist & pre-race transition has run if update_race called directly
        active_cars: set[str] = set()
        active_drvs: set[str] = set()
        for _, row in df_race.iterrows():
            cid = canonical_constructor(row["constructor_lineage"])
            did = str(row["driver_id"])
            self._get_car(cid, season)
            d = self._get_driver(did, season, dob=str(row.get("driver_dob", "")))
            raw_age = self._compute_driver_age(d, season, race_days=race_days)
            self._apply_driver_pre_race_transition(d, season=season, race_days=race_days, age=raw_age)
            active_cars.add(cid)
            active_drvs.add(did)

        self._apply_race_process_noise(active_cars, active_drvs)

        # Step A: Detect constructor-wide upgrade shock (both teammates beat prior in same direction!)
        by_car_q_innov: dict[str, list[float]] = {}
        for idx, row in df_race.iterrows():
            cid = canonical_constructor(row["constructor_lineage"])
            did = str(row["driver_id"])
            c = self.cars[cid]
            d = self.drivers[did]
            qy = q_scores.loc[idx]
            if not np.isnan(qy):
                pred = c.q_mu + d.q_mu
                sd = np.sqrt(c.q_var + d.q_var + self.cfg.r_quali_obs)
                by_car_q_innov.setdefault(cid, []).append((qy - pred) / sd)

        for cid, zs in by_car_q_innov.items():
            if len(zs) >= 2 and np.sign(zs[0]) == np.sign(zs[1]):
                mean_abs_z = abs(float(np.mean(zs)))
                if mean_abs_z > self.cfg.adaptive_z_thresh:
                    boost = self.cfg.adaptive_q_scale * (mean_abs_z - self.cfg.adaptive_z_thresh)
                    self.cars[cid].q_var = min(self.cars[cid].q_var + boost, 1.40)
                    self.cars[cid].r_var = min(self.cars[cid].r_var + boost, 1.40)

        # Step B: Joint Kalman update for Qualifying Pace & Race Pace
        for idx, row in df_race.iterrows():
            cid = canonical_constructor(row["constructor_lineage"])
            did = str(row["driver_id"])
            c = self.cars[cid]
            d = self.drivers[did]

            qy = q_scores.loc[idx]
            if not np.isnan(qy):
                innov_q = qy - (c.q_mu + d.q_mu)
                s_q = c.q_var + d.q_var + self.cfg.r_quali_obs
                k_car = c.q_var / s_q
                k_drv = d.q_var / s_q
                c.q_mu += k_car * innov_q
                d.q_mu += k_drv * innov_q
                if self.cfg.use_m7b_shrinkage:
                    d.q_raw += k_drv * innov_q
                c.q_var = max(0.025, c.q_var * (1.0 - k_car))
                d.q_var = max(0.012, d.q_var * (1.0 - k_drv))
                # Fast horizon EWMA for momentum
                c.q_fast = (1.0 - self.cfg.fast_alpha_car) * c.q_fast + self.cfg.fast_alpha_car * (qy - d.q_mu)
                d.q_fast = (1.0 - self.cfg.fast_alpha_drv) * d.q_fast + self.cfg.fast_alpha_drv * (qy - c.q_mu)
                # Circuit-axis constructor affinity update (bounded & shrunk)
                lr = self.cfg.affinity_lr
                c.aff_downforce = float(np.clip(c.aff_downforce * self.cfg.affinity_decay + lr * innov_q * (prof.downforce - 0.60), -0.6, 0.6))
                c.aff_power = float(np.clip(c.aff_power * self.cfg.affinity_decay + lr * innov_q * (prof.power_sens - 0.65), -0.6, 0.6))
                c.aff_street = float(np.clip(c.aff_street * self.cfg.affinity_decay + lr * innov_q * (prof.is_street - 0.30), -0.6, 0.6))
                d.aff_street = float(np.clip(d.aff_street * 0.98 + 0.08 * innov_q * (prof.is_street - 0.30), -0.4, 0.4))

            ry = r_scores.loc[idx]
            if not np.isnan(ry):
                innov_r = ry - (c.r_mu + d.r_mu)
                s_r = c.r_var + d.r_var + self.cfg.r_race_obs
                k_car_r = c.r_var / s_r
                k_drv_r = d.r_var / s_r
                c.r_mu += k_car_r * innov_r
                d.r_mu += k_drv_r * innov_r
                if self.cfg.use_m7b_shrinkage:
                    d.r_raw += k_drv_r * innov_r
                c.r_var = max(0.030, c.r_var * (1.0 - k_car_r))
                d.r_var = max(0.015, d.r_var * (1.0 - k_drv_r))
                c.r_fast = (1.0 - self.cfg.fast_alpha_car) * c.r_fast + self.cfg.fast_alpha_car * (ry - d.r_mu)
                d.r_fast = (1.0 - self.cfg.fast_alpha_drv) * d.r_fast + self.cfg.fast_alpha_drv * (ry - c.r_mu)
                # Driver wet-weather skill & racecraft delta (race minus quali)
                if not np.isnan(qy):
                    rc_delta = float(np.clip(ry - qy, -2.5, 2.5))
                    d.racecraft_mu = 0.88 * d.racecraft_mu + 0.12 * rc_delta
                if is_wet > 0.2:
                    d.aff_wet = float(np.clip(d.aff_wet * 0.96 + 0.14 * innov_r * float(is_wet), -0.5, 0.5))

            # DNF hazard updates (mechanical -> constructor, crash -> driver)
            c.dnf_num += float(row.get("is_mech_dnf", 0))
            c.dnf_den += 1.0
            is_crash = 1.0 if (int(row.get("is_dnf", 0)) == 1 and int(row.get("is_mech_dnf", 0)) == 0) else 0.0
            d.dnf_num += is_crash
            d.dnf_den += 1.0

            # Counts, points & recent win/podium EWMAs
            pos = int(row.get("position", 20))
            pts = float(row.get("points", 0.0))
            d.starts += 1
            d.w_eff += 1.0
            d.season_starts += 1
            d.season_pts += pts
            c.starts += 1
            c.season_starts += 1
            c.season_pts += pts
            d.recent_wins = 0.85 * d.recent_wins + 0.15 * (1.0 if pos == 1 else 0.0)
            d.recent_podiums = 0.85 * d.recent_podiums + 0.15 * (1.0 if pos <= 3 else 0.0)
            c.last_season = season
            d.last_season = season
            d.last_race_days = race_days
            d.layoff_seasons_applied = 0
            cur_age = self._compute_driver_age(d, season, race_days=race_days)
            if np.isfinite(cur_age):
                d.last_age = cur_age

        # Step C: Explicit Teammate H2H Quali + Race Update (car cancels out identically!)
        for cid, grp in df_race.groupby("constructor_lineage"):
            if len(grp) != 2:
                continue
            i0, i1 = grp.index[0], grp.index[1]
            d0 = self.drivers[str(grp.loc[i0, "driver_id"])]
            d1 = self.drivers[str(grp.loc[i1, "driver_id"])]
            # Quali teammate H2H (clipped to [-1.8, 1.8] so one Q1 red flag / crash doesn't distort driver skill!)
            q0, q1 = q_scores.loc[i0], q_scores.loc[i1]
            if not np.isnan(q0) and not np.isnan(q1):
                diff_obs = float(np.clip(q0 - q1, -1.8, 1.8))
                innov = diff_obs - (d0.q_mu - d1.q_mu)
                s_h2h = d0.q_var + d1.q_var + self.cfg.r_teammate_obs
                k0 = d0.q_var / s_h2h
                k1 = d1.q_var / s_h2h
                d0.q_mu += 0.45 * k0 * innov
                d1.q_mu -= 0.45 * k1 * innov
                if self.cfg.use_m7b_shrinkage:
                    d0.q_raw += 0.45 * k0 * innov
                    d1.q_raw -= 0.45 * k1 * innov
                d0.q_var = max(0.012, d0.q_var * (1.0 - 0.35 * k0))
                d1.q_var = max(0.012, d1.q_var * (1.0 - 0.35 * k1))
            # Race teammate H2H (only when BOTH cars finish cleanly — mechanical DNFs already NaN!)
            r0, r1 = r_scores.loc[i0], r_scores.loc[i1]
            if not np.isnan(r0) and not np.isnan(r1):
                diff_r = float(np.clip(r0 - r1, -2.0, 2.0))
                innov_r = diff_r - (d0.r_mu - d1.r_mu)
                s_h2h_r = d0.r_var + d1.r_var + 0.35
                kr0 = d0.r_var / s_h2h_r
                kr1 = d1.r_var / s_h2h_r
                d0.r_mu += 0.45 * kr0 * innov_r
                d1.r_mu -= 0.45 * kr1 * innov_r
                if self.cfg.use_m7b_shrinkage:
                    d0.r_raw += 0.45 * kr0 * innov_r
                    d1.r_raw -= 0.45 * kr1 * innov_r
                d0.r_var = max(0.015, d0.r_var * (1.0 - 0.30 * kr0))
                d1.r_var = max(0.015, d1.r_var * (1.0 - 0.30 * kr1))

        # Step D: Soft zero-center ONLY constructor ratings (keeps car+driver identifiable)
        if active_cars:
            mean_cq = float(np.mean([self.cars[c].q_mu for c in active_cars]))
            mean_cr = float(np.mean([self.cars[c].r_mu for c in active_cars]))
            for cid in active_cars:
                self.cars[cid].q_mu -= 0.30 * mean_cq
                self.cars[cid].r_mu -= 0.30 * mean_cr
        if active_drvs:
            mean_dq = float(np.mean([self.drivers[d].q_mu for d in active_drvs]))
            mean_dr = float(np.mean([self.drivers[d].r_mu for d in active_drvs]))
            for did in active_drvs:
                self.drivers[did].q_mu -= 0.15 * mean_dq
                self.drivers[did].r_mu -= 0.15 * mean_dr
                if self.cfg.use_m7b_shrinkage:
                    self.drivers[did].q_raw -= 0.15 * mean_dq
                    self.drivers[did].r_raw -= 0.15 * mean_dr

    def run_history(
        self,
        df: pd.DataFrame,
        weather_by_race: dict[tuple[int, int], float] | None = None,
    ) -> pd.DataFrame:
        """Replay chronological F1 history and attach strictly pre-race Kalman features."""
        weather_by_race = weather_by_race or {}
        df_sorted = df.sort_values(["season", "round", "grid", "driver_id"]).reset_index(drop=True)
        feat_rows: list[dict[str, Any]] = []

        for (season, rnd), grp in df_sorted.groupby(["season", "round"], sort=True):
            season_i, rnd_i = int(season), int(rnd)
            if self.current_season is not None and season_i > self.current_season:
                self._apply_offseason_transition(season_i)
            self.current_season = season_i

            is_wet = float(weather_by_race.get((season_i, rnd_i), 0.0))
            rd_val = _parse_date_to_epoch_days(grp["race_date"].iloc[0]) if "race_date" in grp.columns else np.nan
            race_days = int(rd_val) if np.isfinite(rd_val) else _approx_race_days(season_i, rnd_i)
            # 1. Record strictly pre-race features BEFORE updating with this race!
            for idx, row in grp.iterrows():
                snap = self.snapshot_entry(
                    driver_id=str(row["driver_id"]),
                    constructor_id=str(row["constructor_lineage"]),
                    circuit_id=str(row["circuit_id"]),
                    season=season_i,
                    is_wet=is_wet,
                    dob=str(row.get("driver_dob", "")),
                    race_days=race_days,
                )
                snap["_row_idx"] = idx
                snap["is_wet"] = is_wet
                feat_rows.append(snap)

            # 2. Update ratings with the completed race
            self.update_race(grp, is_wet=is_wet, race_days=race_days)

        feat_df = pd.DataFrame(feat_rows).set_index("_row_idx").sort_index()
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
    from scipy.stats import norm

    df = df_in.sort_values(["season", "round", "driver_id"]).reset_index(drop=True)
    qgap = pd.to_numeric(df.get("quali_gap_pct"), errors="coerce")
    qpos = pd.to_numeric(df.get("quali_pos"), errors="coerce").fillna(df["grid"]).clip(1, 22)
    t3_gap = df.groupby(["season", "round"])["quali_gap_pct"].transform(
        lambda s: s.dropna().nsmallest(min(3, int(s.notna().sum()))).median() if s.notna().sum() >= 3 else np.nan
    )
    n_race = df.groupby(["season", "round"])["driver_id"].transform("count").clip(lower=2)
    probit_q = pd.Series(
        norm.ppf(((n_race - qpos + 0.625) / (n_race + 0.25)).clip(0.01, 0.99)),
        index=df.index,
    )
    med_q = df.groupby(["season", "round"])["quali_gap_pct"].transform("median")
    iqr_q = df.groupby(["season", "round"])["quali_gap_pct"].transform(
        lambda s: max(float(s.quantile(0.75) - s.quantile(0.25)) / 1.349, 0.35) if s.notna().sum() >= 6 else 0.5
    )
    z_q = ((med_q - qgap) / iqr_q).clip(-3.0, 3.0).fillna(probit_q)
    phys_q = (t3_gap - qgap).clip(-3.5, 1.0).fillna(probit_q * 0.55 - 0.8)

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

    last_season: int | None = None
    extra_rows: list[dict[str, Any]] = []

    for (season, rnd), grp in df.groupby(["season", "round"], sort=True):
        s_i, r_i = int(season), int(rnd)
        if last_season is not None and s_i > last_season:
            reg_mag = MAJOR_REG_RESET_YEARS.get(s_i, 0.0)
            car_keep = 0.68 * (1.0 - reg_mag * 0.82)
            for k in list(car_q_peak_slow):
                car_q_peak_slow[k] *= car_keep
                car_q_peak_fast[k] = car_q_peak_slow[k]
                car_q_peak_phys[k] *= car_keep
                car_recent_poles[k] *= car_keep
                car_recent_fr[k] *= car_keep
            for k in list(pair_q_slow):
                pk_keep = 0.72 * (1.0 - reg_mag * 0.72)
                pair_q_slow[k] *= pk_keep
                pair_q_fast[k] = pair_q_slow[k]
                pair_q_phys[k] *= pk_keep
            for k in list(drv_tm_fast):
                drv_tm_fast[k] *= 0.90
                drv_tm_slow[k] *= 0.95
                drv_recent_poles[k] *= 0.75 * (1.0 - reg_mag * 0.50)
                drv_recent_fr[k] *= 0.75 * (1.0 - reg_mag * 0.50)
        last_season = s_i
        is_reg_r1 = 1.0 if (MAJOR_REG_RESET_YEARS.get(s_i, 0.0) >= 0.8 and r_i <= 2) else 0.0

        # 1. Record strictly pre-race snapshots BEFORE updating with this race!
        for idx, row in grp.iterrows():
            did = str(row["driver_id"])
            cid = str(row["constructor_lineage"])
            circ = str(row["circuit_id"])
            pk = (did, cid)
            p_n = pair_starts.get(pk, 0)
            prior_fb = float(row["comb_q_mu"])
            alpha_p = p_n / (p_n + 3.0)
            pq_s = alpha_p * pair_q_slow.get(pk, prior_fb) + (1.0 - alpha_p) * prior_fb
            pq_f = alpha_p * pair_q_fast.get(pk, prior_fb) + (1.0 - alpha_p) * prior_fb
            pq_p = pair_q_phys.get(pk, prior_fb * 0.45 - 0.8)

            cp_s = car_q_peak_slow.get(cid, float(row["car_q_mu"]))
            cp_f = car_q_peak_fast.get(cid, float(row["car_q_fast"]))
            cp_p = car_q_peak_phys.get(cid, float(row["car_q_mu"]) * 0.45 - 0.8)

            dc_sum, dc_n = drv_circ_q.get((did, circ), (0.0, 0.0))
            dc_aff = dc_sum / (dc_n + 4.0)

            extra_rows.append({
                "_idx": idx,
                "pair_q_mu": pq_s,
                "pair_q_fast": pq_f,
                "pair_q_phys": pq_p,
                "car_q_peak_mu": cp_s,
                "car_q_peak_fast": cp_f,
                "car_q_peak_phys": cp_p,
                "car_recent_poles": car_recent_poles.get(cid, 0.0),
                "car_recent_fr": car_recent_fr.get(cid, 0.0),
                "drv_tm_q_fast": drv_tm_fast.get(did, float(row["drv_q_vs_teammate"]) * 0.5),
                "drv_tm_q_slow": drv_tm_slow.get(did, float(row["drv_q_vs_teammate"]) * 0.5),
                "drv_recent_poles": drv_recent_poles.get(did, 0.0),
                "drv_recent_fr": drv_recent_fr.get(did, 0.0),
                "drv_circ_q_hist": dc_aff,
                "is_reg_reset_early": is_reg_r1,
                "comb_q_fast_pure": float(row["car_q_fast"]) + float(row["drv_q_mu"]) + float(row["car_circ_aff"]) + float(row["drv_circ_aff"]),
                "comb_peak_q": cp_s + drv_tm_fast.get(did, 0.0) * 0.65,
            })

        # 2. Update states strictly AFTER race qualifying completes!
        for cid, cgrp in grp.groupby("constructor_lineage"):
            cid_s = str(cid)
            c_zq = z_q.loc[cgrp.index].dropna()
            c_pq = phys_q.loc[cgrp.index].dropna()
            if not c_zq.empty:
                peak_z = 0.75 * float(c_zq.max()) + 0.25 * float(c_zq.mean())
                peak_p = 0.75 * float(c_pq.max()) + 0.25 * float(c_pq.mean())
                car_q_peak_slow[cid_s] = 0.72 * car_q_peak_slow.get(cid_s, peak_z) + 0.28 * peak_z
                car_q_peak_fast[cid_s] = 0.42 * car_q_peak_fast.get(cid_s, peak_z) + 0.58 * peak_z
                car_q_peak_phys[cid_s] = 0.68 * car_q_peak_phys.get(cid_s, peak_p) + 0.32 * peak_p
            has_pole = 1.0 if (qpos.loc[cgrp.index] <= 1.0).any() else 0.0
            has_fr = 1.0 if (qpos.loc[cgrp.index] <= 2.0).any() else 0.0
            car_recent_poles[cid_s] = 0.80 * car_recent_poles.get(cid_s, 0.0) + 0.20 * has_pole
            car_recent_fr[cid_s] = 0.80 * car_recent_fr.get(cid_s, 0.0) + 0.20 * has_fr

            if len(cgrp) == 2:
                i0, i1 = cgrp.index[0], cgrp.index[1]
                d0, d1 = str(cgrp.loc[i0, "driver_id"]), str(cgrp.loc[i1, "driver_id"])
                z0, z1 = z_q.loc[i0], z_q.loc[i1]
                if pd.notna(z0) and pd.notna(z1):
                    diff = float(np.clip(z0 - z1, -1.2, 1.2))
                    n0, n1 = pair_starts.get((d0, cid_s), 0), pair_starts.get((d1, cid_s), 0)
                    a0 = 0.40 if n0 < 12 else 0.26
                    a1 = 0.40 if n1 < 12 else 0.26
                    drv_tm_fast[d0] = (1.0 - a0) * drv_tm_fast.get(d0, 0.0) + a0 * (0.5 * diff)
                    drv_tm_fast[d1] = (1.0 - a1) * drv_tm_fast.get(d1, 0.0) + a1 * (-0.5 * diff)
                    drv_tm_slow[d0] = 0.90 * drv_tm_slow.get(d0, 0.0) + 0.10 * (0.5 * diff)
                    drv_tm_slow[d1] = 0.90 * drv_tm_slow.get(d1, 0.0) + 0.10 * (-0.5 * diff)

        for idx, row in grp.iterrows():
            did = str(row["driver_id"])
            cid_s = str(row["constructor_lineage"])
            circ = str(row["circuit_id"])
            pk = (did, cid_s)
            zv = float(z_q.loc[idx])
            pv = float(phys_q.loc[idx])
            n_prev = pair_starts.get(pk, 0)
            a_slow = 0.45 if (n_prev < 3 or is_reg_r1 > 0.5) else 0.26
            a_fast = 0.65 if (n_prev < 3 or is_reg_r1 > 0.5) else 0.50
            pair_q_slow[pk] = (1.0 - a_slow) * pair_q_slow.get(pk, zv) + a_slow * zv
            pair_q_fast[pk] = (1.0 - a_fast) * pair_q_fast.get(pk, zv) + a_fast * zv
            pair_q_phys[pk] = (1.0 - a_slow) * pair_q_phys.get(pk, pv) + a_slow * pv
            pair_starts[pk] = n_prev + 1

            qp = float(qpos.loc[idx])
            drv_recent_poles[did] = 0.82 * drv_recent_poles.get(did, 0.0) + 0.18 * (1.0 if qp <= 1.0 else 0.0)
            drv_recent_fr[did] = 0.82 * drv_recent_fr.get(did, 0.0) + 0.18 * (1.0 if qp <= 2.0 else 0.0)
            resid = float(np.clip(zv - float(row["comb_q_mu"]), -1.5, 1.5))
            s_old, n_old = drv_circ_q.get((did, circ), (0.0, 0.0))
            drv_circ_q[(did, circ)] = (s_old * 0.85 + resid, n_old * 0.85 + 1.0)

    edf = pd.DataFrame(extra_rows).set_index("_idx").sort_index()
    out = pd.concat([df, edf], axis=1)
    for col in ("pair_q_mu", "pair_q_fast", "pair_q_phys", "car_q_peak_mu", "car_q_peak_fast", "comb_peak_q", "comb_q_fast_pure"):
        out[f"{col}_rel_top"] = out[col] - out.groupby(["season", "round"])[col].transform("max")
    return out
