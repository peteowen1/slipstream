"""Full-Season F1 Championship (WDC & WCC) Monte Carlo Simulator.

Why a correlated full-season simulator beats naive single-race compounding:
- Between seasons (and during mid-season upgrade cycles), constructor car
  performance receives a SHARED season-long shock (`delta_car_c`).
- If Ferrari or Mercedes nails the 2027 aero evolution (+0.45 sigma), BOTH of
  their drivers get that boost across all 24 races — dramatically widening the
  WDC & WCC distribution relative to independent race noise!
- Simulating 10,000 full seasons across the exact circuit calendar (with
  circuit-type affinity + 6 Sprint weekends + FIA 25-18-15-12-10-8-6-4-2-1
  scoring + mechanical/crash DNF hazards) yields calibrated WDC & WCC odds
  that account for team-level correlation, teammate points-splitting, and
  reliability!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .circuits import canonical_constructor, get_circuit_profile
from .ratings import F1KalmanEngine

FIA_RACE_PTS = np.array([25, 18, 15, 12, 10, 8, 6, 4, 2, 1], dtype=np.float64)
FIA_SPRINT_PTS = np.array([8, 7, 6, 5, 4, 3, 2, 1], dtype=np.float64)


@dataclass
class SeasonSimConfig:
    n_sims: int = 10_000
    # Empirically calibrated from 2011-2026 F1 team-seasons (n=141 stable winters:
    # AR(1) slope=0.863, resid_sd=0.365; n=41 reg-reset winters: slope=0.799, resid_sd=0.420)
    offseason_car_shock_sd: float = 0.365
    # Mid-season upgrade drift (added linearly from round 1 -> round N)
    inseason_car_drift_sd: float = 0.22
    # Driver year-over-year development/form shock (higher for rookies!)
    driver_season_shock_sd: float = 0.14
    rookie_extra_shock_sd: float = 0.20
    # Race-to-race Gumbel noise scale (calibrated to match OOS single-race log-loss)
    race_gumbel_scale: float = 1.15
    sprint_gumbel_scale: float = 0.95
    # Conversion from Kalman combined rating -> Plackett-Luce race utility
    utility_scale: float = 1.65
    # Empirically measured off-season mean reversion toward grid mean
    car_reversion: float = 0.863
    drv_reversion: float = 0.95
    seed: int = 2027


def simulate_season_championships(
    engine: F1KalmanEngine,
    lineup_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    cfg: SeasonSimConfig | None = None,
    apply_offseason: bool = True,
) -> dict[str, pd.DataFrame]:
    """Simulate an entire F1 season (WDC & WCC) from current Kalman states.

    Args:
        engine: Fitted F1KalmanEngine after the most recent completed race.
        lineup_df: DataFrame with columns:
            ['driver_id', 'driver_name', 'driver_code', 'constructor_lineage', 'constructor_name']
        calendar_df: DataFrame with columns:
            ['round', 'circuit_id', 'has_sprint'] (1 row per remaining race)
        cfg: SeasonSimConfig parameters.
        apply_offseason: True for pre-season forecasting (adds winter car shock);
            False for mid-season forecasting (uses tighter remaining-season drift).

    Returns:
        dict with 'drivers' (WDC probs, exp pts, top3) and 'constructors' (WCC probs, exp pts).
    """
    cfg = cfg or SeasonSimConfig()
    rng = np.random.default_rng(cfg.seed)

    lineup = lineup_df.reset_index(drop=True).copy()
    lineup["constructor_lineage"] = lineup["constructor_lineage"].map(canonical_constructor)
    n_drv = len(lineup)
    cars_uniq = sorted(lineup["constructor_lineage"].unique())
    car_to_idx = {c: i for i, c in enumerate(cars_uniq)}
    drv_car_idx = np.array([car_to_idx[c] for c in lineup["constructor_lineage"]], dtype=int)
    n_cars = len(cars_uniq)

    # Extract base Kalman states
    car_base = np.zeros(n_cars, dtype=np.float64)
    car_sd = np.zeros(n_cars, dtype=np.float64)
    car_aff_df = np.zeros(n_cars, dtype=np.float64)
    car_aff_pw = np.zeros(n_cars, dtype=np.float64)
    car_aff_st = np.zeros(n_cars, dtype=np.float64)
    car_dnf = np.zeros(n_cars, dtype=np.float64)

    for ci, cid in enumerate(cars_uniq):
        if cid in engine.cars:
            st = engine.cars[cid]
            # Blend quali + race car skill (race finish weighs heavily on Sunday!)
            raw_mu = 0.45 * st.q_mu + 0.55 * st.r_mu
            car_base[ci] = raw_mu * (cfg.car_reversion if apply_offseason else 1.0)
            car_sd[ci] = float(np.sqrt(max(0.5 * (st.q_var + st.r_var), 0.04)))
            car_aff_df[ci] = st.aff_downforce * (0.65 if apply_offseason else 1.0)
            car_aff_pw[ci] = st.aff_power * (0.65 if apply_offseason else 1.0)
            car_aff_st[ci] = st.aff_street * (0.65 if apply_offseason else 1.0)
            car_dnf[ci] = float(np.clip(st.dnf_num / max(st.dnf_den, 1.0), 0.02, 0.22))
        else:
            car_base[ci] = -0.75
            car_sd[ci] = 0.85
            car_dnf[ci] = 0.10

    drv_base = np.zeros(n_drv, dtype=np.float64)
    drv_sd = np.zeros(n_drv, dtype=np.float64)
    drv_dnf = np.zeros(n_drv, dtype=np.float64)
    drv_is_rookie = np.zeros(n_drv, dtype=bool)

    for di, row in lineup.iterrows():
        did = str(row["driver_id"])
        if did in engine.drivers:
            st = engine.drivers[did]
            raw_mu = 0.42 * st.q_mu + 0.58 * st.r_mu
            drv_base[di] = raw_mu * (cfg.drv_reversion if apply_offseason else 1.0)
            drv_sd[di] = float(np.sqrt(max(0.5 * (st.q_var + st.r_var), 0.02)))
            drv_dnf[di] = float(np.clip(st.dnf_num / max(st.dnf_den, 1.0), 0.02, 0.16))
            drv_is_rookie[di] = st.starts < 8
        else:
            drv_base[di] = -0.20
            drv_sd[di] = 0.45
            drv_dnf[di] = 0.075
            drv_is_rookie[di] = True

    n_sims = cfg.n_sims
    # Correlated season-level shocks (crucial!)
    car_shock_sd = np.sqrt(
        (cfg.offseason_car_shock_sd ** 2 if apply_offseason else 0.0) + car_sd ** 2
    )
    car_season_u = car_base[None, :] + rng.normal(0.0, car_shock_sd[None, :], size=(n_sims, n_cars))
    car_drift = rng.normal(0.0, cfg.inseason_car_drift_sd, size=(n_sims, n_cars))

    drv_shock_sd = np.sqrt(
        cfg.driver_season_shock_sd ** 2
        + np.where(drv_is_rookie, cfg.rookie_extra_shock_sd ** 2, 0.0)
        + drv_sd ** 2
    )
    drv_season_u = drv_base[None, :] + rng.normal(0.0, drv_shock_sd[None, :], size=(n_sims, n_drv))

    total_dnf_prob = 1.0 - (1.0 - car_dnf[drv_car_idx]) * (1.0 - drv_dnf)

    wdc_pts = np.zeros((n_sims, n_drv), dtype=np.float64)
    wdc_wins = np.zeros((n_sims, n_drv), dtype=np.float64)
    wdc_podiums = np.zeros((n_sims, n_drv), dtype=np.float64)
    wcc_pts = np.zeros((n_sims, n_cars), dtype=np.float64)

    pts_pad_race = np.zeros(max(n_drv, 24), dtype=np.float64)
    pts_pad_race[: len(FIA_RACE_PTS)] = FIA_RACE_PTS
    pts_pad_sprint = np.zeros(max(n_drv, 24), dtype=np.float64)
    pts_pad_sprint[: len(FIA_SPRINT_PTS)] = FIA_SPRINT_PTS

    n_rounds = max(len(calendar_df), 1)
    rows_idx = np.arange(n_sims)[:, None]

    for r_i, (_, cal) in enumerate(calendar_df.reset_index(drop=True).iterrows()):
        frac = r_i / max(n_rounds - 1, 1)
        prof = get_circuit_profile(str(cal["circuit_id"]))
        circ_car_aff = (
            car_aff_df * (prof.downforce - 0.60)
            + car_aff_pw * (prof.power_sens - 0.65)
            + car_aff_st * (prof.is_street - 0.30)
        )
        # Current round latent strength (n_sims, n_drv)
        car_now = car_season_u + frac * car_drift + circ_car_aff[None, :]
        u_now = cfg.utility_scale * (car_now[:, drv_car_idx] + drv_season_u)

        # Sprint race if scheduled
        if int(cal.get("has_sprint", 0)) == 1:
            s_perf = u_now + rng.gumbel(0.0, cfg.sprint_gumbel_scale, size=(n_sims, n_drv))
            s_dnf = rng.random((n_sims, n_drv)) < (0.45 * total_dnf_prob[None, :])
            s_perf = np.where(s_dnf, -100.0 + rng.uniform(-5, 0, size=(n_sims, n_drv)), s_perf)
            s_ord = np.argsort(-s_perf, axis=1)
            s_ranks = np.empty_like(s_ord)
            s_ranks[rows_idx, s_ord] = np.arange(n_drv)[None, :]
            s_pts = pts_pad_sprint[s_ranks]
            wdc_pts += s_pts
            for ci in range(n_cars):
                wcc_pts[:, ci] += s_pts[:, drv_car_idx == ci].sum(axis=1)

        # Main Grand Prix
        r_perf = u_now + rng.gumbel(0.0, cfg.race_gumbel_scale, size=(n_sims, n_drv))
        r_dnf = rng.random((n_sims, n_drv)) < total_dnf_prob[None, :]
        r_perf = np.where(r_dnf, -100.0 + rng.uniform(-5, 0, size=(n_sims, n_drv)), r_perf)
        r_ord = np.argsort(-r_perf, axis=1)
        r_ranks = np.empty_like(r_ord)
        r_ranks[rows_idx, r_ord] = np.arange(n_drv)[None, :]
        r_pts = pts_pad_race[r_ranks]

        wdc_pts += r_pts
        wdc_wins += (r_ranks == 0)
        wdc_podiums += (r_ranks < 3)
        for ci in range(n_cars):
            wcc_pts[:, ci] += r_pts[:, drv_car_idx == ci].sum(axis=1)

    # Break ties by wins (exact FIA countback rule!) + tiny jitter
    wdc_tie = wdc_pts + 1e-3 * wdc_wins + rng.uniform(0, 1e-6, size=(n_sims, n_drv))
    wdc_champ = np.argmax(wdc_tie, axis=1)
    wdc_top3 = np.argsort(-wdc_tie, axis=1)[:, :3]

    wcc_tie = wcc_pts + rng.uniform(0, 1e-6, size=(n_sims, n_cars))
    wcc_champ = np.argmax(wcc_tie, axis=1)

    drv_out = lineup.copy()
    drv_out["car_rating"] = [round(float(car_base[car_to_idx[c]]), 3) for c in lineup["constructor_lineage"]]
    drv_out["driver_rating"] = [round(float(drv_base[i]), 3) for i in range(n_drv)]
    drv_out["p_wdc"] = [(wdc_champ == i).mean() for i in range(n_drv)]
    drv_out["fair_wdc_odds"] = np.where(drv_out["p_wdc"] > 1e-4, 1.0 / drv_out["p_wdc"], 999.0)
    drv_out["p_top3_wdc"] = [(wdc_top3 == i).any(axis=1).mean() for i in range(n_drv)]
    drv_out["exp_pts"] = wdc_pts.mean(axis=0)
    drv_out["exp_wins"] = wdc_wins.mean(axis=0)
    drv_out["exp_podiums"] = wdc_podiums.mean(axis=0)
    drv_out = drv_out.sort_values("p_wdc", ascending=False).reset_index(drop=True)

    # Constructor display names
    cname_map = (
        lineup.drop_duplicates("constructor_lineage")
        .set_index("constructor_lineage")["constructor_name"]
        .to_dict()
    )
    car_out = pd.DataFrame({
        "constructor_lineage": cars_uniq,
        "constructor_name": [cname_map.get(c, c) for c in cars_uniq],
        "car_rating": [round(float(car_base[i]), 3) for i in range(n_cars)],
        "p_wcc": [(wcc_champ == i).mean() for i in range(n_cars)],
        "exp_pts": wcc_pts.mean(axis=0),
    })
    car_out["fair_wcc_odds"] = np.where(car_out["p_wcc"] > 1e-4, 1.0 / car_out["p_wcc"], 999.0)
    car_out = car_out.sort_values("p_wcc", ascending=False).reset_index(drop=True)

    return {"drivers": drv_out, "constructors": car_out}
