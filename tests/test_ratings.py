"""Unit tests for F1KalmanEngine: zero-leakage, driver-constructor separation, reg-reset Q."""

import numpy as np
import pandas as pd

from slipstream.circuits import canonical_constructor, classify_dnf_status
from slipstream.ratings import F1KalmanEngine


def _make_synthetic_season(season: int = 2024, n_rounds: int = 6) -> pd.DataFrame:
    rows = []
    grid_spec = [
        ("verstappen", "red_bull", 0.00, 1),
        ("perez",      "red_bull", 0.45, 4),
        ("norris",     "mclaren",  0.15, 2),
        ("piastri",    "mclaren",  0.30, 3),
        ("leclerc",    "ferrari",  0.50, 5),
        ("sainz",      "ferrari",  0.65, 6),
        ("albon",      "williams", 1.30, 12),
        ("sargeant",   "williams", 2.10, 19),
    ]
    for rnd in range(1, n_rounds + 1):
        for idx, (did, cid, qgap, pos) in enumerate(grid_spec, 1):
            rows.append({
                "season": season,
                "round": rnd,
                "circuit_id": "silverstone" if rnd % 2 else "monaco",
                "driver_id": did,
                "driver_dob": "1997-09-30",
                "constructor_lineage": cid,
                "grid": idx,
                "quali_pos": idx,
                "quali_gap_pct": qgap,
                "position": pos,
                "points": max(0.0, 26.0 - 3.0 * pos),
                "is_dnf": 0,
                "is_mech_dnf": 0,
            })
    return pd.DataFrame(rows)


def test_kalman_zero_leakage_and_teammate_identification():
    df = _make_synthetic_season(2024, n_rounds=6)
    eng = F1KalmanEngine()
    out = eng.run_history(df)

    # Round 1 must be strictly prior (no leakage from Round 1 results!)
    r1 = out[out["round"] == 1]
    assert np.allclose(r1["car_q_mu"].to_numpy(), r1["car_q_mu"].iloc[0])

    # After 6 rounds, Red Bull > McLaren > Ferrari > Williams
    assert eng.cars["red_bull"].q_mu > eng.cars["ferrari"].q_mu > eng.cars["williams"].q_mu

    # Teammate H2H cleanly separates Albon > Sargeant even inside the slowest car!
    assert eng.drivers["albon"].q_mu > eng.drivers["sargeant"].q_mu + 0.20
    assert eng.drivers["verstappen"].q_mu > eng.drivers["perez"].q_mu + 0.15


def test_regulation_reset_inflates_constructor_uncertainty():
    df25 = _make_synthetic_season(2025, n_rounds=5)
    df26 = _make_synthetic_season(2026, n_rounds=1)
    eng = F1KalmanEngine()
    out = eng.run_history(pd.concat([df25, df26], ignore_index=True))

    v25_end = out[(out["season"] == 2025) & (out["round"] == 5) & (out["driver_id"] == "verstappen")]["car_q_var"].iloc[0]
    v26_r1 = out[(out["season"] == 2026) & (out["round"] == 1) & (out["driver_id"] == "verstappen")]["car_q_var"].iloc[0]
    # 2026 active-aero reg reset MUST jump constructor variance dramatically!
    assert v26_r1 > v25_end + 0.50


def test_constructor_lineage_and_dnf_classification():
    assert canonical_constructor("racing-point") == "aston_martin"
    assert canonical_constructor("alphatauri") == "racing_bulls"
    assert canonical_constructor("kick-sauber") == "sauber_audi"
    assert canonical_constructor("audi") == "sauber_audi"
    assert classify_dnf_status("Engine") == (1, 1)
    assert classify_dnf_status("Hydraulics") == (1, 1)
    assert classify_dnf_status("Collision") == (1, 0)
    assert classify_dnf_status("Finished") == (0, 0)


def test_offseason_differentiates_active_vs_missed_seasons():
    from slipstream.ratings import EntityState, veteran_age_drift

    eng = F1KalmanEngine()
    eng.current_season = 2006
    eng.drivers = {
        "active_drv": EntityState(q_mu=0.60, q_var=0.05, r_mu=0.60, r_var=0.05, last_season=2006, dob_year=1982.0),
        "retired_drv": EntityState(q_mu=0.60, q_var=0.05, r_mu=0.60, r_var=0.05, last_season=2006, dob_year=1968.0),
    }
    # Step 2006 -> 2007: both raced in 2006 -> active offseason (0.95 shrink, +0.010 var)
    eng._apply_offseason_transition(2007)
    eng.current_season = 2007
    assert np.isclose(eng.drivers["active_drv"].q_mu, 0.60 * 0.95)
    assert np.isclose(eng.drivers["active_drv"].q_var, 0.06)
    # Mark active_drv as racing every year 2007..2025 while retired_drv never races again
    for yr in range(2008, 2027):
        eng.drivers["active_drv"].last_season = yr - 1
        eng._apply_offseason_transition(yr)
        eng.current_season = yr

    # Retired driver missed 19 seasons (2008..2026): 0.60 * 0.95 * 0.88^19 < 0.06 and var hits 0.60 cap
    assert eng.drivers["retired_drv"].q_mu < 0.06
    assert eng.drivers["retired_drv"].r_mu < 0.06
    assert np.isclose(eng.drivers["retired_drv"].q_var, 0.60)
    # Active driver retained 0.95^20 (not crushed by missed-season decay) and much tighter variance
    assert eng.drivers["active_drv"].q_mu > 0.20
    assert eng.drivers["active_drv"].q_var < 0.30

    # Empirical concave age curve: gentle post-peak decline, -0.102/yr past 38, strong 20yr comeback drop
    assert veteran_age_drift(age_now=25.0, age_ref=24.0) == 0.0
    assert -0.03 < veteran_age_drift(age_now=30.0, age_ref=29.0) < -0.01
    assert np.isclose(veteran_age_drift(age_now=46.0, age_ref=45.0), -0.106176, atol=0.005)
    assert veteran_age_drift(age_now=59.0, age_ref=39.0) <= -1.45


def test_empirical_f1_concave_age_curve_and_guarded_m7b_comeback():
    from slipstream.ratings import (
        F1_AGE_CURVE_PEAK,
        f1_age_curve_delta,
        f1_age_curve_mu,
    )

    # 1. Exact within-driver FE concave age curve checkpoints (Tune 1980-2018)
    assert F1_AGE_CURVE_PEAK == 27.0
    assert np.isclose(f1_age_curve_mu(27.0), 0.0, atol=1e-4)
    assert np.isclose(f1_age_curve_mu(33.0), -0.1339, atol=0.005)
    assert np.isclose(f1_age_curve_mu(36.0), -0.2792, atol=0.005)
    assert np.isclose(f1_age_curve_mu(39.0), -0.5218, atol=0.005)
    assert f1_age_curve_mu(np.nan) == 0.0
    assert f1_age_curve_delta(40.0, np.nan) == 0.0
    assert f1_age_curve_delta(35.0, 35.0) == 0.0
    # Post-38 annual decline matches ~-0.102 quali-SD/yr
    slope_39_40 = f1_age_curve_mu(40.0) - f1_age_curve_mu(39.0)
    assert -0.115 < slope_39_40 < -0.090

    # 2. Guarded M7b_BayesPrior_Age: returning champion after 2 missed seasons does NOT crash
    #    to replacement floor on Race 1 back and adapts rapidly, while rookies do not crash on Race 2.
    s1 = _make_synthetic_season(2018, n_rounds=10)
    s1["driver_dob"] = s1["driver_id"].map({
        "verstappen": "1981-07-29",  # 37yo champion in 2018 -> 40yo returning in 2021
        "perez": "1996-09-17",
        "norris": "1999-11-13",
        "piastri": "2001-04-06",
        "leclerc": "1997-10-16",
        "sainz": "1994-09-01",
        "albon": "1996-03-23",
        "sargeant": "2000-12-31",
    })
    # 2019 & 2020: verstappen sits out (perez stays active with a stand-in)
    s2 = _make_synthetic_season(2019, n_rounds=6)
    s2.loc[s2["driver_id"] == "verstappen", "driver_id"] = "standin"
    s2["driver_dob"] = "1996-01-01"
    s3 = _make_synthetic_season(2020, n_rounds=6)
    s3.loc[s3["driver_id"] == "verstappen", "driver_id"] = "standin"
    s3["driver_dob"] = "1996-01-01"
    # 2021: verstappen returns after 2 missed seasons (age ~39.7)
    s4 = _make_synthetic_season(2021, n_rounds=6)
    s4["driver_dob"] = s1["driver_dob"].iloc[: len(s4)].values

    eng = F1KalmanEngine()
    out = eng.run_history(pd.concat([s1, s2, s3, s4], ignore_index=True))

    # Rookie Race-2 sanity: no crash to -0.87 (stays near rookie prior -0.15)
    r2_mus = out[(out["season"] == 2018) & (out["round"] == 2)]["drv_q_mu"]
    assert float(r2_mus.min()) > -0.45

    # Comeback Race 1 in 2021: aging + layoff damping reduces pre-race rating from 2018 peak,
    # while comeback guard preserves w_eff > 4 and inflates q_var for fast adaptation!
    v_2018_end = out[(out["season"] == 2018) & (out["round"] == 10) & (out["driver_id"] == "verstappen")].iloc[0]
    v_2021_r1 = out[(out["season"] == 2021) & (out["round"] == 1) & (out["driver_id"] == "verstappen")].iloc[0]
    v_2021_r6 = out[(out["season"] == 2021) & (out["round"] == 6) & (out["driver_id"] == "verstappen")].iloc[0]
    assert v_2021_r1["drv_q_mu"] < v_2018_end["drv_q_mu"]
    assert v_2021_r1["drv_q_mu"] > -0.55  # Guard prevents catastrophic crash
    assert v_2021_r1["drv_q_var"] > v_2018_end["drv_q_var"] + 0.08  # Fast post-return uncertainty inflation
    assert v_2021_r6["drv_q_mu"] > v_2021_r1["drv_q_mu"] + 0.15  # Rapid on-track re-adaptation by Race 6!


def test_eb_two_axis_track_affinity_causal_and_reg_reset():
    from slipstream.circuits import canonical_circuit, get_circuit_profile

    assert canonical_circuit("sirius") == "sochi"
    assert get_circuit_profile("sirius").is_street == 1

    # Synthetic season where red_bull excels at high-DF street (monaco) and struggles at low-DF power (monza)
    rows = []
    for rnd in range(1, 9):
        is_monaco = (rnd % 2 == 1)
        circ = "monaco" if is_monaco else "monza"
        spec = [
            ("verstappen", "red_bull", 0.00 if is_monaco else 0.90, 1 if is_monaco else 5),
            ("perez",      "red_bull", 0.15 if is_monaco else 1.05, 2 if is_monaco else 6),
            ("leclerc",    "ferrari",  0.80 if is_monaco else 0.00, 5 if is_monaco else 1),
            ("sainz",      "ferrari",  0.95 if is_monaco else 0.15, 6 if is_monaco else 2),
            ("norris",     "mclaren",  0.40, 3),
            ("piastri",    "mclaren",  0.50, 4),
        ]
        for idx, (did, cid, qgap, pos) in enumerate(spec, 1):
            rows.append({
                "season": 2025,
                "round": rnd,
                "circuit_id": circ,
                "driver_id": did,
                "driver_dob": "1997-09-30",
                "constructor_lineage": cid,
                "grid": idx,
                "quali_pos": idx,
                "quali_gap_pct": qgap,
                "position": pos,
                "points": max(0.0, 26.0 - 3.0 * pos),
                "is_dnf": 0,
                "is_mech_dnf": 0,
            })
    df = pd.DataFrame(rows)
    eng = F1KalmanEngine()
    out1 = eng.run_history(df)

    # Zero-leakage: perturbing final round must not alter earlier car_circ_aff / drv_circ_aff
    df2 = df.copy()
    df2.loc[df2["round"] == 8, "quali_gap_pct"] = 2.0 - df2.loc[df2["round"] == 8, "quali_gap_pct"]
    out2 = F1KalmanEngine().run_history(df2)
    prior = out1["round"] < 8
    assert np.allclose(out1.loc[prior, "car_circ_aff"], out2.loc[prior, "car_circ_aff"])
    assert np.allclose(out1.loc[prior, "drv_circ_aff"], out2.loc[prior, "drv_circ_aff"])

    # Red Bull learned positive street/high-DF affinity; Ferrari learned negative (power-track specialist)
    rb_monaco = eng.snapshot_entry("verstappen", "red_bull", "monaco", 2025)["car_circ_aff"]
    rb_monza = eng.snapshot_entry("verstappen", "red_bull", "monza", 2025)["car_circ_aff"]
    fer_monza = eng.snapshot_entry("leclerc", "ferrari", "monza", 2025)["car_circ_aff"]
    assert rb_monaco > 0.05
    assert rb_monza < -0.05
    assert fer_monza > 0.05

    # Major reg reset (2026) decays constructor EB track affinity strongly (0.10) vs stable offseason (0.65)
    before_xx = eng.cars["red_bull"].aff_dfpw_xx
    eng._apply_offseason_transition(2026)
    assert np.isclose(eng.cars["red_bull"].aff_dfpw_xx, before_xx * eng.cfg.track_aff_car_reg_decay)
