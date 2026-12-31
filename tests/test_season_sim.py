"""Unit tests for Full-Season WDC & WCC Monte Carlo Simulator."""

import numpy as np
import pandas as pd

from slipstream.ratings import EntityState, F1KalmanEngine
from slipstream.season_sim import (
    SeasonSimConfig,
    build_preseason_testing_priors,
    simulate_season_championships,
)


def test_season_sim_wdc_wcc_coherence_and_correlation():
    eng = F1KalmanEngine()
    eng.cars = {
        "mclaren":  EntityState(q_mu=0.90, q_var=0.05, r_mu=0.95, r_var=0.05, dnf_num=1.0, dnf_den=20.0),
        "ferrari":  EntityState(q_mu=0.55, q_var=0.05, r_mu=0.60, r_var=0.05, dnf_num=1.2, dnf_den=20.0),
        "red_bull": EntityState(q_mu=0.45, q_var=0.05, r_mu=0.50, r_var=0.05, dnf_num=1.5, dnf_den=20.0),
        "williams": EntityState(q_mu=-0.80, q_var=0.08, r_mu=-0.80, r_var=0.08, dnf_num=2.0, dnf_den=20.0),
    }
    eng.drivers = {
        "norris":     EntityState(q_mu=0.35, q_var=0.02, r_mu=0.35, r_var=0.02, starts=120, dnf_num=1.0, dnf_den=20.0),
        "piastri":    EntityState(q_mu=0.25, q_var=0.02, r_mu=0.30, r_var=0.02, starts=50, dnf_num=1.0, dnf_den=20.0),
        "leclerc":    EntityState(q_mu=0.38, q_var=0.02, r_mu=0.34, r_var=0.02, starts=140, dnf_num=1.2, dnf_den=20.0),
        "hamilton":   EntityState(q_mu=0.28, q_var=0.02, r_mu=0.32, r_var=0.02, starts=350, dnf_num=0.8, dnf_den=20.0),
        "verstappen": EntityState(q_mu=0.55, q_var=0.02, r_mu=0.58, r_var=0.02, starts=210, dnf_num=0.9, dnf_den=20.0),
        "hadjar":     EntityState(q_mu=-0.10, q_var=0.08, r_mu=-0.10, r_var=0.08, starts=15, dnf_num=1.5, dnf_den=20.0),
        "albon":      EntityState(q_mu=0.10, q_var=0.03, r_mu=0.10, r_var=0.03, starts=100, dnf_num=1.5, dnf_den=20.0),
        "sainz":      EntityState(q_mu=0.22, q_var=0.02, r_mu=0.24, r_var=0.02, starts=200, dnf_num=1.2, dnf_den=20.0),
    }
    lineup = pd.DataFrame([
        {"driver_id": "norris",     "driver_name": "Lando Norris",    "driver_code": "NOR", "constructor_lineage": "mclaren",  "constructor_name": "McLaren"},
        {"driver_id": "piastri",    "driver_name": "Oscar Piastri",   "driver_code": "PIA", "constructor_lineage": "mclaren",  "constructor_name": "McLaren"},
        {"driver_id": "leclerc",    "driver_name": "Charles Leclerc", "driver_code": "LEC", "constructor_lineage": "ferrari",  "constructor_name": "Ferrari"},
        {"driver_id": "hamilton",   "driver_name": "Lewis Hamilton",  "driver_code": "HAM", "constructor_lineage": "ferrari",  "constructor_name": "Ferrari"},
        {"driver_id": "verstappen", "driver_name": "Max Verstappen",  "driver_code": "VER", "constructor_lineage": "red_bull", "constructor_name": "Red Bull"},
        {"driver_id": "hadjar",     "driver_name": "Isack Hadjar",    "driver_code": "HAD", "constructor_lineage": "red_bull", "constructor_name": "Red Bull"},
        {"driver_id": "albon",      "driver_name": "Alex Albon",      "driver_code": "ALB", "constructor_lineage": "williams", "constructor_name": "Williams"},
        {"driver_id": "sainz",      "driver_name": "Carlos Sainz",    "driver_code": "SAI", "constructor_lineage": "williams", "constructor_name": "Williams"},
    ])
    cal = pd.DataFrame([
        {"round": r, "circuit_id": "silverstone" if r % 2 else "monaco", "has_sprint": int(r % 4 == 0)}
        for r in range(1, 25)
    ])
    res = simulate_season_championships(eng, lineup, cal, cfg=SeasonSimConfig(n_sims=2000, seed=42))
    drv, con = res["drivers"], res["constructors"]
    assert np.isclose(drv["p_wdc"].sum(), 1.0, atol=1e-3)
    assert np.isclose(con["p_wcc"].sum(), 1.0, atol=1e-3)
    assert np.isclose(drv["p_top3_wdc"].sum(), 3.0, atol=1e-3)
    # McLaren should lead WCC and Williams should trail
    assert con.iloc[0]["constructor_lineage"] == "mclaren"
    assert con.iloc[-1]["constructor_lineage"] == "williams"
    # Verstappen has stronger individual driver rating than teammate Hadjar
    v_p = drv.loc[drv["driver_id"] == "verstappen", "p_wdc"].iloc[0]
    h_p = drv.loc[drv["driver_id"] == "hadjar", "p_wdc"].iloc[0]
    assert v_p > h_p * 3.0


def test_season_sim_retired_59yo_comeback_vs_active_veterans():
    eng = F1KalmanEngine()
    eng.current_season = 2026
    eng.cars = {
        "mclaren": EntityState(q_mu=0.60, q_var=0.05, r_mu=0.60, r_var=0.05, last_season=2026, dnf_num=1.0, dnf_den=20.0),
        "ferrari": EntityState(q_mu=0.60, q_var=0.05, r_mu=0.60, r_var=0.05, last_season=2026, dnf_num=1.0, dnf_den=20.0),
    }
    # Active prime (Norris), active 46yo veteran (Alonso), 10-yr retired 59yo, and 20-yr retired 59yo
    # (simulating states already decayed in engine after 10 and 20 missed seasons, plus 2027 projection)
    eng.drivers = {
        "norris":      EntityState(q_mu=0.45, q_var=0.02, r_mu=0.45, r_var=0.02, starts=170, last_season=2026, dob_year=1999.0, dnf_num=1.0, dnf_den=20.0),
        "alonso":      EntityState(q_mu=0.10, q_var=0.02, r_mu=0.10, r_var=0.02, starts=345, last_season=2026, dob_year=1981.0, dnf_num=1.0, dnf_den=20.0),
        "comeback_10": EntityState(q_mu=0.60 * 0.95 * (0.78 ** 9), q_var=0.50, r_mu=0.60 * 0.95 * (0.78 ** 9), r_var=0.50, starts=200, last_season=2016, dob_year=1968.0, dnf_num=1.0, dnf_den=20.0),
        "comeback_20": EntityState(q_mu=0.60 * 0.95 * (0.78 ** 19), q_var=0.60, r_mu=0.60 * 0.95 * (0.78 ** 19), r_var=0.60, starts=200, last_season=2006, dob_year=1968.0, dnf_num=1.0, dnf_den=20.0),
    }
    lineup = pd.DataFrame([
        {"driver_id": "norris",      "driver_name": "Lando Norris",    "driver_code": "NOR", "constructor_lineage": "mclaren", "constructor_name": "McLaren"},
        {"driver_id": "alonso",      "driver_name": "Fernando Alonso", "driver_code": "ALO", "constructor_lineage": "mclaren", "constructor_name": "McLaren"},
        {"driver_id": "comeback_10", "driver_name": "Veteran 10y",     "driver_code": "V10", "constructor_lineage": "ferrari", "constructor_name": "Ferrari"},
        {"driver_id": "comeback_20", "driver_name": "Veteran 20y",     "driver_code": "V20", "constructor_lineage": "ferrari", "constructor_name": "Ferrari"},
    ])
    cal = pd.DataFrame([{"round": r, "circuit_id": "silverstone", "date": f"2027-05-{r:02d}", "has_sprint": 0} for r in range(1, 13)])
    res = simulate_season_championships(eng, lineup, cal, cfg=SeasonSimConfig(n_sims=1500, seed=7), apply_offseason=True, season=2027)
    d = res["drivers"].set_index("driver_id")
    # Active 46yo Alonso reflects empirical post-38 concave decline (~0.10*0.95 - 0.106 = -0.011)
    assert -0.05 < d.loc["alonso", "driver_rating"] < 0.03
    # 10-yr and 20-yr retired 59-year-old comebacks decline realistically into deep negative backmarker territory
    assert d.loc["comeback_10", "driver_rating"] < -0.80
    assert d.loc["comeback_20", "driver_rating"] < -1.20
    assert d.loc["norris", "p_wdc"] > d.loc["alonso", "p_wdc"] > d.loc["comeback_20", "p_wdc"]


def test_preseason_testing_priors_update_r0_and_new_constructors():
    test_df = pd.DataFrame([
        {"season": 2026, "session_key": 1, "team_name": "Mercedes", "lr_fuel_comp_gap_pct": 0.10, "comp_best_gap_pct": 0.20},
        {"season": 2026, "session_key": 1, "team_name": "Ferrari", "lr_fuel_comp_gap_pct": 0.25, "comp_best_gap_pct": 0.10},
        {"season": 2026, "session_key": 1, "team_name": "McLaren", "lr_fuel_comp_gap_pct": 0.60, "comp_best_gap_pct": 0.50},
        {"season": 2026, "session_key": 1, "team_name": "Cadillac", "lr_fuel_comp_gap_pct": 2.40, "comp_best_gap_pct": 2.20},
    ])
    priors = build_preseason_testing_priors(test_df)
    assert 2026 in priors
    assert priors[2026]["mercedes"] > priors[2026]["ferrari"] > priors[2026]["mclaren"] > priors[2026]["cadillac"]

    eng = F1KalmanEngine()
    eng.current_season = 2025
    eng.cars = {
        "mclaren": EntityState(q_mu=0.90, q_var=0.05, r_mu=0.90, r_var=0.05, last_season=2025, dnf_num=1.0, dnf_den=20.0),
        "mercedes": EntityState(q_mu=0.10, q_var=0.05, r_mu=0.10, r_var=0.05, last_season=2025, dnf_num=1.0, dnf_den=20.0),
        "ferrari": EntityState(q_mu=0.40, q_var=0.05, r_mu=0.40, r_var=0.05, last_season=2025, dnf_num=1.0, dnf_den=20.0),
    }
    eng.drivers = {
        "norris": EntityState(q_mu=0.35, q_var=0.02, r_mu=0.35, r_var=0.02, starts=120, last_season=2025, dnf_num=1.0, dnf_den=20.0),
        "russell": EntityState(q_mu=0.35, q_var=0.02, r_mu=0.35, r_var=0.02, starts=120, last_season=2025, dnf_num=1.0, dnf_den=20.0),
        "leclerc": EntityState(q_mu=0.35, q_var=0.02, r_mu=0.35, r_var=0.02, starts=120, last_season=2025, dnf_num=1.0, dnf_den=20.0),
        "bottas": EntityState(q_mu=0.00, q_var=0.05, r_mu=0.00, r_var=0.05, starts=200, last_season=2024, dnf_num=1.0, dnf_den=20.0),
    }
    lineup = pd.DataFrame([
        {"driver_id": "norris", "driver_name": "Lando Norris", "driver_code": "NOR", "constructor_lineage": "mclaren", "constructor_name": "McLaren"},
        {"driver_id": "russell", "driver_name": "George Russell", "driver_code": "RUS", "constructor_lineage": "mercedes", "constructor_name": "Mercedes"},
        {"driver_id": "leclerc", "driver_name": "Charles Leclerc", "driver_code": "LEC", "constructor_lineage": "ferrari", "constructor_name": "Ferrari"},
        {"driver_id": "bottas", "driver_name": "Valtteri Bottas", "driver_code": "BOT", "constructor_lineage": "cadillac", "constructor_name": "Cadillac"},
    ])
    cal = pd.DataFrame([{"round": r, "circuit_id": "silverstone", "has_sprint": 0} for r in range(1, 21)])
    base = simulate_season_championships(eng, lineup, cal, cfg=SeasonSimConfig(n_sims=2000, seed=42), apply_offseason=True, season=2026)
    with_test = simulate_season_championships(
        eng, lineup, cal, cfg=SeasonSimConfig(n_sims=2000, seed=42),
        apply_offseason=True, season=2026, testing_priors=priors[2026],
    )
    c_base = base["constructors"].set_index("constructor_lineage")
    c_test = with_test["constructors"].set_index("constructor_lineage")
    # Fastest testing team (Mercedes) must gain substantial WCC probability on a reg-reset winter
    assert c_test.loc["mercedes", "p_wcc"] > c_base.loc["mercedes", "p_wcc"] + 0.08
    assert c_test.loc["cadillac", "car_rating"] < c_test.loc["mclaren", "car_rating"]


def test_active_u27_driver_gets_empirical_development_while_inactive_stays_decline_only():
    eng = F1KalmanEngine()
    eng.current_season = 2025
    eng.cars = {"mercedes": EntityState(q_mu=0.5, q_var=0.05, r_mu=0.5, r_var=0.05, last_season=2025, dnf_num=1.0, dnf_den=20.0)}
    eng.drivers = {
        "active_19": EntityState(q_mu=0.0, q_var=0.04, r_mu=0.0, r_var=0.04, starts=20, last_season=2025, dob_year=2006.0, dnf_num=1.0, dnf_den=20.0),
        "inactive_19": EntityState(q_mu=0.0, q_var=0.04, r_mu=0.0, r_var=0.04, starts=20, last_season=2023, dob_year=2006.0, dnf_num=1.0, dnf_den=20.0),
    }
    lineup = pd.DataFrame([
        {"driver_id": "active_19", "driver_name": "Active Teen", "driver_code": "ACT", "constructor_lineage": "mercedes", "constructor_name": "Mercedes"},
        {"driver_id": "inactive_19", "driver_name": "Inactive Teen", "driver_code": "INA", "constructor_lineage": "mercedes", "constructor_name": "Mercedes"},
    ])
    cal = pd.DataFrame([{"round": r, "circuit_id": "silverstone", "has_sprint": 0} for r in range(1, 10)])
    sim = simulate_season_championships(eng, lineup, cal, cfg=SeasonSimConfig(n_sims=500, seed=7), apply_offseason=True, season=2026)
    d = sim["drivers"].set_index("driver_id")
    assert d.loc["active_19", "driver_rating"] > 0.08
    assert d.loc["inactive_19", "driver_rating"] == 0.0


