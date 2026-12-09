"""Unit tests for Full-Season WDC & WCC Monte Carlo Simulator."""

import numpy as np
import pandas as pd

from slipstream.ratings import EntityState, F1KalmanEngine
from slipstream.season_sim import SeasonSimConfig, simulate_season_championships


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
