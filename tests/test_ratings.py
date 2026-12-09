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
