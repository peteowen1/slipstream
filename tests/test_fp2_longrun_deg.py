"""Unit tests for V1_ExpA1_FP2_LR_Deg fuel/compound-adjusted long-run pace & tyre-deg slope."""

from __future__ import annotations

import numpy as np
import pandas as pd

from slipstream.features import FP2_LR_DEG_WEIGHT, compute_fp2_longrun_deg_z
from slipstream.ingest_openf1 import _attach_stints, compute_stint_longrun_deg


def _build_synthetic_fp2_laps() -> tuple[pd.DataFrame, float]:
    """Create 5 drivers with controlled stint >= 5 long runs + 1 short stint (<5) + 1 traffic lap."""
    sess_best = 90.0
    laps = []
    stints = []

    # Driver 1: SOFT, 10-lap stint (laps 1..10), steady +3.0% over sess_best, zero deg
    stints.append({"driver_number": 1, "stint_number": 1, "lap_start": 1, "lap_end": 10, "compound": "SOFT", "tyre_age_at_start": 0})
    for ln in range(1, 11):
        laps.append({"driver_number": 1, "lap_number": ln, "lap_duration": sess_best * 1.030})

    # Driver 2: HARD, 10-lap stint (laps 1..10), SAME raw +3.0% pace -> strictly faster after HARD (-1.20%) offset!
    stints.append({"driver_number": 2, "stint_number": 1, "lap_start": 1, "lap_end": 10, "compound": "HARD", "tyre_age_at_start": 0})
    for ln in range(1, 11):
        laps.append({"driver_number": 2, "lap_number": ln, "lap_duration": sess_best * 1.030})

    # Driver 3: MEDIUM, 18-lap stint (laps 1..18, heavier fuel!) vs Driver 4 MEDIUM 8-lap stint at SAME raw +3.0% pace
    stints.append({"driver_number": 3, "stint_number": 1, "lap_start": 1, "lap_end": 18, "compound": "MEDIUM", "tyre_age_at_start": 0})
    for ln in range(1, 19):
        # Inject one huge traffic outlier lap (+4.0% slower than stint median) on lap 6 to verify trimming
        mult = 1.070 if ln == 6 else 1.030
        laps.append({"driver_number": 3, "lap_number": ln, "lap_duration": sess_best * mult})

    stints.append({"driver_number": 4, "stint_number": 1, "lap_start": 1, "lap_end": 8, "compound": "MEDIUM", "tyre_age_at_start": 0})
    for ln in range(1, 9):
        laps.append({"driver_number": 4, "lap_number": ln, "lap_duration": sess_best * 1.030})

    # Driver 5: MEDIUM, 10-lap stint with severe tyre degradation (+0.15%/lap)
    stints.append({"driver_number": 5, "stint_number": 1, "lap_start": 1, "lap_end": 10, "compound": "MEDIUM", "tyre_age_at_start": 0})
    for ln in range(1, 11):
        lin = ln - 1
        laps.append({"driver_number": 5, "lap_number": ln, "lap_duration": sess_best * (1.024 + 0.0015 * lin)})

    # Driver 6: Short stint (only 4 laps -> must be excluded by stint_len >= 5!)
    stints.append({"driver_number": 6, "stint_number": 1, "lap_start": 1, "lap_end": 4, "compound": "SOFT", "tyre_age_at_start": 0})
    for ln in range(1, 5):
        laps.append({"driver_number": 6, "lap_number": ln, "lap_duration": sess_best * 1.030})

    df = _attach_stints(pd.DataFrame(laps), stints)
    return df, sess_best


def test_compute_stint_longrun_deg_fuel_and_compound_adjustment():
    df, sess_best = _build_synthetic_fp2_laps()
    stats, ref_fuel = compute_stint_longrun_deg(df, sess_best=sess_best, min_stint_len=5)

    # Drivers 1..5 have valid long runs; Driver 6 (4-lap stint) must be excluded
    assert set(stats.keys()) == {1, 2, 3, 4, 5}
    assert np.isfinite(ref_fuel)

    # Compound adjustment: HARD (drv 2) at identical raw time and stint length is 1.20% faster than SOFT (drv 1)
    assert np.isclose(stats[1]["lr_fuel_comp_med"] - stats[2]["lr_fuel_comp_med"], 1.20, atol=1e-4)

    # Fuel adjustment: 18-lap MEDIUM stint (drv 3) carries more remaining fuel than 8-lap MEDIUM stint (drv 4)
    # -> strictly lower (faster) fuel-corrected gap, and traffic outlier lap was trimmed cleanly
    assert stats[3]["lr_fuel_comp_med"] < stats[4]["lr_fuel_comp_med"] - 0.15
    assert stats[3]["lr_n_laps"] == 15.0  # 18 laps - lap0 - in-lap - 1 traffic outlier

    # Degradation slope: steady stints ~0.0, degrading stint (drv 5) ~+0.15 %/lap
    assert abs(stats[1]["lr_deg_slope"]) < 1e-4
    assert np.isclose(stats[5]["lr_deg_slope"], 0.15, atol=1e-3)


def test_compute_stint_longrun_deg_fallback_when_stints_absent():
    raw = pd.DataFrame({
        "driver_number": [1, 1, 1, 1, 1, 1],
        "lap_number": [1, 2, 3, 4, 5, 6],
        "lap_duration": [92.5, 92.6, 92.7, 92.8, 92.9, 93.0],
    })
    df_no_stints = _attach_stints(raw, [])
    stats, ref_fuel = compute_stint_longrun_deg(df_no_stints, sess_best=90.0)
    assert stats == {}
    assert np.isnan(ref_fuel)


def test_compute_fp2_longrun_deg_z_integrates_deg_slope_and_falls_back():
    # Two drivers with IDENTICAL base fuel/compound pace (0.50%), but driver B degrades +0.12%/lap
    lr_df = pd.DataFrame([
        {"season": 2026, "round": 1, "driver_code": "AAA", "lr_fuel_comp_gap_pct": 0.50, "lr_deg_slope_pct": 0.00},
        {"season": 2026, "round": 1, "driver_code": "BBB", "lr_fuel_comp_gap_pct": 0.50, "lr_deg_slope_pct": 0.12},
        {"season": 2026, "round": 1, "driver_code": "CCC", "lr_fuel_comp_gap_pct": 0.20, "lr_deg_slope_pct": 0.02},
        {"season": 2026, "round": 1, "driver_code": "DDD", "lr_fuel_comp_gap_pct": 0.80, "lr_deg_slope_pct": 0.00},
        {"season": 2026, "round": 1, "driver_code": "EEE", "lr_fuel_comp_gap_pct": np.nan, "lr_deg_slope_pct": np.nan},
    ])
    out = compute_fp2_longrun_deg_z(lr_df, deg_weight=FP2_LR_DEG_WEIGHT).set_index("driver_code")["fp_lr_deg_z"]

    assert FP2_LR_DEG_WEIGHT == 6.0
    # Higher degradation strictly penalizes fp_longrun_z: AAA (0 deg) > BBB (+0.12 deg -> +0.72% effective penalty)
    assert out["AAA"] > out["BBB"] + 1.0
    # Driver with NaN stint data is omitted cleanly so combine_first falls back to baseline fp_longrun_z
    assert "EEE" not in out.index

    # Empty / missing-column fallback returns empty DataFrame without raising
    assert compute_fp2_longrun_deg_z(pd.DataFrame()).empty
    assert compute_fp2_longrun_deg_z(lr_df.drop(columns=["lr_fuel_comp_gap_pct"])).empty
