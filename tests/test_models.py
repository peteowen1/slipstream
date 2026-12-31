"""Unit tests for ConditionalLogitRaceModel, ResidualXGBRaceModel, and MC simulator invariants."""

import numpy as np
import pandas as pd
import pytest

from slipstream.benchmark import walk_forward_predict
from slipstream.models import ConditionalLogitRaceModel, simulate_race_markets


def _make_fake_races(n_races: int = 12, n_drivers: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for r in range(1, n_races + 1):
        true_skill = np.linspace(1.5, -1.5, n_drivers)
        perf = true_skill + rng.gumbel(0, 0.7, size=n_drivers)
        order = np.argsort(-perf)
        ranks = np.empty(n_drivers, dtype=int)
        ranks[order] = np.arange(1, n_drivers + 1)
        for i in range(n_drivers):
            rows.append({
                "season": 2023 + (r > 6),
                "round": r if r <= 6 else r - 6,
                "driver_id": f"drv_{i}",
                "driver_name": f"Driver {i}",
                "driver_code": f"D{i:02d}",
                "constructor_lineage": f"team_{i // 2}",
                "constructor_name": f"Team {i // 2}",
                "position": int(ranks[i]),
                "quali_pos": i + 1,
                "y_win": int(ranks[i] == 1),
                "y_pole": int(i == 0),
                "f1": float(true_skill[i]),
                "f2": float(-np.log(i + 1)),
            })
    return pd.DataFrame(rows)


def test_conditional_logit_probabilities_sum_to_one():
    df = _make_fake_races(12, 10)
    m = ConditionalLogitRaceModel(feature_cols=["f1", "f2"], l2_reg=1.0, pl_top_k=4).fit(df)
    p = m.predict_proba(df)
    df["p"] = p
    sums = df.groupby(["season", "round"])["p"].sum()
    assert np.allclose(sums.to_numpy(), 1.0, atol=1e-6)
    # Stronger driver should have strictly higher win prob
    r1 = df[(df["season"] == 2023) & (df["round"] == 1)]
    assert r1.loc[r1["driver_id"] == "drv_0", "p"].iloc[0] > r1.loc[r1["driver_id"] == "drv_9", "p"].iloc[0]


def test_mc_simulator_coherence_invariants():
    df = _make_fake_races(1, 20)
    u = np.linspace(2.0, -2.0, 20)
    dnf = np.full(20, 0.10)
    sim = simulate_race_markets(df, u, dnf_probs=dnf, n_sims=5000, seed=123)
    assert np.isclose(sim["sim_p_win"].sum(), 1.0, atol=1e-3)
    assert np.isclose(sim["sim_p_podium"].sum(), 3.0, atol=1e-3)
    assert np.isclose(sim["sim_p_top6"].sum(), 6.0, atol=1e-3)
    assert np.isclose(sim["sim_p_top10"].sum(), 10.0, atol=1e-3)
    assert (sim["sim_p_podium"] >= sim["sim_p_win"] - 1e-6).all()
    assert (sim["sim_p_top10"] >= sim["sim_p_podium"] - 1e-6).all()


def test_pole_leakage_guard_raises():
    df = _make_fake_races(2, 6)
    with pytest.raises(ValueError, match="LEAKAGE GUARD"):
        walk_forward_predict(df, stage="post_quali", target="pole", eval_seasons=(2024,))


def test_pole_stage_features_zero_quali_leakage():
    from slipstream.features import POLE_STAGE_FEATURES, STAGE2_QUALI_EXTRA

    forbidden = set(STAGE2_QUALI_EXTRA) | {"quali_pos", "quali_gap_pct", "best_q_sec", "y_pole", "y_win", "position"}
    for stage_name, cols in POLE_STAGE_FEATURES.items():
        leaked = forbidden.intersection(cols)
        assert not leaked, f"Leaked columns in POLE_STAGE_FEATURES[{stage_name}]: {leaked}"


def test_pole_state_features_strictly_causal():
    from slipstream.ratings import compute_pole_state_features

    df = _make_fake_races(6, 8)
    df["grid"] = df["quali_pos"]
    df["circuit_id"] = "monza"
    df["quali_gap_pct"] = (df["quali_pos"] - 1) * 0.25
    df["comb_q_mu"] = df["f1"]
    df["car_q_mu"] = df["f1"] * 0.7
    df["car_q_fast"] = df["f1"] * 0.7
    df["drv_q_mu"] = df["f1"] * 0.3
    df["drv_q_vs_teammate"] = 0.0
    df["car_circ_aff"] = 0.0
    df["drv_circ_aff"] = 0.0

    out1 = compute_pole_state_features(df)

    # Perturb the LAST race's qualifying times drastically; earlier races MUST stay bitwise identical!
    df2 = df.copy()
    last_mask = (df2["season"] == df2["season"].max()) & (df2["round"] == df2["round"].max())
    df2.loc[last_mask, "quali_gap_pct"] = 5.0 - df2.loc[last_mask, "quali_gap_pct"]
    df2.loc[last_mask, "quali_pos"] = 9 - df2.loc[last_mask, "quali_pos"]
    out2 = compute_pole_state_features(df2)

    prior_mask = ~((out1["season"] == out1["season"].max()) & (out1["round"] == out1["round"].max()))
    for col in ("pair_q_mu", "car_q_peak_mu", "drv_tm_q_fast", "drv_recent_poles", "car_recent_poles", "drv_circ_q_hist"):
        assert np.allclose(out1.loc[prior_mask, col], out2.loc[prior_mask, col], equal_nan=True)


def test_oof_temperature_calibration_runs():
    rows = []
    rng = np.random.default_rng(11)
    for yr in range(2018, 2024):
        for rnd in range(1, 9):
            skill = np.linspace(1.8, -1.8, 10)
            perf = skill + rng.gumbel(0, 0.8, size=10)
            order = np.argsort(-perf)
            ranks = np.empty(10, dtype=int)
            ranks[order] = np.arange(1, 11)
            for i in range(10):
                rows.append({
                    "season": yr,
                    "round": rnd,
                    "driver_id": f"d{i}",
                    "quali_pos": int(ranks[i]),
                    "y_pole": int(ranks[i] == 1),
                    "f1": float(skill[i]),
                })
    df = pd.DataFrame(rows)
    m = ConditionalLogitRaceModel(feature_cols=["f1"], l2_reg=2.0, pl_top_k=5).fit(df, rank_col="quali_pos", target_col="y_pole")
    tau = m.calibrate_temperature_oof(df, rank_col="quali_pos", target_col="y_pole", n_cal_seasons=3)
    assert 0.1 < tau < 5.0
    p = m.predict_proba(df)
    assert np.all(np.isfinite(p)) and np.all((p > 0) & (p < 1))


def test_pre_weekend_race_features_zero_weekend_leakage():
    from slipstream.features import PRE_WEEKEND_RACE_FEATURES, STAGE1_FP_EXTRA, STAGE2_QUALI_EXTRA

    forbidden = (
        set(STAGE1_FP_EXTRA)
        | set(STAGE2_QUALI_EXTRA)
        | {"quali_pos", "quali_gap_pct", "best_q_sec", "y_pole", "y_win", "position"}
    )
    leaked = forbidden.intersection(PRE_WEEKEND_RACE_FEATURES)
    assert not leaked, f"Leaked columns in PRE_WEEKEND_RACE_FEATURES: {leaked}"


def test_race_peak_state_features_strictly_causal():
    from slipstream.ratings import compute_race_peak_state_features

    df = _make_fake_races(6, 8)
    df["is_mech_dnf"] = 0
    df["comb_r_mu"] = df["f1"]
    df["car_r_mu"] = df["f1"] * 0.7
    df["car_r_fast"] = df["f1"] * 0.7

    out1 = compute_race_peak_state_features(df)

    df2 = df.copy()
    last_mask = (df2["season"] == df2["season"].max()) & (df2["round"] == df2["round"].max())
    df2.loc[last_mask, "position"] = 9 - df2.loc[last_mask, "position"]
    out2 = compute_race_peak_state_features(df2)

    prior_mask = ~((out1["season"] == out1["season"].max()) & (out1["round"] == out1["round"].max()))
    for col in ("pair_r_mu", "pair_r_fast", "car_r_peak_mu", "car_r_peak_fast"):
        assert np.allclose(out1.loc[prior_mask, col], out2.loc[prior_mask, col], equal_nan=True)


def test_preseason_testing_utility_overlay_decay_and_reg_reset():
    from slipstream.features import apply_preseason_testing_utility_overlay

    base_u = np.array([1.0, 0.0, -1.0], dtype=float)
    r1_stable = pd.DataFrame({
        "season": [2025, 2025, 2025],
        "round": [1, 1, 1],
        "test_car_z": [1.5, 0.0, -1.5],
        "test_has": [1.0, 1.0, 1.0],
    })
    r5_stable = r1_stable.assign(round=5)
    r1_reset = r1_stable.assign(season=2026)
    r1_no_data = r1_stable.assign(test_has=0.0)

    u_r1 = apply_preseason_testing_utility_overlay(base_u, r1_stable, alpha=0.85)
    u_r5 = apply_preseason_testing_utility_overlay(base_u, r5_stable, alpha=0.85)
    u_rr = apply_preseason_testing_utility_overlay(base_u, r1_reset, alpha=0.85)
    u_nd = apply_preseason_testing_utility_overlay(base_u, r1_no_data, alpha=0.85)

    assert np.allclose(u_nd, base_u)
    # Stronger boost in R1 than R5, and stronger in reg-reset year (2026) than stable year (2025)
    assert (u_rr[0] - base_u[0]) > (u_r1[0] - base_u[0]) > (u_r5[0] - base_u[0]) > 0.0
    assert (u_r1[2] - base_u[2]) < 0.0
