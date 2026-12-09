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
