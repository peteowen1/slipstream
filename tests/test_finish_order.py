"""Unit & causality tests for slipstream.finish_order (D-13 hybrid POINTS_FINISH)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from slipstream.finish_order import (
    FinishOrderConfig,
    FinishOrderRankModel,
    prepare_finish_order_features,
    walk_forward_predict_hybrid_top10,
)


def _make_synthetic_race_history(n_seasons: int = 4, rounds_per_season: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    rows: list[dict] = []
    n_cars = 12
    drivers = [f"drv_{i}" for i in range(n_cars)]
    cars = [f"car_{i // 2}" for i in range(n_cars)]
    engines = ["eng_a" if i < 6 else "eng_b" for i in range(n_cars)]
    circuits = ["monaco", "monza", "silverstone", "jeddah", "catalunya"]
    rid = 1
    for s in range(2021, 2021 + n_seasons):
        for r in range(1, rounds_per_season + 1):
            circ = circuits[(r - 1) % len(circuits)]
            car_strength = np.linspace(1.2, -1.2, n_cars)
            quali_score = car_strength + rng.normal(0.0, 0.35, size=n_cars)
            q_order = np.argsort(-quali_score)
            q_pos = np.empty(n_cars, dtype=int)
            q_pos[q_order] = np.arange(1, n_cars + 1)

            race_score = car_strength - 0.12 * q_pos + rng.normal(0.0, 0.6, size=n_cars)
            is_dnf = (rng.random(n_cars) < 0.12).astype(int)
            race_score = np.where(is_dnf == 1, -100.0 + rng.uniform(-5.0, 0.0, size=n_cars), race_score)
            f_order = np.argsort(-race_score)
            f_pos = np.empty(n_cars, dtype=int)
            f_pos[f_order] = np.arange(1, n_cars + 1)

            for i, d in enumerate(drivers):
                rows.append({
                    "race_id": rid,
                    "season": s,
                    "round": r,
                    "circuit_id": circ,
                    "driver_id": d,
                    "driver_name": d,
                    "driver_code": d[-3:].upper(),
                    "constructor_id": cars[i],
                    "constructor_lineage": cars[i],
                    "constructor_name": cars[i],
                    "engine_id": engines[i],
                    "grid_pos": int(q_pos[i]),
                    "quali_pos": int(q_pos[i]),
                    "position_num": int(f_pos[i]),
                    "position_text": "DNF" if is_dnf[i] else str(int(f_pos[i])),
                    "laps": 20 if is_dnf[i] else 50,
                    "is_dnf": int(is_dnf[i]),
                    "is_mech_dnf": int(is_dnf[i] and engines[i] == "eng_b"),
                    "y_win": int(f_pos[i] == 1),
                    "car_r_mu": float(car_strength[i]),
                    "drv_r_mu": 0.0,
                    "quali_pace_z": float(quali_score[i]),
                    "fp_longrun_z": float(car_strength[i]),
                    "drv_racecraft": 0.0,
                    "comb_r_sd": 0.15,
                    "circ_overtake_diff": 0.9 if circ == "monaco" else 0.4,
                    "causal_sc_rate": 0.75 if circ in ("monaco", "jeddah") else 0.45,
                })
            rid += 1
    return pd.DataFrame(rows)


def test_prepare_features_permutation_invariant() -> None:
    df = _make_synthetic_race_history(n_seasons=2, rounds_per_season=3)
    shuf = df.sample(frac=1.0, random_state=55).reset_index(drop=True)
    f1 = prepare_finish_order_features(df).sort_values(["race_id", "driver_id"]).reset_index(drop=True)
    f2 = prepare_finish_order_features(shuf).sort_values(["race_id", "driver_id"]).reset_index(drop=True)
    for col in ("grid_rel_mean", "car_r_rel", "qp_rel", "pen_c", "grid_x_ov_c"):
        np.testing.assert_allclose(f1[col], f2[col], atol=1e-12, rtol=1e-12)


def test_finish_order_sum_invariants_and_monotonicity() -> None:
    df = _make_synthetic_race_history(n_seasons=4, rounds_per_season=6)
    tr = df[df["season"] < 2024].copy()
    te_race = df[(df["season"] == 2024) & (df["round"] == 1)].copy().reset_index(drop=True)
    mdl = FinishOrderRankModel(FinishOrderConfig(l2_reg=5.0, min_train_season=2021, n_sims=4000)).fit(tr, ref_season=2024.0)
    dp = np.full(len(te_race), 0.12)
    sim = mdl.simulate_race(te_race, dnf_probs=dp, n_sims=4000, seed=11)
    assert np.isclose(sim["fo_p_win"].sum(), 1.0, atol=1e-6)
    assert np.isclose(sim["fo_p_podium"].sum(), 3.0, atol=1e-6)
    assert np.isclose(sim["fo_p_top6"].sum(), 6.0, atol=1e-6)
    assert np.isclose(sim["fo_p_top10"].sum(), 10.0, atol=1e-6)

    # Higher DNF risk must reduce Top-10 probability for that runner
    dp_hi = dp.copy()
    dp_hi[0] = 0.40
    sim_hi = mdl.simulate_race(te_race, dnf_probs=dp_hi, n_sims=4000, seed=11)
    assert float(sim_hi["fo_p_top10"].iloc[0]) < float(sim["fo_p_top10"].iloc[0])


def test_strict_causality_future_mutation() -> None:
    df = _make_synthetic_race_history(n_seasons=4, rounds_per_season=4)
    pert = df.copy()
    fut = pert["season"] == 2024
    pert.loc[fut, "position_num"] = 12
    pert.loc[fut, "is_dnf"] = 1
    pert.loc[fut, "laps"] = 5

    cols = ["car_r_mu", "drv_r_mu", "quali_pace_z", "fp_longrun_z", "drv_racecraft"]
    cfg = FinishOrderConfig(l2_reg=5.0, min_train_season=2021, n_sims=500)
    p1 = walk_forward_predict_hybrid_top10(df, cols, eval_seasons=[2023], cfg=cfg)
    p2 = walk_forward_predict_hybrid_top10(pert, cols, eval_seasons=[2023], cfg=cfg)
    np.testing.assert_allclose(p1["hybrid_p_top10"], p2["hybrid_p_top10"], atol=0.0, rtol=0.0)


def test_missing_fields_safe() -> None:
    df = _make_synthetic_race_history(n_seasons=3, rounds_per_season=4)
    df.loc[df["season"] == 2023, ["fp_longrun_z", "drv_racecraft", "quali_pos"]] = np.nan
    cols = ["car_r_mu", "drv_r_mu", "quali_pace_z", "fp_longrun_z", "drv_racecraft"]
    cfg = FinishOrderConfig(l2_reg=5.0, min_train_season=2021, n_sims=400)
    preds = walk_forward_predict_hybrid_top10(df, cols, eval_seasons=[2023], cfg=cfg)
    assert len(preds) > 0
    assert np.all(np.isfinite(preds["hybrid_p_top10"]))
    assert ((preds["hybrid_p_top10"] >= 0.0) & (preds["hybrid_p_top10"] <= 1.0)).all()
    for _, grp in preds.groupby("race_id"):
        assert np.isclose(grp["hybrid_p_top10"].sum(), min(10.0, float(len(grp))), atol=1e-6)
