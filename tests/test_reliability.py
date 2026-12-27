"""Unit & causality tests for slipstream.reliability (F1 TO_BE_CLASSIFIED)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from slipstream.reliability import (
    ClassificationHazardConfig,
    ClassificationHazardModel,
    compute_causal_classification_features,
    compute_fia_classified,
    walk_forward_predict_classification,
)


def _make_synthetic_f1(n_seasons: int = 4, rounds_per_season: int = 6) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows: list[dict] = []
    drivers = [f"drv_{i}" for i in range(6)]
    cars = ["team_fast", "team_fast", "team_mid", "team_mid", "team_fragile", "team_fragile"]
    engines = ["eng_good", "eng_good", "eng_good", "eng_good", "eng_bad", "eng_bad"]
    circuits = ["catalunya", "monaco", "hungaroring", "jeddah", "silverstone", "marina_bay"]

    rid = 1
    for s in range(2021, 2021 + n_seasons):
        for r in range(1, rounds_per_season + 1):
            circ = circuits[(r - 1) % len(circuits)]
            max_laps = 50
            for idx, d in enumerate(drivers):
                grid = idx + 1
                p_dnf = 0.05 + 0.18 * (cars[idx] == "team_fragile") + 0.08 * (circ in ("monaco", "jeddah", "marina_bay"))
                is_dnf = int(rng.random() < p_dnf)
                is_mech = int(is_dnf == 1 and cars[idx] == "team_fragile")
                laps = int(rng.integers(5, 42)) if is_dnf else max_laps
                rows.append({
                    "race_id": rid,
                    "season": s,
                    "round": r,
                    "circuit_id": circ,
                    "driver_id": d,
                    "constructor_id": cars[idx],
                    "constructor_lineage": cars[idx],
                    "engine_id": engines[idx],
                    "grid_pos": grid,
                    "quali_pos": grid,
                    "laps": laps,
                    "position_text": "DNF" if is_dnf else str(grid),
                    "is_dnf": is_dnf,
                    "is_mech_dnf": is_mech,
                })
            rid += 1
    return pd.DataFrame(rows)


def test_fia_90pct_classification_rule() -> None:
    df = pd.DataFrame({
        "race_id": [1, 1, 1, 1],
        "laps": [50, 45, 44, 50],
        "position_text": ["1", "DNF", "DNF", "DSQ"],
    })
    # floor(0.90 * 50) = 45 -> laps 45 is classified, 44 is not, DSQ is not
    assert compute_fia_classified(df).tolist() == [1, 1, 0, 0]


def test_strict_causality_future_mutation() -> None:
    base = _make_synthetic_f1(n_seasons=4, rounds_per_season=6)
    pert = base.copy()
    mask_fut = pert["season"] >= 2024
    pert.loc[mask_fut, "laps"] = 0
    pert.loc[mask_fut, "position_text"] = "DNF"
    pert.loc[mask_fut, "is_dnf"] = 1
    pert.loc[mask_fut, "is_mech_dnf"] = 1

    f_base = compute_causal_classification_features(base)
    f_pert = compute_causal_classification_features(pert)
    m_pre = f_base["season"] < 2024
    for col in ("c_g_cls", "c_car_m", "c_eng_m", "c_drv_nm", "c_circ_cls", "c_drv_starts"):
        np.testing.assert_allclose(f_base.loc[m_pre, col], f_pert.loc[m_pre, col], atol=0.0, rtol=0.0)


def test_within_race_permutation_invariance() -> None:
    base = _make_synthetic_f1(n_seasons=3, rounds_per_season=4)
    shuf = base.sample(frac=1.0, random_state=99).reset_index(drop=True)
    f_base = compute_causal_classification_features(base).sort_values(["race_id", "driver_id"]).reset_index(drop=True)
    f_shuf = compute_causal_classification_features(shuf).sort_values(["race_id", "driver_id"]).reset_index(drop=True)
    for col in ("c_g_cls", "c_car_m", "c_eng_m", "c_drv_nm", "c_circ_cls", "grid_lin", "quali_pos_c"):
        np.testing.assert_allclose(f_base[col], f_shuf[col], atol=0.0, rtol=0.0)


def test_cold_start_and_missing_fields_safe() -> None:
    base = _make_synthetic_f1(n_seasons=4, rounds_per_season=5)
    # Add a brand-new debutant driver, unseen constructor, unseen circuit (madrid), missing quali/grid/engine
    new_row = pd.DataFrame([{
        "race_id": 999,
        "season": 2025,
        "round": 1,
        "circuit_id": "madrid",
        "driver_id": "rookie_x",
        "constructor_id": "cadillac",
        "constructor_lineage": "cadillac",
        "engine_id": None,
        "grid_pos": np.nan,
        "quali_pos": np.nan,
        "laps": 50,
        "position_text": "18",
        "is_dnf": 0,
        "is_mech_dnf": 0,
    }])
    df = pd.concat([base, new_row], ignore_index=True)
    cfg = ClassificationHazardConfig(min_train_season=2021)
    preds = walk_forward_predict_classification(df, eval_seasons=[2025], cfg=cfg)
    assert len(preds) == 1
    p = float(preds["p_classified"].iloc[0])
    assert np.isfinite(p) and 0.0 < p < 1.0
    assert np.isclose(p + float(preds["p_unclassified"].iloc[0]), 1.0)


def test_directional_physics_effects_on_fitted_model() -> None:
    base = _make_synthetic_f1(n_seasons=5, rounds_per_season=6)
    feat = compute_causal_classification_features(base)
    mdl = ClassificationHazardModel(ClassificationHazardConfig(l2_reg=2.0, min_train_season=2021)).fit(feat, ref_season=2026.0)

    # Probe rows holding baseline constant and shifting one physical lever at a time
    ref = feat.iloc[[len(feat) - 1]].copy()
    ref["c_car_m"] = 0.0
    ref["c_eng_m"] = 0.0
    ref["c_circ_cls"] = 0.0
    ref["is_street_walled"] = 0.0
    ref["is_rr_yr"] = 0.0
    ref["grid_lin"] = 4.0
    ref["quali_pos_c"] = np.log(4.0)
    ref["log_starts"] = np.log1p(50.0)

    p_ref = float(mdl.predict_proba(ref)[0])
    hi_car = ref.assign(c_car_m=0.12)
    street = ref.assign(is_street_walled=1.0)
    back = ref.assign(grid_lin=20.0, quali_pos_c=np.log(20.0))
    assert float(mdl.predict_proba(hi_car)[0]) < p_ref
    assert float(mdl.predict_proba(street)[0]) < p_ref
    assert float(mdl.predict_proba(back)[0]) < p_ref


def test_real_data_end_to_end_when_present() -> None:
    from pathlib import Path

    p_feat = Path(r"C:\dev\slipstream\data\processed\f1_features.parquet")
    p_res = Path(r"C:\dev\slipstream\data\raw\f1_results.parquet")
    if not (p_feat.exists() and p_res.exists()):
        return
    feat = pd.read_parquet(p_feat)
    res = pd.read_parquet(p_res)
    if "engine_id" not in feat.columns and "engine_id" in res.columns:
        feat = feat.merge(res[["race_id", "driver_id", "engine_id"]], on=["race_id", "driver_id"], how="left")
    wf = walk_forward_predict_classification(feat, eval_seasons=[2025, 2026])
    assert len(wf) > 800
    assert wf["p_classified"].notna().all()
    assert ((wf["p_classified"] > 0.0) & (wf["p_classified"] < 1.0)).all()
    # Must nail 2026 PU reg-reset directionally lower than 2025
    assert wf.loc[wf["season"] == 2026, "p_classified"].mean() < wf.loc[wf["season"] == 2025, "p_classified"].mean()
