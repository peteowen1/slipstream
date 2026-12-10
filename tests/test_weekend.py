"""Unit tests for the automated race-weekend pricer, coherent H2H/Top-5 simulation, and R2 safety guard."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from slipstream.models import simulate_race_markets
from slipstream.paths import PROCESSED
from slipstream.weekend import price_race_weekend


def test_simulate_race_markets_with_h2h_coherence():
    n = 20
    race_df = pd.DataFrame({
        "driver_id": [f"drv_{i:02d}" for i in range(n)],
        "driver_name": [f"Driver {i:02d}" for i in range(n)],
        "driver_code": [f"D{i:02d}" for i in range(n)],
        "constructor_lineage": [f"team_{i // 2}" for i in range(n)],
        "constructor_name": [f"Team {i // 2}" for i in range(n)],
    })
    utilities = np.linspace(2.0, -2.0, n)
    dnf = np.full(n, 0.10)

    sim_df, h2h_df = simulate_race_markets(
        race_df, utilities=utilities, dnf_probs=dnf, n_sims=4000, seed=123, return_h2h=True
    )

    assert abs(sim_df["sim_p_win"].sum() - 1.0) < 1e-6
    assert abs(sim_df["sim_p_podium"].sum() - 3.0) < 1e-6
    assert abs(sim_df["sim_p_top5"].sum() - 5.0) < 1e-6
    assert abs(sim_df["sim_p_top6"].sum() - 6.0) < 1e-6
    assert abs(sim_df["sim_p_top10"].sum() - 10.0) < 1e-6
    assert abs(sim_df.groupby("constructor_lineage")["sim_p_top_constructor"].first().sum() - 1.0) < 1e-6

    # Pairwise H2H matrix antisymmetry & monotonicity
    assert h2h_df.shape == (n, n)
    for i in range(n):
        assert h2h_df.iloc[i, i] == 0.0
    for i in range(n):
        for j in range(i + 1, n):
            assert abs(h2h_df.iloc[i, j] + h2h_df.iloc[j, i] - 1.0) < 1e-6
    assert h2h_df.loc["drv_00", "drv_19"] > 0.85


def test_weekend_pricer_replay_2026_abu_dhabi(tmp_path: Path):
    out_file = tmp_path / "wknd_2026_r23.json"
    res = price_race_weekend(
        season=2026,
        round_num=23,
        stage="post_quali",
        n_sims=3000,
        seed=42,
        save=True,
        out_path=out_file,
    )
    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["mode"] == "replay"
    assert loaded["season"] == 2026
    assert loaded["round"] == 23
    assert loaded["stage"] == "post_quali"
    assert loaded["n_train_races"] >= 300
    assert abs(loaded["coherence"]["sum_p_win"] - 1.0) < 1e-3
    assert abs(loaded["coherence"]["sum_p_top_constructor"] - 1.0) < 1e-3
    assert abs(loaded["coherence"]["sum_p_podium"] - 3.0) < 1e-3
    assert abs(loaded["coherence"]["sum_p_top5"] - 5.0) < 1e-3
    assert abs(loaded["coherence"]["sum_p_top6"] - 6.0) < 1e-3
    assert abs(loaded["coherence"]["sum_p_top10"] - 10.0) < 1e-3
    assert len(loaded["drivers"]) >= 20
    assert len(loaded["constructors"]) >= 10
    assert len(loaded["h2h_pairs"]) >= 10
    for pair in loaded["h2h_pairs"]:
        assert abs(pair["p_a_beats_b"] + pair["p_b_beats_a"] - 1.0) < 1e-3


def test_weekend_pricer_live_2027_with_grid_overrides(tmp_path: Path):
    overrides = [
        {"driver_code": "VER", "quali_pos": 1, "grid": 1, "quali_gap_pct": 0.0},
        {"driver_code": "NOR", "quali_pos": 2, "grid": 7, "quali_gap_pct": 0.12},  # 5-place grid penalty
    ]
    res = price_race_weekend(
        season=2027,
        round_num=1,
        stage="post_quali",
        grid_overrides=overrides,
        is_wet=0.0,
        n_sims=3000,
        seed=7,
        save=False,
    )
    assert res["mode"] == "live"
    assert res["season"] == 2027
    assert res["round"] == 1
    by_code = {d["driver_code"]: d for d in res["drivers"]}
    assert by_code["VER"]["grid"] == 1
    assert by_code["NOR"]["grid"] == 7
    assert by_code["NOR"]["grid_penalty_places"] == 5.0
    assert by_code["VER"]["p_win"] > by_code["NOR"]["p_win"]
    assert abs(res["coherence"]["sum_p_win"] - 1.0) < 1e-3


def test_weekend_pricer_post_fp_emits_coherent_pole_probs():
    res = price_race_weekend(
        season=2026,
        round_num=10,
        stage="post_fp",
        n_sims=2000,
        seed=42,
        save=False,
    )
    assert res["stage"] == "post_fp"
    assert abs(res["coherence"]["sum_p_pole"] - 1.0) < 1e-3
    assert all("p_pole" in d and "fair_pole_odds" in d for d in res["drivers"])
    con_pole_sum = sum(c["p_constructor_pole"] for c in res["constructors"])
    assert abs(con_pole_sum - 1.0) < 1e-3


def test_r2_prefix_safety_guard(tmp_path: Path, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "publish_r2", Path(__file__).resolve().parents[1] / "scripts" / "06_publish_r2.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    dummy = tmp_path / "test.json"
    dummy.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "dummy_acc")
    monkeypatch.setenv("CLOUDFLARE_R2_TOKEN", "dummy_tok")
    ok, msg = mod.upload_json_to_r2(dummy, "other_sport/test.json")
    assert not ok
    assert "refusing to write outside" in msg
