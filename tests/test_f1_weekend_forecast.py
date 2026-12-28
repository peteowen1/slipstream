"""Unit and integration tests for the v1.3 F1 GP weekend forecast exporter."""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from slipstream.features import build_feature_table
from slipstream.weekend import (
    MARKET_REGISTRY_IDS,
    MODEL_VERSION,
    R2_BUCKET,
    R2_WEEKEND_KEY,
    build_wrangler_r2_put_cmd,
    export_f1_weekend_forecast,
    normalize_export_stage,
    resolve_target_race,
    round_preserving_sum,
    upload_weekend_forecast_r2,
    validate_weekend_forecast_payload,
)


def _load_exporter_cli_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "export_f1_weekend_forecast.py"
    spec = importlib.util.spec_from_file_location("export_f1_weekend_forecast", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def real_feature_bundle():
    """Build the real historical v1.3 feature table once for module integration tests."""
    return build_feature_table(save=False)


def test_round_preserving_sum_invariants():
    # Single-winner awkward fractions
    p1 = round_preserving_sum([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], target_sum=1.0, decimals=6)
    assert abs(sum(p1) - 1.0) < 1e-9
    assert all(0.0 <= p <= 1.0 for p in p1)

    # Podium (sum=3.0) with saturated probabilities
    p3 = round_preserving_sum([1.0, 0.9999999, 0.5000001, 0.3333333, 0.1666667], target_sum=3.0, decimals=6)
    assert abs(sum(p3) - 3.0) < 1e-9
    assert all(0.0 <= p <= 1.0 for p in p3)

    # Top 10 (sum=10.0) across 20 cars
    raw20 = [0.95] * 5 + [0.65] * 5 + [0.35] * 5 + [0.05] * 5
    p10 = round_preserving_sum(raw20, target_sum=10.0, decimals=6)
    assert abs(sum(p10) - 10.0) < 1e-9
    assert all(0.0 <= p <= 1.0 for p in p10)


def test_normalize_export_stage():
    assert normalize_export_stage("pre_weekend") == ("pre_weekend", "pre_weekend")
    assert normalize_export_stage("post_fp2") == ("post_fp2", "post_fp")
    assert normalize_export_stage("post_fp") == ("post_fp2", "post_fp")
    assert normalize_export_stage("post_quali") == ("post_quali", "post_quali")
    with pytest.raises(ValueError, match="Unknown stage"):
        normalize_export_stage("post_sprint_invalid")


def test_resolve_target_race_modes(real_feature_bundle):
    feat_df, _ = real_feature_bundle

    # Off-season auto-detect picks latest completed 2026 GP (Round 23 Abu Dhabi)
    s, r = resolve_target_race(
        feat_df, now_utc=datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)
    )
    assert (s, r) == (2026, 23)

    # Within 10 days of 2027 Bahrain GP (2027-03-14) auto-detect picks 2027 R1
    s_live, r_live = resolve_target_race(
        feat_df, now_utc=datetime(2027, 3, 10, 12, 0, tzinfo=timezone.utc)
    )
    assert (s_live, r_live) == (2027, 1)

    # Explicit upcoming flag selects 2027 R1
    s_up, r_up = resolve_target_race(
        feat_df, upcoming=True, now_utc=datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)
    )
    assert (s_up, r_up) == (2027, 1)

    # Explicit season/round honored verbatim
    assert resolve_target_race(feat_df, season=2026, round_num=10) == (2026, 10)


def test_wrangler_r2_command_and_prefix_guard(tmp_path: Path, monkeypatch):
    sample = tmp_path / "f1_weekend_forecast.json"
    sample.write_text("{}", encoding="utf-8")

    cmd = build_wrangler_r2_put_cmd(sample, bucket=R2_BUCKET, object_key=R2_WEEKEND_KEY)
    assert cmd[1:] == [
        "wrangler",
        "r2",
        "object",
        "put",
        "inthegame-data/f1/f1_weekend_forecast.json",
        "--file",
        str(sample),
        "--content-type",
        "application/json",
        "--remote",
    ]

    # Prefix safety guard refuses non-f1 keys
    with pytest.raises(ValueError, match="Refusing to write outside"):
        build_wrangler_r2_put_cmd(sample, bucket=R2_BUCKET, object_key="afl/f1_weekend_forecast.json")

    ok_bad, msg_bad = upload_weekend_forecast_r2(sample, object_key="other/test.json")
    assert not ok_bad
    assert "Refusing to write outside" in msg_bad

    # Mocked subprocess succeeds cleanly
    class _FakeProc:
        returncode = 0
        stdout = "Upload complete."
        stderr = ""

    captured = {}

    def _fake_run(args, **kwargs):
        captured["args"] = args
        return _FakeProc()

    monkeypatch.setattr("slipstream.weekend.subprocess.run", _fake_run)
    ok, msg = upload_weekend_forecast_r2(sample)
    assert ok
    assert "Upload complete" in msg
    assert "--remote" in captured["args"]
    assert "inthegame-data/f1/f1_weekend_forecast.json" in captured["args"]

    # CLI defaults --upload-r2 to False
    cli_mod = _load_exporter_cli_module()
    parsed = cli_mod.parse_args([])
    assert parsed.upload_r2 is False


@pytest.mark.parametrize(
    ("stage_arg", "expected_stage", "expected_top_con_proven"),
    [
        ("pre_weekend", "pre_weekend", False),
        ("post_fp2", "post_fp2", True),
        ("post_quali", "post_quali", True),
    ],
)
def test_real_data_2026_abu_dhabi_all_stages_and_oos_gating(
    real_feature_bundle,
    tmp_path: Path,
    stage_arg: str,
    expected_stage: str,
    expected_top_con_proven: bool,
):
    feat_df, engine = real_feature_bundle
    out_file = tmp_path / f"f1_weekend_{stage_arg}.json"
    payload = export_f1_weekend_forecast(
        season=2026,
        round_num=23,
        stage=stage_arg,
        n_sims=3000,
        seed=42,
        save=True,
        out_path=out_file,
        feat_df=feat_df,
        engine=engine,
    )

    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    validate_weekend_forecast_payload(loaded)

    assert loaded["model_version"] == MODEL_VERSION
    assert loaded["season"] == 2026
    assert loaded["round"] == 23
    assert loaded["gp_name"] == "Abu Dhabi Grand Prix"
    assert loaded["race_start_utc"] == "2026-12-06T13:00:00Z"
    assert loaded["stage"] == expected_stage
    assert loaded["mode"] == "replay"
    assert loaded["generated_utc"].endswith("Z")

    mkts = loaded["markets"]
    assert set(mkts.keys()) == {
        "top_constructor",
        "race_winner",
        "podium",
        "top5",
        "top6",
        "top10",
        "to_be_classified",
        "pole",
        "h2h",
        "safety_car",
    }

    # Exact probability sums
    assert abs(sum(r["p_model"] for r in mkts["top_constructor"]) - 1.0) < 1e-6
    assert abs(sum(r["p_model"] for r in mkts["race_winner"]) - 1.0) < 1e-6
    assert abs(sum(r["p_model"] for r in mkts["pole"]) - 1.0) < 1e-6
    assert abs(sum(r["p_model"] for r in mkts["podium"]) - 3.0) < 1e-6
    assert abs(sum(r["p_model"] for r in mkts["top5"]) - 5.0) < 1e-6
    assert abs(sum(r["p_model"] for r in mkts["top6"]) - 6.0) < 1e-6
    assert abs(sum(r["p_model"] for r in mkts["top10"]) - 10.0) < 1e-6
    assert abs(sum(r["p_model"] for r in mkts["safety_car"]) - 1.0) < 1e-6
    assert len(mkts["to_be_classified"]) >= 18
    for row in mkts["to_be_classified"]:
        assert abs(row["p_model"] + row["p_no"] - 1.0) < 1e-6
    for pair in mkts["h2h"]:
        assert abs(pair["p_a"] + pair["p_b"] - 1.0) < 1e-6

    # Strict oos_proven gating
    assert all(r["oos_proven"] is expected_top_con_proven for r in mkts["top_constructor"])
    expected_pq_proven = expected_stage == "post_quali"
    for pq_mkt in ("top6", "top10", "to_be_classified"):
        assert all(r["oos_proven"] is expected_pq_proven for r in mkts[pq_mkt])
        assert all(r["registry_id"] == MARKET_REGISTRY_IDS[pq_mkt] for r in mkts[pq_mkt])
    for non_proven_mkt in ("race_winner", "podium", "top5", "pole", "h2h", "safety_car"):
        assert all(r["oos_proven"] is False for r in mkts[non_proven_mkt])
        assert all(r["registry_id"] == MARKET_REGISTRY_IDS[non_proven_mkt] for r in mkts[non_proven_mkt])

    assert all(
        r["registry_id"] == MARKET_REGISTRY_IDS["top_constructor"]
        for r in mkts["top_constructor"]
    )


def test_pole_market_has_zero_quali_leakage_in_post_quali(real_feature_bundle):
    feat_df, engine = real_feature_bundle
    p_fp2 = export_f1_weekend_forecast(
        season=2026,
        round_num=23,
        stage="post_fp2",
        n_sims=1000,
        seed=42,
        save=False,
        feat_df=feat_df,
        engine=engine,
    )
    p_quali = export_f1_weekend_forecast(
        season=2026,
        round_num=23,
        stage="post_quali",
        n_sims=1000,
        seed=42,
        save=False,
        feat_df=feat_df,
        engine=engine,
    )
    # Pole probabilities in post_quali must come strictly from post_fp2 model (zero quali leakage)
    assert p_quali["pole_stage"] == "post_fp2"
    assert p_quali["pole_closed"] is True
    assert p_fp2["pole_closed"] is False
    fp2_pole = {r["driver_id"]: r["p_model"] for r in p_fp2["markets"]["pole"]}
    quali_pole = {r["driver_id"]: r["p_model"] for r in p_quali["markets"]["pole"]}
    assert fp2_pole == quali_pole


def test_real_data_upcoming_2027_bahrain_pre_weekend(real_feature_bundle):
    feat_df, engine = real_feature_bundle
    payload = export_f1_weekend_forecast(
        season=2027,
        round_num=1,
        stage="pre_weekend",
        n_sims=2000,
        seed=42,
        save=False,
        feat_df=feat_df,
        engine=engine,
    )
    validate_weekend_forecast_payload(payload)
    assert payload["mode"] == "live"
    assert payload["gp_name"] == "Bahrain Grand Prix"
    assert payload["race_start_utc"] == "2027-03-14T15:00:00Z"
    assert len(payload["markets"]["top_constructor"]) >= 10
    assert len(payload["markets"]["race_winner"]) >= 20
    # Pre-weekend must NEVER mark top_constructor as oos_proven
    assert all(r["oos_proven"] is False for r in payload["markets"]["top_constructor"])


def test_validate_payload_rejects_broken_invariants(real_feature_bundle):
    feat_df, engine = real_feature_bundle
    payload = export_f1_weekend_forecast(
        season=2026,
        round_num=23,
        stage="pre_weekend",
        n_sims=1000,
        seed=42,
        save=False,
        feat_df=feat_df,
        engine=engine,
    )

    # 1. Tampering oos_proven=True on pre_weekend top_constructor must fail
    bad_oos = json.loads(json.dumps(payload))
    bad_oos["markets"]["top_constructor"][0]["oos_proven"] = True
    with pytest.raises(ValueError, match="oos_proven"):
        validate_weekend_forecast_payload(bad_oos)

    # 2. Tampering oos_proven=True on race_winner must fail
    bad_rw = json.loads(json.dumps(payload))
    bad_rw["markets"]["race_winner"][0]["oos_proven"] = True
    with pytest.raises(ValueError, match="oos_proven"):
        validate_weekend_forecast_payload(bad_rw)

    # 3. Tampering probability sum must fail
    bad_sum = json.loads(json.dumps(payload))
    bad_sum["markets"]["top_constructor"][0]["p_model"] += 0.05
    with pytest.raises(ValueError, match="sum to"):
        validate_weekend_forecast_payload(bad_sum)

    # 4. Tampering H2H pair sum must fail
    bad_h2h = json.loads(json.dumps(payload))
    bad_h2h["markets"]["h2h"][0]["p_b"] += 0.05
    with pytest.raises(ValueError, match="H2H pair"):
        validate_weekend_forecast_payload(bad_h2h)


def test_cli_end_to_end_writes_valid_json(real_feature_bundle, tmp_path: Path, monkeypatch):
    cli_mod = _load_exporter_cli_module()
    monkeypatch.setattr("slipstream.weekend.build_feature_table", lambda save=False: real_feature_bundle)

    out_file = tmp_path / "cli_weekend.json"
    rc = cli_mod.main([
        "--season", "2026",
        "--round", "23",
        "--stage", "post_fp2",
        "--n-sims", "2000",
        "--out", str(out_file),
    ])
    assert rc == 0
    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    validate_weekend_forecast_payload(loaded)
    assert loaded["stage"] == "post_fp2"
    assert all(r["oos_proven"] is True for r in loaded["markets"]["top_constructor"])
    assert all(r["oos_proven"] is False for r in loaded["markets"]["race_winner"])

