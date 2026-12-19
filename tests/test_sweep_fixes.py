"""Regression tests: next_race date logic, Sportsbet failure visibility, OpenF1 cache protection."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from slipstream import live
from slipstream.ingest_openf1 import _write_unless_worse
from slipstream.live import CALENDAR_2027, next_race


def test_next_race_follows_date():
    assert next_race(datetime(2026, 12, 20, tzinfo=timezone.utc))["round"] == 1
    assert next_race(datetime(2027, 3, 15, tzinfo=timezone.utc))["round"] == 2
    assert next_race(datetime(2027, 6, 7, tzinfo=timezone.utc))["round"] == 9
    assert next_race(datetime(2028, 1, 1, tzinfo=timezone.utc)) is CALENDAR_2027[-1]


def test_sportsbet_failure_is_logged(monkeypatch, capsys):
    class R:
        status_code = 503

    monkeypatch.setattr(live.requests, "get", lambda *a, **k: R())
    out = live.fetch_sportsbet_f1_live()
    assert out == {"wdc": {}, "wcc": {}, "events": {}}
    assert "HTTP 503" in capsys.readouterr().out


def test_openf1_write_keeps_larger_cache(tmp_path, capsys):
    path = tmp_path / "x.parquet"
    pd.DataFrame({"a": [1, 2, 3]}).to_parquet(path)
    _write_unless_worse(pd.DataFrame({"a": [1]}), path, "practice")
    assert len(pd.read_parquet(path)) == 3
    _write_unless_worse(pd.DataFrame(), path, "practice")
    assert len(pd.read_parquet(path)) == 3
    _write_unless_worse(pd.DataFrame({"a": [1, 2, 3, 4]}), path, "practice")
    assert len(pd.read_parquet(path)) == 4
    assert "WARNING" in capsys.readouterr().out
