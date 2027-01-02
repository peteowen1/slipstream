"""Tests for slipstream.weather (sportweather v0.2.0 F1 integration)."""

from __future__ import annotations

import math

import pytest

from slipstream.circuits import CIRCUIT_PROFILES
from slipstream.weather import (
    CIRCUIT_TO_SPORTWEATHER_VENUE,
    compute_f1_weather_physics,
    fetch_race_weather,
    fetch_race_weather_safe,
    lookup_f1_circuit,
    resolve_sportweather_venue_name,
)

sportweather = pytest.importorskip("sportweather")


def test_all_active_circuits_resolve_in_sportweather():
    """Every active F1 circuit in CIRCUIT_TO_SPORTWEATHER_VENUE resolves cleanly in sportweather."""
    assert len(CIRCUIT_TO_SPORTWEATHER_VENUE) == 25
    for cid in CIRCUIT_TO_SPORTWEATHER_VENUE:
        assert cid in CIRCUIT_PROFILES, f"{cid} missing from CIRCUIT_PROFILES"
        info = lookup_f1_circuit(cid)
        assert info["found"] is True, f"{cid} did not resolve in sportweather"
        assert info["circuit_id"] == cid
        assert math.isfinite(info["lat"]) and -90.0 <= info["lat"] <= 90.0
        assert math.isfinite(info["lon"]) and -180.0 <= info["lon"] <= 180.0
        assert math.isfinite(info["elevation_m"])
        assert info["timezone"] and "/" in info["timezone"]


def test_kebab_case_and_alias_resolution():
    """F1DB kebab-case and GP aliases map to the exact same canonical sportweather venues."""
    cases = [
        ("spa-francorchamps", "spa", "Circuit de Spa-Francorchamps"),
        ("las-vegas", "vegas", "Las Vegas Strip Circuit"),
        ("mexico-city", "rodriguez", "Autodromo Hermanos Rodriguez"),
        ("sakhir", "bahrain", "Bahrain International Circuit"),
        ("madring", "madrid", "IFEMA Madrid Street Circuit"),
        ("austin", "americas", "Circuit of the Americas"),
    ]
    for raw_id, expected_cid, expected_venue in cases:
        assert resolve_sportweather_venue_name(raw_id) == expected_venue
        info = lookup_f1_circuit(raw_id)
        assert info["found"] is True
        assert info["circuit_id"] == expected_cid
        assert info["venue"] == expected_venue


def test_f1_weather_physics_invariants():
    """Mexico altitude air density, rain wetness, and Singapore heat follow physics."""
    mexico = compute_f1_weather_physics(temp_c=22.0, rel_humidity=45.0, elevation_m=2240.0)
    silverstone = compute_f1_weather_physics(temp_c=16.0, rel_humidity=60.0, elevation_m=153.0)
    wet_spa = compute_f1_weather_physics(
        temp_c=14.0, rel_humidity=90.0, wind_kmh=28.0, rain_mm=6.0, pre_rain_6h_mm=4.0, elevation_m=420.0
    )
    singapore = compute_f1_weather_physics(temp_c=31.0, rel_humidity=82.0, wind_kmh=6.0, elevation_m=4.0)

    # High-altitude Mexico City has substantially thinner air (~22% lower density than sea level)
    assert mexico["air_density_kgm3"] < 0.98
    assert silverstone["air_density_kgm3"] > 1.18
    assert mexico["carry_index"] > silverstone["carry_index"] + 0.20

    # Dry vs wet track severity
    assert silverstone["wet_track_index"] == pytest.approx(0.0, abs=1e-9)
    assert wet_spa["wet_track_index"] > 0.80
    assert wet_spa["wind_disruption"] > silverstone["wind_disruption"]

    # Heat stress at humid night race in Singapore exceeds cool Silverstone
    assert singapore["heat_stress_c"] > silverstone["heat_stress_c"] + 12.0


def test_fetch_race_weather_delegates_forecast_mode(monkeypatch):
    """fetch_race_weather enforces sport='f1', default mode='forecast', and shared cache."""
    captured = {}

    def fake_fetch_kickoff_window(**kwargs):
        captured.update(kwargs)
        return {
            "venue": "Silverstone Circuit",
            "kickoff_utc": "2027-07-04T14:00:00+00:00",
            "timezone": "Europe/London",
            "lat": 52.0786,
            "lon": -1.0169,
            "elevation_m": 153.0,
            "roof_type": "open",
            "is_roof_closed": False,
            "pre_rain_6h_mm": 1.5,
            "match_rain_mm": 3.2,
            "temp_mean_c": 17.5,
            "wind_mean_kmh": 18.0,
            "wind_gust_max_kmh": 31.0,
            "humidity_mean": 78.0,
            "air_density_kgm3": 1.19,
            "carry_index": 1.03,
            "wet_ball_index": 0.61,
            "wind_disruption": 0.35,
            "heat_stress_c": 15.2,
        }

    monkeypatch.setattr(sportweather, "fetch_kickoff_window", fake_fetch_kickoff_window)

    res = fetch_race_weather("silverstone", "2027-07-04 15:00")
    assert captured["venue"] == "Silverstone Circuit"
    assert captured["sport"] == "f1"
    assert captured["mode"] == "forecast"
    assert captured["duration_hours"] == 2
    assert captured["cache"] == "default"
    assert res["circuit_id"] == "silverstone"
    assert res["wet_track_index"] == pytest.approx(0.61)
    assert res["source"] == "sportweather_open_meteo_forecast"


def test_fetch_race_weather_safe_returns_none_on_error(monkeypatch):
    """fetch_race_weather_safe degrades cleanly when offline or outside forecast horizon."""
    def boom(**kwargs):
        raise RuntimeError("network offline")

    monkeypatch.setattr(sportweather, "fetch_kickoff_window", boom)
    assert fetch_race_weather_safe("monaco", "2027-05-30 15:00") is None
