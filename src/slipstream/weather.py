"""Pre-weekend Formula 1 circuit weather & physics via shared `sportweather` v0.2.0.

Wraps the shared `sportweather` registry (25 active F1 circuits, Open-Meteo
Parquet cache, and air-density / wet-surface / wind-heat physics) while
respecting slipstream's strict stage-leakage discipline (`D-08`):

- `fetch_race_weather()` defaults to `mode="forecast"` (strictly pre-race
  Open-Meteo forecast) and NEVER auto-injects observed post-race telemetry
  into `pre_weekend` or `post_quali` model features.
- `compute_f1_weather_physics()` delegates directly to `sportweather` so
  air-density (critical at Mexico City 2,240m, Interlagos 786m, Red Bull Ring
  677m), wet-surface severity, and cockpit/tyre heat stress stay bit-for-bit
  consistent across all verses.
"""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path
from typing import Any, Optional, Union

from .circuits import canonical_circuit

# Canonical slipstream circuit_id -> sportweather venues.csv canonical name (sport="f1")
CIRCUIT_TO_SPORTWEATHER_VENUE: dict[str, str] = {
    "albert_park": "Albert Park Circuit",
    "americas": "Circuit of the Americas",
    "bahrain": "Bahrain International Circuit",
    "baku": "Baku City Circuit",
    "catalunya": "Circuit de Barcelona-Catalunya",
    "hungaroring": "Hungaroring",
    "imola": "Autodromo Enzo e Dino Ferrari",
    "interlagos": "Autodromo Jose Carlos Pace",
    "jeddah": "Jeddah Corniche Circuit",
    "losail": "Lusail International Circuit",
    "madrid": "IFEMA Madrid Street Circuit",
    "marina_bay": "Marina Bay Street Circuit",
    "miami": "Hard Rock Stadium",
    "monaco": "Circuit de Monaco",
    "monza": "Autodromo Nazionale Monza",
    "red_bull_ring": "Red Bull Ring",
    "rodriguez": "Autodromo Hermanos Rodriguez",
    "shanghai": "Shanghai International Circuit",
    "silverstone": "Silverstone Circuit",
    "spa": "Circuit de Spa-Francorchamps",
    "suzuka": "Suzuka International Racing Course",
    "vegas": "Las Vegas Strip Circuit",
    "villeneuve": "Circuit Gilles Villeneuve",
    "yas_marina": "Yas Marina Circuit",
    "zandvoort": "Circuit Zandvoort",
}


def _require_sportweather():
    try:
        import sportweather as sw
    except ImportError as exc:  # pragma: no cover - guarded fallback
        raise ImportError(
            "Package 'sportweather' (>= 0.2.0) is required for F1 weather features. "
            "Install via: pip install 'git+https://github.com/peteowen1/sportweather.git#subdirectory=python'"
        ) from exc
    return sw


def resolve_sportweather_venue_name(circuit_id: str) -> str:
    """Map any slipstream/F1DB/Jolpica circuit ID or alias to its sportweather venue name."""
    cid = canonical_circuit(circuit_id)
    return CIRCUIT_TO_SPORTWEATHER_VENUE.get(cid, str(circuit_id or "").strip())


def lookup_f1_circuit(circuit_id: str) -> dict[str, Any]:
    """Look up circuit coordinates, elevation, roof type, and timezone via `sportweather`.

    Parameters
    ----------
    circuit_id:
        Canonical slipstream circuit_id (e.g. ``"silverstone"``, ``"rodriguez"``),
        F1DB kebab-case slug (e.g. ``"spa-francorchamps"``, ``"mexico-city"``),
        or Grand Prix / venue name.

    Returns
    -------
    dict with keys: ``circuit_id``, ``venue``, ``country``, ``lat``, ``lon``,
    ``elevation_m``, ``roof_type``, ``timezone``, ``found``.
    """
    sw = _require_sportweather()
    cid = canonical_circuit(circuit_id)
    query = resolve_sportweather_venue_name(circuit_id)
    lu = sw.lookup_venue(query, sport="f1")
    row = lu.iloc[0]
    venue_val = row.get("venue")
    found = venue_val is not None and str(venue_val) != "nan" and venue_val == venue_val

    if not found:
        return {
            "circuit_id": cid,
            "venue": None,
            "country": None,
            "lat": float("nan"),
            "lon": float("nan"),
            "elevation_m": float("nan"),
            "roof_type": "open",
            "timezone": "UTC",
            "found": False,
        }

    return {
        "circuit_id": cid,
        "venue": str(row["venue"]),
        "country": str(row["country"]),
        "lat": float(row["lat"]),
        "lon": float(row["lon"]),
        "elevation_m": float(row["elevation_m"]),
        "roof_type": str(row["roof_type"]),
        "timezone": str(row["timezone"]),
        "found": True,
    }


def compute_f1_weather_physics(
    temp_c: float,
    *,
    rel_humidity: float = 50.0,
    wind_kmh: float = 0.0,
    wind_gust_kmh: Optional[float] = None,
    rain_mm: float = 0.0,
    pre_rain_6h_mm: float = 0.0,
    elevation_m: float = 0.0,
    pressure_hpa: Optional[float] = None,
) -> dict[str, float]:
    """Compute F1 air-density, wet-track severity, wind disruption, and heat stress via `sportweather`."""
    sw = _require_sportweather()
    pres = float("nan") if pressure_hpa is None else float(pressure_hpa)
    gust = float("nan") if wind_gust_kmh is None else float(wind_gust_kmh)

    ad = sw.air_density_index(
        temp_c=float(temp_c),
        pressure_hpa=pres,
        rel_humidity=float(rel_humidity),
        elevation_m=float(elevation_m),
    )
    wb = float(
        sw.wet_ball_index(
            pre_rain_6h_mm=float(pre_rain_6h_mm),
            match_rain_mm=float(rain_mm),
            roof_type="open",
        )[0]
    )
    wh = sw.wind_heat_stress(
        temp_c=float(temp_c),
        rel_humidity=float(rel_humidity),
        wind_kmh=float(wind_kmh),
        wind_gust_kmh=gust,
        roof_type="open",
    )

    return {
        "air_density_kgm3": float(ad["air_density_kgm3"].iloc[0]),
        "carry_index": float(ad["carry_index"].iloc[0]),
        "wet_track_index": wb,
        "wind_disruption": float(wh["wind_disruption"].iloc[0]),
        "heat_stress_c": float(wh["heat_stress_c"].iloc[0]),
    }


def fetch_race_weather(
    circuit_id: str,
    lights_out_local: Union[str, dt.datetime],
    *,
    is_utc: bool = False,
    duration_hours: int = 2,
    pre_rain_hours: int = 6,
    mode: str = "forecast",
    cache: Optional[Union[str, Path]] = "default",
    forecast_ttl_hours: float = 2.0,
) -> dict[str, Any]:
    """Fetch race-window weather and physics for an F1 circuit via `sportweather`.

    Defaults to ``mode="forecast"`` (strictly pre-race forecast) and shares the
    cross-verse Open-Meteo Parquet cache (``sportweather.cache_dir()``).

    Parameters
    ----------
    circuit_id:
        Slipstream / F1DB / Jolpica circuit ID or venue name.
    lights_out_local:
        Race start timestamp in local circuit time (or UTC when ``is_utc=True``),
        e.g. ``"2027-03-07 15:00"``.
    is_utc:
        Set True if ``lights_out_local`` is already UTC.
    duration_hours:
        Race window length in hours (default ``2`` for a Grand Prix).
    pre_rain_hours:
        Pre-race track-dampness lookback window in hours (default ``6``).
    mode:
        Open-Meteo mode passed to ``sportweather.fetch_kickoff_window``
        (default ``"forecast"``; use ``"archive"`` or ``"historical_forecast"``
        only for explicit offline research).
    cache:
        Cache directory (``"default"`` uses shared ``sportweather.cache_dir()``;
        pass ``None`` to disable caching).
    forecast_ttl_hours:
        TTL in hours for cached forecast files (default ``2.0``).

    Returns
    -------
    dict combining ``sportweather.fetch_kickoff_window`` outputs with F1
    convenience keys (``circuit_id``, ``wet_track_index``, ``source``).
    """
    sw = _require_sportweather()
    cid = canonical_circuit(circuit_id)
    venue_name = resolve_sportweather_venue_name(circuit_id)
    raw = sw.fetch_kickoff_window(
        venue=venue_name,
        kickoff_local=lights_out_local,
        sport="f1",
        pre_rain_hours=int(pre_rain_hours),
        duration_hours=int(duration_hours),
        is_utc=bool(is_utc),
        mode=mode,
        cache=cache,
        forecast_ttl_hours=float(forecast_ttl_hours),
    )
    if not raw:
        return {}

    wet_idx = float(raw.get("wet_ball_index", 0.0))
    if not math.isfinite(wet_idx):
        wet_idx = 0.0

    out = dict(raw)
    out["circuit_id"] = cid
    out["wet_track_index"] = max(0.0, min(1.0, wet_idx))
    out["source"] = f"sportweather_open_meteo_{mode}"
    return out


def fetch_race_weather_safe(
    circuit_id: str,
    lights_out_local: Union[str, dt.datetime],
    **kwargs: Any,
) -> Optional[dict[str, Any]]:
    """Best-effort wrapper around :func:`fetch_race_weather` returning ``None`` on offline/horizon errors."""
    try:
        res = fetch_race_weather(circuit_id, lights_out_local, **kwargs)
        return res or None
    except Exception:
        return None
