"""Ingest complete historical F1 schedules, race results, qualifying & sprints from Jolpica F1.

Jolpica F1 (https://api.jolpi.ca/ergast/f1/) is the drop-in successor to Ergast
covering 1950-present. We fetch 2010-2026 (full modern era including 2014 hybrid,
2022 ground-effect, and 2026 active-aero regulations) with polite rate limiting
and local Parquet caching.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
import requests

from .circuits import canonical_constructor, classify_dnf_status, is_dsq_status
from .paths import RAW, ensure_dirs

JOLPICA_BASE = "https://api.jolpi.ca/ergast/f1"


def _parse_lap_time_sec(val: str | None) -> float:
    """Parse '1:23.456' or '58.123' into seconds, returning np.nan if missing."""
    if not val or not isinstance(val, str):
        return np.nan
    s = val.strip()
    if not s:
        return np.nan
    try:
        if ":" in s:
            mins, secs = s.split(":", 1)
            return int(mins) * 60.0 + float(secs)
        return float(s)
    except ValueError:
        return np.nan


def _get_json(url: str, session: requests.Session, retries: int = 5) -> dict[str, Any]:
    for attempt in range(retries):
        resp = session.get(url, timeout=25)
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code in (429, 500, 502, 503, 504):
            wait = min(15.0, 1.2 * (2 ** attempt))
            time.sleep(wait)
            continue
        resp.raise_for_status()
    raise RuntimeError(f"Failed to fetch {url} after {retries} retries")


def _fetch_paginated_races(
    season: int, endpoint: str, session: requests.Session, limit: int = 100
) -> list[dict[str, Any]]:
    """Fetch all paginated Race objects for a season endpoint ('results', 'qualifying', 'sprint')."""
    races_by_round: dict[int, dict[str, Any]] = {}
    offset = 0
    while True:
        url = f"{JOLPICA_BASE}/{season}/{endpoint}.json?limit={limit}&offset={offset}"
        data = _get_json(url, session)
        mr = data.get("MRData", {})
        total = int(mr.get("total", 0))
        batch = mr.get("RaceTable", {}).get("Races", [])
        if not batch:
            break
        key_map = {"results": "Results", "qualifying": "QualifyingResults", "sprint": "SprintResults"}
        list_key = key_map[endpoint]
        for r in batch:
            rnd = int(r["round"])
            if rnd not in races_by_round:
                races_by_round[rnd] = dict(r)
                races_by_round[rnd][list_key] = list(r.get(list_key, []))
            else:
                races_by_round[rnd][list_key].extend(r.get(list_key, []))
        offset += limit
        if offset >= total:
            break
        time.sleep(0.28)
    return [races_by_round[k] for k in sorted(races_by_round)]


def ingest_jolpica_seasons(
    start_year: int = 2010,
    end_year: int = 2026,
    force: bool = False,
) -> dict[str, pd.DataFrame]:
    """Fetch and cache race results, qualifying, sprints, and race calendar to Parquet."""
    ensure_dirs()
    out_results = RAW / "jolpica_results.parquet"
    out_quali = RAW / "jolpica_qualifying.parquet"
    out_sprints = RAW / "jolpica_sprints.parquet"
    out_races = RAW / "jolpica_races.parquet"

    if (
        not force
        and out_results.exists()
        and out_quali.exists()
        and out_races.exists()
    ):
        res_df = pd.read_parquet(out_results)
        if res_df["season"].max() >= end_year and res_df["season"].min() <= start_year:
            return {
                "results": res_df,
                "qualifying": pd.read_parquet(out_quali),
                "sprints": pd.read_parquet(out_sprints) if out_sprints.exists() else pd.DataFrame(),
                "races": pd.read_parquet(out_races),
            }

    sess = requests.Session()
    sess.headers.update({"User-Agent": "slipstream-f1/0.1"})

    race_rows: list[dict[str, Any]] = []
    res_rows: list[dict[str, Any]] = []
    quali_rows: list[dict[str, Any]] = []
    sprint_rows: list[dict[str, Any]] = []

    for yr in range(start_year, end_year + 1):
        print(f"[jolpica] Fetching {yr}...", flush=True)
        # 1. Schedule (captures race time UTC, sprint schedule, circuit metadata)
        sched = _get_json(f"{JOLPICA_BASE}/{yr}.json?limit=100", sess)
        for r in sched.get("MRData", {}).get("RaceTable", {}).get("Races", []):
            circ = r.get("Circuit", {})
            loc = circ.get("Location", {})
            race_rows.append({
                "season": yr,
                "round": int(r["round"]),
                "race_name": r.get("raceName", ""),
                "circuit_id": circ.get("circuitId", ""),
                "circuit_name": circ.get("circuitName", ""),
                "country": loc.get("country", ""),
                "lat": float(loc["lat"]) if loc.get("lat") else np.nan,
                "lon": float(loc["long"]) if loc.get("long") else np.nan,
                "race_date": r.get("date", ""),
                "race_time_utc": r.get("time", ""),
                "quali_date": (r.get("Qualifying") or {}).get("date", ""),
                "quali_time_utc": (r.get("Qualifying") or {}).get("time", ""),
                "has_sprint": int("Sprint" in r),
            })
        time.sleep(0.28)

        # 2. Race results
        for r in _fetch_paginated_races(yr, "results", sess):
            rnd = int(r["round"])
            circ_id = r.get("Circuit", {}).get("circuitId", "")
            race_date = r.get("date", "")
            for row in r.get("Results", []):
                drv = row.get("Driver", {})
                con = row.get("Constructor", {})
                status = row.get("status", "")
                pos_txt = str(row.get("positionText", ""))
                is_dsq = is_dsq_status(pos_txt, status)
                if is_dsq:
                    is_dnf, is_mech_dnf = 1, 0
                else:
                    is_dnf, is_mech_dnf = classify_dnf_status(status)
                fl = row.get("FastestLap") or {}
                fl_time = _parse_lap_time_sec((fl.get("Time") or {}).get("time"))
                fl_rank = int(fl["rank"]) if fl.get("rank") else np.nan
                race_time_ms = np.nan
                t_obj = row.get("Time") or {}
                if t_obj.get("millis"):
                    try:
                        race_time_ms = float(t_obj["millis"])
                    except ValueError:
                        pass
                res_rows.append({
                    "season": yr,
                    "round": rnd,
                    "race_date": race_date,
                    "race_name": r.get("raceName", ""),
                    "circuit_id": circ_id,
                    "driver_id": drv.get("driverId", ""),
                    "driver_code": drv.get("code", ""),
                    "driver_name": f"{drv.get('givenName', '')} {drv.get('familyName', '')}".strip(),
                    "driver_dob": drv.get("dateOfBirth", ""),
                    "constructor_id": con.get("constructorId", ""),
                    "constructor_lineage": canonical_constructor(con.get("constructorId", "")),
                    "constructor_name": con.get("name", ""),
                    "grid": int(row.get("grid") or 0),
                    "position": int(row.get("position") or 0),
                    "position_text": pos_txt,
                    "points": float(row.get("points") or 0.0),
                    "laps": int(row.get("laps") or 0),
                    "status": status,
                    "is_dnf": is_dnf,
                    "is_mech_dnf": is_mech_dnf,
                    "is_dsq": is_dsq,
                    "race_time_ms": race_time_ms,
                    "time_penalty_ms": np.nan,
                    "fastest_lap_sec": fl_time,
                    "fastest_lap_rank": fl_rank,
                })
        time.sleep(0.28)

        # 3. Qualifying results
        for r in _fetch_paginated_races(yr, "qualifying", sess):
            rnd = int(r["round"])
            circ_id = r.get("Circuit", {}).get("circuitId", "")
            for row in r.get("QualifyingResults", []):
                drv = row.get("Driver", {})
                con = row.get("Constructor", {})
                q1 = _parse_lap_time_sec(row.get("Q1"))
                q2 = _parse_lap_time_sec(row.get("Q2"))
                q3 = _parse_lap_time_sec(row.get("Q3"))
                best_q = np.nanmin([q1, q2, q3]) if not np.all(np.isnan([q1, q2, q3])) else np.nan
                quali_rows.append({
                    "season": yr,
                    "round": rnd,
                    "circuit_id": circ_id,
                    "driver_id": drv.get("driverId", ""),
                    "driver_code": drv.get("code", ""),
                    "constructor_id": con.get("constructorId", ""),
                    "constructor_lineage": canonical_constructor(con.get("constructorId", "")),
                    "quali_pos": int(row.get("position") or 0),
                    "q1_sec": q1,
                    "q2_sec": q2,
                    "q3_sec": q3,
                    "best_q_sec": best_q,
                })
        time.sleep(0.28)

        # 4. Sprint results (2021+)
        if yr >= 2021:
            for r in _fetch_paginated_races(yr, "sprint", sess):
                rnd = int(r["round"])
                for row in r.get("SprintResults", []):
                    drv = row.get("Driver", {})
                    con = row.get("Constructor", {})
                    sprint_rows.append({
                        "season": yr,
                        "round": rnd,
                        "driver_id": drv.get("driverId", ""),
                        "constructor_lineage": canonical_constructor(con.get("constructorId", "")),
                        "sprint_grid": int(row.get("grid") or 0),
                        "sprint_pos": int(row.get("position") or 0),
                        "sprint_points": float(row.get("points") or 0.0),
                    })
            time.sleep(0.25)

    races_df = pd.DataFrame(race_rows)
    res_df = pd.DataFrame(res_rows)
    quali_df = pd.DataFrame(quali_rows)
    sprints_df = pd.DataFrame(sprint_rows)

    # Compute session-normalized qualifying pace deficit (% off pole / session best)
    if not quali_df.empty:
        pole_time = quali_df.groupby(["season", "round"])["best_q_sec"].transform("min")
        quali_df["quali_gap_pct"] = (quali_df["best_q_sec"] - pole_time) / pole_time * 100.0
        # Cap extreme outliers (e.g. wet/aborted banker lap > 8% off pole)
        quali_df["quali_gap_pct"] = quali_df["quali_gap_pct"].clip(lower=0.0, upper=8.0)

    races_df.to_parquet(out_races, index=False, compression="snappy")
    res_df.to_parquet(out_results, index=False, compression="snappy")
    quali_df.to_parquet(out_quali, index=False, compression="snappy")
    sprints_df.to_parquet(out_sprints, index=False, compression="snappy")

    print(
        f"[jolpica] Saved races={len(races_df)}, results={len(res_df)}, "
        f"quali={len(quali_df)}, sprints={len(sprints_df)}",
        flush=True,
    )
    return {"results": res_df, "qualifying": quali_df, "sprints": sprints_df, "races": races_df}
