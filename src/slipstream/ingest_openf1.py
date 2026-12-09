"""Ingest granular 2023-2026 practice pace (FP1/FP2/FP3) and race weather from OpenF1.

Why OpenF1 matters for beating the market:
- Stage 1 (Post-Practice) edge: Before Qualifying, bookies and exchanges react
  mostly to headline fastest lap in FP2/FP3, underweighting fuel-corrected
  long-run stint median pace (laps within 106% of session best on stints >= 5 laps).
- Weather interaction: Rain (rainfall > 0) and track temperature swings strongly
  interact with driver wet-weather skill and constructor tyre-warmup profile.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd
import requests

from .paths import RAW, ensure_dirs

OPENF1_BASE = "https://api.openf1.org/v1"


def _get_openf1(endpoint: str, params: dict[str, Any], retries: int = 4) -> list[dict[str, Any]]:
    for attempt in range(retries):
        try:
            r = requests.get(f"{OPENF1_BASE}/{endpoint}", params=params, timeout=20)
            if r.status_code == 200:
                data = r.json()
                return data if isinstance(data, list) else []
            if r.status_code == 404:
                return []
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(8.0, 1.0 * (2 ** attempt)))
                continue
        except requests.RequestException:
            time.sleep(min(6.0, 0.8 * (2 ** attempt)))
    return []


def _summarize_practice_session(sess: dict[str, Any]) -> list[dict[str, Any]]:
    """Fetch laps & drivers for a single practice session and compute fast-lap + long-run pace."""
    skey = sess["session_key"]
    drivers = _get_openf1("drivers", {"session_key": skey})
    laps = _get_openf1("laps", {"session_key": skey})
    if not laps or not drivers:
        return []

    drv_map = {
        d["driver_number"]: (d.get("name_acronym") or "").upper()
        for d in drivers
        if d.get("driver_number") is not None
    }
    df = pd.DataFrame(laps)
    if "lap_duration" not in df.columns or "driver_number" not in df.columns:
        return []
    df = df[df["lap_duration"].notna()].copy()
    df["lap_duration"] = pd.to_numeric(df["lap_duration"], errors="coerce")
    df = df[(df["lap_duration"] > 50.0) & (df["lap_duration"] < 180.0)]
    if "is_pit_out_lap" in df.columns:
        df = df[df["is_pit_out_lap"] != True]  # noqa: E712
    if df.empty:
        return []

    sess_best = float(df["lap_duration"].min())
    # Filter clean flying / race-sim laps (exclude slow cooldown / SC laps > 110% of session best)
    df = df[df["lap_duration"] <= sess_best * 1.10].copy()
    if df.empty:
        return []

    # Long-run laps: typically 102.5% to 108.5% of single-lap best (high-fuel race sims)
    lr_df = df[(df["lap_duration"] >= sess_best * 1.02) & (df["lap_duration"] <= sess_best * 1.085)]
    lr_best = float(lr_df["lap_duration"].quantile(0.10)) if len(lr_df) >= 10 else np.nan

    rows = []
    for dnum, grp in df.groupby("driver_number"):
        code = drv_map.get(dnum, "")
        if not code:
            continue
        best_lap = float(grp["lap_duration"].min())
        gap_pct = (best_lap - sess_best) / sess_best * 100.0
        # Top-3 lap average (less noisy than single tow lap)
        top3 = float(grp["lap_duration"].nsmallest(min(3, len(grp))).mean())
        top3_gap_pct = (top3 - sess_best) / sess_best * 100.0
        dlr = lr_df[lr_df["driver_number"] == dnum]
        if len(dlr) >= 4 and not np.isnan(lr_best):
            lr_med = float(dlr["lap_duration"].median())
            lr_gap_pct = (lr_med - lr_best) / lr_best * 100.0
        else:
            lr_gap_pct = np.nan
        rows.append({
            "season": int(sess["year"]),
            "meeting_key": int(sess["meeting_key"]),
            "session_key": int(skey),
            "session_name": sess.get("session_name", ""),
            "circuit_short_name": sess.get("circuit_short_name", ""),
            "country_name": sess.get("country_name", ""),
            "date_start": sess.get("date_start", ""),
            "driver_code": code,
            "n_clean_laps": int(len(grp)),
            "fp_best_gap_pct": round(min(gap_pct, 8.0), 4),
            "fp_top3_gap_pct": round(min(top3_gap_pct, 8.0), 4),
            "fp_longrun_gap_pct": round(min(max(lr_gap_pct, -1.5), 6.0), 4) if not np.isnan(lr_gap_pct) else np.nan,
            "fp_longrun_laps": int(len(dlr)),
        })
    return rows


def _summarize_race_weather(sess: dict[str, Any]) -> dict[str, Any] | None:
    skey = sess["session_key"]
    w = _get_openf1("weather", {"session_key": skey})
    if not w:
        return None
    df = pd.DataFrame(w)
    return {
        "season": int(sess["year"]),
        "meeting_key": int(sess["meeting_key"]),
        "session_key": int(skey),
        "session_name": sess.get("session_name", ""),
        "circuit_short_name": sess.get("circuit_short_name", ""),
        "country_name": sess.get("country_name", ""),
        "date_start": sess.get("date_start", ""),
        "rain_any": int((pd.to_numeric(df.get("rainfall", 0), errors="coerce").fillna(0) > 0).any()),
        "rain_frac": float((pd.to_numeric(df.get("rainfall", 0), errors="coerce").fillna(0) > 0).mean()),
        "track_temp_mean": float(pd.to_numeric(df.get("track_temperature", np.nan), errors="coerce").mean()),
        "air_temp_mean": float(pd.to_numeric(df.get("air_temperature", np.nan), errors="coerce").mean()),
        "wind_speed_mean": float(pd.to_numeric(df.get("wind_speed", np.nan), errors="coerce").mean()),
    }


def ingest_openf1(
    start_year: int = 2023,
    end_year: int = 2026,
    force: bool = False,
    max_workers: int = 4,
) -> dict[str, pd.DataFrame]:
    """Fetch and cache OpenF1 practice summaries (FP1/FP2/FP3) and race/quali weather."""
    ensure_dirs()
    out_fp = RAW / "openf1_practice.parquet"
    out_wx = RAW / "openf1_weather.parquet"

    if not force and out_fp.exists() and out_wx.exists():
        fp_df = pd.read_parquet(out_fp)
        wx_df = pd.read_parquet(out_wx)
        if not fp_df.empty and fp_df["season"].max() >= end_year:
            return {"practice": fp_df, "weather": wx_df}

    all_sessions: list[dict[str, Any]] = []
    for yr in range(start_year, end_year + 1):
        ss = _get_openf1("sessions", {"year": yr})
        all_sessions.extend(ss)
        print(f"[openf1] {yr}: {len(ss)} sessions found", flush=True)
        time.sleep(0.2)

    fp_sessions = [
        s for s in all_sessions
        if s.get("session_name") in ("Practice 1", "Practice 2", "Practice 3")
    ]
    wx_sessions = [
        s for s in all_sessions
        if s.get("session_name") in ("Race", "Qualifying")
    ]

    fp_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_summarize_practice_session, s) for s in fp_sessions]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                fp_rows.extend(fut.result())
            except Exception:
                pass
            if i % 30 == 0 or i == len(futs):
                print(f"[openf1] Practice processed {i}/{len(futs)} ({len(fp_rows)} driver-sessions)", flush=True)

    wx_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_summarize_race_weather, s) for s in wx_sessions]
        for fut in as_completed(futs):
            try:
                res = fut.result()
                if res:
                    wx_rows.append(res)
            except Exception:
                pass

    fp_df = pd.DataFrame(fp_rows)
    wx_df = pd.DataFrame(wx_rows)
    fp_df.to_parquet(out_fp, index=False)
    wx_df.to_parquet(out_wx, index=False)
    print(f"[openf1] Saved practice={len(fp_df)} rows, weather={len(wx_df)} sessions", flush=True)
    return {"practice": fp_df, "weather": wx_df}
