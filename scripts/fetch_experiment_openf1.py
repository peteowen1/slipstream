"""Fetch OpenF1 telemetry caches for F1 Experiments A & B (strictly causal timestamps).

Saves gitignored parquet caches under data/raw/:
  1. openf1_preseason_testing.parquet  (2023-2026 Bahrain Pre-Season Testing, dates < R1)
  2. openf1_fp2_longrun_deg.parquet    (2023-2026 FP2 + Sprint FP1 long-run pace & tyre deg slope)
  3. openf1_prerace_weather.parquet    (2023-2026 strictly pre-lights-out T-30m / T-0m weather + FP2 track temp)
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd

from slipstream.ingest_openf1 import DEFAULT_COMPOUND_DELTA_PCT, _attach_stints, _get_openf1
from slipstream.paths import RAW, ensure_dirs


def _estimate_compound_deltas(df: pd.DataFrame, sess_best: float) -> dict[str, float]:
    comp_delta = dict(DEFAULT_COMPOUND_DELTA_PCT)
    # Handle testing compound labels (C1..C5 or SOFT/MEDIUM/HARD)
    comp_delta.update({
        "C5": 0.00,
        "C4": 0.45,
        "C3": 0.90,
        "C2": 1.35,
        "C1": 1.80,
        "C6": -0.30,
    })
    dry = df[df["compound"].isin(["SOFT", "MEDIUM", "HARD"])].copy()
    if not dry.empty:
        piv = dry.groupby(["driver_number", "compound"])["lap_duration"].min().unstack()
        if "SOFT" in piv.columns:
            for c_name in ("MEDIUM", "HARD"):
                if c_name in piv.columns:
                    both = piv[["SOFT", c_name]].dropna()
                    if len(both) >= 5:
                        emp = float(((both[c_name] - both["SOFT"]) / sess_best * 100.0).median())
                        comp_delta[c_name] = float(
                            np.clip(0.5 * emp + 0.5 * DEFAULT_COMPOUND_DELTA_PCT[c_name], 0.15, 2.2)
                        )
    return comp_delta


def _summarize_longrun_and_deg(
    sess: dict[str, Any],
    min_stint_len: int = 5,
    is_testing: bool = False,
) -> list[dict[str, Any]]:
    skey = sess["session_key"]
    drivers = _get_openf1("drivers", {"session_key": skey})
    laps = _get_openf1("laps", {"session_key": skey})
    if not laps or not drivers:
        return []
    stints = _get_openf1("stints", {"session_key": skey})

    drv_code_map = {
        d["driver_number"]: (d.get("name_acronym") or "").upper()
        for d in drivers
        if d.get("driver_number") is not None
    }
    drv_team_map = {
        d["driver_number"]: str(d.get("team_name") or "")
        for d in drivers
        if d.get("driver_number") is not None
    }

    raw_df = pd.DataFrame(laps)
    if "lap_duration" not in raw_df.columns or "driver_number" not in raw_df.columns:
        return []
    raw_df = _attach_stints(raw_df, stints)
    for col in ("lap_duration", "st_speed", "lap_number"):
        if col in raw_df.columns:
            raw_df[col] = pd.to_numeric(raw_df[col], errors="coerce")
        else:
            raw_df[col] = np.nan

    non_out = raw_df.copy()
    if "is_pit_out_lap" in non_out.columns:
        non_out = non_out[non_out["is_pit_out_lap"] != True]  # noqa: E712

    df = non_out[non_out["lap_duration"].notna()].copy()
    df = df[(df["lap_duration"] > 50.0) & (df["lap_duration"] < 180.0)]
    if df.empty:
        return []

    sess_best = float(df["lap_duration"].min())
    # Keep clean flying / race-sim laps <= 111% of session best
    df = df[df["lap_duration"] <= sess_best * 1.11].copy()
    if df.empty:
        return []

    df["gap_pct_raw"] = (df["lap_duration"] - sess_best) / sess_best * 100.0
    comp_delta = _estimate_compound_deltas(df, sess_best)
    df["comp_offset_pct"] = df["compound"].map(comp_delta).fillna(0.65)
    df["gap_pct_comp"] = df["gap_pct_raw"] - df["comp_offset_pct"]

    # Speed trap
    fast_spd = df[df["lap_duration"] <= sess_best * 1.05]
    drv_st_max = (
        fast_spd.groupby("driver_number")["st_speed"].quantile(0.90)
        if fast_spd["st_speed"].notna().any()
        else pd.Series(dtype=float)
    )
    sess_st_med = float(drv_st_max.median()) if len(drv_st_max.dropna()) >= 5 else np.nan

    # Long-run stints: stint_len >= min_stint_len, excluding stint in-lap and first lap (outlap/warmup)
    # Lap window 101.5%..109.5% of sess_best (slightly wider for heavy-fuel testing runs)
    hi_mult = 1.105 if is_testing else 1.095
    lr = df[
        (df["stint_len"] >= float(min_stint_len))
        & (~df["is_stint_in_lap"])
        & (df["lap_in_stint"] >= 1.0)
        & (df["lap_duration"] >= sess_best * 1.012)
        & (df["lap_duration"] <= sess_best * hi_mult)
        & (~df["compound"].isin(["INTERMEDIATE", "WET"]))
    ].copy()

    # Trim per-stint slow traffic outlier laps (> stint_median + 1.8%)
    if not lr.empty:
        st_med = lr.groupby(["driver_number", "stint_number"])["gap_pct_raw"].transform("median")
        lr = lr[(lr["gap_pct_raw"] <= st_med + 1.8) & (lr["gap_pct_raw"] >= st_med - 1.5)].copy()

    # Keep only stints with >= 4 clean representative laps after filtering
    stint_stats: dict[Any, dict[str, float]] = {}
    if not lr.empty:
        # Fuel correction: ~0.050 %/lap remaining in stint; compound offset already computed
        # Also compute tyre-deg slope (OLS of gap_pct_raw vs lap_in_stint within each stint)
        # Note: positive slope means laps are getting SLOWER despite burning fuel -> high tyre deg!
        for dnum, dgrp in lr.groupby("driver_number"):
            st_raw_meds, st_comp_meds, st_fuel_meds, st_slopes, st_iqrs, st_weights = [], [], [], [], [], []
            max_slen = 0.0
            n_stints = 0
            n_lr_laps = 0
            for snum, sgrp in dgrp.groupby("stint_number"):
                if len(sgrp) < 4:
                    continue
                n_stints += 1
                n_lr_laps += len(sgrp)
                slen = float(sgrp["stint_len"].iloc[0])
                max_slen = max(max_slen, slen)

                x = sgrp["lap_in_stint"].to_numpy(dtype=float)
                y_raw = sgrp["gap_pct_raw"].to_numpy(dtype=float)
                y_comp = sgrp["gap_pct_comp"].to_numpy(dtype=float)
                rem = np.clip(slen - 1.0 - x, 0.0, 25.0)
                # Fuel-corrected & compound-adjusted pace (normalized to 0-remaining-laps / end-of-stint fuel)
                y_fuel_comp = y_comp - 0.050 * rem

                w = float(len(sgrp))
                st_raw_meds.append(float(np.median(y_raw)))
                st_comp_meds.append(float(np.median(y_comp)))
                st_fuel_meds.append(float(np.median(y_fuel_comp)))
                st_iqrs.append(float(np.percentile(y_raw, 75) - np.percentile(y_raw, 25)))
                st_weights.append(w)

                # Degradation slope (only if stint spans >= 4 laps)
                xc = x - x.mean()
                denom = float(np.dot(xc, xc))
                if denom >= 6.0:
                    slope = float(np.dot(xc, y_raw - y_raw.mean()) / denom)
                    st_slopes.append((float(np.clip(slope, -0.35, 0.55)), w))

            if st_weights:
                ws = np.array(st_weights, dtype=float)
                ws = ws / ws.sum()
                deg_slope = np.nan
                if st_slopes:
                    sw = np.array([b for _, b in st_slopes], dtype=float)
                    sv = np.array([a for a, _ in st_slopes], dtype=float)
                    deg_slope = float(np.dot(sv, sw) / sw.sum())
                stint_stats[dnum] = {
                    "lr_raw_med": float(np.dot(st_raw_meds, ws)),
                    "lr_comp_med": float(np.dot(st_comp_meds, ws)),
                    "lr_fuel_comp_med": float(np.dot(st_fuel_meds, ws)),
                    "lr_deg_slope": deg_slope,
                    "lr_iqr": float(np.dot(st_iqrs, ws)),
                    "lr_n_laps": float(n_lr_laps),
                    "lr_n_stints": float(n_stints),
                    "lr_max_stint_len": float(max_slen),
                }

    # Session reference baselines for long runs (10th percentile of drivers with valid long runs)
    def _q10(key: str) -> float:
        vals = [v[key] for v in stint_stats.values() if not np.isnan(v[key])]
        return float(np.percentile(vals, 10)) if len(vals) >= 4 else np.nan

    ref_raw = _q10("lr_raw_med")
    ref_comp = _q10("lr_comp_med")
    ref_fuel = _q10("lr_fuel_comp_med")
    comp_best = float(df["gap_pct_comp"].min()) if len(df) >= 5 else np.nan

    # Also compute total raw laps (including pit laps) as reliability mileage indicator for testing
    total_laps_by_drv = raw_df.groupby("driver_number").size().to_dict()

    rows = []
    for dnum, grp in df.groupby("driver_number"):
        code = drv_code_map.get(dnum, "")
        if not code:
            continue
        team = drv_team_map.get(dnum, "")
        best_lap = float(grp["lap_duration"].min())
        best_gap = (best_lap - sess_best) / sess_best * 100.0
        comp_gap = float(grp["gap_pct_comp"].min()) - comp_best if not np.isnan(comp_best) else np.nan

        ss = stint_stats.get(dnum)
        lr_raw_gap = (ss["lr_raw_med"] - ref_raw) if (ss and not np.isnan(ref_raw)) else np.nan
        lr_comp_gap = (ss["lr_comp_med"] - ref_comp) if (ss and not np.isnan(ref_comp)) else np.nan
        lr_fuel_gap = (ss["lr_fuel_comp_med"] - ref_fuel) if (ss and not np.isnan(ref_fuel)) else np.nan

        st_val = float(drv_st_max.get(dnum, np.nan)) if dnum in drv_st_max.index else np.nan
        st_rel = (st_val - sess_st_med) if (not np.isnan(st_val) and not np.isnan(sess_st_med)) else np.nan

        rows.append({
            "season": int(sess["year"]),
            "meeting_key": int(sess["meeting_key"]),
            "session_key": int(skey),
            "session_name": str(sess.get("session_name", "")),
            "circuit_short_name": str(sess.get("circuit_short_name", "")),
            "country_name": str(sess.get("country_name", "")),
            "date_start": str(sess.get("date_start", "")),
            "driver_code": code,
            "team_name": team,
            "total_laps": int(total_laps_by_drv.get(dnum, len(grp))),
            "n_clean_laps": int(len(grp)),
            "best_gap_pct": round(min(best_gap, 10.0), 4),
            "comp_best_gap_pct": round(float(np.clip(comp_gap, -0.5, 10.0)), 4) if not np.isnan(comp_gap) else np.nan,
            "lr_raw_gap_pct": round(float(np.clip(lr_raw_gap, -2.0, 8.0)), 4) if not np.isnan(lr_raw_gap) else np.nan,
            "lr_comp_gap_pct": round(float(np.clip(lr_comp_gap, -2.0, 8.0)), 4) if not np.isnan(lr_comp_gap) else np.nan,
            "lr_fuel_comp_gap_pct": round(float(np.clip(lr_fuel_gap, -2.0, 8.0)), 4) if not np.isnan(lr_fuel_gap) else np.nan,
            "lr_deg_slope_pct": round(float(ss["lr_deg_slope"]), 5) if (ss and not np.isnan(ss["lr_deg_slope"])) else np.nan,
            "lr_iqr_pct": round(float(ss["lr_iqr"]), 4) if ss else np.nan,
            "lr_n_laps": int(ss["lr_n_laps"]) if ss else 0,
            "lr_n_stints": int(ss["lr_n_stints"]) if ss else 0,
            "lr_max_stint_len": int(ss["lr_max_stint_len"]) if ss else 0,
            "st_speed_rel": round(st_rel, 2) if not np.isnan(st_rel) else np.nan,
        })
    return rows


def _summarize_prerace_weather(sess: dict[str, Any]) -> dict[str, Any] | None:
    skey = sess["session_key"]
    w = _get_openf1("weather", {"session_key": skey})
    if not w:
        return None
    df = pd.DataFrame(w)
    if "date" not in df.columns:
        return None
    df["_dt"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    t_start = pd.to_datetime(sess.get("date_start"), utc=True, errors="coerce")
    if pd.isna(t_start):
        return None
    df["_mins_to_start"] = (t_start - df["_dt"]).dt.total_seconds() / 60.0
    for c in ("rainfall", "track_temperature", "air_temperature", "humidity", "wind_speed"):
        df[c] = pd.to_numeric(df.get(c, np.nan), errors="coerce")

    def _agg_slice(sub: pd.DataFrame, prefix: str) -> dict[str, Any]:
        if sub.empty:
            return {
                f"{prefix}_n": 0,
                f"{prefix}_rain_any": np.nan,
                f"{prefix}_rain_frac": np.nan,
                f"{prefix}_track_temp": np.nan,
                f"{prefix}_air_temp": np.nan,
                f"{prefix}_humidity": np.nan,
                f"{prefix}_wind": np.nan,
            }
        rain = sub["rainfall"].fillna(0.0) > 0.0
        return {
            f"{prefix}_n": int(len(sub)),
            f"{prefix}_rain_any": float(rain.any()),
            f"{prefix}_rain_frac": float(rain.mean()),
            f"{prefix}_track_temp": float(sub["track_temperature"].mean()),
            f"{prefix}_air_temp": float(sub["air_temperature"].mean()),
            f"{prefix}_humidity": float(sub["humidity"].mean()),
            f"{prefix}_wind": float(sub["wind_speed"].mean()),
        }

    # Strictly causal T-30m pre-race window (matches p_pre_race close!)
    pre30 = df[df["_mins_to_start"] >= 30.0]
    # Grid window strictly before lights out (T-60m..T-0m)
    pre0 = df[df["_mins_to_start"] > 0.0]
    # In-race window (ORACLE ONLY — for diagnostic comparison, never causal!)
    inrace = df[df["_mins_to_start"] <= 0.0]

    out = {
        "season": int(sess["year"]),
        "meeting_key": int(sess["meeting_key"]),
        "session_key": int(skey),
        "session_name": str(sess.get("session_name", "")),
        "circuit_short_name": str(sess.get("circuit_short_name", "")),
        "country_name": str(sess.get("country_name", "")),
        "date_start": str(sess.get("date_start", "")),
    }
    out.update(_agg_slice(pre30, "pre30"))
    out.update(_agg_slice(pre0, "pre0"))
    out.update(_agg_slice(inrace, "inrace"))
    return out


def main() -> None:
    ensure_dirs()
    all_sessions: list[dict[str, Any]] = []
    for yr in (2023, 2024, 2025, 2026):
        ss = _get_openf1("sessions", {"year": yr})
        all_sessions.extend(ss)
        print(f"[openf1] {yr}: {len(ss)} sessions", flush=True)
        time.sleep(0.25)

    # 1. Pre-Season Testing (Day 1 / Day 2 / Day 3 at Sakhir, strictly < R1)
    test_sessions = [
        s for s in all_sessions
        if s.get("session_name") in ("Day 1", "Day 2", "Day 3")
    ]
    print(f"\n[1/3] Fetching {len(test_sessions)} Pre-Season Testing sessions...", flush=True)
    test_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_summarize_longrun_and_deg, s, 5, True) for s in test_sessions]
        for fut in as_completed(futs):
            try:
                test_rows.extend(fut.result())
            except Exception as e:
                print(f"  testing err: {e}", flush=True)
    test_df = pd.DataFrame(test_rows)
    out_test = RAW / "openf1_preseason_testing.parquet"
    test_df.to_parquet(out_test, index=False, compression="snappy")
    print(f"Saved {len(test_df)} testing driver-day rows -> {out_test}", flush=True)

    # 2. FP2 (+ Sprint weekend FP1 where no FP2 exists) Long-Run Pace & Tyre Deg Slope
    meetings_with_fp2 = {
        (int(s["year"]), int(s["meeting_key"]))
        for s in all_sessions
        if s.get("session_name") == "Practice 2"
    }
    lr_sessions = [
        s for s in all_sessions
        if s.get("session_name") == "Practice 2"
        or (
            s.get("session_name") == "Practice 1"
            and (int(s["year"]), int(s["meeting_key"])) not in meetings_with_fp2
        )
    ]
    print(f"\n[2/3] Fetching {len(lr_sessions)} FP2 / Sprint-FP1 long-run & tyre-deg sessions...", flush=True)
    lr_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_summarize_longrun_and_deg, s, 5, False) for s in lr_sessions]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                lr_rows.extend(fut.result())
            except Exception as e:
                print(f"  lr err: {e}", flush=True)
            if i % 20 == 0 or i == len(futs):
                print(f"  FP2/LR progress {i}/{len(futs)} ({len(lr_rows)} rows)", flush=True)
    lr_df = pd.DataFrame(lr_rows)
    out_lr = RAW / "openf1_fp2_longrun_deg.parquet"
    lr_df.to_parquet(out_lr, index=False, compression="snappy")
    print(f"Saved {len(lr_df)} FP2/LR driver-session rows -> {out_lr}", flush=True)

    # 3. Strictly Pre-Lights-Out Race Weather + FP2/FP1 Track Temp
    wx_sessions = [
        s for s in all_sessions
        if s.get("session_name") in ("Race", "Practice 2")
        or (
            s.get("session_name") == "Practice 1"
            and (int(s["year"]), int(s["meeting_key"])) not in meetings_with_fp2
        )
    ]
    print(f"\n[3/3] Fetching {len(wx_sessions)} Race & FP2 pre-session weather logs...", flush=True)
    wx_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_summarize_prerace_weather, s) for s in wx_sessions]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                res = fut.result()
                if res:
                    wx_rows.append(res)
            except Exception as e:
                print(f"  wx err: {e}", flush=True)
            if i % 40 == 0 or i == len(futs):
                print(f"  Weather progress {i}/{len(futs)} ({len(wx_rows)} rows)", flush=True)
    wx_df = pd.DataFrame(wx_rows)
    out_wx = RAW / "openf1_prerace_weather.parquet"
    wx_df.to_parquet(out_wx, index=False, compression="snappy")
    print(f"Saved {len(wx_df)} weather session rows -> {out_wx}", flush=True)


if __name__ == "__main__":
    main()
