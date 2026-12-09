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


def _get_openf1(endpoint: str, params: dict[str, Any], retries: int = 5) -> list[dict[str, Any]]:
    for attempt in range(retries):
        try:
            r = requests.get(f"{OPENF1_BASE}/{endpoint}", params=params, timeout=20)
            if r.status_code == 200:
                data = r.json()
                return data if isinstance(data, list) else []
            if r.status_code == 404:
                return []
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(12.0, 1.2 * (2 ** attempt)))
                continue
        except requests.RequestException:
            time.sleep(min(8.0, 0.8 * (2 ** attempt)))
    return []


# Physical F1 dry tyre compound pace offsets relative to SOFT (% of lap time, positive = slower than SOFT)
DEFAULT_COMPOUND_DELTA_PCT: dict[str, float] = {
    "SOFT": 0.0,
    "MEDIUM": 0.65,
    "HARD": 1.20,
}


def _attach_stints(laps_df: pd.DataFrame, stints: list[dict[str, Any]]) -> pd.DataFrame:
    """Join OpenF1 stint metadata (compound, stint_len, tyre_age, lap_in_stint) onto laps."""
    df = laps_df.copy()
    df["compound"] = ""
    df["stint_number"] = np.nan
    df["stint_len"] = np.nan
    df["lap_in_stint"] = np.nan
    df["tyre_age"] = np.nan
    df["is_stint_in_lap"] = False
    if not stints or "lap_number" not in df.columns:
        return df

    sdf = pd.DataFrame(stints)
    if not {"driver_number", "lap_start", "lap_end"}.issubset(sdf.columns):
        return df

    sdf["lap_start"] = pd.to_numeric(sdf["lap_start"], errors="coerce")
    sdf["lap_end"] = pd.to_numeric(sdf["lap_end"], errors="coerce")
    sdf["tyre_age_at_start"] = pd.to_numeric(sdf.get("tyre_age_at_start", 0), errors="coerce").fillna(0)
    sdf["compound"] = sdf.get("compound", "").astype(str).str.upper()

    by_drv: dict[Any, list[tuple[float, float, int, str, float]]] = {}
    for _, srow in sdf.dropna(subset=["lap_start", "lap_end"]).iterrows():
        dn = srow["driver_number"]
        ls, le = float(srow["lap_start"]), float(srow["lap_end"])
        sn = int(srow.get("stint_number") or 0)
        comp = str(srow["compound"] or "")
        age0 = float(srow["tyre_age_at_start"])
        by_drv.setdefault(dn, []).append((ls, le, sn, comp, age0))

    comps, snums, slens, lins, tages, inlaps = [], [], [], [], [], []
    for dnum, lnum in zip(df["driver_number"].tolist(), pd.to_numeric(df["lap_number"], errors="coerce").tolist()):
        matched = None
        if not np.isnan(lnum):
            for ls, le, sn, comp, age0 in by_drv.get(dnum, ()):
                if ls <= lnum <= le:
                    matched = (ls, le, sn, comp, age0)
                    break
        if matched is None:
            comps.append("")
            snums.append(np.nan)
            slens.append(np.nan)
            lins.append(np.nan)
            tages.append(np.nan)
            inlaps.append(False)
        else:
            ls, le, sn, comp, age0 = matched
            slen = max(1.0, le - ls + 1.0)
            lin = lnum - ls
            comps.append(comp)
            snums.append(sn)
            slens.append(slen)
            lins.append(lin)
            tages.append(age0 + lin)
            inlaps.append(bool(slen >= 2.0 and lnum == le))

    df["compound"] = comps
    df["stint_number"] = snums
    df["stint_len"] = slens
    df["lap_in_stint"] = lins
    df["tyre_age"] = tages
    df["is_stint_in_lap"] = inlaps
    return df


def _summarize_practice_session(sess: dict[str, Any]) -> list[dict[str, Any]]:
    """Fetch laps, stints & drivers for a single practice session; compute tyre- & fuel-corrected pace."""
    skey = sess["session_key"]
    drivers = _get_openf1("drivers", {"session_key": skey})
    laps = _get_openf1("laps", {"session_key": skey})
    if not laps or not drivers:
        return []
    stints = _get_openf1("stints", {"session_key": skey})

    drv_map = {
        d["driver_number"]: (d.get("name_acronym") or "").upper()
        for d in drivers
        if d.get("driver_number") is not None
    }
    df = pd.DataFrame(laps)
    if "lap_duration" not in df.columns or "driver_number" not in df.columns:
        return []
    df = _attach_stints(df, stints)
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

    # Estimate empirical session compound deltas (MEDIUM/HARD vs SOFT) when enough drivers ran both
    dry_df = df[df["compound"].isin(["SOFT", "MEDIUM", "HARD"])].copy()
    comp_delta = dict(DEFAULT_COMPOUND_DELTA_PCT)
    if not dry_df.empty:
        drv_comp_best = dry_df.groupby(["driver_number", "compound"])["lap_duration"].min().unstack()
        if "SOFT" in drv_comp_best.columns:
            for c_name in ("MEDIUM", "HARD"):
                if c_name in drv_comp_best.columns:
                    both = drv_comp_best[["SOFT", c_name]].dropna()
                    if len(both) >= 5:
                        emp_pct = float(((both[c_name] - both["SOFT"]) / sess_best * 100.0).median())
                        # Shrink empirical delta toward physical prior to avoid fuel-load confounding
                        comp_delta[c_name] = float(np.clip(0.5 * emp_pct + 0.5 * DEFAULT_COMPOUND_DELTA_PCT[c_name], 0.15, 2.2))

    # Tyre-corrected single-lap gap (normalized to SOFT equivalent, dry laps only)
    df["gap_pct_raw"] = (df["lap_duration"] - sess_best) / sess_best * 100.0
    df["comp_offset_pct"] = df["compound"].map(comp_delta)
    df["gap_pct_tyre_corr"] = df["gap_pct_raw"] - df["comp_offset_pct"]
    soft_df = df[df["compound"] == "SOFT"]
    soft_best = float(soft_df["lap_duration"].min()) if len(soft_df) >= 5 else np.nan
    tyre_corr_best = float(df["gap_pct_tyre_corr"].min()) if df["gap_pct_tyre_corr"].notna().sum() >= 5 else np.nan

    # Classic window long-run laps: 102.0% to 108.5% of single-lap best (high-fuel race sims)
    lr_df = df[(df["lap_duration"] >= sess_best * 1.02) & (df["lap_duration"] <= sess_best * 1.085)]
    lr_best = float(lr_df["lap_duration"].quantile(0.10)) if len(lr_df) >= 10 else np.nan

    # Stint-based fuel- & tyre-corrected long-run pace:
    # Genuine race-sim stints: >= 5 total stint laps, excluding in-lap, within 101.5%-109.0% of sess_best
    stint_lr = df[
        (df["stint_len"] >= 5.0)
        & (~df["is_stint_in_lap"])
        & (df["lap_duration"] >= sess_best * 1.015)
        & (df["lap_duration"] <= sess_best * 1.090)
        & (df["compound"].isin(["SOFT", "MEDIUM", "HARD"]))
    ].copy()
    if not stint_lr.empty:
        # Fuel burn (~0.045%/lap remaining in stint) & tyre deg (~0.030%/lap of tyre age) + compound offset
        rem_laps = np.clip(stint_lr["stint_len"] - 1.0 - stint_lr["lap_in_stint"], 0.0, 20.0)
        tyre_age_c = np.clip(stint_lr["tyre_age"].fillna(0.0), 0.0, 25.0)
        stint_lr["stint_corr_pct"] = (
            stint_lr["gap_pct_raw"]
            - stint_lr["comp_offset_pct"].fillna(0.0)
            - 0.045 * rem_laps
            - 0.030 * tyre_age_c
        )
        # Keep only stints with >= 4 clean timed laps
        valid_stints = stint_lr.groupby(["driver_number", "stint_number"]).size()
        valid_keys = set(valid_stints[valid_stints >= 4].index)
        stint_lr = stint_lr[
            [k in valid_keys for k in zip(stint_lr["driver_number"], stint_lr["stint_number"])]
        ]
    if not stint_lr.empty:
        drv_meds = stint_lr.groupby("driver_number")["stint_corr_pct"].median()
        stint_lr_best = float(drv_meds.quantile(0.10)) if len(drv_meds) >= 5 else np.nan
    else:
        stint_lr_best = np.nan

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

        # Soft-only best lap gap (critical for Qualifying Pole!)
        dsoft = soft_df[soft_df["driver_number"] == dnum]
        if len(dsoft) >= 1 and not np.isnan(soft_best):
            soft_gap_pct = (float(dsoft["lap_duration"].min()) - soft_best) / soft_best * 100.0
        else:
            soft_gap_pct = np.nan

        # Tyre-corrected best lap gap
        dtc = grp["gap_pct_tyre_corr"].dropna()
        if len(dtc) >= 1 and not np.isnan(tyre_corr_best):
            tc_gap_pct = float(dtc.min()) - tyre_corr_best
        else:
            tc_gap_pct = np.nan

        dlr = lr_df[lr_df["driver_number"] == dnum]
        if len(dlr) >= 4 and not np.isnan(lr_best):
            lr_med = float(dlr["lap_duration"].median())
            lr_gap_pct = (lr_med - lr_best) / lr_best * 100.0
        else:
            lr_gap_pct = np.nan

        dslr = stint_lr[stint_lr["driver_number"] == dnum] if not stint_lr.empty else pd.DataFrame()
        if len(dslr) >= 4 and not np.isnan(stint_lr_best):
            slr_gap_pct = float(dslr["stint_corr_pct"].median()) - stint_lr_best
        else:
            slr_gap_pct = np.nan

        best_idx = grp["lap_duration"].idxmin()
        best_comp = str(grp.loc[best_idx, "compound"] or "")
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
            "fp_best_compound": best_comp,
            "fp_n_soft_laps": int(len(dsoft)),
            "fp_best_gap_pct": round(min(gap_pct, 8.0), 4),
            "fp_top3_gap_pct": round(min(top3_gap_pct, 8.0), 4),
            "fp_soft_gap_pct": round(min(max(soft_gap_pct, -0.5), 8.0), 4) if not np.isnan(soft_gap_pct) else np.nan,
            "fp_tyre_corr_gap_pct": round(min(max(tc_gap_pct, -0.5), 8.0), 4) if not np.isnan(tc_gap_pct) else np.nan,
            "fp_longrun_gap_pct": round(min(max(lr_gap_pct, -1.5), 6.0), 4) if not np.isnan(lr_gap_pct) else np.nan,
            "fp_longrun_laps": int(len(dlr)),
            "fp_stint_lr_gap_pct": round(min(max(slr_gap_pct, -1.5), 6.0), 4) if not np.isnan(slr_gap_pct) else np.nan,
            "fp_stint_lr_laps": int(len(dslr)),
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
    max_workers: int = 2,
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
