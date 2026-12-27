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


def _write_unless_worse(df: pd.DataFrame, path: Any, label: str) -> None:
    """Write df to parquet, but never replace an existing cache with an empty or smaller frame."""
    if path.exists():
        try:
            n_old = len(pd.read_parquet(path))
        except Exception:
            n_old = 0
        if len(df) < n_old:
            print(f"[openf1] WARNING: new {label} has {len(df)} rows < cached {n_old}; keeping cached file", flush=True)
            return
    if df.empty:
        print(f"[openf1] WARNING: {label} is empty; not writing", flush=True)
        return
    df.to_parquet(path, index=False, compression="snappy")


def _get_openf1(endpoint: str, params: dict[str, Any], retries: int = 5) -> list[dict[str, Any]]:
    last_exc: Exception | None = None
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
            print(f"[openf1] {endpoint} {params}: HTTP {r.status_code}", flush=True)
            return []
        except requests.RequestException as exc:
            time.sleep(min(8.0, 0.8 * (2 ** attempt)))
            last_exc = exc
    print(f"[openf1] {endpoint} {params}: giving up after {retries} attempts ({last_exc or 'retryable HTTP status'})", flush=True)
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


def compute_stint_longrun_deg(
    df: pd.DataFrame,
    sess_best: float,
    comp_delta: dict[str, float] | None = None,
    min_stint_len: int = 5,
    fuel_pct_per_lap: float = 0.050,
) -> tuple[dict[Any, dict[str, float]], float]:
    """Compute stint >= 5 fuel- & compound-adjusted long-run pace and tyre-deg slope.

    Returns ``(stats_by_driver_number, session_q10_ref_fuel_comp)``.
    Cleanly returns ``({}, nan)`` whenever OpenF1 stint metadata is absent or insufficient.
    """
    required = {"driver_number", "lap_duration", "stint_len", "stint_number", "lap_in_stint", "is_stint_in_lap", "compound"}
    if df.empty or not required.issubset(df.columns) or not np.isfinite(sess_best) or sess_best <= 0.0:
        return {}, np.nan

    work = df.copy()
    if "gap_pct_raw" not in work.columns:
        work["gap_pct_raw"] = (work["lap_duration"] - sess_best) / sess_best * 100.0
    cmap = dict(DEFAULT_COMPOUND_DELTA_PCT)
    if comp_delta:
        cmap.update(comp_delta)
    comp_off = work["compound"].astype(str).str.upper().map(cmap).fillna(0.65)
    work["gap_pct_comp"] = work["gap_pct_raw"] - comp_off

    lr = work[
        (work["stint_len"] >= float(min_stint_len))
        & (~work["is_stint_in_lap"].astype(bool))
        & (work["lap_in_stint"] >= 1.0)
        & (work["lap_duration"] >= sess_best * 1.012)
        & (work["lap_duration"] <= sess_best * 1.095)
        & (~work["compound"].astype(str).str.upper().isin(["INTERMEDIATE", "WET"]))
    ].copy()
    if lr.empty:
        return {}, np.nan

    # Trim per-stint slow traffic outlier laps (> stint_median + 1.8% or < stint_median - 1.5%)
    st_med = lr.groupby(["driver_number", "stint_number"])["gap_pct_raw"].transform("median")
    lr = lr[(lr["gap_pct_raw"] <= st_med + 1.8) & (lr["gap_pct_raw"] >= st_med - 1.5)].copy()
    if lr.empty:
        return {}, np.nan

    stint_stats: dict[Any, dict[str, float]] = {}
    for dnum, dgrp in lr.groupby("driver_number"):
        st_fuel_meds: list[float] = []
        st_slopes: list[tuple[float, float]] = []
        st_weights: list[float] = []
        n_lr_laps = 0
        for _, sgrp in dgrp.groupby("stint_number"):
            if len(sgrp) < 4:
                continue
            n_lr_laps += len(sgrp)
            slen = float(sgrp["stint_len"].iloc[0])
            x = sgrp["lap_in_stint"].to_numpy(dtype=float)
            y_raw = sgrp["gap_pct_raw"].to_numpy(dtype=float)
            y_comp = sgrp["gap_pct_comp"].to_numpy(dtype=float)
            rem = np.clip(slen - 1.0 - x, 0.0, 25.0)
            y_fuel_comp = y_comp - float(fuel_pct_per_lap) * rem

            w = float(len(sgrp))
            st_fuel_meds.append(float(np.median(y_fuel_comp)))
            st_weights.append(w)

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
                "lr_fuel_comp_med": float(np.dot(st_fuel_meds, ws)),
                "lr_deg_slope": deg_slope,
                "lr_n_laps": float(n_lr_laps),
            }

    vals = [v["lr_fuel_comp_med"] for v in stint_stats.values() if np.isfinite(v["lr_fuel_comp_med"])]
    ref_fuel = float(np.percentile(vals, 10)) if len(vals) >= 4 else np.nan
    return stint_stats, ref_fuel


def _summarize_practice_session(sess: dict[str, Any]) -> list[dict[str, Any]]:
    """Fetch laps, stints & drivers for a single practice / sprint-quali session; compute rich telemetry pace."""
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
    raw_df = pd.DataFrame(laps)
    if "lap_duration" not in raw_df.columns or "driver_number" not in raw_df.columns:
        return []
    raw_df = _attach_stints(raw_df, stints)
    for scol in ("lap_duration", "duration_sector_1", "duration_sector_2", "duration_sector_3", "st_speed", "i1_speed", "i2_speed"):
        if scol in raw_df.columns:
            raw_df[scol] = pd.to_numeric(raw_df[scol], errors="coerce")
        else:
            raw_df[scol] = np.nan

    # Session elapsed minutes for track-evolution adjustment
    sess_t0 = pd.to_datetime(sess.get("date_start"), utc=True, errors="coerce")
    if "date_start" in raw_df.columns and pd.notna(sess_t0):
        lap_dt = pd.to_datetime(raw_df["date_start"], utc=True, errors="coerce")
        raw_df["t_min"] = (lap_dt - sess_t0).dt.total_seconds() / 60.0
    else:
        raw_df["t_min"] = np.nan

    # Non-pit-out laps for aborted-lap sector bests (S1/S2 can be valid even when driver pits on S3!)
    non_out = raw_df.copy()
    if "is_pit_out_lap" in non_out.columns:
        non_out = non_out[non_out["is_pit_out_lap"] != True]  # noqa: E712

    df = non_out[non_out["lap_duration"].notna()].copy()
    df = df[(df["lap_duration"] > 50.0) & (df["lap_duration"] < 180.0)]
    if df.empty:
        return []

    sess_best = float(df["lap_duration"].min())
    # Filter clean flying / race-sim laps (exclude slow cooldown / SC laps > 110% of session best)
    df = df[df["lap_duration"] <= sess_best * 1.10].copy()
    if df.empty:
        return []

    # Clean sector bounds (based on valid timed laps so cut-track / partial glitches never corrupt min(S))
    s1_valid = df["duration_sector_1"].dropna()
    s2_valid = df["duration_sector_2"].dropna()
    s3_valid = df["duration_sector_3"].dropna()
    s1_min_s = float(s1_valid[s1_valid > 10.0].min()) if (s1_valid > 10.0).any() else np.nan
    s2_min_s = float(s2_valid[s2_valid > 10.0].min()) if (s2_valid > 10.0).any() else np.nan
    s3_min_s = float(s3_valid[s3_valid > 10.0].min()) if (s3_valid > 10.0).any() else np.nan

    # Valid S1 & S2 from all non-pit-out laps (catches aborted flying laps!), S3 from completed clean laps only
    def _best_sectors_for(sub_all: pd.DataFrame, sub_clean: pd.DataFrame) -> float:
        if np.isnan(s1_min_s) or np.isnan(s2_min_s) or np.isnan(s3_min_s):
            return np.nan
        s1s = sub_all["duration_sector_1"]
        s1s = s1s[(s1s >= s1_min_s * 0.96) & (s1s <= s1_min_s * 1.15)]
        s2s = sub_all["duration_sector_2"]
        s2s = s2s[(s2s >= s2_min_s * 0.96) & (s2s <= s2_min_s * 1.15)]
        s3s = sub_clean["duration_sector_3"]
        s3s = s3s[(s3s >= s3_min_s * 0.96) & (s3s <= s3_min_s * 1.15)]
        if s1s.empty or s2s.empty or s3s.empty:
            return np.nan
        return float(s1s.min() + s2s.min() + s3s.min())

    # Track-evolution slope: robust OLS on fast dry laps (<= 104.5% of sess_best) vs elapsed session minutes
    # Rubbering-in improves lap times over session -> slope <= 0; clip to [-0.045, 0.0] %/min
    fast_ev = df[(df["lap_duration"] <= sess_best * 1.045) & df["t_min"].notna()].copy()
    t_ref = float(fast_ev["t_min"].quantile(0.90)) if len(fast_ev) >= 10 else 50.0
    t_span = max(float(df["t_min"].max() - df["t_min"].min()), 1.0) if df["t_min"].notna().sum() >= 5 else 60.0
    t_min_0 = float(df["t_min"].min()) if df["t_min"].notna().any() else 0.0
    evol_slope = 0.0
    if len(fast_ev) >= 18 and float(fast_ev["t_min"].std()) >= 5.0:
        # Remove per-driver mean so driver quality doesn't confound timing!
        fast_ev["_gap_pct"] = (fast_ev["lap_duration"] - sess_best) / sess_best * 100.0
        fast_ev["_t_c"] = fast_ev["t_min"] - fast_ev.groupby("driver_number")["t_min"].transform("mean")
        fast_ev["_g_c"] = fast_ev["_gap_pct"] - fast_ev.groupby("driver_number")["_gap_pct"].transform("mean")
        denom = float((fast_ev["_t_c"] ** 2).sum())
        if denom > 50.0:
            raw_slope = float((fast_ev["_t_c"] * fast_ev["_g_c"]).sum() / denom)
            evol_slope = float(np.clip(raw_slope, -0.045, 0.0))

    # Evolution-adjusted gap_pct (projected forward to end-of-session t_ref)
    df["gap_pct_raw"] = (df["lap_duration"] - sess_best) / sess_best * 100.0
    df["gap_pct_evol"] = np.where(
        df["t_min"].notna(),
        df["gap_pct_raw"] + evol_slope * np.clip(t_ref - df["t_min"], -15.0, 50.0),
        df["gap_pct_raw"],
    )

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
                        comp_delta[c_name] = float(np.clip(0.5 * emp_pct + 0.5 * DEFAULT_COMPOUND_DELTA_PCT[c_name], 0.15, 2.2))

    df["comp_offset_pct"] = df["compound"].map(comp_delta)
    df["gap_pct_tyre_corr"] = df["gap_pct_raw"] - df["comp_offset_pct"]
    soft_df = df[df["compound"] == "SOFT"]
    soft_all = non_out[non_out["compound"] == "SOFT"]
    fresh_soft_df = soft_df[soft_df["tyre_age"].fillna(99.0) <= 2.0]
    soft_best = float(soft_df["lap_duration"].min()) if len(soft_df) >= 5 else np.nan
    fresh_soft_best = float(fresh_soft_df["lap_duration"].min()) if len(fresh_soft_df) >= 5 else np.nan
    evol_best = float(df["gap_pct_evol"].min()) if len(df) >= 5 else np.nan
    soft_evol_best = float(soft_df["gap_pct_evol"].min()) if len(soft_df) >= 5 else np.nan
    tyre_corr_best = float(df["gap_pct_tyre_corr"].min()) if df["gap_pct_tyre_corr"].notna().sum() >= 5 else np.nan

    # Pre-compute theoretical bests across drivers so we have session min theoretical lap
    theo_by_drv: dict[Any, float] = {}
    soft_theo_by_drv: dict[Any, float] = {}
    for dnum, grp in df.groupby("driver_number"):
        d_all = non_out[non_out["driver_number"] == dnum]
        t_all = _best_sectors_for(d_all, grp)
        if not np.isnan(t_all):
            theo_by_drv[dnum] = t_all
        dsoft_c = soft_df[soft_df["driver_number"] == dnum]
        dsoft_a = soft_all[soft_all["driver_number"] == dnum]
        if not dsoft_c.empty:
            t_s = _best_sectors_for(dsoft_a, dsoft_c)
            if not np.isnan(t_s):
                soft_theo_by_drv[dnum] = t_s
    theo_best = min(theo_by_drv.values()) if len(theo_by_drv) >= 5 else np.nan
    soft_theo_best = min(soft_theo_by_drv.values()) if len(soft_theo_by_drv) >= 5 else np.nan

    # Speed trap baselines (fast flying laps <= 105% of sess_best so cooldown laps don't dilute)
    fast_spd = df[df["lap_duration"] <= sess_best * 1.05]
    drv_st_max = fast_spd.groupby("driver_number")["st_speed"].quantile(0.90) if fast_spd["st_speed"].notna().any() else pd.Series(dtype=float)
    sess_st_med = float(drv_st_max.median()) if len(drv_st_max.dropna()) >= 5 else np.nan
    fast_spd_mean = fast_spd[["i1_speed", "i2_speed", "st_speed"]].mean(axis=1)
    drv_spd_mean = fast_spd_mean.groupby(fast_spd["driver_number"]).quantile(0.90) if fast_spd_mean.notna().any() else pd.Series(dtype=float)
    sess_spd_med = float(drv_spd_mean.median()) if len(drv_spd_mean.dropna()) >= 5 else np.nan

    # Classic window long-run laps: 102.0% to 108.5% of single-lap best (high-fuel race sims)
    lr_df = df[(df["lap_duration"] >= sess_best * 1.02) & (df["lap_duration"] <= sess_best * 1.085)]
    lr_best = float(lr_df["lap_duration"].quantile(0.10)) if len(lr_df) >= 10 else np.nan

    # Stint-based fuel- & tyre-corrected long-run pace:
    stint_lr = df[
        (df["stint_len"] >= 5.0)
        & (~df["is_stint_in_lap"])
        & (df["lap_duration"] >= sess_best * 1.015)
        & (df["lap_duration"] <= sess_best * 1.090)
        & (df["compound"].isin(["SOFT", "MEDIUM", "HARD"]))
    ].copy()
    if not stint_lr.empty:
        rem_laps = np.clip(stint_lr["stint_len"] - 1.0 - stint_lr["lap_in_stint"], 0.0, 20.0)
        tyre_age_c = np.clip(stint_lr["tyre_age"].fillna(0.0), 0.0, 25.0)
        stint_lr["stint_corr_pct"] = (
            stint_lr["gap_pct_raw"]
            - stint_lr["comp_offset_pct"].fillna(0.0)
            - 0.045 * rem_laps
            - 0.030 * tyre_age_c
        )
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

    # Verified OOS V1_ExpA1_FP2_LR_Deg: stint >= 5 fuel/compound-adjusted median pace + OLS tyre-deg slope
    lr_deg_stats, ref_fuel_deg = compute_stint_longrun_deg(df, sess_best=sess_best, comp_delta=comp_delta, min_stint_len=5)

    rows = []
    for dnum, grp in df.groupby("driver_number"):
        code = drv_map.get(dnum, "")
        if not code:
            continue
        best_lap = float(grp["lap_duration"].min())
        gap_pct = (best_lap - sess_best) / sess_best * 100.0
        top3 = float(grp["lap_duration"].nsmallest(min(3, len(grp))).mean())
        top3_gap_pct = (top3 - sess_best) / sess_best * 100.0

        dsoft = soft_df[soft_df["driver_number"] == dnum]
        if len(dsoft) >= 1 and not np.isnan(soft_best):
            soft_gap_pct = (float(dsoft["lap_duration"].min()) - soft_best) / soft_best * 100.0
            soft_top2 = float(dsoft["lap_duration"].nsmallest(min(2, len(dsoft))).mean())
            soft_top2_gap_pct = (soft_top2 - soft_best) / soft_best * 100.0
            soft_evol_gap_pct = float(dsoft["gap_pct_evol"].min()) - soft_evol_best if not np.isnan(soft_evol_best) else np.nan
        else:
            soft_gap_pct = np.nan
            soft_top2_gap_pct = np.nan
            soft_evol_gap_pct = np.nan

        dfresh = fresh_soft_df[fresh_soft_df["driver_number"] == dnum]
        if len(dfresh) >= 1 and not np.isnan(fresh_soft_best):
            fresh_soft_gap_pct = (float(dfresh["lap_duration"].min()) - fresh_soft_best) / fresh_soft_best * 100.0
        else:
            fresh_soft_gap_pct = np.nan

        evol_gap_pct = float(grp["gap_pct_evol"].min()) - evol_best if not np.isnan(evol_best) else np.nan

        if dnum in theo_by_drv and not np.isnan(theo_best):
            theo_gap_pct = (theo_by_drv[dnum] - theo_best) / theo_best * 100.0
        else:
            theo_gap_pct = np.nan
        if dnum in soft_theo_by_drv and not np.isnan(soft_theo_best):
            soft_theo_gap_pct = (soft_theo_by_drv[dnum] - soft_theo_best) / soft_theo_best * 100.0
        else:
            soft_theo_gap_pct = np.nan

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

        ld_s = lr_deg_stats.get(dnum)
        lr_fuel_deg_gap = (ld_s["lr_fuel_comp_med"] - ref_fuel_deg) if (ld_s and not np.isnan(ref_fuel_deg)) else np.nan
        lr_deg_slope = ld_s["lr_deg_slope"] if (ld_s and not np.isnan(ld_s["lr_deg_slope"])) else np.nan

        best_idx = grp["lap_duration"].idxmin()
        best_comp = str(grp.loc[best_idx, "compound"] or "")
        best_t = grp.loc[best_idx, "t_min"]
        best_t_frac = float(np.clip((best_t - t_min_0) / t_span, 0.0, 1.0)) if pd.notna(best_t) else np.nan

        st_val = float(drv_st_max.get(dnum, np.nan)) if dnum in drv_st_max.index else np.nan
        st_rel = (st_val - sess_st_med) if (not np.isnan(st_val) and not np.isnan(sess_st_med)) else np.nan
        spd_val = float(drv_spd_mean.get(dnum, np.nan)) if dnum in drv_spd_mean.index else np.nan
        spd_rel = (spd_val - sess_spd_med) if (not np.isnan(spd_val) and not np.isnan(sess_spd_med)) else np.nan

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
            "fp_soft_top2_gap_pct": round(min(max(soft_top2_gap_pct, -0.5), 8.0), 4) if not np.isnan(soft_top2_gap_pct) else np.nan,
            "fp_fresh_soft_gap_pct": round(min(max(fresh_soft_gap_pct, -0.5), 8.0), 4) if not np.isnan(fresh_soft_gap_pct) else np.nan,
            "fp_theo_gap_pct": round(min(max(theo_gap_pct, -0.5), 8.0), 4) if not np.isnan(theo_gap_pct) else np.nan,
            "fp_soft_theo_gap_pct": round(min(max(soft_theo_gap_pct, -0.5), 8.0), 4) if not np.isnan(soft_theo_gap_pct) else np.nan,
            "fp_evol_gap_pct": round(min(max(evol_gap_pct, -0.5), 8.0), 4) if not np.isnan(evol_gap_pct) else np.nan,
            "fp_soft_evol_gap_pct": round(min(max(soft_evol_gap_pct, -0.5), 8.0), 4) if not np.isnan(soft_evol_gap_pct) else np.nan,
            "fp_evol_slope": round(evol_slope, 5),
            "fp_best_lap_t_frac": round(best_t_frac, 4) if not np.isnan(best_t_frac) else np.nan,
            "fp_st_speed_max": round(st_val, 2) if not np.isnan(st_val) else np.nan,
            "fp_st_speed_rel": round(st_rel, 2) if not np.isnan(st_rel) else np.nan,
            "fp_speed_mean_rel": round(spd_rel, 2) if not np.isnan(spd_rel) else np.nan,
            "fp_tyre_corr_gap_pct": round(min(max(tc_gap_pct, -0.5), 8.0), 4) if not np.isnan(tc_gap_pct) else np.nan,
            "fp_longrun_gap_pct": round(min(max(lr_gap_pct, -1.5), 6.0), 4) if not np.isnan(lr_gap_pct) else np.nan,
            "fp_longrun_laps": int(len(dlr)),
            "fp_stint_lr_gap_pct": round(min(max(slr_gap_pct, -1.5), 6.0), 4) if not np.isnan(slr_gap_pct) else np.nan,
            "fp_stint_lr_laps": int(len(dslr)),
            "fp_lr_fuel_comp_gap_pct": round(float(np.clip(lr_fuel_deg_gap, -2.0, 8.0)), 4) if not np.isnan(lr_fuel_deg_gap) else np.nan,
            "fp_lr_deg_slope_pct": round(float(lr_deg_slope), 5) if not np.isnan(lr_deg_slope) else np.nan,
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
        if s.get("session_name") in ("Practice 1", "Practice 2", "Practice 3", "Sprint Qualifying")
    ]
    wx_sessions = [
        s for s in all_sessions
        if s.get("session_name") in ("Race", "Qualifying")
    ]

    fp_rows: list[dict[str, Any]] = []
    fp_failed = 0
    wx_failed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_summarize_practice_session, s) for s in fp_sessions]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                fp_rows.extend(fut.result())
            except Exception as exc:
                fp_failed += 1
                print(f"[openf1] practice session worker failed: {type(exc).__name__}: {exc}", flush=True)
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
            except Exception as exc:
                wx_failed += 1
                print(f"[openf1] weather session worker failed: {type(exc).__name__}: {exc}", flush=True)

    fp_df = pd.DataFrame(fp_rows)
    wx_df = pd.DataFrame(wx_rows)
    print(f"[openf1] Failed workers: practice {fp_failed}/{len(fp_sessions)}, weather {wx_failed}/{len(wx_sessions)}", flush=True)
    if fp_failed > 0.1 * max(len(fp_sessions), 1) or wx_failed > 0.1 * max(len(wx_sessions), 1):
        print("[openf1] WARNING: more than 10% of sessions failed; results are partial", flush=True)
    _write_unless_worse(fp_df, out_fp, "practice")
    _write_unless_worse(wx_df, out_wx, "weather")
    print(f"[openf1] Saved practice={len(fp_df)} rows, weather={len(wx_df)} sessions", flush=True)
    return {"practice": fp_df, "weather": wx_df}
