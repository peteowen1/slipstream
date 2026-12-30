r"""Live 2027 F1 Championship (WDC & WCC) & Upcoming Grand Prix Value Pricer.

Generates:
1. Full 10,000-draw 2027 WDC & WCC probabilities from the latest Kalman states
   using the confirmed 2027 22-driver / 11-team grid and 24-race FIA calendar.
2. Live comparison against active Kalshi (`KXF1-27`, `KXF1CONSTRUCTORS-27`) and
   local Sportsbet / TAB / PointsBet AU caches (if present in C:\dev\betting).
3. Clean machine-readable JSON feed (`data/processed/f1_live_forecasts.json`)
   ready for direct ingestion into the ITG Value Bets Hub (`C:\dev\betting`)!
"""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from .circuits import canonical_constructor
from .features import build_feature_table
from .ingest_markets import fetch_kalshi_f1_markets
from .paths import MARKETS, PROCESSED, RAW, ensure_dirs
from .ratings import veteran_age_drift
from .season_sim import SeasonSimConfig, load_preseason_testing_priors, simulate_season_championships

SB_F1_COMP_URL = "https://www.sportsbet.com.au/apigw/sportsbook-sports/Sportsbook/Sports/Competitions/1810/Events?displayType=default"
SB_EVENT_MKTS_URL = "https://www.sportsbet.com.au/apigw/sportsbook-sports/Sportsbook/Sports/Events/{eid}/Markets"
SB_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json",
}


def fetch_sportsbet_f1_live() -> dict[str, dict[str, dict[str, Any]]]:
    """Fetch live Sportsbet AU Formula 1 odds (2027 WDC, 2027 WCC, and upcoming GP markets)."""
    out: dict[str, dict[str, dict[str, Any]]] = {"wdc": {}, "wcc": {}, "events": {}}
    try:
        r = requests.get(SB_F1_COMP_URL, headers=SB_HEADERS, timeout=12)
        if r.status_code != 200:
            print(f"[live] Sportsbet competition fetch failed: HTTP {r.status_code}", flush=True)
            return out
        d = r.json()
        evs = d if isinstance(d, list) else d.get("events", [])
        for ev in evs:
            eid = str(ev.get("id") or "")
            ename = str(ev.get("name") or "")
            if not eid:
                continue
            mr = requests.get(SB_EVENT_MKTS_URL.format(eid=eid), headers=SB_HEADERS, timeout=12)
            if mr.status_code != 200:
                print(f"[live] Sportsbet markets fetch failed for event {eid}: HTTP {mr.status_code}", flush=True)
                continue
            mkts = mr.json()
            if not isinstance(mkts, list):
                continue
            bet_url = f"https://www.sportsbet.com.au/betting/motor-racing/formula-1/{re.sub(r'[^a-z0-9]+', '-', ename.lower()).strip('-')}-{eid}"
            el = ename.lower()
            if "drivers" in el and "championship" in el:
                for m in mkts[:1]:
                    for s in m.get("selections", []):
                        px = (s.get("price") or {}).get("winPrice")
                        if px and float(px) > 1.0:
                            out["wdc"][_norm(s.get("name", ""))] = {
                                "name": s.get("name", ""),
                                "price": float(px),
                                "url": bet_url,
                                "event": ename,
                            }
            elif "constructors" in el and "championship" in el:
                for m in mkts[:1]:
                    for s in m.get("selections", []):
                        px = (s.get("price") or {}).get("winPrice")
                        if px and float(px) > 1.0:
                            out["wcc"][_norm(s.get("name", ""))] = {
                                "name": s.get("name", ""),
                                "price": float(px),
                                "url": bet_url,
                                "event": ename,
                            }
    # AttributeError/TypeError/KeyError: the scraped JSON changed shape; keep partial odds, don't abort the forecast.
    except (requests.RequestException, ValueError, AttributeError, TypeError, KeyError) as exc:
        print(f"[live] Sportsbet fetch error: {type(exc).__name__}: {exc}", flush=True)
    return out

# Confirmed 2027 24-race FIA F1 Calendar
CALENDAR_2027: list[dict[str, Any]] = [
    {"round": 1,  "race_name": "Bahrain Grand Prix",       "circuit_id": "bahrain",       "date": "2027-03-14", "has_sprint": 0},
    {"round": 2,  "race_name": "Saudi Arabian Grand Prix", "circuit_id": "jeddah",        "date": "2027-03-21", "has_sprint": 0},
    {"round": 3,  "race_name": "Australian Grand Prix",    "circuit_id": "albert_park",   "date": "2027-04-04", "has_sprint": 0},
    {"round": 4,  "race_name": "Japanese Grand Prix",      "circuit_id": "suzuka",        "date": "2027-04-11", "has_sprint": 0},
    {"round": 5,  "race_name": "Chinese Grand Prix",       "circuit_id": "shanghai",      "date": "2027-04-18", "has_sprint": 1},
    {"round": 6,  "race_name": "Miami Grand Prix",         "circuit_id": "miami",         "date": "2027-05-02", "has_sprint": 1},
    {"round": 7,  "race_name": "Canadian Grand Prix",      "circuit_id": "villeneuve",    "date": "2027-05-23", "has_sprint": 1},
    {"round": 8,  "race_name": "Monaco Grand Prix",        "circuit_id": "monaco",        "date": "2027-06-06", "has_sprint": 0},
    {"round": 9,  "race_name": "Portuguese Grand Prix",    "circuit_id": "portimao",      "date": "2027-06-20", "has_sprint": 0},
    {"round": 10, "race_name": "British Grand Prix",       "circuit_id": "silverstone",   "date": "2027-07-04", "has_sprint": 0},
    {"round": 11, "race_name": "Austrian Grand Prix",      "circuit_id": "red_bull_ring", "date": "2027-07-11", "has_sprint": 1},
    {"round": 12, "race_name": "Belgian Grand Prix",       "circuit_id": "spa",           "date": "2027-07-25", "has_sprint": 0},
    {"round": 13, "race_name": "Hungarian Grand Prix",     "circuit_id": "hungaroring",   "date": "2027-08-01", "has_sprint": 0},
    {"round": 14, "race_name": "Italian Grand Prix",       "circuit_id": "monza",         "date": "2027-09-05", "has_sprint": 0},
    {"round": 15, "race_name": "Spanish Grand Prix",       "circuit_id": "madrid",        "date": "2027-09-12", "has_sprint": 0},
    {"round": 16, "race_name": "Azerbaijan Grand Prix",    "circuit_id": "baku",          "date": "2027-09-26", "has_sprint": 0},
    {"round": 17, "race_name": "Turkish Grand Prix",       "circuit_id": "istanbul",      "date": "2027-10-03", "has_sprint": 0},
    {"round": 18, "race_name": "Singapore Grand Prix",     "circuit_id": "marina_bay",    "date": "2027-10-10", "has_sprint": 0},
    {"round": 19, "race_name": "United States Grand Prix", "circuit_id": "americas",      "date": "2027-10-24", "has_sprint": 1},
    {"round": 20, "race_name": "Mexico City Grand Prix",   "circuit_id": "rodriguez",     "date": "2027-10-31", "has_sprint": 0},
    {"round": 21, "race_name": "Sao Paulo Grand Prix",     "circuit_id": "interlagos",    "date": "2027-11-07", "has_sprint": 1},
    {"round": 22, "race_name": "Las Vegas Grand Prix",     "circuit_id": "vegas",         "date": "2027-11-20", "has_sprint": 0},
    {"round": 23, "race_name": "Qatar Grand Prix",         "circuit_id": "losail",        "date": "2027-11-28", "has_sprint": 0},
    {"round": 24, "race_name": "Abu Dhabi Grand Prix",     "circuit_id": "yas_marina",    "date": "2027-12-12", "has_sprint": 0},
]


def next_race(now: datetime | None = None) -> dict[str, Any]:
    """First 2027 calendar race on or after `now` (race day counts until 15:00 UTC); the last race once the season is over."""
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    for cal in CALENDAR_2027:
        if datetime.fromisoformat(f"{cal['date']}T15:00:00+00:00") >= now:
            return cal
    return CALENDAR_2027[-1]


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def get_2027_lineup_from_latest_grid() -> pd.DataFrame:
    """Derive the 2027 22-driver grid from the 2026 Abu Dhabi final grid."""
    res = pd.read_parquet(RAW / "f1_results.parquet")
    r26 = res[res["season"] == 2026]
    last_rnd = int(r26["round"].max())
    grid = (
        r26[r26["round"] == last_rnd][
            ["driver_id", "driver_name", "driver_code", "constructor_lineage", "constructor_name"]
        ]
        .drop_duplicates("driver_id")
        .reset_index(drop=True)
    )
    return grid


def generate_live_2027_forecasts(
    n_sims: int = 10_000,
    refresh_kalshi: bool = True,
) -> dict[str, Any]:
    """Run full-season 2027 WDC & WCC simulation and compare against live Kalshi 2027 markets."""
    ensure_dirs()
    _, engine = build_feature_table(save=False)
    lineup = get_2027_lineup_from_latest_grid()
    cal_df = pd.DataFrame(CALENDAR_2027)

    testing_priors_2027 = load_preseason_testing_priors(2027)
    sim = simulate_season_championships(
        engine=engine,
        lineup_df=lineup,
        calendar_df=cal_df,
        cfg=SeasonSimConfig(n_sims=n_sims, seed=2027),
        apply_offseason=True,
        season=2027,
        testing_priors=testing_priors_2027 or None,
    )
    drv_df = sim["drivers"]
    con_df = sim["constructors"]

    # Fetch live Kalshi 2027 WDC & WCC markets
    km_path = MARKETS / "kalshi_f1_markets.parquet"
    if refresh_kalshi or not km_path.exists():
        km = fetch_kalshi_f1_markets(series_list=["KXF1", "KXF1CONSTRUCTORS"])
    else:
        km = pd.read_parquet(km_path)

    wdc_k = km[km["event_ticker"] == "KXF1-27"].copy() if not km.empty else pd.DataFrame()
    wcc_k = km[km["event_ticker"] == "KXF1CONSTRUCTORS-27"].copy() if not km.empty else pd.DataFrame()

    # Devig Kalshi mid probs
    for kdf in (wdc_k, wcc_k):
        if not kdf.empty:
            s_mid = float(kdf["mid_prob"].sum())
            kdf["fair_prob"] = kdf["mid_prob"] / s_mid if s_mid > 0.5 else kdf["mid_prob"]

    # Fetch live Sportsbet AU F1 2027 WDC & WCC odds
    sb = fetch_sportsbet_f1_live()
    if not sb["wdc"] and not sb["wcc"]:
        print("[live] WARNING: no Sportsbet WDC/WCC odds returned (API failure or no markets); "
              "sportsbet columns will be empty", flush=True)

    # Match WDC rows
    wdc_records = []
    for _, row in drv_df.iterrows():
        dn = _norm(row["driver_name"])
        last = dn.split()[-1] if dn else ""
        k_match = None
        if not wdc_k.empty:
            for _, kr in wdc_k.iterrows():
                ks = _norm(kr["selection"])
                if ks == dn or (last and len(last) >= 4 and last in ks.split()):
                    k_match = kr
                    break
        sb_match = None
        for sk, sv in sb.get("wdc", {}).items():
            if sk == dn or (last and len(last) >= 4 and last in sk.split()):
                sb_match = sv
                break
        k_mid = float(k_match["fair_prob"]) if k_match is not None else None
        k_ask = float(k_match["yes_ask"]) if (k_match is not None and k_match["yes_ask"] > 0) else None
        k_bid = float(k_match["yes_bid"]) if (k_match is not None and k_match["yes_bid"] > 0) else None
        sb_px = float(sb_match["price"]) if sb_match is not None else None
        p_mod = float(row["p_wdc"])
        wdc_records.append({
            "driver_id": row["driver_id"],
            "driver_name": row["driver_name"],
            "driver_code": row["driver_code"],
            "constructor_lineage": row["constructor_lineage"],
            "constructor_name": row["constructor_name"],
            "car_rating": float(row["car_rating"]),
            "driver_rating": float(row["driver_rating"]),
            "p_model": round(p_mod, 4),
            "fair_odds": round(float(row["fair_wdc_odds"]), 2),
            "p_top3": round(float(row["p_top3_wdc"]), 4),
            "exp_pts": round(float(row["exp_pts"]), 1),
            "exp_wins": round(float(row["exp_wins"]), 2),
            "sb_odds": round(sb_px, 2) if sb_px is not None else None,
            "sb_url": sb_match["url"] if sb_match is not None else None,
            "edge_vs_sb_pct": round((p_mod * sb_px - 1.0) * 100.0, 1) if sb_px is not None else None,
            "kalshi_ticker": str(k_match["ticker"]) if k_match is not None else None,
            "kalshi_bid": round(k_bid, 4) if k_bid is not None else None,
            "kalshi_ask": round(k_ask, 4) if k_ask is not None else None,
            "kalshi_fair": round(k_mid, 4) if k_mid is not None else None,
            "edge_vs_kalshi_fair_pp": round((p_mod - k_mid) * 100.0, 2) if k_mid is not None else None,
            "edge_vs_kalshi_ask_pp": round((p_mod - k_ask) * 100.0, 2) if k_ask is not None else None,
        })

    # Match WCC rows
    wcc_records = []
    for _, row in con_df.iterrows():
        cn = _norm(row["constructor_name"])
        cid = row["constructor_lineage"]
        k_match = None
        if not wcc_k.empty:
            for _, kr in wcc_k.iterrows():
                ks = _norm(kr["selection"])
                if canonical_constructor(ks.replace(" ", "_")) == cid or cn in ks or ks in cn:
                    k_match = kr
                    break
        sb_match = None
        for sk, sv in sb.get("wcc", {}).items():
            if canonical_constructor(sk.replace(" ", "_")) == cid or cn in sk or sk in cn:
                sb_match = sv
                break
        k_mid = float(k_match["fair_prob"]) if k_match is not None else None
        k_ask = float(k_match["yes_ask"]) if (k_match is not None and k_match["yes_ask"] > 0) else None
        k_bid = float(k_match["yes_bid"]) if (k_match is not None and k_match["yes_bid"] > 0) else None
        sb_px = float(sb_match["price"]) if sb_match is not None else None
        p_mod = float(row["p_wcc"])
        wcc_records.append({
            "constructor_lineage": cid,
            "constructor_name": row["constructor_name"],
            "car_rating": float(row["car_rating"]),
            "p_model": round(p_mod, 4),
            "fair_odds": round(float(row["fair_wcc_odds"]), 2),
            "exp_pts": round(float(row["exp_pts"]), 1),
            "sb_odds": round(sb_px, 2) if sb_px is not None else None,
            "sb_url": sb_match["url"] if sb_match is not None else None,
            "edge_vs_sb_pct": round((p_mod * sb_px - 1.0) * 100.0, 1) if sb_px is not None else None,
            "kalshi_ticker": str(k_match["ticker"]) if k_match is not None else None,
            "kalshi_bid": round(k_bid, 4) if k_bid is not None else None,
            "kalshi_ask": round(k_ask, 4) if k_ask is not None else None,
            "kalshi_fair": round(k_mid, 4) if k_mid is not None else None,
            "edge_vs_kalshi_fair_pp": round((p_mod - k_mid) * 100.0, 2) if k_mid is not None else None,
            "edge_vs_kalshi_ask_pp": round((p_mod - k_ask) * 100.0, 2) if k_ask is not None else None,
        })

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "season": 2027,
        "n_sims": n_sims,
        "next_race": next_race(),
        "sportsbet_available": bool(sb["wdc"] or sb["wcc"]),
        "wdc_2027": wdc_records,
        "wcc_2027": wcc_records,
    }
    out_path = PROCESSED / "f1_live_forecasts.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[live] Wrote 2027 WDC & WCC forecasts -> {out_path}", flush=True)
    return payload


def generate_power_rankings_json(
    save: bool = True,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Generate machine-readable F1 constructor & driver Kalman power rankings JSON for R2 / web."""
    ensure_dirs()
    feat_df, engine = build_feature_table(save=False)
    latest_season = int(feat_df["season"].max())
    s_df = feat_df[feat_df["season"] == latest_season]
    latest_round = int(s_df["round"].max())
    latest_race_name = str(s_df[s_df["round"] == latest_round]["race_name"].iloc[0])
    lineup = get_2027_lineup_from_latest_grid()
    cname_map = dict(zip(lineup["constructor_lineage"], lineup["constructor_name"]))

    constructors_out = []
    for cid, st in engine.cars.items():
        if st.last_season < latest_season:
            continue
        rating = 0.45 * st.q_mu + 0.55 * st.r_mu
        constructors_out.append({
            "constructor_lineage": cid,
            "constructor_name": cname_map.get(cid, cid.replace("_", " ").title()),
            "combined_rating": round(float(rating), 4),
            "quali_rating": round(float(st.q_mu), 4),
            "race_rating": round(float(st.r_mu), 4),
            "quali_fast": round(float(st.q_fast), 4),
            "race_fast": round(float(st.r_fast), 4),
            "momentum": round(float(0.5 * (st.q_fast - st.q_mu) + 0.5 * (st.r_fast - st.r_mu)), 4),
            "mech_dnf_rate": round(float(st.dnf_num / max(st.dnf_den, 1.0)), 4),
            "aff_downforce": round(float(st.aff_downforce), 4),
            "aff_power": round(float(st.aff_power), 4),
            "aff_street": round(float(st.aff_street), 4),
            "starts": int(st.starts),
        })
    constructors_out.sort(key=lambda x: -x["combined_rating"])
    for i, c in enumerate(constructors_out, 1):
        c["rank"] = i

    drivers_out = []
    for _, lrow in lineup.iterrows():
        did = str(lrow["driver_id"])
        cid = str(lrow["constructor_lineage"])
        dst = engine.drivers.get(did)
        cst = engine.cars.get(cid)
        if dst is None:
            continue
        raw_drv_skill = 0.45 * dst.q_mu + 0.55 * dst.r_mu
        age_now = (float(latest_season) - float(dst.dob_year)) if np.isfinite(dst.dob_year) else None
        age_ref = (float(dst.last_season) - float(dst.dob_year)) if (np.isfinite(dst.dob_year) and dst.last_season > 0) else None
        age_drift = (
            veteran_age_drift(age_now=age_now, age_ref=age_ref)
            if age_now is not None
            else 0.0
        )
        drv_skill = raw_drv_skill + age_drift
        car_skill = (0.45 * cst.q_mu + 0.55 * cst.r_mu) if cst is not None else 0.0
        drivers_out.append({
            "driver_id": did,
            "driver_name": str(lrow["driver_name"]),
            "driver_code": str(lrow["driver_code"]),
            "constructor_lineage": cid,
            "constructor_name": str(lrow["constructor_name"]),
            "driver_skill": round(float(drv_skill), 4),
            "car_rating": round(float(car_skill), 4),
            "package_rating": round(float(drv_skill + car_skill), 4),
            "quali_skill": round(float(dst.q_mu), 4),
            "race_skill": round(float(dst.r_mu), 4),
            "racecraft_mu": round(float(dst.racecraft_mu), 4),
            "crash_dnf_rate": round(float(dst.dnf_num / max(dst.dnf_den, 1.0)), 4),
            "aff_street": round(float(dst.aff_street), 4),
            "aff_wet": round(float(dst.aff_wet), 4),
            "age": round(float(age_now), 1) if age_now is not None else None,
            "age_drift": round(float(age_drift), 4),
            "starts": int(dst.starts),
        })
    drivers_out.sort(key=lambda x: -x["driver_skill"])
    for i, d in enumerate(drivers_out, 1):
        d["skill_rank"] = i

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "as_of_season": latest_season,
        "as_of_round": latest_round,
        "as_of_race_name": latest_race_name,
        "constructors": constructors_out,
        "drivers": drivers_out,
    }
    if save:
        dest = out_path or (PROCESSED / "f1_power_rankings.json")
        dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[live] Wrote F1 power rankings ({len(constructors_out)} teams, {len(drivers_out)} drivers) -> {dest}", flush=True)
    return payload
