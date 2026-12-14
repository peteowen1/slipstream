"""Archive historical & live F1 market odds from Polymarket CLOB and Kalshi.

Crucial for honest OOS market benchmarking (no synthetic baselines):
- Polymarket (`tag_slug=f1`, 2024-2026): 50+ Grand Prix Winner, Pole Position,
  Podium, Constructor Winner, WDC & WCC events with hourly CLOB price history.
  For every Grand Prix we extract THREE timestamp-aligned market snapshots:
    1. `p_open_pre_wknd`: Pre-weekend opening price (~48-72h before race, before FP1)
    2. `p_post_fp`:       Post-practice price (~2-4h before qualifying)
    3. `p_close_prerace`: Pre-race closing price (~30-90m before lights out, post-quali!)
- Kalshi (`KXF1RACE`, `KXF1POLE`, `KXF1RACEPODIUM`, `KXF1TOPCONSTRUCTOR`,
  `KXF1`, `KXF1CONSTRUCTORS`): Hourly candlesticks + LIVE 2027 WDC & WCC orderbooks!
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests

from .paths import MARKETS, RAW, ensure_dirs

GAMMA_BASE = "https://gamma-api.polymarket.com"
CLOB_BASE = "https://clob.polymarket.com"
KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"


def _parse_iso_ts(s: str | None) -> int | None:
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    except ValueError:
        return None


def _pick_price_before(hist: list[dict[str, Any]], target_ts: int, min_ts: int | None = None) -> float:
    """Return the last observed CLOB price at or before target_ts (and >= min_ts)."""
    best_t = -1
    best_p = np.nan
    for pt in hist:
        t = int(pt.get("t", 0))
        if t <= target_ts and (min_ts is None or t >= min_ts) and t > best_t:
            best_t = t
            best_p = float(pt.get("p", np.nan))
    return best_p


def _extract_driver_from_question(q: str, group_title: str = "") -> str:
    if group_title and len(group_title.strip()) >= 3:
        return group_title.strip()
    m = re.match(r"Will\s+(.+?)\s+(?:win|finish|get|take|score|be\b)", str(q or ""), flags=re.I)
    if m:
        return m.group(1).strip()
    return str(q or "").strip()


def _classify_pm_event_market(slug: str, title: str) -> str | None:
    s = f"{slug} {title}".lower()
    if any(k in s for k in ("sprint", "h2h", "matchup", "safety-car", "safety car", "fastest-lap", "fastest lap", "2nd", "second", "3rd", "third", "4th", "fourth", "5th", "fifth")):
        return None
    if "constructors-champion" in s or "constructors-championship" in s or "constructor championship" in s:
        return "wcc"
    if "drivers-champion" in s or "drivers-championship" in s or "f1-champion" in s or "world-champion" in s:
        return "wdc"
    if "pole" in s and "grand-prix" in s:
        return "pole"
    if "podium" in s and "grand-prix" in s:
        return "podium"
    if ("most-points" in s or "most points" in s or "top-scoring-constructor" in s or "top scoring constructor" in s or "top-constructor" in s) and "grand-prix" in s:
        return "race_constructor"
    if "grand-prix-winner" in s or ("grand prix" in s and "winner" in s):
        return "race_winner"
    return None


def _fetch_pm_market_history(
    event_meta: dict[str, Any],
    market: dict[str, Any],
    race_ts: int,
    quali_ts: int,
) -> dict[str, Any] | None:
    tids_raw = market.get("clobTokenIds")
    if isinstance(tids_raw, str):
        try:
            tids = json.loads(tids_raw)
        except Exception:
            return None
    else:
        tids = tids_raw or []
    if not tids:
        return None
    yes_token = str(tids[0])
    outcome_prices = market.get("outcomePrices")
    if isinstance(outcome_prices, str):
        try:
            outcome_prices = json.loads(outcome_prices)
        except Exception:
            outcome_prices = []
    settled_yes = np.nan
    if outcome_prices and len(outcome_prices) >= 1:
        try:
            p0 = float(outcome_prices[0])
            if p0 >= 0.98:
                settled_yes = 1.0
            elif p0 <= 0.02:
                settled_yes = 0.0
        except ValueError:
            pass

    start_ts = race_ts - 86400 * 10
    end_ts = race_ts + 3600 * 6
    hist: list[dict[str, Any]] = []
    for attempt in range(3):
        try:
            r = requests.get(
                f"{CLOB_BASE}/prices-history",
                params={"market": yes_token, "startTs": start_ts, "endTs": end_ts, "fidelity": 60},
                timeout=15,
            )
            if r.status_code == 200:
                hist = r.json().get("history", [])
                break
            if r.status_code in (429, 500, 502, 503):
                time.sleep(1.0 * (attempt + 1))
        except requests.RequestException:
            time.sleep(0.8 * (attempt + 1))

    if not hist:
        return None

    # Timestamp-aligned snapshots (strictly BEFORE the relevant session starts!)
    # Pre-weekend: 48h before quali (Thursday) -> strictly before FP1!
    p_pre_wknd = _pick_price_before(hist, quali_ts - 36 * 3600)
    # Post-FP / Pre-Quali: 1h before qualifying starts (after FP1/FP2/FP3)
    p_pre_quali = _pick_price_before(hist, quali_ts - 3600, min_ts=quali_ts - 48 * 3600)
    # Pre-Race Close: 30m before race start (after qualifying grid is locked!)
    p_pre_race = _pick_price_before(hist, race_ts - 1800, min_ts=quali_ts + 1800)

    sel = _extract_driver_from_question(market.get("question", ""), market.get("groupItemTitle", ""))
    return {
        "source": "polymarket",
        "market_type": event_meta["market_type"],
        "event_slug": event_meta["slug"],
        "event_title": event_meta["title"],
        "season": event_meta["season"],
        "round": event_meta["round"],
        "race_name": event_meta["race_name"],
        "circuit_id": event_meta["circuit_id"],
        "selection_raw": sel,
        "volume_usd": float(market.get("volumeNum") or market.get("volume") or 0.0),
        "event_volume_usd": float(event_meta["event_volume"]),
        "p_pre_wknd": p_pre_wknd,
        "p_pre_quali": p_pre_quali,
        "p_pre_race": p_pre_race,
        "settled_yes": settled_yes,
        "n_hist_pts": len(hist),
    }


def _match_pm_event_to_race(ev: dict[str, Any], races_df: pd.DataFrame) -> pd.Series | None:
    """Match a Polymarket GP event to its exact Jolpica (season, round) by date + race/country name."""
    end_ts = _parse_iso_ts(ev.get("endDate"))
    if end_ts is None:
        return None
    end_dt = datetime.fromtimestamp(end_ts, tz=timezone.utc)
    # Find races within +-10 days of Polymarket endDate
    sub = races_df.copy()
    sub["_rdt"] = pd.to_datetime(sub["race_date"], utc=True, errors="coerce")
    sub["_diff_days"] = (sub["_rdt"] - pd.Timestamp(end_dt)).abs().dt.total_seconds() / 86400.0
    cand = sub[sub["_diff_days"] <= 10.0].sort_values("_diff_days")
    if cand.empty:
        return None
    slug_l = f"{ev.get('slug', '')} {ev.get('title', '')}".lower()
    # Prefer country/race keyword match if multiple races within 10d
    for _, row in cand.iterrows():
        tokens = [
            str(row["country"]).lower(),
            str(row["circuit_id"]).lower().replace("_", " "),
            str(row["race_name"]).lower().replace("grand prix", "").strip(),
        ]
        if any(tok and len(tok) >= 3 and tok[:5] in slug_l for tok in tokens):
            return row
    # Common slug aliases (brazlian, azerbijan, us-grand-prix, vegas, emilia, etc.)
    aliases = {
        "us-grand-prix": "americas",
        "united-states": "americas",
        "saudi": "jeddah",
        "braz": "interlagos",
        "sao-paulo": "interlagos",
        "azerb": "baku",
        "emilia": "imola",
        "british": "silverstone",
        "dutch": "zandvoort",
        "spanish": "catalunya",
        "hungar": "hungaroring",
        "belgian": "spa",
        "italian": "monza",
        "austrian": "red_bull_ring",
        "austral": "albert_park",
        "canad": "villeneuve",
        "mexic": "rodriguez",
        "vegas": "vegas",
        "qatar": "losail",
        "abu-dhabi": "yas_marina",
        "singapore": "marina_bay",
        "japan": "suzuka",
        "china": "shanghai",
        "chinese": "shanghai",
        "bahrain": "bahrain",
        "miami": "miami",
        "monaco": "monaco",
        "madrid": "madrid",
    }
    for k, cid in aliases.items():
        if k in slug_l:
            hit = cand[cand["circuit_id"] == cid]
            if not hit.empty:
                return hit.iloc[0]
    return cand.iloc[0] if cand.iloc[0]["_diff_days"] <= 3.5 else None


def ingest_polymarket_f1(
    races_df: pd.DataFrame,
    force: bool = False,
    max_workers: int = 8,
) -> pd.DataFrame:
    """Archive all closed 2024-2026 Polymarket F1 race winner / pole / podium markets."""
    ensure_dirs()
    out_path = MARKETS / "polymarket_f1_history.parquet"
    if not force and out_path.exists():
        return pd.read_parquet(out_path)

    pm_evs: list[dict[str, Any]] = []
    for offset in range(0, 600, 100):
        r = requests.get(
            f"{GAMMA_BASE}/events",
            params={"limit": 100, "offset": offset, "closed": "true", "tag_slug": "f1"},
            timeout=20,
        )
        if r.status_code != 200:
            break
        batch = r.json()
        if not batch:
            break
        pm_evs.extend(batch)
        if len(batch) < 100:
            break
    print(f"[polymarket] Fetched {len(pm_evs)} closed F1 events", flush=True)

    tasks: list[tuple[dict[str, Any], dict[str, Any], int, int]] = []
    for ev in pm_evs:
        mtype = _classify_pm_event_market(ev.get("slug", ""), ev.get("title", ""))
        if mtype not in ("race_winner", "pole", "podium", "race_constructor"):
            continue
        race_row = _match_pm_event_to_race(ev, races_df)
        if race_row is None:
            continue
        rdate = str(race_row["race_date"])
        rtime = str(race_row.get("race_time_utc") or "13:00:00Z")
        race_ts = _parse_iso_ts(f"{rdate}T{rtime}")
        qdate = str(race_row.get("quali_date") or "")
        qtime = str(race_row.get("quali_time_utc") or "14:00:00Z")
        quali_ts = _parse_iso_ts(f"{qdate}T{qtime}") if qdate else (race_ts - 86400 if race_ts else None)
        if not race_ts or not quali_ts:
            continue
        meta = {
            "market_type": mtype,
            "slug": ev.get("slug", ""),
            "title": ev.get("title", ""),
            "season": int(race_row["season"]),
            "round": int(race_row["round"]),
            "race_name": str(race_row["race_name"]),
            "circuit_id": str(race_row["circuit_id"]),
            "event_volume": float(ev.get("volume") or 0.0),
        }
        for m in ev.get("markets", []):
            if m.get("active") is False and not m.get("closed"):
                continue
            tasks.append((meta, m, race_ts, quali_ts))

    print(f"[polymarket] Pulling CLOB price history for {len(tasks)} F1 runner markets...", flush=True)
    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_fetch_pm_market_history, *t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                res = fut.result()
                if res:
                    rows.append(res)
            except Exception:
                pass
            if i % 200 == 0 or i == len(futs):
                print(f"[polymarket] CLOB progress {i}/{len(futs)} ({len(rows)} rows)", flush=True)

    df = pd.DataFrame(rows)
    if not df.empty:
        # Compute overround & devigged probabilities per event snapshot
        for col in ("p_pre_wknd", "p_pre_quali", "p_pre_race"):
            grp_sum = df.groupby(["event_slug", "market_type"])[col].transform("sum")
            df[f"{col}_overround"] = grp_sum
            # For race_winner/pole/race_constructor sum=1; for podium sum=3
            target_sum = np.where(df["market_type"] == "podium", 3.0, 1.0)
            df[f"{col}_fair"] = np.where(grp_sum > 0.5, df[col] * target_sum / grp_sum, np.nan)
    df.to_parquet(out_path, index=False, compression="snappy")
    print(f"[polymarket] Saved {len(df)} runner-market rows -> {out_path}", flush=True)
    return df


def fetch_kalshi_f1_markets(
    series_list: list[str] | None = None,
    save: bool = True,
) -> pd.DataFrame:
    """Fetch Kalshi F1 markets (historical 2026 + LIVE 2027 WDC/WCC)."""
    ensure_dirs()
    if series_list is None:
        series_list = ["KXF1", "KXF1CONSTRUCTORS", "KXF1RACE", "KXF1POLE", "KXF1RACEPODIUM", "KXF1TOPCONSTRUCTOR"]

    rows: list[dict[str, Any]] = []
    for s in series_list:
        cur = None
        while True:
            params: dict[str, Any] = {"series_ticker": s, "limit": 200}
            if cur:
                params["cursor"] = cur
            r = requests.get(f"{KALSHI_BASE}/markets", params=params, timeout=15)
            if r.status_code != 200:
                break
            data = r.json()
            batch = data.get("markets", [])
            for m in batch:
                yb = float(m.get("yes_bid_dollars") or 0.0)
                ya = float(m.get("yes_ask_dollars") or 0.0)
                lp = float(m.get("last_price_dollars") or 0.0)
                mid = (yb + ya) / 2.0 if (yb > 0 and ya > 0 and ya < 1.0) else lp
                rows.append({
                    "series": s,
                    "ticker": m.get("ticker", ""),
                    "event_ticker": m.get("event_ticker", ""),
                    "status": m.get("status", ""),
                    "title": m.get("title", ""),
                    "selection": m.get("yes_sub_title", "") or m.get("subtitle", ""),
                    "yes_bid": yb,
                    "yes_ask": ya,
                    "last_price": lp,
                    "mid_prob": mid,
                    "volume_fp": float(m.get("volume_fp") or m.get("volume") or 0.0),
                    "open_interest_fp": float(m.get("open_interest_fp") or m.get("open_interest") or 0.0),
                    "open_time": m.get("open_time", ""),
                    "close_time": m.get("close_time", ""),
                    "result": m.get("result", ""),
                })
            cur = data.get("cursor")
            if not cur or not batch:
                break
    df = pd.DataFrame(rows)
    if save:
        out_path = MARKETS / "kalshi_f1_markets.parquet"
        df.to_parquet(out_path, index=False, compression="snappy")
        print(f"[kalshi] Saved {len(df)} F1 markets across {df['series'].nunique() if not df.empty else 0} series", flush=True)
    return df


def fetch_kalshi_f1_candlesticks(races_df: pd.DataFrame, force: bool = False, max_workers: int = 6) -> pd.DataFrame:
    """Pull hourly candlesticks for finalized Kalshi KXF1RACE, KXF1POLE, KXF1RACEPODIUM, KXF1TOPCONSTRUCTOR."""
    ensure_dirs()
    out_path = MARKETS / "kalshi_f1_history.parquet"
    if not force and out_path.exists():
        return pd.read_parquet(out_path)

    km = fetch_kalshi_f1_markets()
    fin = km[(km["status"] == "finalized") & (km["series"].isin(["KXF1RACE", "KXF1POLE", "KXF1RACEPODIUM", "KXF1TOPCONSTRUCTOR"]))].copy()
    if fin.empty:
        return pd.DataFrame()

    # Map Kalshi event codes (ABUD26, QATA26, LASV26, BRAZ26, UNIS26, SIN26, BAH26, LUSA26) -> (season, round)
    code_to_cid = {
        "ABUD": "yas_marina",
        "QATA": "losail",
        "LUSA": "losail",
        "LASV": "vegas",
        "BRAZ": "interlagos",
        "UNIS": "americas",
        "SIN": "marina_bay",
        "BAH": "bahrain",
        "MEX": "rodriguez",
        "ITA": "monza",
        "MON": "monaco",
        "AUS": "albert_park",
        "JAP": "suzuka",
        "CHI": "shanghai",
        "MIA": "miami",
        "CAN": "villeneuve",
        "SPA": "catalunya",
        "BEL": "spa",
        "BRI": "silverstone",
        "HUN": "hungaroring",
        "DUT": "zandvoort",
        "AZE": "baku",
        "SAU": "jeddah",
        "EMI": "imola",
        "AUT": "red_bull_ring",
        "MAD": "madrid",
    }

    def _one(row: dict[str, Any]) -> dict[str, Any] | None:
        ev = str(row["event_ticker"])
        m = re.search(r"-([A-Z]+)(\d{2})$", ev)
        if not m:
            return None
        code, yr2 = m.group(1), int(m.group(2))
        season = 2000 + yr2
        cid = code_to_cid.get(code)
        if not cid:
            return None
        rm = races_df[(races_df["season"] == season) & (races_df["circuit_id"] == cid)]
        if rm.empty:
            return None
        rrow = rm.iloc[0]
        rdate = str(rrow["race_date"])
        rtime = str(rrow.get("race_time_utc") or "13:00:00Z")
        race_ts = _parse_iso_ts(f"{rdate}T{rtime}")
        qdate = str(rrow.get("quali_date") or "")
        qtime = str(rrow.get("quali_time_utc") or "14:00:00Z")
        quali_ts = _parse_iso_ts(f"{qdate}T{qtime}") if qdate else (race_ts - 86400 if race_ts else None)
        ot = _parse_iso_ts(row["open_time"]) or (race_ts - 86400 * 7)
        ct = _parse_iso_ts(row["close_time"]) or (race_ts + 7200)
        if not race_ts or not quali_ts:
            return None

        r = requests.get(
            f"{KALSHI_BASE}/series/{row['series']}/markets/{row['ticker']}/candlesticks",
            params={"start_ts": ot, "end_ts": ct, "period_interval": 60},
            timeout=15,
        )
        if r.status_code != 200:
            return None
        cs = r.json().get("candlesticks", [])
        if not cs:
            return None
        # Convert candles to (ts, mid)
        hist = []
        for c in cs:
            ts = int(c.get("end_period_ts", 0))
            yb = float((c.get("yes_bid") or {}).get("close_dollars") or 0.0)
            ya = float((c.get("yes_ask") or {}).get("close_dollars") or 0.0)
            pc = (c.get("price") or {}).get("close_dollars")
            if yb > 0 and ya > 0 and (ya - yb) <= 0.15:
                p = 0.5 * (yb + ya)
            elif pc is not None:
                p = float(pc)
            elif ya > 0:
                p = 0.5 * (yb + ya)
            else:
                continue
            hist.append({"t": ts, "p": p})
        if not hist:
            return None

        mtype_map = {
            "KXF1RACE": "race_winner",
            "KXF1POLE": "pole",
            "KXF1RACEPODIUM": "podium",
            "KXF1TOPCONSTRUCTOR": "race_constructor",
        }
        return {
            "source": "kalshi",
            "market_type": mtype_map[row["series"]],
            "event_slug": ev,
            "event_title": row["title"],
            "season": season,
            "round": int(rrow["round"]),
            "race_name": str(rrow["race_name"]),
            "circuit_id": cid,
            "selection_raw": str(row["selection"]),
            "volume_usd": float(row["volume_fp"]),
            "event_volume_usd": np.nan,
            "p_pre_wknd": _pick_price_before(hist, quali_ts - 36 * 3600),
            "p_pre_quali": _pick_price_before(hist, quali_ts - 3600, min_ts=quali_ts - 48 * 3600),
            "p_pre_race": _pick_price_before(hist, race_ts - 1800, min_ts=quali_ts + 1800),
            "settled_yes": 1.0 if row["result"] == "yes" else 0.0,
            "n_hist_pts": len(hist),
        }

    recs = fin.to_dict("records")
    out: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_one, r) for r in recs]
        for fut in as_completed(futs):
            try:
                res = fut.result()
                if res:
                    out.append(res)
            except Exception:
                pass
    df = pd.DataFrame(out)
    if not df.empty:
        for col in ("p_pre_wknd", "p_pre_quali", "p_pre_race"):
            grp_sum = df.groupby(["event_slug", "market_type"])[col].transform("sum")
            df[f"{col}_overround"] = grp_sum
            target_sum = np.where(df["market_type"] == "podium", 3.0, 1.0)
            df[f"{col}_fair"] = np.where(grp_sum > 0.5, df[col] * target_sum / grp_sum, np.nan)
    df.to_parquet(out_path, index=False, compression="snappy")
    print(f"[kalshi] Saved {len(df)} historical F1 candlestick rows -> {out_path}", flush=True)
    return df


def _is_pm_driver_h2h_event(slug: str, title: str) -> bool:
    s = f"{slug} {title}".lower()
    if not any(k in s for k in ("head-to-head", "head to head", "h2h")):
        return False
    if any(k in s for k in ("constructor", "sprint", "quali", "qualifying", "championship", "season")):
        return False
    return True


def _fetch_pm_h2h_market_history(
    event_meta: dict[str, Any],
    market: dict[str, Any],
    race_ts: int,
    quali_ts: int,
) -> dict[str, Any] | None:
    outcomes_raw = market.get("outcomes")
    if isinstance(outcomes_raw, str):
        try:
            outcomes = json.loads(outcomes_raw)
        except Exception:
            return None
    else:
        outcomes = outcomes_raw or []
    if len(outcomes) != 2:
        return None
    drv_a, drv_b = str(outcomes[0]).strip(), str(outcomes[1]).strip()
    if drv_a.lower() in ("yes", "no") or drv_b.lower() in ("yes", "no"):
        return None

    tids_raw = market.get("clobTokenIds")
    if isinstance(tids_raw, str):
        try:
            tids = json.loads(tids_raw)
        except Exception:
            return None
    else:
        tids = tids_raw or []
    if not tids:
        return None
    tok_a = str(tids[0])

    outcome_prices = market.get("outcomePrices")
    if isinstance(outcome_prices, str):
        try:
            outcome_prices = json.loads(outcome_prices)
        except Exception:
            outcome_prices = []
    settled_yes = np.nan
    if outcome_prices and len(outcome_prices) >= 2:
        try:
            p0, p1 = float(outcome_prices[0]), float(outcome_prices[1])
            if p0 >= 0.98 and p1 <= 0.02:
                settled_yes = 1.0
            elif p0 <= 0.02 and p1 >= 0.98:
                settled_yes = 0.0
            # Note: 0.5 / 0.5 pushes (e.g. double DNF) stay NaN and are excluded from scoring!
        except ValueError:
            pass

    start_ts = race_ts - 86400 * 10
    end_ts = race_ts + 3600 * 6
    hist: list[dict[str, Any]] = []
    for attempt in range(3):
        try:
            r = requests.get(
                f"{CLOB_BASE}/prices-history",
                params={"market": tok_a, "startTs": start_ts, "endTs": end_ts, "fidelity": 60},
                timeout=15,
            )
            if r.status_code == 200:
                hist = r.json().get("history", [])
                break
            if r.status_code in (429, 500, 502, 503):
                time.sleep(1.0 * (attempt + 1))
        except requests.RequestException:
            time.sleep(0.8 * (attempt + 1))
    if not hist:
        return None

    p_pre_wknd = _pick_price_before(hist, quali_ts - 36 * 3600)
    p_pre_quali = _pick_price_before(hist, quali_ts - 3600, min_ts=quali_ts - 48 * 3600)
    p_pre_race = _pick_price_before(hist, race_ts - 1800, min_ts=quali_ts + 1800)

    return {
        "source": "polymarket",
        "market_type": "h2h",
        "event_slug": event_meta["slug"],
        "event_title": event_meta["title"],
        "season": event_meta["season"],
        "round": event_meta["round"],
        "race_name": event_meta["race_name"],
        "circuit_id": event_meta["circuit_id"],
        "selection_raw": drv_a,
        "opponent_raw": drv_b,
        "volume_usd": float(market.get("volumeNum") or market.get("volume") or 0.0),
        "event_volume_usd": float(event_meta["event_volume"]),
        "p_pre_wknd": p_pre_wknd,
        "p_pre_quali": p_pre_quali,
        "p_pre_race": p_pre_race,
        "p_pre_wknd_overround": 1.0 if not np.isnan(p_pre_wknd) else np.nan,
        "p_pre_quali_overround": 1.0 if not np.isnan(p_pre_quali) else np.nan,
        "p_pre_race_overround": 1.0 if not np.isnan(p_pre_race) else np.nan,
        "p_pre_wknd_fair": p_pre_wknd,
        "p_pre_quali_fair": p_pre_quali,
        "p_pre_race_fair": p_pre_race,
        "settled_yes": settled_yes,
        "n_hist_pts": len(hist),
    }


def ingest_polymarket_h2h(
    races_df: pd.DataFrame,
    force: bool = False,
    max_workers: int = 8,
) -> pd.DataFrame:
    """Archive all closed 2024-2026 Polymarket F1 Driver Head-to-Head matchup markets."""
    ensure_dirs()
    out_path = MARKETS / "polymarket_f1_h2h.parquet"
    if not force and out_path.exists():
        return pd.read_parquet(out_path)

    pm_evs: list[dict[str, Any]] = []
    for offset in range(0, 800, 100):
        r = requests.get(
            f"{GAMMA_BASE}/events",
            params={"limit": 100, "offset": offset, "closed": "true", "tag_slug": "f1"},
            timeout=20,
        )
        if r.status_code != 200:
            break
        batch = r.json()
        if not batch:
            break
        pm_evs.extend(batch)
        if len(batch) < 100:
            break

    tasks: list[tuple[dict[str, Any], dict[str, Any], int, int]] = []
    for ev in pm_evs:
        slug = ev.get("slug", "")
        title = ev.get("title", "")
        if not _is_pm_driver_h2h_event(slug, title):
            continue
        race_row = _match_pm_event_to_race(ev, races_df)
        if race_row is None:
            continue
        rdate = str(race_row["race_date"])
        rtime = str(race_row.get("race_time_utc") or "13:00:00Z")
        race_ts = _parse_iso_ts(f"{rdate}T{rtime}")
        qdate = str(race_row.get("quali_date") or "")
        qtime = str(race_row.get("quali_time_utc") or "14:00:00Z")
        quali_ts = _parse_iso_ts(f"{qdate}T{qtime}") if qdate else (race_ts - 86400 if race_ts else None)
        if not race_ts or not quali_ts:
            continue
        meta = {
            "slug": slug,
            "title": title,
            "season": int(race_row["season"]),
            "round": int(race_row["round"]),
            "race_name": str(race_row["race_name"]),
            "circuit_id": str(race_row["circuit_id"]),
            "event_volume": float(ev.get("volume") or 0.0),
        }
        for m in ev.get("markets", []):
            if m.get("active") is False and not m.get("closed"):
                continue
            tasks.append((meta, m, race_ts, quali_ts))

    print(f"[polymarket-h2h] Pulling CLOB history for {len(tasks)} driver H2H matchups...", flush=True)
    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_fetch_pm_h2h_market_history, *t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                res = fut.result()
                if res:
                    rows.append(res)
            except Exception:
                pass
            if i % 150 == 0 or i == len(futs):
                print(f"[polymarket-h2h] CLOB progress {i}/{len(futs)} ({len(rows)} rows)", flush=True)

    df = pd.DataFrame(rows)
    df.to_parquet(out_path, index=False, compression="snappy")
    print(f"[polymarket-h2h] Saved {len(df)} driver H2H rows -> {out_path}", flush=True)
    return df


def fetch_kalshi_f1_derivatives(
    races_df: pd.DataFrame,
    force: bool = False,
    max_workers: int = 2,
) -> pd.DataFrame:
    """Pull hourly candlesticks for finalized Kalshi KXF1TOP5, KXF1TOP10, and KXF1H2H."""
    ensure_dirs()
    out_path = MARKETS / "kalshi_f1_derivatives.parquet"
    if not force and out_path.exists():
        return pd.read_parquet(out_path)

    km = fetch_kalshi_f1_markets(series_list=["KXF1TOP5", "KXF1TOP10", "KXF1H2H"], save=False)
    fin = km[km["status"] == "finalized"].copy() if not km.empty else pd.DataFrame()
    if fin.empty:
        return pd.DataFrame()

    code_to_cid = {
        "ABUD": "yas_marina",
        "QATA": "losail",
        "LUSA": "losail",
        "LASV": "vegas",
        "BRAZ": "interlagos",
        "UNIS": "americas",
        "SIN": "marina_bay",
        "BAH": "bahrain",
        "MEX": "rodriguez",
        "ITA": "monza",
        "MON": "monaco",
        "AUS": "albert_park",
        "JAP": "suzuka",
        "CHI": "shanghai",
        "MIA": "miami",
        "CAN": "villeneuve",
        "SPA": "catalunya",
        "BEL": "spa",
        "BRI": "silverstone",
        "HUN": "hungaroring",
        "DUT": "zandvoort",
        "AZE": "baku",
        "SAU": "jeddah",
        "EMI": "imola",
        "AUT": "red_bull_ring",
        "MAD": "madrid",
    }

    def _one(row: dict[str, Any]) -> dict[str, Any] | None:
        ev = str(row["event_ticker"])
        series = str(row["series"])
        if series == "KXF1H2H":
            m = re.search(r"-([A-Z]{3,4})(\d{2})[A-Z]{6}$", ev)
        else:
            m = re.search(r"-([A-Z]+)(\d{2})$", ev)
        if not m:
            return None
        code, yr2 = m.group(1), int(m.group(2))
        season = 2000 + yr2
        cid = code_to_cid.get(code)
        if not cid:
            return None
        rm = races_df[(races_df["season"] == season) & (races_df["circuit_id"] == cid)]
        if rm.empty:
            return None
        rrow = rm.iloc[0]
        rdate = str(rrow["race_date"])
        rtime = str(rrow.get("race_time_utc") or "13:00:00Z")
        race_ts = _parse_iso_ts(f"{rdate}T{rtime}")
        qdate = str(rrow.get("quali_date") or "")
        qtime = str(rrow.get("quali_time_utc") or "14:00:00Z")
        quali_ts = _parse_iso_ts(f"{qdate}T{qtime}") if qdate else (race_ts - 86400 if race_ts else None)
        ot = _parse_iso_ts(row["open_time"]) or (race_ts - 86400 * 7)
        ct = _parse_iso_ts(row["close_time"]) or (race_ts + 7200)
        if not race_ts or not quali_ts:
            return None

        cs = []
        for attempt in range(5):
            try:
                r = requests.get(
                    f"{KALSHI_BASE}/series/{series}/markets/{row['ticker']}/candlesticks",
                    params={"start_ts": ot, "end_ts": ct, "period_interval": 60},
                    timeout=15,
                )
                if r.status_code == 200:
                    cs = r.json().get("candlesticks", [])
                    break
                if r.status_code in (429, 500, 502, 503):
                    time.sleep(min(8.0, 0.8 * (2 ** attempt)))
                    continue
                return None
            except requests.RequestException:
                time.sleep(0.8 * (attempt + 1))
        if not cs:
            return None
        hist = []
        for c in cs:
            ts = int(c.get("end_period_ts", 0))
            yb = float((c.get("yes_bid") or {}).get("close_dollars") or 0.0)
            ya = float((c.get("yes_ask") or {}).get("close_dollars") or 0.0)
            pc = (c.get("price") or {}).get("close_dollars")
            if yb > 0 and ya > 0 and (ya - yb) <= 0.15:
                p = 0.5 * (yb + ya)
            elif pc is not None:
                p = float(pc)
            elif ya > 0:
                p = 0.5 * (yb + ya)
            else:
                continue
            hist.append({"t": ts, "p": p})
        if not hist:
            return None

        opp_raw = ""
        if series == "KXF1H2H":
            mt = re.match(r"Will\s+.+?\s+beat\s+(.+?)\s+in\s+the\b", str(row["title"]), flags=re.I)
            if mt:
                opp_raw = mt.group(1).strip()

        mtype_map = {
            "KXF1TOP5": "top5",
            "KXF1TOP10": "top10",
            "KXF1H2H": "h2h",
        }
        return {
            "source": "kalshi",
            "market_type": mtype_map[series],
            "event_slug": ev,
            "event_title": row["title"],
            "season": season,
            "round": int(rrow["round"]),
            "race_name": str(rrow["race_name"]),
            "circuit_id": cid,
            "selection_raw": str(row["selection"]),
            "opponent_raw": opp_raw,
            "volume_usd": float(row["volume_fp"]),
            "event_volume_usd": np.nan,
            "p_pre_wknd": _pick_price_before(hist, quali_ts - 36 * 3600),
            "p_pre_quali": _pick_price_before(hist, quali_ts - 3600, min_ts=quali_ts - 48 * 3600),
            "p_pre_race": _pick_price_before(hist, race_ts - 1800, min_ts=quali_ts + 1800),
            "settled_yes": 1.0 if row["result"] == "yes" else (0.0 if row["result"] == "no" else np.nan),
            "n_hist_pts": len(hist),
        }

    recs = fin.to_dict("records")
    out: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_one, r) for r in recs]
        for fut in as_completed(futs):
            try:
                res = fut.result()
                if res:
                    out.append(res)
            except Exception:
                pass

    df = pd.DataFrame(out)
    if not df.empty:
        target_map = {"top5": 5.0, "top10": 10.0, "h2h": 1.0}
        target_sum = df["market_type"].map(target_map).fillna(1.0)
        for col in ("p_pre_wknd", "p_pre_quali", "p_pre_race"):
            grp_sum = df.groupby(["event_slug", "market_type"])[col].transform("sum")
            df[f"{col}_overround"] = grp_sum
            df[f"{col}_fair"] = np.where(grp_sum > 0.5, df[col] * target_sum / grp_sum, np.nan)
    df.to_parquet(out_path, index=False, compression="snappy")
    print(f"[kalshi-derivs] Saved {len(df)} derivative rows ({df['market_type'].value_counts().to_dict() if not df.empty else {}}) -> {out_path}", flush=True)
    return df
