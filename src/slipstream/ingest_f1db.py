"""Instant bulk F1 historical ingestion from official F1DB GitHub Releases.

F1DB (https://github.com/f1db/f1db) publishes a clean, schema-validated 4.5 MB
CSV bundle after every single Grand Prix covering 1950-2026:
  - Complete Race Results (with exact mechanical vs crash `reasonRetired`!)
  - Qualifying Q1/Q2/Q3 times & gaps
  - Free Practice 1, 2, 3 times & gaps going all the way back to 2005+!
  - Sprint Qualifying & Sprint Race Results (2021-2026)
  - Starting Grid Positions & exact `gridPenaltyPositions`
  - Engine Manufacturer IDs, Drivers (DOB, abbreviation), Constructors, Circuits
"""

from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import requests

from .circuits import canonical_circuit, canonical_constructor, classify_dnf_status, is_dsq_status
from .paths import RAW, ensure_dirs

F1DB_ZIP_URL = "https://github.com/f1db/f1db/releases/latest/download/f1db-csv.zip"


def ingest_f1db(
    start_year: int = 2008,
    end_year: int = 2026,
    force: bool = False,
) -> dict[str, pd.DataFrame]:
    """Download F1DB release archive and emit standardized Parquet tables."""
    ensure_dirs()
    out_races = RAW / "f1_races.parquet"
    out_results = RAW / "f1_results.parquet"
    out_quali = RAW / "f1_qualifying.parquet"
    out_fp = RAW / "f1_practice_f1db.parquet"
    out_sprints = RAW / "f1_sprints.parquet"
    out_sq = RAW / "f1_sprint_qualifying.parquet"
    out_grid = RAW / "f1_starting_grid.parquet"

    if (
        not force
        and out_races.exists()
        and out_results.exists()
        and out_quali.exists()
        and out_fp.exists()
        and out_sq.exists()
    ):
        res_df = pd.read_parquet(out_results)
        has_hygiene_cols = {"is_dsq", "time_penalty_ms"}.issubset(res_df.columns)
        has_dnp = bool((res_df["position_text"].fillna("").astype(str).str.upper().str.strip() == "DNP").any())
        if (
            has_hygiene_cols
            and not has_dnp
            and res_df["season"].max() >= end_year
            and res_df["season"].min() <= start_year
        ):
            return {
                "races": pd.read_parquet(out_races),
                "results": res_df,
                "qualifying": pd.read_parquet(out_quali),
                "practice": pd.read_parquet(out_fp),
                "sprints": pd.read_parquet(out_sprints) if out_sprints.exists() else pd.DataFrame(),
                "sprint_qualifying": pd.read_parquet(out_sq),
                "starting_grid": pd.read_parquet(out_grid) if out_grid.exists() else pd.DataFrame(),
            }

    print(f"[f1db] Downloading {F1DB_ZIP_URL} ...", flush=True)
    resp = requests.get(F1DB_ZIP_URL, timeout=45)
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
        races_raw = pd.read_csv(z.open("f1db-races.csv"), low_memory=False)
        res_raw = pd.read_csv(z.open("f1db-races-race-results.csv"), low_memory=False)
        quali_raw = pd.read_csv(z.open("f1db-races-qualifying-results.csv"), low_memory=False)
        grid_raw = pd.read_csv(z.open("f1db-races-starting-grid-positions.csv"), low_memory=False)
        sprint_raw = pd.read_csv(z.open("f1db-races-sprint-race-results.csv"), low_memory=False)
        sq_raw = pd.read_csv(z.open("f1db-races-sprint-qualifying-results.csv"), low_memory=False)
        fp1_raw = pd.read_csv(z.open("f1db-races-free-practice-1-results.csv"), low_memory=False)
        fp2_raw = pd.read_csv(z.open("f1db-races-free-practice-2-results.csv"), low_memory=False)
        fp3_raw = pd.read_csv(z.open("f1db-races-free-practice-3-results.csv"), low_memory=False)
        drivers_raw = pd.read_csv(z.open("f1db-drivers.csv"), low_memory=False)
        cons_raw = pd.read_csv(z.open("f1db-constructors.csv"), low_memory=False)
        circs_raw = pd.read_csv(z.open("f1db-circuits.csv"), low_memory=False)

    # Filter year window
    races = races_raw[(races_raw["year"] >= start_year) & (races_raw["year"] <= end_year)].copy()
    races["season"] = races["year"].astype(int)
    races["round"] = races["round"].astype(int)
    races["circuit_id_raw"] = races["circuitId"].astype(str)
    races["circuit_id"] = races["circuitId"].map(canonical_circuit)

    # Attach country & circuit name
    c_meta = circs_raw[["id", "name", "countryId", "latitude", "longitude"]].rename(
        columns={"id": "circuitId", "name": "circuit_name", "countryId": "country", "latitude": "lat", "longitude": "lon"}
    )
    races = races.merge(c_meta, on="circuitId", how="left")
    races["race_name"] = races["officialName"].fillna(races["grandPrixId"]).astype(str)
    races["race_date"] = races["date"].fillna("").astype(str)
    races["race_time_utc"] = races["time"].fillna("13:00").astype(str).apply(
        lambda s: f"{s}:00Z" if len(s) == 5 else (s if s.endswith("Z") else f"{s}Z")
    )
    races["quali_date"] = races["qualifyingDate"].fillna("").astype(str)
    races["quali_time_utc"] = races["qualifyingTime"].fillna("14:00").astype(str).apply(
        lambda s: f"{s}:00Z" if len(s) == 5 else (s if s.endswith("Z") else f"{s}Z")
    )
    races["has_sprint"] = races["sprintRaceDate"].notna().astype(int)

    races_out = races[[
        "id", "season", "round", "race_name", "grandPrixId", "circuit_id", "circuit_id_raw",
        "circuit_name", "circuitType", "country", "lat", "lon", "race_date", "race_time_utc",
        "quali_date", "quali_time_utc", "has_sprint", "courseLength", "turns",
    ]].rename(columns={"id": "race_id"}).reset_index(drop=True)

    # Driver & constructor lookup tables
    d_lu = drivers_raw[["id", "name", "abbreviation", "dateOfBirth"]].rename(
        columns={"id": "driverId", "name": "driver_name", "abbreviation": "driver_code", "dateOfBirth": "driver_dob"}
    )
    con_lu = cons_raw[["id", "name"]].rename(columns={"id": "constructorId", "name": "constructor_name"})

    # Race results
    res = res_raw[(res_raw["year"] >= start_year) & (res_raw["year"] <= end_year)].copy()
    res = res.merge(races_out[["race_id", "race_date", "race_name", "circuit_id"]], left_on="raceId", right_on="race_id", how="inner")
    res = res.merge(d_lu, on="driverId", how="left")
    res = res.merge(con_lu, on="constructorId", how="left")

    # Classify DNFs cleanly using F1DB's rich `reasonRetired` + `positionText`
    is_dnf_list = []
    is_mech_list = []
    is_dsq_list = []
    for pos_txt, reason in zip(res["positionText"].fillna(""), res["reasonRetired"].fillna("")):
        pt = str(pos_txt).strip().upper()
        rs = str(reason).strip()
        dsq_flag = is_dsq_status(pt, rs)
        is_dsq_list.append(dsq_flag)
        if dsq_flag:
            # Technical disqualifications (skid block wear, underweight, fuel sample, etc.)
            # are exclusions, NOT mechanical failures or driver crashes.
            is_dnf_list.append(1)
            is_mech_list.append(0)
        elif rs:
            d_flag, m_flag = classify_dnf_status(rs)
            is_dnf_list.append(d_flag)
            is_mech_list.append(m_flag)
        elif pt in ("DNF", "RET", "DSQ", "DQ", "DNS", "DNQ", "DNP", "NC", "W"):
            is_dnf_list.append(1)
            is_mech_list.append(0)
        else:
            is_dnf_list.append(0)
            is_mech_list.append(0)

    time_pen_ms = (
        pd.to_numeric(res["timePenaltyMillis"], errors="coerce")
        if "timePenaltyMillis" in res.columns
        else pd.Series(np.nan, index=res.index, dtype=float)
    )

    res_out = pd.DataFrame({
        "race_id": res["raceId"].astype(int),
        "season": res["year"].astype(int),
        "round": res["round"].astype(int),
        "race_date": res["race_date"],
        "race_name": res["race_name"],
        "circuit_id": res["circuit_id"],
        "driver_id": res["driverId"].astype(str),
        "driver_code": res["driver_code"].fillna("").astype(str).str.upper(),
        "driver_name": res["driver_name"].fillna(res["driverId"]).astype(str),
        "driver_dob": res["driver_dob"].fillna("").astype(str),
        "constructor_id": res["constructorId"].astype(str),
        "constructor_lineage": res["constructorId"].map(canonical_constructor),
        "constructor_name": res["constructor_name"].fillna(res["constructorId"]).astype(str),
        "engine_id": res["engineManufacturerId"].fillna("").astype(str),
        "grid": pd.to_numeric(res["gridPositionNumber"], errors="coerce").fillna(0).astype(int),
        "position": pd.to_numeric(res["positionDisplayOrder"], errors="coerce").fillna(20).astype(int),
        "position_num": pd.to_numeric(res["positionNumber"], errors="coerce"),
        "position_text": res["positionText"].fillna("").astype(str),
        "points": pd.to_numeric(res["points"], errors="coerce").fillna(0.0),
        "laps": pd.to_numeric(res["laps"], errors="coerce").fillna(0).astype(int),
        "reason_retired": res["reasonRetired"].fillna("").astype(str),
        "is_dnf": is_dnf_list,
        "is_mech_dnf": is_mech_list,
        "is_dsq": is_dsq_list,
        "race_time_ms": pd.to_numeric(res["timeMillis"], errors="coerce"),
        "time_penalty_ms": time_pen_ms,
        "gap_ms": pd.to_numeric(res["gapMillis"], errors="coerce"),
    })
    # Drop DNS/DNQ/DNP non-starters so field only includes actual race starters
    res_out = res_out[
        ~res_out["position_text"].str.upper().str.strip().isin(["DNS", "DNQ", "DNP", "DNPQ", "EX", "W"])
    ].reset_index(drop=True)

    # Qualifying
    q = quali_raw[(quali_raw["year"] >= start_year) & (quali_raw["year"] <= end_year)].copy()
    q1 = pd.to_numeric(q["q1Millis"], errors="coerce") / 1000.0
    q2 = pd.to_numeric(q["q2Millis"], errors="coerce") / 1000.0
    q3 = pd.to_numeric(q["q3Millis"], errors="coerce") / 1000.0
    qt = pd.to_numeric(q["timeMillis"], errors="coerce") / 1000.0
    best_q = pd.concat([q1, q2, q3, qt], axis=1).min(axis=1)
    quali_out = pd.DataFrame({
        "race_id": q["raceId"].astype(int),
        "season": q["year"].astype(int),
        "round": q["round"].astype(int),
        "driver_id": q["driverId"].astype(str),
        "constructor_lineage": q["constructorId"].map(canonical_constructor),
        "quali_pos": pd.to_numeric(q["positionDisplayOrder"], errors="coerce").fillna(20).astype(int),
        "q1_sec": q1,
        "q2_sec": q2,
        "q3_sec": q3,
        "best_q_sec": best_q,
    })
    pole_t = quali_out.groupby(["season", "round"])["best_q_sec"].transform("min")
    quali_out["quali_gap_pct"] = ((quali_out["best_q_sec"] - pole_t) / pole_t * 100.0).clip(0.0, 8.0)

    # Starting grid (exact grid penalties!)
    g = grid_raw[(grid_raw["year"] >= start_year) & (grid_raw["year"] <= end_year)].copy()
    grid_out = pd.DataFrame({
        "race_id": g["raceId"].astype(int),
        "season": g["year"].astype(int),
        "round": g["round"].astype(int),
        "driver_id": g["driverId"].astype(str),
        "grid_pos": pd.to_numeric(g["positionDisplayOrder"], errors="coerce").fillna(20).astype(int),
        "grid_penalty_pos": pd.to_numeric(g["gridPenaltyPositions"], errors="coerce").fillna(0.0),
    })

    # Practice FP1/FP2/FP3 across ALL years (huge signal!)
    fp_parts = []
    for s_num, fp_df in [(1, fp1_raw), (2, fp2_raw), (3, fp3_raw)]:
        sub = fp_df[(fp_df["year"] >= start_year) & (fp_df["year"] <= end_year)].copy()
        t_sec = pd.to_numeric(sub["timeMillis"], errors="coerce") / 1000.0
        part = pd.DataFrame({
            "season": sub["year"].astype(int),
            "round": sub["round"].astype(int),
            "fp_session": s_num,
            "driver_id": sub["driverId"].astype(str),
            "constructor_lineage": sub["constructorId"].map(canonical_constructor),
            "fp_pos": pd.to_numeric(sub["positionDisplayOrder"], errors="coerce").fillna(20).astype(int),
            "fp_time_sec": t_sec,
            "fp_laps": pd.to_numeric(sub["laps"], errors="coerce").fillna(0).astype(int),
        })
        best_t = part.groupby(["season", "round", "fp_session"])["fp_time_sec"].transform("min")
        part["fp_gap_pct"] = ((part["fp_time_sec"] - best_t) / best_t * 100.0).clip(0.0, 8.0)
        fp_parts.append(part)
    fp_out = pd.concat(fp_parts, ignore_index=True)

    # Sprints
    sp = sprint_raw[(sprint_raw["year"] >= start_year) & (sprint_raw["year"] <= end_year)].copy()
    sprint_out = pd.DataFrame({
        "season": sp["year"].astype(int),
        "round": sp["round"].astype(int),
        "driver_id": sp["driverId"].astype(str),
        "constructor_lineage": sp["constructorId"].map(canonical_constructor),
        "sprint_pos": pd.to_numeric(sp["positionDisplayOrder"], errors="coerce").fillna(20).astype(int),
        "sprint_points": pd.to_numeric(sp["points"], errors="coerce").fillna(0.0),
    })

    # Sprint Qualifying (SQ1/SQ2/SQ3 — runs Friday afternoon BEFORE Main Quali in 2024+!)
    sq = sq_raw[(sq_raw["year"] >= start_year) & (sq_raw["year"] <= end_year)].copy()
    sq1 = pd.to_numeric(sq["q1Millis"], errors="coerce") / 1000.0
    sq2 = pd.to_numeric(sq["q2Millis"], errors="coerce") / 1000.0
    sq3 = pd.to_numeric(sq["q3Millis"], errors="coerce") / 1000.0
    sqt = pd.to_numeric(sq["timeMillis"], errors="coerce") / 1000.0
    best_sq = pd.concat([sq1, sq2, sq3, sqt], axis=1).min(axis=1)
    sq_out = pd.DataFrame({
        "race_id": sq["raceId"].astype(int),
        "season": sq["year"].astype(int),
        "round": sq["round"].astype(int),
        "driver_id": sq["driverId"].astype(str),
        "constructor_lineage": sq["constructorId"].map(canonical_constructor),
        "sq_pos": pd.to_numeric(sq["positionDisplayOrder"], errors="coerce").fillna(20).astype(int),
        "sq1_sec": sq1,
        "sq2_sec": sq2,
        "sq3_sec": sq3,
        "best_sq_sec": best_sq,
    })
    sq_pole_t = sq_out.groupby(["season", "round"])["best_sq_sec"].transform("min")
    sq_out["sq_gap_pct"] = ((sq_out["best_sq_sec"] - sq_pole_t) / sq_pole_t * 100.0).clip(0.0, 8.0)

    races_out.to_parquet(out_races, index=False, compression="snappy")
    res_out.to_parquet(out_results, index=False, compression="snappy")
    quali_out.to_parquet(out_quali, index=False, compression="snappy")
    fp_out.to_parquet(out_fp, index=False, compression="snappy")
    sprint_out.to_parquet(out_sprints, index=False, compression="snappy")
    sq_out.to_parquet(out_sq, index=False, compression="snappy")
    grid_out.to_parquet(out_grid, index=False, compression="snappy")

    print(
        f"[f1db] Saved {start_year}-{end_year}: races={len(races_out)}, results={len(res_out)}, "
        f"quali={len(quali_out)}, practice={len(fp_out)}, sprints={len(sprint_out)}, sprint_quali={len(sq_out)}",
        flush=True,
    )
    return {
        "races": races_out,
        "results": res_out,
        "qualifying": quali_out,
        "practice": fp_out,
        "sprints": sprint_out,
        "sprint_qualifying": sq_out,
        "starting_grid": grid_out,
    }
