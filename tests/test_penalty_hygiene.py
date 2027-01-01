"""Unit tests for B1 (DNF/DSQ/DNP hygiene), D1 (F1DB pre-penalty finish position),
and C2 (smooth probit grid-penalty pace & racecraft de-biasing).
"""

from __future__ import annotations

import io
import zipfile
from unittest.mock import patch

import numpy as np
import pandas as pd

from slipstream.circuits import classify_dnf_status, is_dsq_status, is_medical_retirement
from slipstream.ingest_f1db import ingest_f1db
from slipstream.ratings import (
    F1KalmanEngine,
    KalmanConfig,
    _normalize_race_finish_arr,
    compute_race_peak_state_features,
    reconstruct_pre_penalty_positions,
)
from slipstream.reliability import compute_causal_classification_features


# ---------------------------------------------------------------------------
# B1: Status / DSQ / DNP / Formation-Lap / Spin / Medical Hygiene
# ---------------------------------------------------------------------------

def test_b1_classify_dnf_status_fixes_formation_lap_spin_medical() -> None:
    # Hadjar 2025 R1 ("Accident on formation lap") must be crash DNF (1, 0), not lapped (0, 0)
    assert classify_dnf_status("Accident on formation lap") == (1, 0)
    assert classify_dnf_status("Formation lap") == (1, 0)
    # "Spin" (Maldonado 2011 R19) must match "Spun off" as non-mechanical crash DNF (1, 0)
    assert classify_dnf_status("Spin") == (1, 0)
    assert classify_dnf_status("Spun off") == (1, 0)
    # Medical withdrawals (Sargeant 2023 R17 Unwell, Stroll 2026 R22 Injury) must not be mech
    assert classify_dnf_status("Unwell") == (1, 0)
    assert classify_dnf_status("Injury") == (1, 0)
    assert classify_dnf_status("Illness") == (1, 0)
    assert is_medical_retirement("Unwell") is True
    assert is_medical_retirement("Injury") is True
    assert is_medical_retirement("Engine") is False
    # Lapped finishers remain (0, 0) and true mechanical failures remain (1, 1)
    assert classify_dnf_status("+1 Lap") == (0, 0)
    assert classify_dnf_status("2 Laps") == (0, 0)
    assert classify_dnf_status("Finished") == (0, 0)
    assert classify_dnf_status("Engine") == (1, 1)
    assert classify_dnf_status("Gearbox") == (1, 1)
    assert classify_dnf_status("Hydraulics") == (1, 1)


def test_b1_dsq_detection_f1db_and_jolpica_fallback() -> None:
    # F1DB format: positionText="DSQ" with technical reasonRetired
    assert is_dsq_status("DSQ", "Illegal skid block wear") == 1
    assert is_dsq_status("DQ", "Car underweight") == 1
    # Jolpica / Ergast fallback: positionText="D", status="Disqualified"
    assert is_dsq_status("D", "Disqualified") == 1
    assert is_dsq_status("", "Disqualified") == 1
    # Normal finishes & DNFs are not DSQs
    assert is_dsq_status("1", "") == 0
    assert is_dsq_status("DNF", "Engine") == 0
    assert is_dsq_status("DNF", "Collision") == 0


def test_b1_dsq_and_medical_masked_from_pace_and_both_hazards_in_kalman() -> None:
    def _make_race(rnd: int, extra_d1: dict) -> pd.DataFrame:
        rows = [
            {
                "season": 2025,
                "round": rnd,
                "circuit_id": "shanghai",
                "driver_id": "drv_a",
                "constructor_lineage": "ferrari",
                "grid": 1,
                "quali_pos": 1,
                "quali_gap_pct": 0.0,
                "position": 1,
                "position_text": "1",
                "reason_retired": "",
                "points": 25.0,
                "laps": 56,
                "is_dnf": 0,
                "is_mech_dnf": 0,
                "is_dsq": 0,
            },
            {
                "season": 2025,
                "round": rnd,
                "circuit_id": "shanghai",
                "driver_id": "drv_b",
                "constructor_lineage": "mclaren",
                "grid": 2,
                "quali_pos": 2,
                "quali_gap_pct": 0.2,
                "position": 2,
                "position_text": "2",
                "reason_retired": "",
                "points": 18.0,
                "laps": 56,
                "is_dnf": 0,
                "is_mech_dnf": 0,
                "is_dsq": 0,
            },
            {
                "season": 2025,
                "round": rnd,
                "circuit_id": "shanghai",
                "driver_id": "drv_c",
                "constructor_lineage": "mercedes",
                "grid": 3,
                "quali_pos": 3,
                "quali_gap_pct": 0.5,
                "position": 3,
                "position_text": "3",
                "reason_retired": "",
                "points": 15.0,
                "laps": 56,
                "is_dnf": 0,
                "is_mech_dnf": 0,
                "is_dsq": 0,
            },
            {
                "season": 2025,
                "round": rnd,
                "circuit_id": "shanghai",
                "driver_id": "drv_d",
                "constructor_lineage": "red_bull",
                "grid": 4,
                "quali_pos": 4,
                "quali_gap_pct": 0.8,
                "position": 4,
                "position_text": "4",
                "reason_retired": "",
                "points": 12.0,
                "laps": 56,
                "is_dnf": 0,
                "is_mech_dnf": 0,
                "is_dsq": 0,
            },
        ]
        rows[0].update(extra_d1)
        return pd.DataFrame(rows)

    # 1. F1DB DSQ (even if legacy is_mech_dnf=1!) -> masked from pace & BOTH hazards
    eng_dsq = F1KalmanEngine()
    prior_mech_num = eng_dsq._get_car("ferrari", 2025).dnf_num
    prior_crash_num = eng_dsq._get_driver("drv_a", 2025).dnf_num
    r_mu_before = eng_dsq.cars["ferrari"].r_mu
    r_var_before = eng_dsq.cars["ferrari"].r_var
    df_dsq = _make_race(1, {
        "position": 4,
        "position_text": "DSQ",
        "reason_retired": "Illegal skid block wear",
        "is_dnf": 1,
        "is_mech_dnf": 1,  # legacy bad flag must still be cleaned!
        "is_dsq": 1,
        "points": 0.0,
    })
    eng_dsq.update_race(df_dsq)
    # Neither mechanical DNF nor crash DNF numerator should increment on DSQ
    assert np.isclose(eng_dsq.cars["ferrari"].dnf_num, prior_mech_num)
    assert np.isclose(eng_dsq.drivers["drv_a"].dnf_num, prior_crash_num)
    # Race pace update was completely skipped (r_var only gained q_car_race, r_fast & racecraft untouched!)
    assert eng_dsq.drivers["drv_a"].racecraft_mu == 0.0
    assert np.isclose(eng_dsq.cars["ferrari"].r_fast, r_mu_before)
    assert np.isclose(eng_dsq.cars["ferrari"].r_var, r_var_before + eng_dsq.cfg.q_car_race)

    # 2. Jolpica fallback DSQ (no is_dsq column, position_text="D", status="Disqualified")
    eng_jol = F1KalmanEngine()
    p_mech_j = eng_jol._get_car("ferrari", 2025).dnf_num
    p_crash_j = eng_jol._get_driver("drv_a", 2025).dnf_num
    df_jol = _make_race(1, {
        "position": 4,
        "position_text": "D",
        "status": "Disqualified",
        "is_dnf": 1,
        "is_mech_dnf": 0,
        "points": 0.0,
    }).drop(columns=["is_dsq", "reason_retired"])
    eng_jol.update_race(df_jol)
    assert np.isclose(eng_jol.cars["ferrari"].dnf_num, p_mech_j)
    assert np.isclose(eng_jol.drivers["drv_a"].dnf_num, p_crash_j)
    assert eng_jol.drivers["drv_a"].racecraft_mu == 0.0

    # 3. Hadjar "Accident on formation lap" -> increments driver crash hazard, NOT car mech hazard
    eng_fl = F1KalmanEngine()
    p_mech_fl = eng_fl._get_car("ferrari", 2025).dnf_num
    p_crash_fl = eng_fl._get_driver("drv_a", 2025).dnf_num
    df_fl = _make_race(1, {
        "position": 4,
        "position_text": "DNF",
        "reason_retired": "Accident on formation lap",
        "is_dnf": 0,       # stale pre-B1 flag
        "is_mech_dnf": 0,
        "is_dsq": 0,
        "laps": 0,
        "points": 0.0,
    })
    eng_fl.update_race(df_fl)
    assert np.isclose(eng_fl.cars["ferrari"].dnf_num, p_mech_fl)
    assert np.isclose(eng_fl.drivers["drv_a"].dnf_num, p_crash_fl + 1.0)

    # 4. Medical withdrawal ("Unwell") -> masked from pace & excluded from both hazards
    eng_med = F1KalmanEngine()
    p_mech_m = eng_med._get_car("ferrari", 2025).dnf_num
    p_crash_m = eng_med._get_driver("drv_a", 2025).dnf_num
    df_med = _make_race(1, {
        "position": 4,
        "position_text": "DNF",
        "reason_retired": "Unwell",
        "is_dnf": 1,
        "is_mech_dnf": 1,  # stale pre-B1 flag
        "is_dsq": 0,
        "points": 0.0,
    })
    eng_med.update_race(df_med)
    assert np.isclose(eng_med.cars["ferrari"].dnf_num, p_mech_m)
    assert np.isclose(eng_med.drivers["drv_a"].dnf_num, p_crash_m)
    assert eng_med.drivers["drv_a"].racecraft_mu == 0.0

    # 5. compute_race_peak_state_features also masks DSQ so P20 DSQ never pollutes pair_r_mu
    df_2r = pd.concat([df_dsq, _make_race(2, {})], ignore_index=True)
    out_2r = F1KalmanEngine().run_history(df_2r)
    out_2r = compute_race_peak_state_features(out_2r)
    r2_a = out_2r[(out_2r["round"] == 2) & (out_2r["driver_id"] == "drv_a")].iloc[0]
    assert np.isclose(r2_a["pair_r_mu"], r2_a["comb_r_mu"])


def test_b1_reliability_excludes_dsq_from_mechanical_hazard() -> None:
    df = pd.DataFrame([
        # Round 1: ferrari suffers a DSQ (even with legacy is_mech_dnf=1!), haas suffers an Engine failure
        {
            "race_id": 1, "season": 2025, "round": 1, "circuit_id": "shanghai",
            "driver_id": "leclerc", "constructor_id": "ferrari", "constructor_lineage": "ferrari",
            "engine_id": "ferrari", "grid_pos": 5, "quali_pos": 5, "laps": 56,
            "position_text": "DSQ", "reason_retired": "Car underweight",
            "is_dnf": 1, "is_mech_dnf": 1, "is_dsq": 1,
        },
        {
            "race_id": 1, "season": 2025, "round": 1, "circuit_id": "shanghai",
            "driver_id": "bearman", "constructor_id": "haas", "constructor_lineage": "haas",
            "engine_id": "ferrari", "grid_pos": 15, "quali_pos": 15, "laps": 12,
            "position_text": "DNF", "reason_retired": "Engine",
            "is_dnf": 1, "is_mech_dnf": 1, "is_dsq": 0,
        },
        {
            "race_id": 1, "season": 2025, "round": 1, "circuit_id": "shanghai",
            "driver_id": "norris", "constructor_id": "mclaren", "constructor_lineage": "mclaren",
            "engine_id": "mercedes", "grid_pos": 1, "quali_pos": 1, "laps": 56,
            "position_text": "1", "reason_retired": "",
            "is_dnf": 0, "is_mech_dnf": 0, "is_dsq": 0,
        },
        # Round 2: snapshot pre-race features to inspect causal car_m hazard
        {
            "race_id": 2, "season": 2025, "round": 2, "circuit_id": "suzuka",
            "driver_id": "leclerc", "constructor_id": "ferrari", "constructor_lineage": "ferrari",
            "engine_id": "ferrari", "grid_pos": 4, "quali_pos": 4, "laps": 53,
            "position_text": "4", "reason_retired": "",
            "is_dnf": 0, "is_mech_dnf": 0, "is_dsq": 0,
        },
        {
            "race_id": 2, "season": 2025, "round": 2, "circuit_id": "suzuka",
            "driver_id": "bearman", "constructor_id": "haas", "constructor_lineage": "haas",
            "engine_id": "ferrari", "grid_pos": 12, "quali_pos": 12, "laps": 53,
            "position_text": "12", "reason_retired": "",
            "is_dnf": 0, "is_mech_dnf": 0, "is_dsq": 0,
        },
        {
            "race_id": 2, "season": 2025, "round": 2, "circuit_id": "suzuka",
            "driver_id": "norris", "constructor_id": "mclaren", "constructor_lineage": "mclaren",
            "engine_id": "mercedes", "grid_pos": 1, "quali_pos": 1, "laps": 53,
            "position_text": "1", "reason_retired": "",
            "is_dnf": 0, "is_mech_dnf": 0, "is_dsq": 0,
        },
    ])
    feat = compute_causal_classification_features(df)
    r1_fer = feat[(feat["round"] == 1) & (feat["driver_id"] == "leclerc")].iloc[0]
    r1_haas = feat[(feat["round"] == 1) & (feat["driver_id"] == "bearman")].iloc[0]
    assert r1_fer["fia_classified"] == 0  # DSQ is still unclassified under FIA rules
    assert r1_fer["is_mech_unclass"] == 0.0  # DSQ MUST NOT be counted as mechanical failure!
    assert r1_haas["is_mech_unclass"] == 1.0  # Genuine Engine DNF IS mechanical
    # On Round 2, Ferrari and McLaren both had 0 mechanical failures so their c_car_m must match!
    r2_fer = feat[(feat["round"] == 2) & (feat["driver_id"] == "leclerc")].iloc[0]
    r2_mcl = feat[(feat["round"] == 2) & (feat["driver_id"] == "norris")].iloc[0]
    r2_haas = feat[(feat["round"] == 2) & (feat["driver_id"] == "bearman")].iloc[0]
    assert np.isclose(r2_fer["c_car_m"], r2_mcl["c_car_m"])
    assert r2_haas["c_car_m"] > r2_fer["c_car_m"]


def test_b1_ingest_f1db_drops_dnp_and_ingests_time_penalty_and_dsq(tmp_path) -> None:
    # Build minimal in-memory F1DB zip containing DNP, DSQ, Hadjar formation lap, and timePenaltyMillis
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(
            "f1db-races.csv",
            "id,year,round,officialName,grandPrixId,circuitId,circuitType,date,time,qualifyingDate,qualifyingTime,sprintRaceDate,courseLength,turns\n"
            "1001,2025,1,Australian GP,australia,melbourne,STREET,2025-03-16,04:00,2025-03-15,05:00,,5.278,14\n",
        )
        z.writestr(
            "f1db-races-race-results.csv",
            "raceId,year,round,driverId,constructorId,engineManufacturerId,gridPositionNumber,positionDisplayOrder,positionNumber,positionText,points,laps,reasonRetired,timeMillis,timePenaltyMillis,gapMillis\n"
            "1001,2025,1,norris,mclaren,mercedes,1,1,1,1,25,57,,5400000,,0\n"
            "1001,2025,1,verstappen,red-bull,honda,2,2,2,2,18,57,,5406000,10000,6000\n"
            "1001,2025,1,leclerc,ferrari,ferrari,3,3,,DSQ,0,57,Illegal skid block wear,,,\n"
            "1001,2025,1,hadjar,racing-bulls,honda,11,4,,DNF,0,0,Accident on formation lap,,,\n"
            "1001,2025,1,ghost,haas,ferrari,0,5,,DNP,0,0,,,,\n",
        )
        z.writestr(
            "f1db-races-qualifying-results.csv",
            "raceId,year,round,driverId,constructorId,positionDisplayOrder,q1Millis,q2Millis,q3Millis,timeMillis\n"
            "1001,2025,1,norris,mclaren,1,75000,74500,74000,74000\n",
        )
        z.writestr(
            "f1db-races-starting-grid-positions.csv",
            "raceId,year,round,driverId,positionDisplayOrder,gridPenaltyPositions\n"
            "1001,2025,1,norris,1,0\n",
        )
        z.writestr(
            "f1db-races-sprint-race-results.csv",
            "year,round,driverId,constructorId,positionDisplayOrder,points\n",
        )
        z.writestr(
            "f1db-races-sprint-qualifying-results.csv",
            "raceId,year,round,driverId,constructorId,positionDisplayOrder,q1Millis,q2Millis,q3Millis,timeMillis\n",
        )
        for k in (1, 2, 3):
            z.writestr(
                f"f1db-races-free-practice-{k}-results.csv",
                "year,round,driverId,constructorId,positionDisplayOrder,timeMillis,laps\n"
                "2025,1,norris,mclaren,1,76000,20\n",
            )
        z.writestr(
            "f1db-drivers.csv",
            "id,name,abbreviation,dateOfBirth\n"
            "norris,Lando Norris,NOR,1999-11-13\n"
            "verstappen,Max Verstappen,VER,1997-09-30\n"
            "leclerc,Charles Leclerc,LEC,1997-10-16\n"
            "hadjar,Isack Hadjar,HAD,2004-09-28\n"
            "ghost,Ghost Driver,GHO,1995-01-01\n",
        )
        z.writestr(
            "f1db-constructors.csv",
            "id,name\nmclaren,McLaren\nred-bull,Red Bull\nferrari,Ferrari\nracing-bulls,Racing Bulls\nhaas,Haas\n",
        )
        z.writestr(
            "f1db-circuits.csv",
            "id,name,countryId,latitude,longitude\nmelbourne,Albert Park,australia,-37.8497,144.968\n",
        )

    class _FakeResp:
        content = buf.getvalue()
        def raise_for_status(self) -> None:
            return None

    with (
        patch("slipstream.ingest_f1db.RAW", tmp_path),
        patch("slipstream.ingest_f1db.ensure_dirs", lambda: None),
        patch("slipstream.ingest_f1db.requests.get", return_value=_FakeResp()),
    ):
        tables = ingest_f1db(start_year=2025, end_year=2025, force=True)

    res = tables["results"]
    assert "ghost" not in set(res["driver_id"])  # DNP dropped!
    assert len(res) == 4
    ver = res[res["driver_id"] == "verstappen"].iloc[0]
    lec = res[res["driver_id"] == "leclerc"].iloc[0]
    had = res[res["driver_id"] == "hadjar"].iloc[0]
    assert np.isclose(ver["time_penalty_ms"], 10000.0)
    assert np.isclose(ver["race_time_ms"], 5406000.0)
    assert lec["is_dsq"] == 1 and lec["is_mech_dnf"] == 0 and lec["is_dnf"] == 1
    assert had["is_dnf"] == 1 and had["is_mech_dnf"] == 0 and had["is_dsq"] == 0


# ---------------------------------------------------------------------------
# D1: Pre-Penalty On-Track Finish Position
# ---------------------------------------------------------------------------

def test_d1_reconstruct_pre_penalty_positions_same_laps_and_fallback() -> None:
    # Driver A crossed line first (5,400,000 ms) but took a 10s (10,000 ms) penalty -> official P4 (5,410,000 ms).
    # Drivers B, C, D finished at 5,402,000, 5,405,000, 5,408,000 (official P1, P2, P3).
    # Driver E is 1 lap down (laps=55) and Driver F DNF'd (no race_time_ms).
    pos = np.array([1, 2, 3, 4, 5, 6], dtype=float)
    is_dnf = np.array([0, 0, 0, 0, 0, 1], dtype=int)
    laps = np.array([56, 56, 56, 56, 55, 20], dtype=float)
    rt = np.array([5402000.0, 5405000.0, 5408000.0, 5410000.0, 5390000.0, np.nan])
    tp = np.array([0.0, np.nan, 0.0, 10000.0, 0.0, np.nan])

    pre = reconstruct_pre_penalty_positions(pos, is_dnf, laps, rt, tp)
    # A (index 3) moves to P1; B, C, D shift to P2, P3, P4; lapped E stays P5; DNF F stays P6
    assert pre.tolist() == [2.0, 3.0, 4.0, 1.0, 5.0, 6.0]
    # Official input array must NOT be mutated
    assert pos.tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

    # Graceful fallback when timing or penalties are absent (synthetic / Jolpica)
    assert reconstruct_pre_penalty_positions(pos, is_dnf, laps, None, tp).tolist() == pos.tolist()
    assert reconstruct_pre_penalty_positions(pos, is_dnf, laps, rt, None).tolist() == pos.tolist()


def test_d1_kalman_uses_pre_penalty_pace_while_preserving_official_target_position() -> None:
    def _build_df(with_penalty: bool) -> pd.DataFrame:
        rows = [
            # Driver B won officially (P1), Driver A crossed line first but got 10s penalty -> official P4!
            {"driver_id": "drv_b", "constructor_lineage": "mclaren",  "grid": 2, "quali_pos": 2, "quali_gap_pct": 0.1, "position": 1, "points": 25.0, "laps": 56, "race_time_ms": 5402000.0, "time_penalty_ms": 0.0},
            {"driver_id": "drv_c", "constructor_lineage": "ferrari",  "grid": 3, "quali_pos": 3, "quali_gap_pct": 0.3, "position": 2, "points": 18.0, "laps": 56, "race_time_ms": 5405000.0, "time_penalty_ms": 0.0},
            {"driver_id": "drv_d", "constructor_lineage": "mercedes", "grid": 4, "quali_pos": 4, "quali_gap_pct": 0.5, "position": 3, "points": 15.0, "laps": 56, "race_time_ms": 5408000.0, "time_penalty_ms": 0.0},
            {"driver_id": "drv_a", "constructor_lineage": "red_bull", "grid": 1, "quali_pos": 1, "quali_gap_pct": 0.0, "position": 4, "points": 12.0, "laps": 56, "race_time_ms": 5410000.0, "time_penalty_ms": 10000.0 if with_penalty else 0.0},
        ]
        for r in rows:
            r.update({"season": 2025, "round": 1, "circuit_id": "silverstone", "is_dnf": 0, "is_mech_dnf": 0})
        return pd.DataFrame(rows)

    eng_pen = F1KalmanEngine(KalmanConfig(pace_grid_pen_beta=0.0))
    out_pen = eng_pen.run_history(_build_df(with_penalty=True))

    eng_raw = F1KalmanEngine(KalmanConfig(pace_grid_pen_beta=0.0))
    eng_raw.run_history(_build_df(with_penalty=False))

    # Official `position` column in output DataFrame must remain strictly untouched (drv_a=4, drv_b=1)!
    assert int(out_pen.loc[out_pen["driver_id"] == "drv_a", "position"].iloc[0]) == 4
    assert int(out_pen.loc[out_pen["driver_id"] == "drv_b", "position"].iloc[0]) == 1
    # Official wins tracker must still credit official winner drv_b, NOT penalized drv_a
    assert eng_pen.drivers["drv_b"].recent_wins > 0.0
    assert eng_pen.drivers["drv_a"].recent_wins == 0.0
    # Race-pace Kalman state for drv_a & red_bull MUST be substantially higher when D1 restores P1 pace!
    assert eng_pen.cars["red_bull"].r_mu > eng_raw.cars["red_bull"].r_mu + 0.50
    assert eng_pen.drivers["drv_a"].r_mu > eng_raw.drivers["drv_a"].r_mu + 0.20


# ---------------------------------------------------------------------------
# C2: Smooth Probit Grid-Penalty Pace & Racecraft De-Biasing
# ---------------------------------------------------------------------------

def test_c2_smooth_probit_grid_penalty_debiasing() -> None:
    assert np.isclose(KalmanConfig().pace_grid_pen_beta, 0.1567, atol=1e-6)

    n = 20
    pos = np.arange(1, n + 1, dtype=float)
    mask = np.zeros(n, dtype=bool)
    qpos = np.arange(1, n + 1, dtype=float)

    # 1. Zero shift (grid == quali_pos) => exact identity with beta=0.0 (no cliffs / offset)
    r_base = _normalize_race_finish_arr(pos, mask, qpos_arr=qpos, grid_arr=qpos, pace_grid_pen_beta=0.0)
    r_c2_zero = _normalize_race_finish_arr(pos, mask, qpos_arr=qpos, grid_arr=qpos, pace_grid_pen_beta=0.1567)
    np.testing.assert_allclose(r_c2_zero, r_base, atol=1e-12)

    # 2. P2 qualifier takes engine penalty -> starts P12 (grid=12, quali_pos=2), finishes P5.
    #    Another driver (P12 qualifier) is promoted to P10 (grid=10, quali_pos=12).
    grid_pen = qpos.copy()
    grid_pen[1] = 12.0   # P2 qualifier dropped to P12
    grid_pen[11] = 10.0  # P12 qualifier promoted to P10
    pos_fin = pos.copy()
    pos_fin[1] = 5.0
    r_no_c2 = _normalize_race_finish_arr(pos_fin, mask, qpos_arr=qpos, grid_arr=grid_pen, pace_grid_pen_beta=0.0)
    r_with_c2 = _normalize_race_finish_arr(pos_fin, mask, qpos_arr=qpos, grid_arr=grid_pen, pace_grid_pen_beta=0.1567)

    # Penalized back-of-grid charger gets smooth positive pace credit (not falsely deflated!)
    assert r_with_c2[1] > r_no_c2[1] + 0.15
    # Promoted driver gets mild symmetric negative adjustment
    assert r_with_c2[11] < r_no_c2[11]
    # Unpenalized drivers are untouched
    assert np.isclose(r_with_c2[0], r_no_c2[0])

    # 3. Masked mechanical DNF remains NaN even with a grid penalty
    mask_dnf = mask.copy()
    mask_dnf[1] = True
    r_masked = _normalize_race_finish_arr(pos_fin, mask_dnf, qpos_arr=qpos, grid_arr=grid_pen, pace_grid_pen_beta=0.1567)
    assert np.isnan(r_masked[1])

    # 4. End-to-end Kalman racecraft & race-pace de-biasing for penalized charger
    rows = []
    for i in range(1, 11):
        rows.append({
            "season": 2025,
            "round": 1,
            "circuit_id": "spa",
            "driver_id": f"drv_{i}",
            "constructor_lineage": f"team_{(i - 1) // 2}",
            "quali_pos": i,
            "grid": 10 if i == 1 else (i - 1 if i > 1 else i),  # P1 qualifier takes back-of-grid engine penalty!
            "quali_gap_pct": (i - 1) * 0.25,
            "position": 4 if i == 1 else (i if i >= 5 else i - 1),  # Charges from P10 -> P4!
            "points": 12.0 if i == 1 else 0.0,
            "is_dnf": 0,
            "is_mech_dnf": 0,
        })
    df_gp = pd.DataFrame(rows)
    eng_c2 = F1KalmanEngine(KalmanConfig(pace_grid_pen_beta=0.1567))
    eng_c2.run_history(df_gp)
    eng_no = F1KalmanEngine(KalmanConfig(pace_grid_pen_beta=0.0))
    eng_no.run_history(df_gp)
    # Without C2, P1 quali -> P4 finish looks like negative racecraft; C2 lifts both pace & racecraft!
    assert eng_c2.drivers["drv_1"].racecraft_mu > eng_no.drivers["drv_1"].racecraft_mu + 0.03
    assert eng_c2.cars["team_0"].r_mu > eng_no.cars["team_0"].r_mu + 0.10
