"""Experiment C: Audit & Strictly Causal OOS Benchmark of Untapped F1 Soft Props.

Covers:
  1. Fastest Lap (Kalshi KXF1FASTLAP + Polymarket fastest_lap, 2025-2026)
     vs dedicated Top-5 Plackett-Luce Conditional-Logit trained strictly on 2010-2025 F1DB fl_pos.
  2. Safety Car (Polymarket safety_car, 2025-2026)
     vs zero-param physical circuit prior + strictly causal Ridge Logistic Regression
     trained on OpenF1 race_control Safety Car history (2023-2025).
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from slipstream.benchmark import _binary_logloss, _match_selection_to_driver
from slipstream.features import STAGE_FEATURES, _align_openf1_to_races
from slipstream.models import ConditionalLogitRaceModel
from slipstream.paths import MARKETS, PROCESSED, RAW


def _boot_ci_p(diff: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    if len(diff) < 3:
        return (np.nan, np.nan, 1.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    obs = float(diff.mean())
    p1 = float((means >= 0).mean()) if obs < 0 else float((means <= 0).mean())
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), min(1.0, 2.0 * p1))


def run_fastest_lap_benchmark(feat: pd.DataFrame, sp: pd.DataFrame) -> dict[str, Any]:
    fl = pd.read_parquet(RAW / "f1_fastest_laps.parquet").drop_duplicates(["season", "round", "driver_id"])
    df = feat.merge(fl[["season", "round", "driver_id", "fl_pos"]], on=["season", "round", "driver_id"], how="left")
    df["fl_pos"] = df["fl_pos"].fillna(20).astype(int)
    df["y_fl"] = (df["fl_pos"] == 1).astype(int)

    fcols = list(STAGE_FEATURES["post_quali"])
    # Config locked strictly on 2024-2025 F1DB y_fl NLL: l2_reg=50.0, pl_top_k=5, oof_temp=True
    tr_prev = df[(df["season"] >= 2010) & (df["season"] < 2026)].copy()
    cal_m = ConditionalLogitRaceModel(fcols, l2_reg=50.0, pl_top_k=5).fit(tr_prev, rank_col="fl_pos", target_col="y_fl")
    oof_tau = cal_m.calibrate_temperature_oof(tr_prev, rank_col="fl_pos", target_col="y_fl", n_cal_seasons=4)

    preds_26 = []
    for r in sorted(df[df["season"] == 2026]["round"].unique()):
        tr = df[((df["season"] >= 2010) & (df["season"] < 2026)) | ((df["season"] == 2026) & (df["round"] < r))].copy()
        te = df[(df["season"] == 2026) & (df["round"] == r)].copy()
        m = ConditionalLogitRaceModel(fcols, l2_reg=50.0, pl_top_k=5).fit(tr, rank_col="fl_pos", target_col="y_fl")
        m.temp_ = oof_tau
        te["p_fl"] = m.predict_proba(te)
        preds_26.append(te)
    pred_26 = pd.concat(preds_26, ignore_index=True)

    fl_mkt = sp[
        (sp["market_type"] == "fastest_lap")
        & (sp["season"] == 2026)
        & sp["p_pre_race"].notna()
        & sp["p_pre_race_fair"].notna()
    ].copy()

    out: dict[str, Any] = {}
    for label, sub_m in [
        ("kalshi_clean", fl_mkt[(fl_mkt["source"] == "kalshi") & fl_mkt["p_pre_race_overround"].between(0.85, 1.25)]),
        ("pm_clean", fl_mkt[(fl_mkt["source"] == "polymarket") & fl_mkt["p_pre_race_overround"].between(0.85, 1.25)]),
        ("combined_clean", fl_mkt[fl_mkt["p_pre_race_overround"].between(0.85, 1.25)]),
    ]:
        rows = []
        for (s, r, src), mg in sub_m.groupby(["season", "round", "source"]):
            pg = pred_26[(pred_26["season"] == s) & (pred_26["round"] == r)]
            if pg.empty:
                continue
            for _, mr in mg.iterrows():
                did = _match_selection_to_driver(mr["selection_raw"], pg)
                if not did:
                    continue
                hit = pg[pg["driver_id"] == did]
                if hit.empty:
                    continue
                rows.append({
                    "season": int(s), "round": int(r), "source": src, "driver_id": did,
                    "p_mod": float(hit["p_fl"].iloc[0]),
                    "p_mkt": float(mr["p_pre_race_fair"]),
                    "p_raw": float(mr["p_pre_race"]),
                    "y": int(hit["y_fl"].iloc[0]),
                    "settled": float(mr["settled_yes"]) if pd.notna(mr["settled_yes"]) else np.nan,
                })
        adf = pd.DataFrame(rows).groupby(["season", "round", "source", "driver_id"], as_index=False).first()
        adf["llm"] = _binary_logloss(adf["y"].to_numpy(), adf["p_mod"].to_numpy())
        adf["llk"] = _binary_logloss(adf["y"].to_numpy(), adf["p_mkt"].to_numpy())
        adf["llb"] = _binary_logloss(adf["y"].to_numpy(), 0.5 * (adf["p_mod"] + adf["p_mkt"]).to_numpy())
        rll = adf.groupby(["season", "round", "source"]).agg(m=("llm", "mean"), k=("llk", "mean"), b=("llb", "mean"))
        ci_lo, ci_hi, p_val = _boot_ci_p((rll["m"] - rll["k"]).to_numpy())
        _, _, bp_val = _boot_ci_p((rll["b"] - rll["k"]).to_numpy())
        trd = adf[(adf["p_raw"] >= 0.125) & (adf["p_raw"] <= 0.92)].copy()
        trd["edge"] = trd["p_mod"] - trd["p_raw"]
        trd["pnl"] = np.where(trd["y"] == 1, 1.0 / trd["p_raw"] - 1.0, -1.0)
        sub_b = trd[trd["edge"] >= 0.03]
        out[label] = {
            "n_races": int(len(rll)),
            "n_runners": int(len(adf)),
            "disagree": int((adf["settled"].round().astype(int) != adf["y"]).sum()),
            "model_ll": round(float(adf["llm"].mean()), 5),
            "market_ll": round(float(adf["llk"].mean()), 5),
            "delta_ll": round(float(adf["llm"].mean() - adf["llk"].mean()), 5),
            "ci95": [round(ci_lo, 5), round(ci_hi, 5)],
            "p_val": round(p_val, 4),
            "blend50_delta": round(float(adf["llb"].mean() - adf["llk"].mean()), 5),
            "blend50_p": round(bp_val, 4),
            "roi_cap8_pct": round(float(sub_b["pnl"].mean() * 100.0), 2) if len(sub_b) else None,
            "n_bets_cap8": int(len(sub_b)),
        }
    return out


def run_safety_car_benchmark(feat: pd.DataFrame, races: pd.DataFrame, sp: pd.DataFrame) -> dict[str, Any]:
    sc_al = _align_openf1_to_races(pd.read_parquet(RAW / "openf1_safety_car.parquet"), races).drop_duplicates(["season", "round"])
    wx = _align_openf1_to_races(pd.read_parquet(RAW / "openf1_prerace_weather.parquet"), races)
    rw = wx[wx["session_name"] == "Race"][["season", "round", "pre30_rain_any"]].drop_duplicates(["season", "round"])

    rf = feat.groupby(["season", "round"], as_index=False).agg(
        circ_sc_rate=("circ_sc_rate", "first"),
        circ_is_street=("circ_is_street", "first"),
        mean_crash_dnf=("drv_crash_dnf_rate", "mean"),
        n_rookies=("drv_is_rookie", "sum"),
    )
    rf = rf.merge(sc_al[["season", "round", "has_full_sc"]], on=["season", "round"], how="inner")
    rf = rf.merge(rw, on=["season", "round"], how="left")
    rf["pre30_rain_any"] = rf["pre30_rain_any"].fillna(0.0)

    xcols = ["circ_sc_rate", "circ_is_street", "pre30_rain_any", "mean_crash_dnf", "n_rookies"]
    preds = []
    for s, r in rf[rf["season"].isin([2025, 2026])][["season", "round"]].values:
        tr = rf[(rf["season"] < s) | ((rf["season"] == s) & (rf["round"] < r))]
        te = rf[(rf["season"] == s) & (rf["round"] == r)].copy()
        if len(tr) >= 20:
            clf = LogisticRegression(C=0.5).fit(tr[xcols].fillna(0.0), tr["has_full_sc"])
            te["p_sc_lr"] = clf.predict_proba(te[xcols].fillna(0.0))[:, 1]
        else:
            te["p_sc_lr"] = te["circ_sc_rate"]
        te["p_sc_prior"] = np.clip(te["circ_sc_rate"] + 0.15 * te["pre30_rain_any"], 0.15, 0.92)
        preds.append(te)
    pdf = pd.concat(preds, ignore_index=True)

    sc_mkt = sp[(sp["market_type"] == "safety_car") & sp["p_pre_race"].notna() & sp["settled_yes"].notna()].copy()
    ev = sc_mkt.merge(pdf[["season", "round", "p_sc_lr", "p_sc_prior", "has_full_sc"]], on=["season", "round"], how="inner")

    out: dict[str, Any] = {}
    for slabel, sub in [
        ("all_25_26", ev),
        ("hold_2026", ev[ev["season"] == 2026]),
        ("vol_ge_1000", ev[ev["event_volume_usd"] >= 1000.0]),
        ("vol_ge_3000", ev[ev["event_volume_usd"] >= 3000.0]),
    ]:
        y = sub["settled_yes"].round().to_numpy(dtype=int)
        pm = sub["p_pre_race"].to_numpy(dtype=float)
        ll_mkt = _binary_logloss(y, pm)
        out[slabel] = {"n_races": int(len(sub)), "mean_mkt_p": round(float(pm.mean()), 4), "actual_yes_rate": round(float(y.mean()), 4)}
        for col in ("p_sc_prior", "p_sc_lr"):
            p = sub[col].to_numpy(dtype=float)
            ll_m = _binary_logloss(y, p)
            ll_b = _binary_logloss(y, 0.5 * (p + pm))
            ci_lo, ci_hi, p_val = _boot_ci_p(ll_m - ll_mkt)
            _, _, bp_val = _boot_ci_p(ll_b - ll_mkt)
            ea, eb = p - pm, (1.0 - p) - (1.0 - pm)
            sy = ea >= eb
            edge = np.where(sy, ea, eb)
            price = np.where(sy, pm, 1.0 - pm)
            win = np.where(sy, y == 1, y == 0)
            m3 = (edge >= 0.03) & (price >= 0.125) & (price <= 0.92)
            out[slabel][col] = {
                "model_ll": round(float(ll_m.mean()), 5),
                "market_ll": round(float(ll_mkt.mean()), 5),
                "delta_ll": round(float((ll_m - ll_mkt).mean()), 5),
                "ci95": [round(ci_lo, 5), round(ci_hi, 5)],
                "p_val": round(p_val, 4),
                "blend50_delta": round(float((ll_b - ll_mkt).mean()), 5),
                "blend50_p": round(bp_val, 4),
                "roi_cap8_pct": round(float(np.where(win[m3], 1.0 / price[m3] - 1.0, -1.0).mean() * 100.0), 2) if m3.any() else None,
                "n_bets_cap8": int(m3.sum()),
            }
    return out


def main() -> None:
    feat = pd.read_parquet(PROCESSED / "f1_features.parquet")
    races = pd.read_parquet(RAW / "f1_races.parquet")
    sp = pd.read_parquet(MARKETS / "exp_c_soft_props.parquet")

    res = {
        "fastest_lap_2026_oneshot": run_fastest_lap_benchmark(feat, sp),
        "safety_car_2025_2026": run_safety_car_benchmark(feat, races, sp),
    }
    out_p = PROCESSED / "oos_experiment_c_report.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
