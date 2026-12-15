#!/usr/bin/env python3
"""Locked, zero-leakage out-of-sample evaluation harness for `slipstream` (F1).

Protocol:
  - Locked temporal holdout: 2025-2026 Formula 1 seasons (strict expanding
    walk-forward trained strictly on prior races (season < s) or (season == s
    and round < r); ZERO future races, ZERO market odds in training).
  - Live recompute: calls `build_feature_table(save=False)` and
    `walk_forward_predict()` directly from current `src/slipstream/` code
    without touching production outputs.
  - Primary metric: Runner-level binary `log_loss` on locked 2025-2026
    `race_winner | post_quali` vs Polymarket & Kalshi Pre-Race Close (`p_pre_race`).
  - Secondary diagnostics: `brier`, `delta_ll_vs_market`, race-clustered paired
    bootstrap p-value (2,000 resamples, fixed seed) vs locked `baseline_v0`,
    plus `h2h`, `race_constructor`, `podium`, `post_fp`, and `pole | post_fp`.
  - Acceptance gate: `gate_pass = true` ONLY IF `delta_ll_vs_baseline < 0` AND
    `bootstrap_p_value < 0.05` AND `leakage_pass == true`.

Usage:
  python scripts/autoresearch/eval_oos.py
  python scripts/autoresearch/eval_oos.py --log "<hypothesis>"
  python scripts/autoresearch/eval_oos.py --init-baseline --log "baseline_v0"
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from slipstream.benchmark import (
    _binary_logloss,
    _compute_concordance,
    _match_selection_to_driver,
    evaluate_h2h_vs_market,
    evaluate_vs_market,
    load_all_markets,
    walk_forward_predict,
)
from slipstream.features import build_feature_table
from slipstream.paths import PROCESSED

EVAL_SEASONS: tuple[int, ...] = (2025, 2026)
BOOT_REPS = 2000
BOOT_SEED = 20261215

AR_DIR = REPO_ROOT / "scripts" / "autoresearch"
TSV_PATH = AR_DIR / "experiments.tsv"
BASELINE_PREDS_PATH = PROCESSED / "autoresearch_baseline_preds.parquet"

TSV_COLUMNS = [
    "timestamp_utc",
    "git_sha",
    "hypothesis",
    "status",
    "gate_pass",
    "primary_metric",
    "log_loss",
    "brier",
    "mae",
    "rmse",
    "market_log_loss",
    "delta_ll_vs_market",
    "delta_ll_vs_baseline",
    "bootstrap_p_value",
    "oos_n",
    "runtime_sec",
    "notes",
]


def get_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def align_race_winner_market(
    pred_df: pd.DataFrame,
    market_df: pd.DataFrame,
    price_col: str = "p_pre_race",
    model_prob_col: str = "p_model",
    min_overround: float = 0.85,
    max_overround: float = 1.25,
) -> pd.DataFrame:
    """Align walk-forward race_winner predictions to Polymarket/Kalshi closing runners."""
    mkt = market_df[market_df["market_type"] == "race_winner"].copy()
    fair_col = f"{price_col}_fair"
    ov_col = f"{price_col}_overround"
    mkt = mkt[mkt[price_col].notna() & mkt[fair_col].notna()].copy()
    mkt = mkt[(mkt[ov_col] >= min_overround) & (mkt[ov_col] <= max_overround)]

    rows: list[dict[str, Any]] = []
    for (s, r, src), mg in mkt.groupby(["season", "round", "source"]):
        pg = pred_df[(pred_df["season"] == s) & (pred_df["round"] == r)]
        if pg.empty:
            continue
        for _, mrow in mg.iterrows():
            did = _match_selection_to_driver(mrow["selection_raw"], pg)
            if not did:
                continue
            hit = pg[pg["driver_id"] == did]
            if hit.empty:
                continue
            rows.append(
                {
                    "season": int(s),
                    "round": int(r),
                    "source": str(src),
                    "driver_id": str(did),
                    "y": int(hit["y_win"].iloc[0]),
                    "p_model": float(hit[model_prob_col].iloc[0]),
                    "p_mkt_fair": float(mrow[fair_col]),
                    "settled_yes": float(mrow["settled_yes"]) if pd.notna(mrow.get("settled_yes")) else np.nan,
                }
            )

    adf = pd.DataFrame(rows)
    if adf.empty:
        return adf
    adf = (
        adf.groupby(["season", "round", "source", "driver_id"], as_index=False)
        .first()
        .sort_values(["season", "round", "source", "driver_id"])
        .reset_index(drop=True)
    )
    adf["ll_model"] = _binary_logloss(adf["y"].to_numpy(), adf["p_model"].to_numpy())
    adf["ll_mkt"] = _binary_logloss(adf["y"].to_numpy(), adf["p_mkt_fair"].to_numpy())
    adf["brier_model"] = (adf["p_model"] - adf["y"]) ** 2
    adf["brier_mkt"] = (adf["p_mkt_fair"] - adf["y"]) ** 2
    return adf


def paired_cluster_bootstrap_p(
    cluster_diffs: np.ndarray,
    n_boot: int = BOOT_REPS,
    seed: int = BOOT_SEED,
) -> float:
    """One-sided paired cluster bootstrap p-value for H1: mean(cand - ref) < 0."""
    d = cluster_diffs[np.isfinite(cluster_diffs)]
    n = len(d)
    if n < 5 or np.all(np.abs(d) < 1e-12):
        return 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = d[idx].mean(axis=1)
    return float((np.sum(boot_means >= 0.0) + 1.0) / (n_boot + 1.0))


def check_leakage_guards(
    feat_df: pd.DataFrame,
    pred_pq: pd.DataFrame,
    adf: pd.DataFrame,
    extra_results: list[dict[str, Any]],
) -> tuple[bool, list[str]]:
    """Run hard leakage, probability-coherence, and settlement integrity checks."""
    issues: list[str] = []

    # 1. Stage leakage guard: predicting Pole with post_quali MUST raise ValueError
    try:
        walk_forward_predict(
            feat_df.iloc[:40],
            stage="post_quali",
            target="pole",
            eval_seasons=(2025,),
            n_sims=10,
        )
        issues.append("pole_post_quali_leakage_guard_missing")
    except ValueError:
        pass

    # 2. Eval seasons strictly locked to EVAL_SEASONS
    pred_seasons = set(int(x) for x in pred_pq["season"].unique())
    if not pred_seasons.issubset(set(EVAL_SEASONS)):
        issues.append(f"unexpected_eval_seasons:{sorted(pred_seasons)}")

    # 3. Finite valid probabilities summing to ~1 per race
    p = pred_pq["p_model"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(p)) or np.any(p <= 0.0) or np.any(p >= 1.0):
        issues.append("invalid_or_nonfinite_p_model")
    race_sums = pred_pq.groupby(["season", "round"])["p_model"].sum()
    if float((race_sums - 1.0).abs().max()) > 1e-4:
        issues.append("race_probs_do_not_sum_to_1")

    # 4. Zero settlement disagreements on primary + secondary market checks
    has_s = adf["settled_yes"].notna()
    if has_s.any():
        dis = int((adf.loc[has_s, "settled_yes"].round().astype(int) != adf.loc[has_s, "y"]).sum())
        if dis > 0:
            issues.append(f"primary_settlement_disagree:{dis}")
    for res in extra_results:
        if int(res.get("n_settlement_disagree", 0) or 0) > 0:
            issues.append(f"secondary_settlement_disagree:{res.get('market_type')}")

    return (len(issues) == 0), issues


def append_tsv(row: dict[str, Any]) -> None:
    AR_DIR.mkdir(parents=True, exist_ok=True)
    need_header = (not TSV_PATH.exists()) or (TSV_PATH.stat().st_size == 0)

    def fmt(v: Any, digits: int = 6) -> str:
        if v is None:
            return "NA"
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, int):
            return str(v)
        if isinstance(v, float):
            if not np.isfinite(v):
                return "NA"
            return f"{v:.{digits}f}"
        return str(v).replace("\t", " ").replace("\r", " ").replace("\n", " ")

    vals = [
        fmt(row["timestamp_utc"]),
        fmt(row["git_sha"]),
        fmt(row["hypothesis"]),
        fmt(row["status"]),
        fmt(row["gate_pass"]),
        fmt(row["primary_metric"]),
        fmt(row["log_loss"], 6),
        fmt(row["brier"], 6),
        fmt(row["mae"], 6),
        fmt(row["rmse"], 6),
        fmt(row["market_log_loss"], 6),
        fmt(row["delta_ll_vs_market"], 6),
        fmt(row["delta_ll_vs_baseline"], 6),
        fmt(row["bootstrap_p_value"], 6),
        fmt(row["oos_n"]),
        fmt(row["runtime_sec"], 2),
        fmt(row["notes"]),
    ]
    with TSV_PATH.open("a", encoding="utf-8", newline="\n") as fh:
        if need_header:
            fh.write("\t".join(TSV_COLUMNS) + "\n")
        fh.write("\t".join(vals) + "\n")


def main() -> None:
    t0 = time.perf_counter()
    parser = argparse.ArgumentParser(description="Slipstream locked OOS autoresearch evaluator")
    parser.add_argument("--log", type=str, default=None, help="Hypothesis slug to append to experiments.tsv")
    parser.add_argument("--init-baseline", action="store_true", help="Save/lock baseline_v0 predictions")
    parser.add_argument("--update-baseline", action="store_true", help="Promote current model as new baseline")
    parser.add_argument("--quiet", action="store_true", help="Suppress human-readable banner")
    args = parser.parse_args()

    # 1. Live feature build (in-memory only, never mutates production parquet)
    feat_df, _ = build_feature_table(save=False)
    mkt_df = load_all_markets()

    # 2. Primary flagship walk-forward: post_quali race_winner + coherent MC + H2H
    pred_pq, h2h_pq = walk_forward_predict(
        feat_df,
        stage="post_quali",
        target="race_winner",
        eval_seasons=EVAL_SEASONS,
        l2_reg=6.0,
        pl_top_k=5,
        xgb_weight=0.0,
        n_sims=5000,
        retrain_every_rounds=3,
        return_h2h=True,
        oof_temp=False,
    )

    # 3. Secondary stages (post_fp race_winner + post_fp pole) for broad regression visibility
    pred_fp = walk_forward_predict(
        feat_df,
        stage="post_fp",
        target="race_winner",
        eval_seasons=EVAL_SEASONS,
        l2_reg=6.0,
        pl_top_k=5,
        xgb_weight=0.0,
        n_sims=2000,
        retrain_every_rounds=3,
        return_h2h=False,
        oof_temp=False,
    )
    pred_pole = walk_forward_predict(
        feat_df,
        stage="post_fp",
        target="pole",
        eval_seasons=EVAL_SEASONS,
        l2_reg=25.0,
        pl_top_k=5,
        xgb_weight=0.0,
        n_sims=1000,
        retrain_every_rounds=3,
        return_h2h=False,
        oof_temp=True,
    )

    # 4. Score primary + secondary markets against real Polymarket & Kalshi archives
    adf = align_race_winner_market(pred_pq, mkt_df, price_col="p_pre_race", model_prob_col="p_model")
    if adf.empty:
        raise RuntimeError("No aligned 2025-2026 post_quali race_winner market rows found.")

    res_ctor = evaluate_vs_market(pred_pq, mkt_df, market_type="race_constructor", price_col="p_pre_race", model_prob_col="sim_p_top_constructor")
    res_pod = evaluate_vs_market(pred_pq, mkt_df, market_type="podium", price_col="p_pre_race", model_prob_col="sim_p_podium")
    res_h2h = evaluate_h2h_vs_market(pred_pq, h2h_pq, mkt_df, price_col="p_pre_race")
    res_fp = evaluate_vs_market(pred_fp, mkt_df, market_type="race_winner", price_col="p_pre_quali", model_prob_col="p_model")
    res_pole = evaluate_vs_market(pred_pole, mkt_df, market_type="pole", price_col="p_pre_quali", model_prob_col="p_model")

    conc_pq = _compute_concordance(pred_pq, "u_model", rank_col="position")
    leakage_pass, leak_issues = check_leakage_guards(
        feat_df, pred_pq, adf, [res_ctor, res_pod, res_h2h, res_fp, res_pole]
    )

    oos_n = int(len(adf))
    n_races = int(adf.groupby(["season", "round"]).ngroups)
    log_loss = float(adf["ll_model"].mean())
    brier = float(adf["brier_model"].mean())
    mkt_log_loss = float(adf["ll_mkt"].mean())
    delta_ll_mkt = log_loss - mkt_log_loss

    # Race-clustered paired bootstrap vs market
    race_mkt = adf.groupby(["season", "round", "source"], as_index=False).agg(
        ll_mod=("ll_model", "mean"),
        ll_mkt=("ll_mkt", "mean"),
    )
    market_p_value = paired_cluster_bootstrap_p((race_mkt["ll_mod"] - race_mkt["ll_mkt"]).to_numpy())

    # 5. Compare against locked baseline_v0 predictions (race-clustered paired bootstrap)
    if args.init_baseline or args.update_baseline or (not BASELINE_PREDS_PATH.exists()):
        PROCESSED.mkdir(parents=True, exist_ok=True)
        base_save = adf[["season", "round", "source", "driver_id", "y", "p_model", "ll_model"]].rename(
            columns={"p_model": "p_baseline", "ll_model": "ll_baseline"}
        )
        base_save.to_parquet(BASELINE_PREDS_PATH, index=False)

    base_df = pd.read_parquet(BASELINE_PREDS_PATH)
    cmp = adf[["season", "round", "source", "driver_id", "ll_model"]].merge(
        base_df[["season", "round", "source", "driver_id", "ll_baseline"]],
        on=["season", "round", "source", "driver_id"],
        how="inner",
    )
    if len(cmp) != oos_n:
        raise RuntimeError(f"Baseline alignment mismatch: current oos_n={oos_n} vs matched={len(cmp)}")

    baseline_log_loss = float(cmp["ll_baseline"].mean())
    delta_ll_vs_baseline = log_loss - baseline_log_loss
    race_cmp = cmp.groupby(["season", "round", "source"], as_index=False).agg(
        ll_mod=("ll_model", "mean"),
        ll_base=("ll_baseline", "mean"),
    )
    bootstrap_p_value = paired_cluster_bootstrap_p((race_cmp["ll_mod"] - race_cmp["ll_base"]).to_numpy())

    gate_pass = bool(
        leakage_pass
        and np.isfinite(delta_ll_vs_baseline)
        and (delta_ll_vs_baseline < 0.0)
        and np.isfinite(bootstrap_p_value)
        and (bootstrap_p_value < 0.05)
    )

    is_baseline_run = bool(args.init_baseline) or (args.log == "baseline_v0")
    status = "BASELINE" if is_baseline_run else ("KEEP" if gate_pass else "DISCARD")

    runtime_sec = round(time.perf_counter() - t0, 2)
    ts_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    git_sha = get_git_sha()
    holdout_lbl = f"{EVAL_SEASONS[0]}..{EVAL_SEASONS[-1]} ({n_races} GPs)"

    def _d(res: dict[str, Any]) -> str:
        val = res.get("bin_ll_diff")
        return f"{val:+.5f}" if isinstance(val, (int, float)) and np.isfinite(val) else "NA"

    notes = (
        f"races={n_races} conc={conc_pq:.4f} | "
        f"h2h_dll={_d(res_h2h)} ctor_dll={_d(res_ctor)} pod_dll={_d(res_pod)} "
        f"postfp_dll={_d(res_fp)} pole_dll={_d(res_pole)}"
    )
    if leak_issues:
        notes += " | LEAK_ISSUES=" + ",".join(leak_issues)

    result_obj: dict[str, Any] = {
        "repo": "slipstream",
        "sport": "f1",
        "timestamp_utc": ts_utc,
        "git_sha": git_sha,
        "hypothesis": args.log if args.log is not None else "ad_hoc_eval",
        "holdout_period": holdout_lbl,
        "primary_metric": "log_loss",
        "log_loss": round(log_loss, 6),
        "brier": round(brier, 6),
        "mae": None,
        "rmse": None,
        "market_log_loss": round(mkt_log_loss, 6),
        "delta_ll_vs_market": round(delta_ll_mkt, 6),
        "baseline_log_loss": round(baseline_log_loss, 6),
        "delta_ll_vs_baseline": round(delta_ll_vs_baseline, 6),
        "bootstrap_p_value": round(bootstrap_p_value, 6),
        "market_p_value": round(market_p_value, 6),
        "oos_n": oos_n,
        "leakage_pass": leakage_pass,
        "gate_pass": gate_pass,
        "status": status,
        "runtime_sec": runtime_sec,
        "notes": notes,
    }

    if args.log is not None:
        append_tsv(result_obj)

    if not args.quiet:
        print("------------------------------------------------------------------------")
        print(f"SLIPSTREAM LOCKED OOS ({holdout_lbl}, n={oos_n} Post-Quali Winner runners)")
        print(f"  Model LL      : {log_loss:.6f}  (Brier: {brier:.6f} | Conc: {conc_pq:.4f})")
        print(f"  Market Close  : {mkt_log_loss:.6f}  (dLL vs mkt: {delta_ll_mkt:+.6f}, p={market_p_value:.4f})")
        print(f"  Baseline v0   : {baseline_log_loss:.6f}  (dLL vs base: {delta_ll_vs_baseline:+.6f}, boot p={bootstrap_p_value:.4f})")
        print(f"  Secondary     : {notes}")
        print(f"  Leakage / Gate: leakage_pass={str(leakage_pass).lower()} | gate_pass={str(gate_pass).lower()} | status={status} | {runtime_sec:.2f}s")
        print("------------------------------------------------------------------------")

    print("AUTORESEARCH_RESULT: " + json.dumps(result_obj, separators=(",", ":")))


if __name__ == "__main__":
    main()
