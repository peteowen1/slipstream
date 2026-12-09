"""Step 3: Build zero-leakage F1 feature panel, run walk-forward OOS models, and benchmark vs Polymarket & Kalshi."""

from __future__ import annotations

import json
import pandas as pd

from slipstream.benchmark import _compute_concordance, evaluate_vs_market, walk_forward_predict
from slipstream.features import build_feature_table
from slipstream.paths import MARKETS, PROCESSED


def load_all_markets() -> pd.DataFrame:
    parts = []
    for fn in ("polymarket_f1_history.parquet", "kalshi_f1_history.parquet"):
        p = MARKETS / fn
        if p.exists():
            df = pd.read_parquet(p)
            if not df.empty:
                parts.append(df)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def main() -> None:
    feat_df, engine = build_feature_table(save=True)
    print("\n=== Final 2026 End-of-Season Kalman Ratings ===")
    top_cars = sorted(engine.cars.items(), key=lambda kv: 0.45 * kv[1].q_mu + 0.55 * kv[1].r_mu, reverse=True)[:11]
    print("Top Constructors (q_mu / r_mu / mech_dnf):")
    for cid, st in top_cars:
        if st.last_season >= 2026:
            print(f"  {cid:16s} q={st.q_mu:+.3f}  r={st.r_mu:+.3f}  mom={st.q_fast - st.q_mu:+.3f}  mech_dnf={st.dnf_num/max(st.dnf_den,1):.1%}")

    top_drvs = sorted(
        [(d, st) for d, st in engine.drivers.items() if st.last_season >= 2026],
        key=lambda kv: 0.45 * kv[1].q_mu + 0.55 * kv[1].r_mu,
        reverse=True,
    )[:15]
    print("\nTop Drivers (car-independent skill: q_mu / r_mu / racecraft):")
    for did, st in top_drvs:
        print(f"  {did:22s} q={st.q_mu:+.3f}  r={st.r_mu:+.3f}  rc={st.racecraft_mu:+.3f}  starts={st.starts}")

    mkt_df = load_all_markets()
    print(f"\nLoaded historical market archive: {len(mkt_df)} runner-market rows")
    if not mkt_df.empty:
        print(mkt_df.groupby(["source", "market_type"]).size())

    results_summary = []

    configs = [
        ("race_winner",      "pre_weekend", "p_pre_wknd",  "p_model"),
        ("race_winner",      "post_fp",     "p_pre_quali", "p_model"),
        ("race_winner",      "post_quali",  "p_pre_race",  "p_model"),
        ("race_constructor", "post_quali",  "p_pre_race",  "sim_p_top_constructor"),
        ("podium",           "post_quali",  "p_pre_race",  "sim_p_podium"),
        ("pole",             "pre_weekend", "p_pre_wknd",  "p_model"),
        ("pole",             "post_fp",     "p_pre_quali", "p_model"),
    ]

    cache_preds: dict[tuple[str, str], pd.DataFrame] = {}
    for mtype, stage, price_col, prob_col in configs:
        target = "pole" if mtype == "pole" else "race_winner"
        key = (target, stage)
        if key not in cache_preds:
            cache_preds[key] = walk_forward_predict(
                feat_df,
                stage=stage,
                target=target,
                eval_seasons=(2024, 2025, 2026),
                l2_reg=6.0,
                pl_top_k=5,
                xgb_weight=0.0,
                n_sims=5000,
                retrain_every_rounds=3,
            )
        pred_df = cache_preds[key]
        rank_col = "quali_pos" if target == "pole" else "position"
        conc = _compute_concordance(pred_df, "u_model", rank_col=rank_col)
        res = evaluate_vs_market(
            pred_df, mkt_df, market_type=mtype, price_col=price_col, model_prob_col=prob_col
        )
        res["stage"] = stage
        res["concordance"] = round(conc, 4)
        results_summary.append(res)
        print(
            f"\n[{mtype:16s} | {stage:11s} vs {price_col:11s}] "
            f"races={res.get('n_races',0):2d} runners={res.get('n_runners',0):4d} | conc={conc:.4f}\n"
            f"  Bin LL: mod={res.get('bin_ll_model')} vs mkt={res.get('bin_ll_mkt')} "
            f"(diff={res.get('bin_ll_diff')}, p={res.get('bin_ll_p')}) | "
            f"50/50={res.get('bin_ll_blend50')} (diff={res.get('bin_ll_blend50_diff')}, p={res.get('bin_ll_blend50_p')})\n"
            f"  Cat LL: mod={res.get('cat_ll_model')} vs mkt={res.get('cat_ll_mkt')} | 50/50={res.get('cat_ll_blend50')}\n"
            f"  ROI >=3pp: flat={res.get('flat_roi_3pp')}% qK={res.get('qk_roi_3pp')}% (n={res.get('n_bets_3pp')}) | "
            f">=5pp: flat={res.get('flat_roi_5pp')}% qK={res.get('qk_roi_5pp')}% (n={res.get('n_bets_5pp')})"
        )

    out_json = PROCESSED / "oos_benchmark_summary.json"
    out_json.write_text(json.dumps(results_summary, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark summary -> {out_json}")


if __name__ == "__main__":
    main()
