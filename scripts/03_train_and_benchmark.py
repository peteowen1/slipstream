"""Step 3: Build zero-leakage F1 feature panel, run walk-forward OOS models, and benchmark vs Polymarket & Kalshi."""

from __future__ import annotations

import json
import pandas as pd

from slipstream.benchmark import (
    _compute_concordance,
    evaluate_h2h_vs_market,
    evaluate_vs_market,
    walk_forward_predict,
)
from slipstream.features import build_feature_table
from slipstream.paths import MARKETS, PROCESSED


def load_all_markets() -> pd.DataFrame:
    parts = []
    for fn in (
        "polymarket_f1_history.parquet",
        "kalshi_f1_history.parquet",
        "polymarket_f1_h2h.parquet",
        "kalshi_f1_derivatives.parquet",
    ):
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
        ("top5",             "post_quali",  "p_pre_race",  "sim_p_top5"),
        ("top10",            "post_quali",  "p_pre_race",  "sim_p_top10"),
        ("pole",             "pre_weekend", "p_pre_wknd",  "p_model"),
        ("pole",             "post_fp",     "p_pre_quali", "p_model"),
    ]

    cache_preds: dict[tuple[str, str], pd.DataFrame] = {}
    cache_h2h: dict[tuple[str, str], dict[tuple[int, int], pd.DataFrame]] = {}
    for mtype, stage, price_col, prob_col in configs:
        target = "pole" if mtype == "pole" else "race_winner"
        key = (target, stage)
        if key not in cache_preds:
            need_h2h = (target == "race_winner" and stage == "post_quali")
            # Pre-2025-CV-selected Pole settings (causal OOF temperature + proper Ridge scaling);
            # Race models keep verified v1.1 settings untouched!
            if target == "pole":
                l2_use = 80.0 if stage == "pre_weekend" else 25.0
                oof_use = True
            else:
                l2_use = 6.0
                oof_use = False
            wf_out = walk_forward_predict(
                feat_df,
                stage=stage,
                target=target,
                eval_seasons=(2024, 2025, 2026),
                l2_reg=l2_use,
                pl_top_k=5,
                xgb_weight=0.0,
                n_sims=5000,
                retrain_every_rounds=3,
                return_h2h=need_h2h,
                oof_temp=oof_use,
            )
            if need_h2h:
                cache_preds[key], cache_h2h[key] = wf_out
            else:
                cache_preds[key] = wf_out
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
            f"races={res.get('n_races',0):2d} runners={res.get('n_runners',0):4d} "
            f"disagree={res.get('n_settlement_disagree',0)} | conc={conc:.4f}\n"
            f"  Bin LL: mod={res.get('bin_ll_model')} vs mkt={res.get('bin_ll_mkt')} "
            f"(diff={res.get('bin_ll_diff')}, p={res.get('bin_ll_p')}) | "
            f"50/50={res.get('bin_ll_blend50')} (diff={res.get('bin_ll_blend50_diff')}, p={res.get('bin_ll_blend50_p')})\n"
            f"  Cat LL: mod={res.get('cat_ll_model')} vs mkt={res.get('cat_ll_mkt')} | 50/50={res.get('cat_ll_blend50')}\n"
            f"  ROI >=3pp: flat={res.get('flat_roi_3pp')}% qK={res.get('qk_roi_3pp')}% (n={res.get('n_bets_3pp')}) | "
            f">=5pp: flat={res.get('flat_roi_5pp')}% qK={res.get('qk_roi_5pp')}% (n={res.get('n_bets_5pp')})"
        )

    # Driver H2H benchmark (Post-Quali vs Pre-Race Close)
    if ("race_winner", "post_quali") in cache_h2h and not mkt_df.empty and (mkt_df["market_type"] == "h2h").any():
        pred_pq = cache_preds[("race_winner", "post_quali")]
        h2h_pq = cache_h2h[("race_winner", "post_quali")]
        h2h_res = evaluate_h2h_vs_market(pred_pq, h2h_pq, mkt_df, price_col="p_pre_race")
        h2h_res["stage"] = "post_quali"
        results_summary.append(h2h_res)
        print(
            f"\n[{'h2h':16s} | {'post_quali':11s} vs {'p_pre_race':11s}] "
            f"races={h2h_res.get('n_races',0):2d} matchups={h2h_res.get('n_matchups',0):4d} "
            f"disagree={h2h_res.get('n_settlement_disagree',0)} | acc={h2h_res.get('acc_model')} vs {h2h_res.get('acc_mkt')}\n"
            f"  Bin LL: mod={h2h_res.get('bin_ll_model')} vs mkt={h2h_res.get('bin_ll_mkt')} "
            f"(diff={h2h_res.get('bin_ll_diff')}, p={h2h_res.get('bin_ll_p')}) | "
            f"50/50={h2h_res.get('bin_ll_blend50')} (diff={h2h_res.get('bin_ll_blend50_diff')}, p={h2h_res.get('bin_ll_blend50_p')})\n"
            f"  ROI >=3pp: flat={h2h_res.get('flat_roi_3pp')}% qK={h2h_res.get('qk_roi_3pp')}% (n={h2h_res.get('n_bets_3pp')}) | "
            f">=5pp: flat={h2h_res.get('flat_roi_5pp')}% qK={h2h_res.get('qk_roi_5pp')}% (n={h2h_res.get('n_bets_5pp')})"
        )

    out_json = PROCESSED / "oos_benchmark_summary.json"
    out_json.write_text(json.dumps(results_summary, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark summary -> {out_json}")


if __name__ == "__main__":
    main()
