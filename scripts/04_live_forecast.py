"""Step 4: Generate live 2027 F1 WDC & WCC forecasts and compare vs Sportsbet AU & Kalshi."""

from slipstream.live import generate_live_2027_forecasts


def main() -> None:
    res = generate_live_2027_forecasts(n_sims=10_000, refresh_kalshi=True)
    print("\n=== 2027 F1 Drivers' Championship (WDC) — Slipstream vs Sportsbet & Kalshi ===")
    print(f"{'Driver':20s} {'Team':12s} {'Model':>6s} {'Fair':>6s} {'SB':>6s} {'SB Edge':>8s} {'Kalshi':>7s} {'ExpPts':>7s}")
    for r in res["wdc_2027"][:14]:
        sb = f"${r['sb_odds']:5.2f}" if r["sb_odds"] is not None else "   n/a"
        sbe = f"{r['edge_vs_sb_pct']:+6.1f}%" if r["edge_vs_sb_pct"] is not None else "     n/a"
        kf = f"{r['kalshi_fair']*100:5.1f}%" if r["kalshi_fair"] is not None else "    n/a"
        print(
            f"{r['driver_name']:20s} {r['constructor_name']:12s} "
            f"{r['p_model']*100:5.1f}% ${r['fair_odds']:5.2f} {sb:>6s} {sbe:>8s} {kf:>7s} {r['exp_pts']:7.1f}"
        )

    print("\n=== 2027 F1 Constructors' Championship (WCC) — Slipstream vs Sportsbet & Kalshi ===")
    print(f"{'Constructor':20s} {'CarRtg':>7s} {'Model':>6s} {'Fair':>6s} {'SB':>6s} {'SB Edge':>8s} {'Kalshi':>7s} {'ExpPts':>7s}")
    for r in res["wcc_2027"]:
        sb = f"${r['sb_odds']:5.2f}" if r["sb_odds"] is not None else "   n/a"
        sbe = f"{r['edge_vs_sb_pct']:+6.1f}%" if r["edge_vs_sb_pct"] is not None else "     n/a"
        kf = f"{r['kalshi_fair']*100:5.1f}%" if r["kalshi_fair"] is not None else "    n/a"
        print(
            f"{r['constructor_name']:20s} {r['car_rating']:+7.3f} "
            f"{r['p_model']*100:5.1f}% ${r['fair_odds']:5.2f} {sb:>6s} {sbe:>8s} {kf:>7s} {r['exp_pts']:7.1f}"
        )


if __name__ == "__main__":
    main()
