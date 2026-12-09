"""Step 5: Automated Race-Weekend Multi-Stage Pricer CLI.

Examples:
  # Replay 2026 Abu Dhabi GP (Round 23) strictly causally post-qualifying:
  python scripts/05_weekend_pricer.py --season 2026 --round 23 --stage post_quali

  # Price upcoming 2027 Bahrain GP (Round 1) pre-weekend:
  python scripts/05_weekend_pricer.py --season 2027 --round 1 --stage pre_weekend

  # Price with custom confirmed grid JSON file:
  python scripts/05_weekend_pricer.py --season 2027 --round 1 --stage post_quali --grid-json grid.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from slipstream.weekend import price_race_weekend


def main() -> None:
    ap = argparse.ArgumentParser(description="Slipstream Automated Race-Weekend Pricer")
    ap.add_argument("--season", type=int, default=2026, help="F1 season year (default: 2026)")
    ap.add_argument("--round", type=int, default=23, help="Grand Prix round number (default: 23)")
    ap.add_argument(
        "--stage",
        type=str,
        default="post_quali",
        choices=["pre_weekend", "post_fp", "post_quali"],
        help="Forecast stage",
    )
    ap.add_argument("--grid-json", type=str, default=None, help="Optional JSON file with grid/quali overrides")
    ap.add_argument("--wet", type=float, default=None, help="Optional race rain fraction override (0.0-1.0)")
    ap.add_argument("--n-sims", type=int, default=10_000, help="Monte Carlo simulation draws")
    ap.add_argument("--out", type=str, default=None, help="Optional output JSON path")
    args = ap.parse_args()

    overrides = None
    if args.grid_json:
        overrides = json.loads(Path(args.grid_json).read_text(encoding="utf-8"))

    res = price_race_weekend(
        season=args.season,
        round_num=args.round,
        stage=args.stage,
        grid_overrides=overrides,
        is_wet=args.wet,
        n_sims=args.n_sims,
        save=True,
        out_path=Path(args.out) if args.out else None,
    )

    print(
        f"\n=== {res['season']} R{res['round']} {res['race_name']} "
        f"[{res['stage']} | {res['mode']} | train={res['n_train_races']} races] ==="
    )
    print(f"Coherence: {res['coherence']}")
    print(
        f"\n{'Driver':20s} {'Team':12s} {'Grid':>4s} {'Win':>6s} {'Fair':>6s} "
        f"{'Pod':>6s} {'Top6':>6s} {'Top10':>6s} {'ExpPts':>6s}"
        + (f" {'Act':>4s}" if res["mode"] == "replay" else "")
    )
    for d in res["drivers"][:12]:
        act = f" P{d['actual_pos']:<2d}" if "actual_pos" in d else ""
        print(
            f"{d['driver_name']:20s} {d['constructor_name'][:12]:12s} P{d['grid']:<3d} "
            f"{d['p_win']*100:5.1f}% ${d['fair_win_odds']:5.2f} "
            f"{d['p_podium']*100:5.1f}% {d['p_top6']*100:5.1f}% {d['p_top10']*100:5.1f}% "
            f"{d['exp_pts']:6.2f}{act}"
        )

    print("\nTop-Scoring Constructor:")
    for c in res["constructors"][:6]:
        print(
            f"  {c['constructor_name']:18s} ({'/'.join(c['drivers'])}) "
            f"p_top={c['p_top_constructor']*100:5.1f}% (${c['fair_odds']:5.2f}) exp_pts={c['exp_pts']:5.2f}"
        )

    print("\nFeatured Driver H2H Matchups:")
    for h in res["h2h_pairs"][:10]:
        print(
            f"  [{h['matchup_type']:10s}] {h['driver_a_name']:18s} vs {h['driver_b_name']:18s} -> "
            f"{h['p_a_beats_b']*100:5.1f}% / {h['p_b_beats_a']*100:5.1f}% "
            f"(${h['fair_odds_a']:.2f} / ${h['fair_odds_b']:.2f})"
        )


if __name__ == "__main__":
    main()
