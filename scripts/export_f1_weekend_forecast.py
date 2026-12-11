"""Export live or historical F1 GP weekend forecasts for C:\\dev\\betting ingestion.

Produces `data/processed/f1_weekend_forecast.json` using the promoted
slipstream v1.3 Kalman + OpenF1 FP2/Quali physics + coherent MC engine across
all GP weekend markets:
  - top_constructor (OOS-proven ONLY for post_fp2 and post_quali; false pre_weekend)
  - race_winner
  - podium
  - top5
  - top10
  - pole (strictly zero-leakage pre-qualifying model)
  - h2h

Examples:
  # Auto-detect latest completed GP (or upcoming GP within 10 days):
  python scripts/export_f1_weekend_forecast.py

  # Replay 2026 Abu Dhabi GP (Round 23) post-qualifying:
  python scripts/export_f1_weekend_forecast.py --season 2026 --round 23 --stage post_quali

  # Forecast upcoming 2027 Bahrain GP pre-weekend:
  python scripts/export_f1_weekend_forecast.py --upcoming --stage pre_weekend

  # Export and push to Cloudflare R2 (off by default):
  python scripts/export_f1_weekend_forecast.py --season 2027 --round 1 --stage post_quali --upload-r2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from slipstream.paths import PROCESSED
from slipstream.weekend import (
    R2_BUCKET,
    R2_WEEKEND_KEY,
    export_f1_weekend_forecast,
    upload_weekend_forecast_r2,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Slipstream v1.3 F1 GP Weekend Forecast Exporter"
    )
    ap.add_argument(
        "--season",
        type=int,
        default=None,
        help="F1 season year (default: auto-detect upcoming GP or latest completed GP)",
    )
    ap.add_argument(
        "--round",
        type=int,
        default=None,
        help="Grand Prix round number (default: auto-detect)",
    )
    ap.add_argument(
        "--upcoming",
        action="store_true",
        help="Select the next upcoming Grand Prix on the 2027 calendar",
    )
    ap.add_argument(
        "--stage",
        type=str,
        default=None,
        choices=["pre_weekend", "post_fp2", "post_fp", "post_quali"],
        help="Forecast stage (default: post_quali for replay/grid overrides, pre_weekend for upcoming)",
    )
    ap.add_argument(
        "--grid-json",
        type=str,
        default=None,
        help="Optional JSON file with confirmed grid/quali/FP overrides",
    )
    ap.add_argument(
        "--wet",
        type=float,
        default=None,
        help="Optional race rain fraction override (0.0-1.0)",
    )
    ap.add_argument(
        "--n-sims",
        type=int,
        default=10_000,
        help="Monte Carlo simulation draws (default: 10000)",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for Monte Carlo simulator (default: 42)",
    )
    ap.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output JSON path (default: data/processed/f1_weekend_forecast.json)",
    )
    ap.add_argument(
        "--upload-r2",
        action="store_true",
        default=False,
        help="Upload output JSON to Cloudflare R2 via wrangler (off by default)",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    overrides = None
    if args.grid_json:
        overrides = json.loads(Path(args.grid_json).read_text(encoding="utf-8"))

    out_path = Path(args.out) if args.out else (PROCESSED / "f1_weekend_forecast.json")
    payload = export_f1_weekend_forecast(
        season=args.season,
        round_num=args.round,
        stage=args.stage,
        upcoming=args.upcoming,
        grid_overrides=overrides,
        is_wet=args.wet,
        n_sims=args.n_sims,
        seed=args.seed,
        save=True,
        out_path=out_path,
    )

    mkts = payload["markets"]
    top_con_proven = mkts["top_constructor"][0]["oos_proven"]
    print(
        f"\n=== {payload['season']} R{payload['round']} {payload['gp_name']} "
        f"[{payload['stage']} | {payload['mode']} | {payload['model_version']}] ==="
    )
    print(
        f"race_start_utc={payload['race_start_utc']} | "
        f"top_constructor oos_proven={top_con_proven} | "
        f"n_train_races={payload['n_train_races']}"
    )
    print(f"Coherence: {payload['coherence']}")

    print("\nTop Constructor (slipstream_f1_top_constructor):")
    for row in mkts["top_constructor"][:6]:
        print(
            f"  {row['constructor']:16s} ({'/'.join(row['drivers'])}) "
            f"p={row['p_model']*100:5.2f}%  fair=${row['fair_odds']:5.2f}  "
            f"exp_pts={row['exp_pts']:5.2f}  oos_proven={row['oos_proven']}"
        )

    print("\nRace Winner (slipstream_f1_race_winner):")
    for row in mkts["race_winner"][:8]:
        print(
            f"  P{row['grid']:<2d} {row['driver']:20s} {row['constructor']:14s} "
            f"p={row['p_model']*100:5.2f}%  fair=${row['fair_odds']:6.2f}"
        )

    print(f"\nPole Position (stage={payload['pole_stage']}, closed={payload['pole_closed']}):")
    for row in mkts["pole"][:5]:
        print(
            f"  {row['driver']:20s} {row['constructor']:14s} "
            f"p={row['p_model']*100:5.2f}%  fair=${row['fair_odds']:6.2f}"
        )

    print("\nFeatured H2H (slipstream_f1_h2h):")
    for row in mkts["h2h"][:6]:
        print(
            f"  [{row['matchup_type']:10s}] {row['driver_a']:18s} vs {row['driver_b']:18s} "
            f"{row['p_a']*100:5.2f}% / {row['p_b']*100:5.2f}%"
        )

    if args.upload_r2:
        ok, msg = upload_weekend_forecast_r2(
            local_path=out_path,
            bucket=R2_BUCKET,
            object_key=R2_WEEKEND_KEY,
        )
        status = "OK" if ok else "FAIL"
        print(f"\n[r2:{status}] {R2_BUCKET}/{R2_WEEKEND_KEY}: {msg}", flush=True)
        if not ok:
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
