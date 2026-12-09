"""Step 2: Archive historical & live F1 market odds from Polymarket CLOB + Kalshi."""

import argparse
import pandas as pd

from slipstream.ingest_markets import (
    fetch_kalshi_f1_candlesticks,
    fetch_kalshi_f1_derivatives,
    fetch_kalshi_f1_markets,
    ingest_polymarket_f1,
    ingest_polymarket_h2h,
)
from slipstream.paths import RAW


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    races_df = pd.read_parquet(RAW / "f1_races.parquet")
    pm_df = ingest_polymarket_f1(races_df, force=args.force)
    pm_h2h = ingest_polymarket_h2h(races_df, force=args.force)
    km_live = fetch_kalshi_f1_markets()
    km_hist = fetch_kalshi_f1_candlesticks(races_df, force=args.force)
    km_deriv = fetch_kalshi_f1_derivatives(races_df, force=args.force)
    print(
        f"Done: polymarket={len(pm_df)}, pm_h2h={len(pm_h2h)}, "
        f"kalshi_live={len(km_live)}, kalshi_hist={len(km_hist)}, kalshi_deriv={len(km_deriv)}"
    )


if __name__ == "__main__":
    main()
