"""Step 1: Ingest complete F1 history from F1DB (2008-2026) + optional OpenF1 weather/long-run pace (2023-2026)."""

import argparse

from slipstream.ingest_f1db import ingest_f1db
from slipstream.ingest_openf1 import ingest_openf1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-year", type=int, default=2008)
    ap.add_argument("--end-year", type=int, default=2026)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--with-openf1", action="store_true", help="Also fetch OpenF1 weather & long-run stint telemetry (2023-2026)")
    args = ap.parse_args()

    ingest_f1db(args.start_year, args.end_year, force=args.force)
    if args.with_openf1:
        ingest_openf1(max(2023, args.start_year), args.end_year, force=args.force)


if __name__ == "__main__":
    main()
