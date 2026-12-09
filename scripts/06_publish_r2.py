"""Step 6: Publish Slipstream F1 JSON feeds to Cloudflare R2 (`inthegame-data` under `f1/` prefix).

Uploads ONLY under the clean `f1/` prefix (never overwrites any other sport's objects):
  - `f1/f1_live_forecasts.json`  (2027 WDC & WCC forecasts vs Sportsbet AU & Kalshi)
  - `f1/f1_power_rankings.json`  (Constructor & Driver Kalman ratings + circuit affinities)
  - `f1/f1_weekend_forecast.json` (Optional, when `--include-weekend` is passed and file exists)

Auth uses `CLOUDFLARE_ACCOUNT_ID` + `CLOUDFLARE_R2_TOKEN` (falling back to `CLOUDFLARE_API_TOKEN`).
Never prints token values.
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

from slipstream.live import generate_live_2027_forecasts, generate_power_rankings_json
from slipstream.paths import PROCESSED

DEFAULT_BUCKET = "inthegame-data"
DEFAULT_PREFIX = "f1"
PUBLIC_R2_BASE = "https://pub-6b15c40f2aee412a8e668e6269bee347.r2.dev"


def _cf_creds() -> tuple[str, list[str]]:
    aid = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    tokens: list[str] = []
    for k in ("CLOUDFLARE_R2_TOKEN", "CLOUDFLARE_API_TOKEN"):
        v = os.environ.get(k, "").strip()
        if v and v not in tokens:
            tokens.append(v)
    return aid, tokens


def upload_json_to_r2(
    local_path: Path,
    object_key: str,
    bucket: str = DEFAULT_BUCKET,
    timeout: int = 30,
) -> tuple[bool, str]:
    """PUT a local JSON file to Cloudflare R2 via REST API."""
    if not local_path.exists():
        return False, f"missing local file: {local_path}"
    aid, tokens = _cf_creds()
    if not aid or not tokens:
        return False, "CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_R2_TOKEN not set in environment"

    key_clean = object_key.lstrip("/")
    if not key_clean.startswith(f"{DEFAULT_PREFIX}/"):
        return False, f"refusing to write outside '{DEFAULT_PREFIX}/' prefix: {key_clean}"

    url = f"https://api.cloudflare.com/client/v4/accounts/{aid}/r2/buckets/{bucket}/objects/{key_clean}"
    data = local_path.read_bytes()
    last_err = ""
    for tok in tokens:
        req = urllib.request.Request(
            url,
            data=data,
            method="PUT",
            headers={
                "Authorization": f"Bearer {tok}",
                "Content-Type": "application/json; charset=utf-8",
                "Cache-Control": "public, max-age=300",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if 200 <= resp.status < 300:
                    return True, f"HTTP {resp.status} ({len(data)/1024:.1f} KB) -> {PUBLIC_R2_BASE}/{key_clean}"
                last_err = f"unexpected HTTP {resp.status}"
        except urllib.error.HTTPError as e:
            last_err = f"HTTP {e.code} {e.read().decode('utf-8', 'replace')[:200]}"
            if e.code in (401, 403):
                continue
            break
        except Exception as e:
            last_err = str(e)
            break
    return False, last_err


def main() -> None:
    ap = argparse.ArgumentParser(description="Publish Slipstream F1 JSON feeds to Cloudflare R2")
    ap.add_argument("--bucket", type=str, default=DEFAULT_BUCKET)
    ap.add_argument("--refresh", action="store_true", help="Regenerate forecasts & power rankings before uploading")
    ap.add_argument("--include-weekend", action="store_true", help="Also upload f1_weekend_forecast.json if present")
    ap.add_argument("--dry-run", action="store_true", help="Generate JSON files but skip network upload")
    args = ap.parse_args()

    live_path = PROCESSED / "f1_live_forecasts.json"
    rank_path = PROCESSED / "f1_power_rankings.json"
    wknd_path = PROCESSED / "f1_weekend_forecast.json"

    if args.refresh or not live_path.exists():
        generate_live_2027_forecasts(n_sims=10_000, refresh_kalshi=True)
    if args.refresh or not rank_path.exists():
        generate_power_rankings_json(save=True)

    targets: list[tuple[Path, str]] = [
        (live_path, f"{DEFAULT_PREFIX}/f1_live_forecasts.json"),
        (rank_path, f"{DEFAULT_PREFIX}/f1_power_rankings.json"),
    ]
    if args.include_weekend and wknd_path.exists():
        targets.append((wknd_path, f"{DEFAULT_PREFIX}/f1_weekend_forecast.json"))

    if args.dry_run:
        for lp, key in targets:
            print(f"[dry-run] Would upload {lp} ({lp.stat().st_size/1024:.1f} KB) -> {args.bucket}/{key}")
        return

    all_ok = True
    for lp, key in targets:
        ok, msg = upload_json_to_r2(lp, key, bucket=args.bucket)
        status = "OK" if ok else "FAIL"
        print(f"[r2:{status}] {args.bucket}/{key}: {msg}", flush=True)
        if not ok:
            all_ok = False

    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
