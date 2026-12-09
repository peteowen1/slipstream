"""Repository-relative paths for slipstream."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
MARKETS = DATA / "markets"
MODELS = ROOT / "models"
DOCS = ROOT / "docs"


def ensure_dirs() -> None:
    for d in (DATA, RAW, PROCESSED, MARKETS, MODELS):
        d.mkdir(parents=True, exist_ok=True)
