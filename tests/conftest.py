"""Unpack the bundled, hash-checked dataset before test collection so that every
data-dependent test runs on a clean checkout (no network)."""
from pathlib import Path

from src.data import ensure_raw

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / "data/condition_monitoring_of_hydraulic_systems.zip").exists():
    ensure_raw(ROOT / "data/raw", ROOT / "data/manifest.json", ROOT)
