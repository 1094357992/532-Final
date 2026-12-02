"""Optional setup. The repository already bundles the UCI #447 archive under data/,
and `run`/`evaluate` unpack it automatically (no network). This script does the same
explicitly, and downloads the archive only if the bundled copy is absent.
Usage: python scripts/fetch_data.py
"""
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "data/manifest.json").read_text())


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    archive = ROOT / "data/condition_monitoring_of_hydraulic_systems.zip"
    if not archive.exists():
        archive = ROOT / "data/download/hydraulic.zip"
        archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        print("downloading", MANIFEST["source_url"])
        urllib.request.urlretrieve(MANIFEST["source_url"], archive)
    if sha256(archive) != MANIFEST["archive_sha256"]:
        sys.exit("archive SHA-256 mismatch; refusing to unpack")
    raw = ROOT / "data/raw"
    if raw.is_symlink():
        raw.unlink()
    raw.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for name in MANIFEST["files"]:
            (raw / name).write_bytes(z.read(name))
    bad = [n for n, h in MANIFEST["files"].items() if sha256(raw / n) != h]
    if bad:
        sys.exit(f"file hash mismatch: {bad}")
    print(f"OK: {len(MANIFEST['files'])} files verified in {raw}")


if __name__ == "__main__":
    main()
