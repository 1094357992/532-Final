"""Data access, integrity verification, cached loading, and blocked partitions.

Dataset: UCI #447 "Condition monitoring of hydraulic systems" (Helwig et al., 2015),
CC BY 4.0. 2205 sixty-second load cycles, 17 sensors at 1/10/100 Hz.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

SENSORS: dict[str, int] = {  # name -> sampling rate (Hz)
    "PS1": 100, "PS2": 100, "PS3": 100, "PS4": 100, "PS5": 100, "PS6": 100,
    "EPS1": 100, "FS1": 10, "FS2": 10,
    "TS1": 1, "TS2": 1, "TS3": 1, "TS4": 1, "VS1": 1, "CE": 1, "CP": 1, "SE": 1,
}
MODALITY: dict[str, str] = {
    **{f"PS{i}": "pressure" for i in range(1, 7)},
    "EPS1": "electrical", "FS1": "flow", "FS2": "flow",
    **{f"TS{i}": "thermal" for i in range(1, 5)},
    "VS1": "vibration", "CE": "virtual", "CP": "virtual", "SE": "virtual",
}
TARGETS: dict[str, list[int]] = {
    "cooler": [3, 20, 100],
    "valve": [73, 80, 90, 100],
    "pump": [0, 1, 2],
    "accumulator": [90, 100, 115, 130],
}
CYCLE_SECONDS = 60


class DataIntegrityError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def verify_manifest(raw_dir: Path, manifest_path: Path) -> dict:
    """Fail closed if any expected file is missing or its hash differs."""
    manifest = json.loads(Path(manifest_path).read_text())
    for name, expected in manifest["files"].items():
        p = Path(raw_dir) / name
        if not p.exists():
            raise DataIntegrityError(f"missing data file {p}")
        got = sha256_file(p)
        if got != expected:
            raise DataIntegrityError(f"hash mismatch for {name}: {got} != {expected}")
    return manifest


@dataclass
class Dataset:
    signals: dict[str, np.ndarray]          # sensor -> (n_cycles, samples) float32
    labels: pd.DataFrame                    # cooler, valve, pump, accumulator, stable
    provenance: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.labels)

    def subset(self, idx: np.ndarray) -> "Dataset":
        idx = np.asarray(idx)
        return Dataset({s: v[idx] for s, v in self.signals.items()},
                       self.labels.iloc[idx].reset_index(drop=True),
                       {**self.provenance, "subset_size": int(len(idx))})


BUNDLED_ARCHIVE = "data/condition_monitoring_of_hydraulic_systems.zip"


def ensure_raw(raw_dir: Path, manifest_path: Path, root: Path) -> None:
    """Offline setup: if data/raw is incomplete, unpack the bundled UCI archive.

    The archive's SHA-256 is checked against the manifest before anything is unpacked;
    per-file hashes are then checked by verify_manifest (fail closed)."""
    manifest = json.loads(Path(manifest_path).read_text())
    raw_dir = Path(raw_dir)
    if all((raw_dir / n).exists() for n in manifest["files"]):
        return
    archive = Path(root) / BUNDLED_ARCHIVE
    if not archive.exists():
        raise DataIntegrityError(f"data missing in {raw_dir} and no bundled archive at {archive}")
    if sha256_file(archive) != manifest["archive_sha256"]:
        raise DataIntegrityError("bundled archive SHA-256 mismatch; refusing to unpack")
    import zipfile
    raw_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for name in manifest["files"]:
            (raw_dir / name).write_bytes(z.read(name))


def load(cfg: dict, root: Path) -> Dataset:
    dcfg = cfg["data"]
    raw_dir = root / dcfg["raw_dir"]
    ensure_raw(raw_dir, root / dcfg["manifest"], root)
    manifest = verify_manifest(raw_dir, root / dcfg["manifest"])
    mhash = sha256_json(manifest)[:16]
    cache = root / dcfg["cache"] / f"signals_{mhash}.npz"
    if cache.exists():
        with np.load(cache) as z:
            signals = {s: z[s] for s in SENSORS}
    else:
        signals = {s: pd.read_csv(raw_dir / f"{s}.txt", sep="\t", header=None)
                   .to_numpy(np.float32) for s in SENSORS}
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **signals)
    labels = pd.read_csv(raw_dir / "profile.txt", sep="\t", header=None,
                         names=["cooler", "valve", "pump", "accumulator", "stable"])
    # Data invariant: every sensor has rate * 60 samples for every cycle.
    for s, rate in SENSORS.items():
        if signals[s].shape != (len(labels), rate * CYCLE_SECONDS):
            raise DataIntegrityError(f"{s} shape {signals[s].shape} violates rate contract")
    ds = Dataset(signals, labels, {"dataset": manifest["dataset"], "manifest_sha256": sha256_json(manifest)})
    stride = int(dcfg.get("subset", {}).get("stride", 1))
    if stride > 1:
        ds = ds.subset(np.arange(0, ds.n, stride))
    return ds


def blocked_split(n: int, labels: pd.DataFrame, cfg: dict, seed: int) -> dict[str, np.ndarray]:
    """Contiguous blocks of cycles are assigned to train/cal/test to avoid
    leakage between adjacent, near-identical cycles. Unstable cycles
    (stable flag = 1) form a separate natural-shift partition."""
    scfg = cfg["split"]
    rng = np.random.default_rng(seed)
    bs = int(scfg["block_size"])
    blocks = np.arange(n) // bs
    ub = np.unique(blocks)
    rng.shuffle(ub)
    fr = scfg["fractions"]
    n_tr = int(round(fr["train"] * len(ub)))
    n_ca = int(round(fr["cal"] * len(ub)))
    assign = {b: ("train" if i < n_tr else "cal" if i < n_tr + n_ca else "test") for i, b in enumerate(ub)}
    part = np.array([assign[b] for b in blocks])
    stable = labels["stable"].to_numpy() == 0
    out = {k: np.where((part == k) & stable)[0] for k in ("train", "cal", "test")}
    out["shift_unstable"] = np.where(~stable & (part == "test"))[0]
    hold = scfg.get("holdout_grade")  # e.g. {"valve": 73}: novel-severity partition
    if hold:
        (comp, grade), = hold.items()
        novel = labels[comp].to_numpy() == grade
        out["novel_severity"] = np.where(novel & stable & (part == "test"))[0]
        for k in ("train", "cal", "test"):
            out[k] = out[k][~novel[out[k]]]
    return out
