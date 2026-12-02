"""A1 interface: frozen, deterministic representation with representation evidence."""
from __future__ import annotations

import hashlib
import warnings

import numpy as np

SPEC_VERSION = "seg6-stats-v1"


def extract(signals: dict[str, np.ndarray], sensors: list[str], segments: int = 6):
    cols, names = [], []
    for s in sensors:
        x = signals[s].astype(np.float64)
        n, T = x.shape
        seg = x.reshape(n, segments, T // segments).mean(axis=2)
        t = np.linspace(-1.0, 1.0, T)
        slope = (x - x.mean(1, keepdims=True)) @ t / (t @ t)
        feats = [seg, x.std(1)[:, None], x.min(1)[:, None], x.max(1)[:, None], slope[:, None]]
        cols.append(np.hstack(feats))
        names += [f"{s}:seg{i}" for i in range(segments)] + [f"{s}:{k}" for k in ("std", "min", "max", "slope")]
    return np.hstack(cols), names


def representation_evidence(F: np.ndarray, names: list[str], sensors: list[str], segments: int) -> dict:
    """A1 record consumed downstream: what the representation is and how it was made."""
    return {
        "interface": "A1.RepresentationEvidence",
        "spec_version": SPEC_VERSION,
        "sensors": sensors,
        "segments": segments,
        "dim": int(F.shape[1]),
        "n": int(F.shape[0]),
        "feature_names_sha256": hashlib.sha256("|".join(names).encode()).hexdigest(),
        "nan_fraction": float(np.isnan(F).mean()),
    }


def sensor_columns(names: list[str], sensor: str) -> np.ndarray:
    return np.array([n.split(":")[0] == sensor for n in names])


# --- A1 interface: collapse diagnostics (A1 conventions: row-l2-normalized rows, erank from
# singular values, sample std with ddof=1, lower-middle median) ---------------------------------
def standardize(F: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    Z = (np.where(np.isfinite(F), F, np.nan) - mu) / sd
    return np.nan_to_num(Z, nan=0.0)  # missing values sit at the training mean


def collapse_diagnostics(F: np.ndarray, mu: np.ndarray, sd: np.ndarray, ref_std: np.ndarray | None = None) -> dict:
    Z = standardize(F, mu, sd)
    Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
    s = np.linalg.svd(Z, compute_uv=False)
    p = s / s.sum()
    p = p[p > 0]
    erank = float(np.exp(-(p * np.log(p)).sum()))
    std = np.sort(Z.std(axis=0, ddof=1))
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns -> std 0 (dead)
        raw_std = np.nanstd(np.where(np.isfinite(F), F, np.nan), axis=0)
    raw_std = np.where(np.isfinite(raw_std), raw_std, 0.0)
    ref = raw_std if ref_std is None else ref_std
    live = ref > 0
    dead = int(((raw_std < 1e-3 * ref) & live).sum())
    return {"erank": erank, "std_min": float(std[0]), "std_median": float(std[(len(std) - 1) // 2]),
            "std_max": float(std[-1]), "dead_dims": dead, "constant_in_reference": int((~live).sum()),
            "dim": int(F.shape[1])}
