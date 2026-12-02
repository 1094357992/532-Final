import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.checkers import IntegrityChecker, PhysicsChecker
from src.data import SENSORS, DataIntegrityError, blocked_split, load, verify_manifest
from src.inject import inject

ROOT = Path(__file__).resolve().parents[1]
HAVE_DATA = (ROOT / "data/raw/profile.txt").exists()


def synthetic(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return {s: (rng.normal(10, 1, (n, 1)) + rng.normal(0, 0.5, (n, r * 60))).astype(np.float32)
            for s, r in SENSORS.items()}


def test_integrity_flags_dropout_stuck_range():
    sig = synthetic()
    c1 = IntegrityChecker({}).fit(sig)
    assert c1.check(sig).mean() < 0.01
    scale = {s: 1.0 for s in SENSORS}
    rng = np.random.default_rng(0)
    j = list(SENSORS).index("TS1")
    for mode, params in [("dropout", {}), ("stuck", {}), ("offset", {"offset_sd": 50})]:
        bad = c1.check(inject(sig, mode, "TS1", scale, rng, params))
        assert bad[:, j].all(), mode


def test_blocked_split_disjoint_and_contiguous():
    labels = pd.DataFrame({"stable": np.zeros(300, int)})
    cfg = {"split": {"block_size": 30, "fractions": {"train": 0.6, "cal": 0.2, "test": 0.2}}}
    p = blocked_split(300, labels, cfg, seed=1)
    allidx = np.concatenate([p["train"], p["cal"], p["test"]])
    assert len(set(allidx)) == len(allidx) == 300
    for k in ("train", "cal", "test"):
        blocks = set(p[k] // 30)
        for other in {"train", "cal", "test"} - {k}:
            assert not blocks & set(p[other] // 30)


@pytest.mark.skipif(not HAVE_DATA, reason="dataset not fetched")
def test_manifest_fails_closed_on_tamper(tmp_path):
    raw = tmp_path / "raw"
    shutil.copytree(ROOT / "data/raw", raw, symlinks=False,
                    ignore=shutil.ignore_patterns("PS*", "EPS1*", "FS*"))
    m = json.loads((ROOT / "data/manifest.json").read_text())
    m["files"] = {k: v for k, v in m["files"].items() if (raw / k).exists()}
    (tmp_path / "m.json").write_text(json.dumps(m))
    verify_manifest(raw, tmp_path / "m.json")
    with open(raw / "TS1.txt", "a") as f:
        f.write("0\n")
    with pytest.raises(DataIntegrityError):
        verify_manifest(raw, tmp_path / "m.json")


@pytest.mark.skipif(not HAVE_DATA, reason="dataset not fetched")
def test_physics_checker_detects_and_localizes_offset():
    cfg = yaml.safe_load((ROOT / "config/smoke.yaml").read_text())
    ds = load(cfg, ROOT)
    p = blocked_split(ds.n, ds.labels, cfg, 532)
    tr, te = ds.subset(p["train"]), ds.subset(p["test"])
    c2 = PhysicsChecker(cfg["checkers"]["physics"]).fit(tr.signals)
    fail, _, _ = c2.check(te.signals)
    assert fail.any(1).mean() < 0.05                     # clean false-alarm rate
    sd = {s: float(tr.signals[s].mean(1).std()) for s in SENSORS}
    bad = inject(te.signals, "offset", "TS1", sd, np.random.default_rng(0), {"offset_sd": 3.0})
    fail, _, impl = c2.check(bad)
    assert fail.any(1).mean() > 0.95
    assert np.mean(["TS1" in s for s in impl]) > 0.9      # localization
