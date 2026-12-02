import copy
import shutil
from pathlib import Path

import pytest
import yaml

from src.pipeline import run
from utilities.verification.validate import validate_receipt

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not ((ROOT / "data/raw/profile.txt").exists()
                         or (ROOT / "data/condition_monitoring_of_hydraulic_systems.zip").exists()),
                    reason="dataset not available")
def test_replay_is_bit_identical_and_course_schema_valid():
    """Two runs of the same config produce identical traces, metrics, and course receipts,
    and the receipt passes the course validator in strict mode."""
    cfg_path = ROOT / "config/smoke.yaml"
    base = yaml.safe_load(cfg_path.read_text())
    base["data"]["subset"] = {"stride": 9}
    base["policy"]["repair"] = False
    base["injection"].update(modes=["dropout"], sensors=["TS1"])
    out = []
    try:
        for i in range(2):
            cfg = copy.deepcopy(base)
            cfg["outputs"]["dir"] = "experiments/_determinism"
            res = run(cfg, ROOT, cfg_path, "run")
            out.append((res["audit"]["artifacts"]["trace"]["sha256"], res["audit"]["results"], res["receipt"]))
    finally:
        shutil.rmtree(ROOT / "experiments/_determinism", ignore_errors=True)
    assert out[0] == out[1]
    receipt = out[0][2]
    assert receipt["assignment"] == "project"
    assert validate_receipt(receipt, strict=True) == []
