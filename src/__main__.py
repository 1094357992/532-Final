"""CLI: python -m src.run|src.evaluate --config <yaml> --device cpu
(also: python -m src {run,evaluate} --config <yaml> --device cpu)"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # deterministic, CPU-only

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import yaml  # noqa: E402

from .pipeline import run  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main(command=None, argv=None):
    ap = argparse.ArgumentParser(prog=f"python -m src.{command}" if command else "python -m src")
    if command is None:
        ap.add_argument("command", choices=["run", "evaluate"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default="cpu", choices=["cpu"])
    a = ap.parse_args(argv)
    command = command or a.command
    cfg_path = (ROOT / a.config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text())
    out = run(cfg, ROOT, cfg_path, command)
    a, r = out["audit"], out["receipt"]
    tag = next(iter(a["results"]))
    clean = a["results"][tag]["clean"]["variants"]
    print(json.dumps({"status": a["status"], "invariant_violations": a["invariant"]["violations"],
                      "claim_injection_admitted": a["claim_injection"]["admitted"],
                      "course_receipt": {"run_id": r["run_id"], "claims": len(r["claims"]),
                                         "gates": len(r["action_gates"]), "outcome": r["outcome"]},
                      "clean_G_full": clean["G_full"], "compute": out["compute"]}, indent=1))
    # Latest run is mirrored to experiments/ for the course reproduction gate.
    exp = ROOT / "experiments"
    exp.mkdir(exist_ok=True)
    (exp / "receipt.json").write_text(json.dumps(r, indent=1, sort_keys=True))
    (exp / "audit.json").write_text(json.dumps(a, indent=1, sort_keys=True))
    (exp / "compute.json").write_text(json.dumps(out["compute"], indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
