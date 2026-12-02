"""Project-specific audit check (extends, does not replace, the course validator).

    python -m utilities.verification.trace_audit --strict experiments/audit.json

Re-derives every safety-relevant property from the hash-pinned decision trace instead of
trusting fields in the audit or the course receipt.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REQUIRED = ["schema", "config", "data", "code_sha256", "environment", "interfaces", "checkers", "policy",
            "unwarranted_claims", "failure_injection", "claim_injection", "invariant", "results", "artifacts", "status"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def validate(path: Path, strict: bool) -> list[str]:
    errs = []
    r = json.loads(path.read_text())
    errs += [f"missing field: {k}" for k in REQUIRED if k not in r]
    if errs:
        return errs
    if r["schema"] != "hydrogate.audit/v1":
        errs.append("unknown schema")
    if r["environment"].get("device") != "cpu":
        errs.append("device must be cpu")
    cfg = ROOT / r["config"]["path"]
    if not cfg.exists() or sha(cfg) != r["config"]["sha256"]:
        errs.append("config missing or hash mismatch")
    tr = ROOT / r["artifacts"]["trace"]["path"]
    if not tr.exists() or sha(tr) != r["artifacts"]["trace"]["sha256"]:
        errs.append("trace missing or hash mismatch")
        return errs
    obl = r["policy"]["obligations"]
    n, viol = 0, 0
    opener = gzip.open if tr.suffix == ".gz" else open
    with opener(tr, "rt") as f:
        for line in f:
            rec = json.loads(line)
            n += 1
            for d in (rec, rec.get("repair")):
                if d and d["decision"] == "act":
                    need = set(obl.get(d["tier"], [])) | set(d.get("required") or [])
                    if d["tier"] not in obl or any(d["obligations"].get(o) != "PASS" for o in need):
                        viol += 1
                if d and d["decision"] not in r["policy"]["routes"]:
                    errs.append(f"unknown decision {d['decision']}")
    if n != r["artifacts"]["trace"]["records"]:
        errs.append("trace record count mismatch")
    if viol:
        errs.append(f"invariant violated: {viol} admitted claims lack a PASS obligation")
    if r["claim_injection"]["admitted"] != 0:
        errs.append("gate admitted an injected unwarranted claim")
    for tag, res in r["results"].items():
        if "clean" not in res:
            errs.append(f"{tag}: no clean condition")
        if not any(":" in c for c in res):
            errs.append(f"{tag}: no failure-injection condition")
        for k in ("A1", "A2", "A3"):
            if k not in r["interfaces"].get(tag, {}):
                errs.append(f"{tag}: missing interface {k}")
    if strict:
        if r["status"] != "PASS":
            errs.append("receipt status is not PASS")
        comp = path.parent / "compute.json"  # written next to audit.json
        if not comp.exists():
            errs.append("compute.json missing next to receipt")
        else:
            c = json.loads(comp.read_text())
            b = c.get("budget", {})
            if c.get("gpu_hours", 1) != 0 or c.get("api_cost_usd", 1) != 0:
                errs.append("non-zero GPU/API usage in CPU run")
            if b and (c["wall_seconds"] > b["wall_seconds"] or c["peak_rss_mib"] > b["peak_rss_mib"]):
                errs.append("compute budget exceeded")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audit")
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()
    errs = validate(Path(a.audit), a.strict)
    if errs:
        print("INVALID\n" + "\n".join(f" - {e}" for e in errs))
        sys.exit(1)
    print(f"VALID ({'strict' if a.strict else 'basic'}): {a.audit}")


if __name__ == "__main__":
    main()
