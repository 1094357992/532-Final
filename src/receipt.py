"""Course schema 1.0 receipt (utilities/verification/schema.py) for the final project.

The detailed per-run audit (audit.json) and per-decision trace (trace.jsonl.gz) stay as
hash-pinned artifacts; this module projects them onto the shared vocabulary
observation -> claim -> obligation -> checker -> warrant -> action gate -> receipt, so
`python -m utilities.verification.validate --strict experiments/receipt.json` can check it.
"""
from __future__ import annotations

import platform
from collections import defaultdict

import numpy as np
import scipy
import sklearn

from .data import MODALITY, TARGETS, sha256_file
from .gate import OBLIGATIONS, TIER, UNWARRANTED

STAMP = "2026-11-06T00:00:00Z"  # data-access date; fixed so receipts replay bit-identically
KIND = {"O1_integrity": "deterministic", "O2_physics": "statistical", "O3_confidence": "statistical",
        "O4_causal_signature": "statistical", "O5_conformal_singleton": "statistical"}
DESC = {"O1_integrity": "C1: every channel used passes non-finite/range/flatline/jump tests",
        "O2_physics": "C2: all cross-modal balance relations within training residual bounds",
        "O3_confidence": "A2: calibrated confidence >= tier threshold",
        "O4_causal_signature": "A3: causal-signature interval matches the claimed grade",
        "O5_conformal_singleton": "A2: split-conformal set equals the claimed grade"}


def _f(x, d=4):
    return float(round(float(x), d))


def _family(cond: str) -> str:
    return cond.split(":")[0]


def build_course_receipt(audit: dict, trace: list[dict], cfg: dict, root, audit_path) -> dict:
    rel = lambda p: str(p.relative_to(root))  # noqa: E731
    trace_art = audit["artifacts"]["trace"]
    obs, claims, obls, checks, warrants, gates = [], [], [], [], [], []

    def add_claim(cid, ctype, statement, evidence, tier, checkers, outcome=None, reason=None,
                  confidence=None, warrant=None):
        """checkers: list of (checker_id, kind, passed, message, scope)."""
        claims.append({"claim_id": cid, "claim_type": ctype, "statement": statement, "confidence": confidence,
                       "evidence_ids": evidence, "risk_tier": tier})
        met = True
        for chk_id, kind, passed, msg, scope in checkers:
            obls.append({"obligation_id": f"obl:{cid}:{chk_id}", "claim_id": cid, "checker_id": chk_id,
                         "description": scope, "required": True})
            if not any(c["checker_id"] == chk_id for c in checks):
                checks.append({"checker_id": chk_id, "checker_kind": kind, "passed": bool(passed), "message": msg,
                               "scope": scope, "input_contract": {}, "unavailable": False})
            met = met and bool(next(c for c in checks if c["checker_id"] == chk_id)["passed"])
        out = outcome or ("act" if met else "defer")
        assert not (out == "act" and not met)
        gates.append({"claim_id": cid, "risk_tier": tier, "outcome": out,
                      "reason": reason or ("All required obligations satisfied" if met else "Required check failed"),
                      "obligations_met": met, "fail_closed": True})
        if warrant:
            warrants.append({"claim_id": cid, **warrant})

    # ---------------- observations ----------------
    groups = defaultdict(list)
    for s, m in MODALITY.items():
        groups[m].append(s)
    manifest = audit["data"]["manifest_sha256"]
    for m, sens in sorted(groups.items()):
        obs.append({"source": f"uci447:{m}", "modality": m, "timestamp": STAMP,
                    "payload_ref": ", ".join(f"data/raw/{s}.txt" for s in sens),
                    "provenance": {"dataset": audit["data"]["dataset"], "manifest_sha256": manifest,
                                   "sensors": sens}})
    obs.append({"source": "uci447:labels", "modality": "condition-labels", "timestamp": STAMP,
                "payload_ref": "data/raw/profile.txt", "provenance": {"manifest_sha256": manifest}})
    sensor_sources = [o["source"] for o in obs if o["modality"] != "condition-labels"]
    obs.append({"source": "decision-trace", "modality": "derived", "timestamp": STAMP,
                "payload_ref": trace_art["path"],
                "provenance": {"sha256": trace_art["sha256"], "records": trace_art["records"]}})
    obs.append({"source": "audit", "modality": "derived", "timestamp": STAMP, "payload_ref": rel(audit_path),
                "provenance": {"sha256": sha256_file(audit_path)}})
    families = sorted({_family(c) for res in audit["results"].values() for c in res})
    for fam in families:
        obs.append({"source": f"eval:{fam}", "modality": "derived", "timestamp": STAMP,
                    "payload_ref": f"{rel(audit_path)}#/results/*/{fam}*",
                    "provenance": {"partitions": audit["data"]["partitions"]}})

    tags = list(audit["results"])
    kinds = sorted({t.split("/")[0] for t in tags})

    # ---------------- A1: representation evidence ----------------
    a1 = [audit["interfaces"][t]["A1"] for t in tags]
    er = [r["collapse_diagnostics"]["erank"] for r in a1]
    dd = [r["collapse_diagnostics"]["dead_dims"] for r in a1]
    passed = all(r["checker"]["passed"] for r in a1)
    add_claim("a1-representation", "representation",
              f"{a1[0]['artifact_id']}: {a1[0]['dim']}-d frozen features; train effective rank "
              f"{min(er):.1f}-{max(er):.1f} over {len(tags)} runs (floor {a1[0]['checker']['erank_floor']}), "
              f"{max(dd)} dead dims", sensor_sources, "low",
              [("a1-collapse-train", "statistical", passed,
                f"erank {min(er):.2f}-{max(er):.2f} >= floor and dead dims = 0" if passed else "collapse detected",
                "A1 collapse diagnostics on train features")],
              warrant={"supports": a1[0]["supported_claim"], "excludes": "learned or pretrained encoders; other rigs",
                       "calibration": None, "assumptions": a1[0]["bounded_conditions"]})

    # ---------------- A2: calibrated evidence per component and model ----------------
    alpha = audit["policy"]["alpha"]
    for k in kinds:
        for comp in TARGETS:
            recs = [audit["interfaces"][t]["A2"][comp] for t in tags if t.startswith(k)]
            ece, nll = np.mean([r["ece"] for r in recs]), np.mean([r["nll"] for r in recs])
            cov, size = np.mean([r["cal_coverage"] for r in recs]), np.mean([r["mean_set_size"] for r in recs])
            cov_ok, ece_ok = cov >= 1 - alpha - 0.02, ece <= 0.10
            cid = f"a2-calibration-{k}-{comp}"
            add_claim(cid, "calibration",
                      f"{k}, {comp}, {len(recs)} seeds, calibration split: ECE(B=15) {ece:.3f}, NLL {nll:.3f}, "
                      f"conformal coverage {cov:.3f} (target {1 - alpha:.2f}), mean set size {size:.2f}",
                      sensor_sources, "medium",
                      [(f"{cid}:coverage", "statistical", cov_ok, f"coverage {cov:.3f} vs target {1 - alpha:.2f}",
                        "A2 split-conformal coverage on the calibration partition"),
                       (f"{cid}:ece", "statistical", ece_ok, f"ECE {ece:.3f} vs bound 0.10",
                        "A2 calibration bound before confidence may gate actions")],
                      outcome=None if (cov_ok and ece_ok) else "request_evidence",
                      warrant={"supports": "calibration of this component model on stable UCI-447 cycles",
                               "excludes": "unstable cycles, unseen severities, other rigs",
                               "calibration": _f(ece), "assumptions": ["exchangeable calibration and test cycles"]})

    # ---------------- A3: typed causal claims ----------------
    a3_ids = sorted(audit["interfaces"][tags[0]]["A3"])
    for cid3 in a3_ids:
        recs = [audit["interfaces"][t]["A3"][cid3] for t in tags]
        sup = [r["support"] for r in recs]
        ok = all(r["status"] == "SUPPORTED" for r in recs)
        r0 = recs[0]
        direction = "higher" if r0["sign"] > 0 else "lower"
        add_claim(cid3, "interventional",
                  f"Setting a higher {r0['cause']} condition grade (designed intervention on the rig) yields "
                  f"{direction} {r0['effect']}; stratified sign agreement {min(sup):.2f}-{max(sup):.2f} "
                  f"over {len(recs)} runs",
                  sensor_sources + ["uci447:labels"], "high",
                  [(f"{cid3}:strata", "statistical", ok, f"support {min(sup):.2f}-{max(sup):.2f}; {r0['falsifier']}",
                    "A3 falsifier: within-stratum sign agreement >= 0.9 with other components held fixed")],
                  warrant={"supports": f"{r0['mechanism']} ({r0['scope']})",
                           "excludes": "magnitudes outside trained grades; field machines",
                           "calibration": None, "assumptions": ["other components fixed within strata"]})
    add_claim("a3-accumulator-signature", "deferred",
              "No causal signature for accumulator pressure is identified from the available channels; "
              "critical accumulator claims therefore cannot satisfy O4 and are never admitted",
              sensor_sources + ["uci447:labels"], "critical",
              [("a3-accumulator:identified", "statistical", False,
                "no candidate channel passed the stratified sign test (not yet searched systematically)",
                "A3 identification of an accumulator signature")],
              outcome="defer", reason="Non-identified causal signature: fail closed")

    # ---------------- policy / gate results per evaluation family ----------------
    inv = audit["invariant"]
    inj = audit["claim_injection"]
    inv_ok = inv["violations"] == 0
    checks_common = [("trace-invariant", "deterministic", inv_ok,
                      f"{inv['violations']} admitted claims lack a PASS obligation over {inv['checked_records']} records",
                      "No action without an executed PASS on every obligation of its tier"),
                     ("trace-hash", "deterministic", sha256_file(root / trace_art["path"]) == trace_art["sha256"],
                      f"trace sha256 {trace_art['sha256'][:16]}", "Metrics derive from the hash-pinned trace")]
    for k in kinds:
        for fam in families:
            vals = defaultdict(list)
            det = defaultdict(list)
            for t in tags:
                if not t.startswith(k):
                    continue
                for c, v in audit["results"][t].items():
                    if _family(c) != fam:
                        continue
                    for var in ("B0_always_act", "B2_conformal", "G_full", "G_full_repair"):
                        vals[var].append((v["variants"][var]["false_admission_rate"], v["variants"][var]["coverage"]))
                    for key in ("C1_any", "C2_any", "A1_passed", "A1_dead_dims"):
                        det[key].append(v["detection"][key])
            if not vals:
                continue
            m = {var: np.mean(x, axis=0) for var, x in vals.items()}
            d = {key: float(np.mean(x)) for key, x in det.items()}
            cid = f"policy-{k}-{fam}"
            stmt = (f"{k}, {fam} ({len(vals['G_full'])} runs): FAR/coverage B0 {100 * m['B0_always_act'][0]:.1f}%/"
                    f"{100 * m['B0_always_act'][1]:.1f}%, B2 {100 * m['B2_conformal'][0]:.1f}%/"
                    f"{100 * m['B2_conformal'][1]:.1f}%, G {100 * m['G_full'][0]:.1f}%/{100 * m['G_full'][1]:.1f}%, "
                    f"G+repair {100 * m['G_full_repair'][0]:.1f}%/{100 * m['G_full_repair'][1]:.1f}%")
            add_claim(cid, "statistical", stmt, [f"eval:{fam}", "decision-trace"], "high", checks_common,
                      warrant={"supports": f"policy behaviour under '{fam}' on UCI-447 test blocks",
                               "excludes": "; ".join(UNWARRANTED), "calibration": None,
                               "assumptions": ["blocked split", "train-fit checker thresholds"]})
            if fam != "clean":
                # Failure injection record: detected anomaly -> failed checker -> non-act gate.
                fid = f"failure-{k}-{fam}"
                fchecks = [
                    (f"{fid}:C1", "deterministic", d["C1_any"] < 0.01, f"C1 flagged {100 * d['C1_any']:.1f}% of cycles",
                     "C1 per-channel integrity on injected evidence"),
                    (f"{fid}:C2", "statistical", d["C2_any"] < 0.01, f"C2 flagged {100 * d['C2_any']:.1f}% of cycles",
                     "C2 cross-modal physics on injected evidence"),
                    (f"{fid}:A1", "statistical", d["A1_passed"] >= 0.999,
                     f"A1 batch collapse check passed in {100 * d['A1_passed']:.0f}% of runs; "
                     f"mean dead dims {d['A1_dead_dims']:.1f}", "A1 collapse diagnostics on injected evidence")]
                detected = any(not c[2] for c in fchecks)
                outcome = "repair" if fam in ("dropout", "stuck", "offset", "gain", "spike") else "hand_off"
                add_claim(fid, "protocol",
                          f"Evidence under the '{fam}' condition is fit to act on without checks "
                          f"(ungated FAR would be {100 * m['B0_always_act'][0]:.1f}%)",
                          [f"eval:{fam}"], "high", fchecks,
                          outcome=None if not detected else outcome,
                          reason=(f"Detected by checkers; G FAR {100 * m['G_full'][0]:.1f}%, "
                                  f"G+repair FAR {100 * m['G_full_repair'][0]:.1f}%") if detected else
                          "No checker detected this condition")

    # ---------------- invariant and fabricated-claim rejection ----------------
    add_claim("invariant-no-unverified-admission", "protocol",
              f"No component-condition claim was admitted without an executed PASS on every obligation of its tier "
              f"({inv['checked_records']} decision records)", ["decision-trace"], "critical", checks_common)
    add_claim("claim-injection-rejected", "protocol",
              f"All {inj['cases']} fabricated or unwarranted claims were rejected by the gate", ["audit"], "critical",
              [("claim-injection", "deterministic", inj["admitted"] == 0,
                f"{inj['admitted']}/{inj['cases']} admitted: {inj['per_case_admitted']}",
                "Gate rejects unknown types, missing provenance, interpolated grades, missing obligations")])

    # ---------------- exemplar decisions in full course form ----------------
    first = tags[0]
    seen = set()
    for rec in trace:
        if not rec["id"].startswith(first + ":"):
            continue
        key = (rec["decision"], "repair" in rec and rec["repair"]["decision"] == "act")
        if key in seen:
            continue
        seen.add(key)
        for d, suffix in ((rec, ""), (rec.get("repair"), ":repaired")):
            if not d:
                continue
            cid = f"decision:{rec['id']}{suffix}"
            tier = d["tier"]
            add_claim(cid, "statistical",
                      f"{rec['cond']} cycle {rec['cycle']}: {rec['component']} grade {d['claim']} "
                      f"(conformal set {d['set']}; licenses {d.get('action') or 'nothing'})"
                      + (f"; re-derived without {d['dropped']}" if suffix else ""),
                      sensor_sources + [f"eval:{_family(rec['cond'])}"], tier,
                      [(f"{cid}:{o}", KIND[o], d["obligations"][o] == "PASS",
                        f"{o} = {d['obligations'][o]}", DESC[o]) for o in (d.get("required") or OBLIGATIONS[tier])],
                      outcome=d["decision"], reason=f"route={d['decision']}", confidence=_f(d["conf"]))
        if len(seen) >= 6:
            break

    failures = ([f"{m} on {', '.join(cfg['injection']['sensors'])} (all test cycles)" for m in cfg["injection"]["modes"]]
                + [f"adversarial C1-passing bias on {s}" for s in cfg["injection"].get("adversarial_sensors", [])]
                + [f"fabricated claim: {c}" for c in inj["per_case_admitted"]])
    env = (f"{platform.system()} {platform.machine()}, Python {platform.python_version()}, numpy {np.__version__}, "
           f"scikit-learn {sklearn.__version__}, device cpu, 1 thread")
    return {
        "run_id": f"project-{cfg['run_id']}-{manifest[:8]}",
        "assignment": "project",
        "environment": env,
        "observations": obs, "claims": claims, "obligations": obls, "checker_results": checks,
        "warrants": warrants, "action_gates": gates,
        "versions": {"schema": "1.0", "python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
                     "dataset_manifest_sha256": manifest, "code_sha256": audit["code_sha256"],
                     "config": audit["config"]["path"], "config_sha256": audit["config"]["sha256"],
                     "trace_sha256": trace_art["sha256"], "audit_sha256": sha256_file(audit_path)},
        "failures_injected": failures,
        "outcome": "defer" if any(g["outcome"] != "act" for g in gates) else "act",
    }
