"""Check ablation over every combination of C1, C2 and A3, recomputed from the decision trace.

Usage: python scripts/ablate_checks.py [experiments/cpu]

Every trace record stores the PASS/FAIL result of every obligation, so a gate that keeps
only some checks is re-applied exactly: a claim acts iff every required obligation that is
kept returned PASS (fail-closed: NOT_IMPLEMENTED or ERROR is not PASS). Repair needs both
C1 (to name the sensor) and C2 (the repair guard), so repair rows exist only when both are kept.

Shares (false admission, coverage, wrong claims, unnecessary deferral; % of claims) are computed
per run (model/seed x injected condition), averaged over the runs of a fault family, and then over
the seven held-out families with equal weight, the same way as summary.json, so the rows for the
full gate, single-check ablations and B2 reproduce the main evaluation. Miss rate (FA / wrong) and
false-alarm rate (UD / correct) are ratios of those averaged shares. Writes check_ablation.json next to the trace.
"""
from __future__ import annotations

import gzip
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("experiments/cpu")
CHECKS = {"C1": "O1_integrity", "C2": "O2_physics", "A3": "O4_causal_signature"}
HELD = ["dropout", "stuck", "gain", "time_shift", "drift", "two", "adv_offset"]

POLICIES = []
for keep in itertools.product([True, False], repeat=3):
    kept = tuple(c for c, k in zip(CHECKS, keep) if k)
    POLICIES.append(("+".join(kept) or "none", kept, False))
POLICIES.insert(0, ("C1+C2+A3+R", ("C1", "C2", "A3"), True))
POLICIES.insert(1, ("C1+C2+R", ("C1", "C2"), True))


def passes(obl, req, removed):
    return all(obl[q] == "PASS" for q in req if q not in removed)


# counts[model][policy][(seed, cond)] = [n, acted, wrong_acted, wrong, correct_blocked]
counts = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0, 0])))
with gzip.open(RUN / "trace.jsonl.gz", "rt", encoding="utf-8") as fh:
    for line in fh:
        r = json.loads(line)
        model, rest = r["id"].split("/", 1)
        run = (rest.split(":", 1)[0], r["cond"])
        obl, req, truth = r["obligations"], r["required"], r["truth"]
        for name, kept, repair in POLICIES:
            removed = {CHECKS[c] for c in CHECKS if c not in kept}
            claim, act = r["claim"], passes(obl, req, removed)
            if not act and repair and r["decision"] == "repair":
                rp = r["repair"]
                claim, act = rp["claim"], passes(rp["obligations"], rp["required"], removed)
            ok = claim == truth
            c = counts[model][name][run]
            c[0] += 1
            c[1] += act
            c[2] += act and not ok
            c[3] += not ok
            c[4] += (not act) and ok


def rate(num, den):
    return 100.0 * num / den if den else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


out = {}
for model, pols in counts.items():
    out[model] = {}
    for name, runs in pols.items():
        fams = defaultdict(list)
        for (seed, cond), (n, a, wa, w, cb) in runs.items():
            fams[cond.split(":")[0]].append({
                "false_admission": rate(wa, n), "coverage": rate(a, n),
                "wrong": rate(w, n), "unnecessary_deferral": rate(cb, n)})
        per_fam = {f: {k: mean([x[k] for x in xs]) for k in xs[0]} for f, xs in fams.items()}
        held = {k: mean([per_fam[f][k] for f in HELD]) for k in per_fam["clean"]}
        for d in list(per_fam.values()) + [held]:
            # ratios of the averaged shares, so they agree with the confusion-matrix cells
            d["miss_rate"] = 100.0 * d["false_admission"] / d["wrong"] if d["wrong"] else None
            d["false_alarm_rate"] = (100.0 * d["unnecessary_deferral"] / (100.0 - d["wrong"])
                                     if d["wrong"] < 100 else None)
        out[model][name] = {"families": per_fam, "held_out": held}
(RUN / "check_ablation.json").write_text(json.dumps(out, indent=1))

for model in out:
    print(model)
    for name, _, _ in POLICIES:
        c, h = out[model][name]["families"]["clean"], out[model][name]["held_out"]
        print(f"  {name:12s} clean FA {c['false_admission']:4.1f} cov {c['coverage']:5.1f} | held FA "
              f"{h['false_admission']:5.1f} cov {h['coverage']:5.1f} miss {h['miss_rate']:5.1f} "
              f"false-alarm {h['false_alarm_rate']:5.1f}")
