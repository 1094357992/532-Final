"""TP / TN / FP / FN for every baseline and HydroGate, recomputed from the decision trace.

Usage: python scripts/confusion_matrix.py [experiments/cpu]

The gate is scored as a detector of wrong claims; "positive" means the claim is blocked
(not acted on). TP = wrong claim blocked, TN = correct claim acted on, FP = correct claim
blocked (false alarm), FN = wrong claim acted on (false admission).

Policies are re-applied exactly from the obligation results stored in each trace record:
  B0 always act; B1 confidence >= tier threshold (O3); B1-SGR selective-guaranteed-risk
  threshold; B2 = B1 + singleton conformal set at high/critical (O5); B3 = B2 + anomaly
  p-value > 0.05; G = full gate without repair; G+R = HydroGate (the trace's own decision,
  using the repaired claim when repair acted).

Counts are pooled over runs (absolute numbers only). Shares (% of all claims) are averaged per
run and then per fault family, as in summary.json, so the FN share equals the false-admission
rate and the FP share the unnecessary-deferral rate. TPR, FNR (miss rate), TNR, FPR (false-alarm
rate) and precision are ratios of those averaged shares. Writes confusion_matrix.json next to the trace.
"""
from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("experiments/cpu")
HELD = ["dropout", "stuck", "gain", "time_shift", "drift", "two", "adv_offset"]
GROUPS = {"clean": ["clean"], "held_out": HELD}
ORDER = ["B0", "B1", "B1-SGR", "B2", "B3", "G", "G+R"]
CELLS = ["TP", "TN", "FP", "FN"]


def decisions(r):
    o, tier = r["obligations"], r["tier"]
    b1 = o["O3_confidence"] == "PASS"
    b2 = b1 and (tier == "medium" or o["O5_conformal_singleton"] == "PASS")
    out = {"B0": (True, r["claim"]), "B1": (b1, r["claim"]),
           "B1-SGR": (o["SGR_threshold"] == "PASS", r["claim"]), "B2": (b2, r["claim"]),
           "B3": (b2 and o["ANOM_conformal"] == "PASS", r["claim"]),
           "G": (all(o[q] == "PASS" for q in r["required"]), r["claim"])}
    if r["decision"] == "repair":
        out["G+R"] = (r["repair"]["decision"] == "act", r["repair"]["claim"])
    else:
        out["G+R"] = (r["decision"] == "act", r["claim"])
    return out


# counts[model][policy][(seed, cond)] = [TP, TN, FP, FN]
counts = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0])))
with gzip.open(RUN / "trace.jsonl.gz", "rt", encoding="utf-8") as fh:
    for line in fh:
        r = json.loads(line)
        model, rest = r["id"].split("/", 1)
        run = (rest.split(":", 1)[0], r["cond"])
        for pol, (act, claim) in decisions(r).items():
            ok = claim == r["truth"]
            counts[model][pol][run][(0 if not act else 3) if not ok else (1 if act else 2)] += 1

out = {}
for model, pols in counts.items():
    out[model] = {}
    for pol in ORDER:
        runs = pols[pol]
        out[model][pol] = {}
        for g, fams in GROUPS.items():
            sel = {k: v for k, v in runs.items() if k[1].split(":")[0] in fams}
            tot = [sum(v[i] for v in sel.values()) for i in range(4)]
            fam_share = []
            for f in fams:
                rs = [v for k, v in sel.items() if k[1].split(":")[0] == f]
                fam_share.append([sum(100.0 * v[i] / sum(v) for v in rs) / len(rs) for i in range(4)])
            share = [sum(s[i] for s in fam_share) / len(fam_share) for i in range(4)]
            tp, tn, fp, fn = share   # rates are ratios of the family-averaged shares
            out[model][pol][g] = {
                "counts": dict(zip(CELLS, tot)), "share_pct": dict(zip(CELLS, share)),
                "TPR": 100.0 * tp / (tp + fn) if tp + fn else None,
                "FNR": 100.0 * fn / (tp + fn) if tp + fn else None,
                "TNR": 100.0 * tn / (tn + fp) if tn + fp else None,
                "FPR": 100.0 * fp / (tn + fp) if tn + fp else None,
                "precision_of_actions": 100.0 * tn / (tn + fn) if tn + fn else None}
(RUN / "confusion_matrix.json").write_text(json.dumps(out, indent=1))

for model in out:
    for g in GROUPS:
        print(f"{model} {g}")
        for pol in ORDER:
            d = out[model][pol][g]
            c, s = d["counts"], d["share_pct"]
            print(f"  {pol:7s} " + " ".join(f"{k} {c[k]:7d} ({s[k]:4.1f}%)" for k in CELLS))
