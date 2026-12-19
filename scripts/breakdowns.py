"""Breakdowns of HydroGate's decisions, recomputed from the decision trace.

Usage: python scripts/breakdowns.py [experiments/cpu]

Writes breakdowns.json next to the trace with, for logistic regression:
  routes    - where each claim ends up (acted directly, repaired then acted, request evidence,
              defer, hand off), per fault family, and the precision of the acted-on claims;
  tiers     - false admission and coverage of B2 and HydroGate per risk tier (medium/high/critical);
  examples  - two full trace records used as worked examples in the report;
  task      - accuracy, macro-F1 and balanced accuracy per component on clean test cycles
              (computed per seed, then averaged over seeds), for both classifiers;
  repair    - per fault family: claims sent to repair, claims acted on after repair, and correct
              actions after repair (% of claims), plus repair success = correct / sent;
  detection - per fault family, % of claims whose C1, C2, or either check failed;
  coverage  - for each obligation, how many decisions it failed (all models), i.e. whether its
              check ever fired during testing.

Aggregation (the same everywhere, and the same as summary.json): every share is computed per run
(seed x injected condition), averaged over the runs of a fault family, and "held_out" averages the
seven held-out families with equal weight. Rates that divide two shares (precision, repair
success) are ratios of those averaged shares. "*_count" fields are pooled absolute counts.
"""
from __future__ import annotations

import gzip
import json
import sys
import warnings
from collections import defaultdict
from pathlib import Path

from sklearn.metrics import balanced_accuracy_score, f1_score

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("experiments/cpu")
MODEL = "logreg"
HELD = ["dropout", "stuck", "gain", "time_shift", "drift", "two", "adv_offset"]
FAMS = ["clean"] + HELD + ["offset", "spike", "shift_unstable", "novel_severity"]
ROUTES = ["act", "repair_act", "request_evidence", "defer", "hand_off"]
TIERS = ["medium", "high", "critical"]
EXAMPLES = ["logreg/s0:stuck:PS1:114:pump", "logreg/s0:stuck:PS1:19:cooler"]


def new_run():
    return {"n": 0, "acted": 0, "acted_wrong": 0, "sent": 0, "rep_act": 0, "rep_act_ok": 0,
            "C1": 0, "C2": 0, "either": 0, **{k: 0 for k in ROUTES},
            "tiers": {t: [0, 0, 0, 0, 0] for t in TIERS}}   # [n, b2_act, b2_wrong, gr_act, gr_wrong]


runs = defaultdict(new_run)                        # (fam, seed, cond) -> counters, logistic regression
examples = {}
task = defaultdict(lambda: ([], []))               # (model, seed, component) -> (y_true, y_pred), clean
obl_fail = defaultdict(int)                        # obligation -> number of FAIL results (all models)
obl_seen = defaultdict(int)

with gzip.open(RUN / "trace.jsonl.gz", "rt", encoding="utf-8") as fh:
    for line in fh:
        r = json.loads(line)
        if r["id"] in EXAMPLES:
            examples[r["id"]] = r
        for q in r["required"]:
            obl_seen[q] += 1
            obl_fail[q] += r["obligations"][q] == "FAIL"
        model, rest = r["id"].split("/", 1)
        seed = rest.split(":", 1)[0]
        fam = r["cond"].split(":")[0]
        if fam == "clean":
            yt, yp = task[(model, seed, r["component"])]
            yt.append(r["truth"])
            yp.append(r["claim"])
        if model != MODEL:
            continue
        o = r["obligations"]
        u = runs[(fam, seed, r["cond"])]
        u["n"] += 1
        c1, c2 = o["O1_integrity"] == "FAIL", o["O2_physics"] == "FAIL"
        u["C1"] += c1
        u["C2"] += c2
        u["either"] += c1 or c2
        if r["decision"] == "repair":
            rp = r["repair"]
            u["sent"] += 1
            route = "repair_act" if rp["decision"] == "act" else rp["decision"]
            act, claim = rp["decision"] == "act", rp["claim"]
            u["rep_act"] += act
            u["rep_act_ok"] += act and claim == r["truth"]
        else:
            route, act, claim = r["decision"], r["decision"] == "act", r["claim"]
        u[route] += 1
        u["acted"] += act
        u["acted_wrong"] += act and claim != r["truth"]
        b2 = o["O3_confidence"] == "PASS" and (r["tier"] == "medium" or o["O5_conformal_singleton"] == "PASS")
        t = u["tiers"][r["tier"]]
        t[0] += 1
        t[1] += b2
        t[2] += b2 and r["claim"] != r["truth"]
        t[3] += act
        t[4] += act and claim != r["truth"]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def pct(a, b):
    return 100.0 * a / b if b else None


def run_shares(u):
    """Per-run shares, % of the run's claims (tiers too: joint shares, so tier rates are ratios of averaged shares)."""
    s = {k: pct(u[k], u["n"]) for k in ROUTES + ["acted", "acted_wrong", "sent", "rep_act", "rep_act_ok",
                                                 "C1", "C2", "either"]}
    for t in TIERS:
        n, b2a, b2w, gra, grw = u["tiers"][t]
        # joint shares (% of ALL the run's claims); per-tier rates are formed after averaging
        s[f"{t}_share"] = pct(n, u["n"])
        s[f"{t}_B2_wrong"], s[f"{t}_B2_act"] = pct(b2w, u["n"]), pct(b2a, u["n"])
        s[f"{t}_GR_wrong"], s[f"{t}_GR_act"] = pct(grw, u["n"]), pct(gra, u["n"])
    return s


fam_runs = defaultdict(list)
fam_counts = defaultdict(lambda: {"claims": 0, "sent": 0})
for (fam, _seed, _cond), u in runs.items():
    fam_runs[fam].append(run_shares(u))
    fam_counts[fam]["claims"] += u["n"]
    fam_counts[fam]["sent"] += u["sent"]
fam_mean = {f: {k: mean([x[k] for x in xs]) for k in xs[0]} for f, xs in fam_runs.items()}
fam_mean["held_out"] = {k: mean([fam_mean[f][k] for f in HELD]) for k in fam_mean["clean"]}
fam_counts["held_out"] = {k: sum(fam_counts[f][k] for f in HELD) for k in ("claims", "sent")}

res = {"aggregation": "per-run shares, averaged per family, held_out = equal-weight mean of the "
                      "seven held-out families; ratios are computed from the averaged shares",
       "routes": {}, "repair": {}, "detection": {}, "tiers": {}, "examples": examples}
for f in FAMS + ["held_out"]:
    if f not in fam_mean:
        continue
    d = fam_mean[f]
    acted = d["act"] + d["repair_act"]
    res["routes"][f] = {**{k: d[k] for k in ROUTES}, "acted": acted, "false_admission": d["acted_wrong"],
                        "precision_of_actions": pct(acted - d["acted_wrong"], acted),
                        "claims_count": fam_counts[f]["claims"]}
    res["repair"][f] = {"sent_to_repair": d["sent"], "acted_after_repair": d["rep_act"],
                        "correct_after_repair": d["rep_act_ok"],
                        "repair_success": pct(d["rep_act_ok"], d["sent"]) if d["sent"] >= 0.5 else None,
                        "precision_after_repair": pct(d["rep_act_ok"], d["rep_act"]) if d["rep_act"] >= 0.5 else None,
                        "sent_count": fam_counts[f]["sent"]}
    res["detection"][f] = {k: d[k] for k in ("C1", "C2", "either")}
    res["tiers"][f] = {t: {"share_of_claims": d[f"{t}_share"],
                           "B2_fa": pct(d[f"{t}_B2_wrong"], d[f"{t}_share"]),
                           "B2_cov": pct(d[f"{t}_B2_act"], d[f"{t}_share"]),
                           "GR_fa": pct(d[f"{t}_GR_wrong"], d[f"{t}_share"]),
                           "GR_cov": pct(d[f"{t}_GR_act"], d[f"{t}_share"])} for t in TIERS}

per_seed = defaultdict(lambda: defaultdict(list))
for (model, _seed, comp), (yt, yp) in task.items():
    per_seed[model][comp].append({"accuracy": 100.0 * sum(a == b for a, b in zip(yt, yp)) / len(yt),
                                  "macro_f1": 100.0 * f1_score(yt, yp, average="macro"),
                                  "balanced_accuracy": 100.0 * balanced_accuracy_score(yt, yp)})
res["task"] = {m: {c: {k: mean([x[k] for x in v]) for k in v[0]} for c, v in comps.items()}
               for m, comps in per_seed.items()}
res["coverage"] = {q: {"required_in": obl_seen[q], "failed": obl_fail[q]} for q in sorted(obl_seen)}
(RUN / "breakdowns.json").write_text(json.dumps(res, indent=1))

print("routes (% of claims):", ", ".join(ROUTES), "| precision")
for f in FAMS + ["held_out"]:
    if f in res["routes"]:
        d = res["routes"][f]
        print(f"  {f:15s}" + "".join(f"{d[k]:7.1f}" for k in ROUTES) + f"  | {d['precision_of_actions']:5.1f}")
for f in FAMS + ["held_out"]:
    d = res["repair"].get(f)
    if d and d["repair_success"] is not None:
        print(f"repair {f:15s} sent {d['sent_to_repair']:5.1f} acted {d['acted_after_repair']:5.1f} "
              f"success {d['repair_success']:5.1f} precision {d['precision_after_repair'] or 0:5.1f}")
for f in ("clean", "held_out"):
    for t in TIERS:
        d = res["tiers"][f][t]
        print(f"tiers {f:9s} {t:9s} share {d['share_of_claims']:5.1f}  B2 {d['B2_fa']:5.1f}/{d['B2_cov']:5.1f}  "
              f"G+R {d['GR_fa']:5.1f}/{d['GR_cov']:5.1f}")
for m in res["task"]:
    for c, d in res["task"][m].items():
        print(f"task {m:6s} {c:11s} acc {d['accuracy']:5.1f} macroF1 {d['macro_f1']:5.1f} "
              f"balacc {d['balanced_accuracy']:5.1f}")
for f in FAMS:
    if f in res["detection"]:
        d = res["detection"][f]
        print(f"detect {f:15s} C1 {d['C1']:5.1f} C2 {d['C2']:5.1f} either {d['either']:5.1f}")
for q, d in res["coverage"].items():
    print(f"coverage {q:24s} required {d['required_in']:7d} failed {d['failed']:7d}")
