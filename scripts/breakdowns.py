"""Breakdowns of HydroGate's decisions, recomputed from the decision trace.

Usage: python scripts/breakdowns.py [experiments/cpu]

Writes breakdowns.json next to the trace with, for logistic regression:
  routes    - where each claim ends up (acted directly, repaired then acted, request evidence,
              defer, hand off), per fault family, and the share of acted claims that were correct;
  tiers     - false admission and coverage of B2 and HydroGate per risk tier (medium/high/critical);
  examples  - two full trace records used as worked examples in the report.
Shares are pooled within each fault family; "held_out" averages the seven held-out families
with equal weight, as in summary.json.
"""
from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("experiments/cpu")
MODEL = "logreg"
HELD = ["dropout", "stuck", "gain", "time_shift", "drift", "two", "adv_offset"]
FAMS = ["clean"] + HELD + ["offset", "spike", "shift_unstable", "novel_severity"]
ROUTES = ["act", "repair_act", "request_evidence", "defer", "hand_off"]
TIERS = ["medium", "high", "critical"]
EXAMPLES = ["logreg/s0:stuck:PS1:114:pump", "logreg/s0:stuck:PS1:19:cooler"]

routes = defaultdict(lambda: defaultdict(int))     # fam -> route -> n ; plus acted_ok
tiers = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0, 0]))  # fam -> tier -> [n, b2_act, b2_wrong, gr_act, gr_wrong]
examples = {}

with gzip.open(RUN / "trace.jsonl.gz", "rt", encoding="utf-8") as fh:
    for line in fh:
        r = json.loads(line)
        if r["id"] in EXAMPLES:
            examples[r["id"]] = r
        if not r["id"].startswith(MODEL + "/"):
            continue
        fam = r["cond"].split(":")[0]
        o = r["obligations"]
        if r["decision"] == "repair":
            rp = r["repair"]
            route = "repair_act" if rp["decision"] == "act" else rp["decision"]
            act, claim = rp["decision"] == "act", rp["claim"]
        else:
            route, act, claim = r["decision"], r["decision"] == "act", r["claim"]
        routes[fam][route] += 1
        routes[fam]["n"] += 1
        if act:
            routes[fam]["acted"] += 1
            routes[fam]["acted_ok"] += claim == r["truth"]
        b2 = o["O3_confidence"] == "PASS" and (r["tier"] == "medium" or o["O5_conformal_singleton"] == "PASS")
        t = tiers[fam][r["tier"]]
        t[0] += 1
        t[1] += b2
        t[2] += b2 and r["claim"] != r["truth"]
        t[3] += act
        t[4] += act and claim != r["truth"]


def route_shares(fam):
    d = routes[fam]
    out = {k: 100.0 * d[k] / d["n"] for k in ROUTES}
    out["precision_of_actions"] = 100.0 * d["acted_ok"] / d["acted"] if d["acted"] else None
    out["claims"] = d["n"]
    return out


def tier_rates(fam):
    out = {}
    tot = sum(tiers[fam][t][0] for t in TIERS)
    for t in TIERS:
        n, b2a, b2w, gra, grw = tiers[fam][t]
        out[t] = {"share_of_claims": 100.0 * n / tot, "B2_fa": 100.0 * b2w / n, "B2_cov": 100.0 * b2a / n,
                  "GR_fa": 100.0 * grw / n, "GR_cov": 100.0 * gra / n}
    return out


def avg(dicts):
    keys = [k for k in dicts[0] if dicts[0][k] is not None and not isinstance(dicts[0][k], dict)]
    return {k: sum(d[k] for d in dicts) / len(dicts) for k in keys}


res = {"routes": {f: route_shares(f) for f in FAMS if f in routes},
       "tiers": {f: tier_rates(f) for f in FAMS if f in tiers},
       "examples": examples}
res["routes"]["held_out"] = avg([res["routes"][f] for f in HELD])
res["tiers"]["held_out"] = {t: avg([res["tiers"][f][t] for f in HELD]) for t in TIERS}
(RUN / "breakdowns.json").write_text(json.dumps(res, indent=1))

print("routes (%):", ", ".join(ROUTES), "| precision")
for f in FAMS + ["held_out"]:
    if f in res["routes"]:
        d = res["routes"][f]
        print(f"  {f:15s}" + "".join(f"{d[k]:7.1f}" for k in ROUTES) + f"  | {d['precision_of_actions']:5.1f}")
for f in ("clean", "held_out"):
    print("tiers", f)
    for t in TIERS:
        d = res["tiers"][f][t]
        print(f"  {t:9s} share {d['share_of_claims']:5.1f}  B2 {d['B2_fa']:5.1f}/{d['B2_cov']:5.1f}  "
              f"G+R {d['GR_fa']:5.1f}/{d['GR_cov']:5.1f}")
print("examples:", sorted(examples))
