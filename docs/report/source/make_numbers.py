"""Generate numbers.tex (macros + tables) for the final report from the frozen run.
Usage: python make_numbers.py <experiments dir> <out numbers.tex>"""
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

EXP, OUT = Path(sys.argv[1]), Path(sys.argv[2])
A = json.loads((EXP / "cpu/audit.json").read_text())
S = json.loads((EXP / "cpu/summary.json").read_text())
C = json.loads((EXP / "cpu/compute.json").read_text())
SC = json.loads((EXP / "smoke/compute.json").read_text())
SA = json.loads((EXP / "smoke/audit.json").read_text())
R = json.loads((EXP / "cpu/receipt.json").read_text())
L, H = S["families"]["logreg"], S["families"]["hgb"]
HELD = ["dropout", "stuck", "gain", "time_shift", "drift", "two", "adv_offset"]
f1 = lambda x: f"{x:.1f}"  # noqa: E731
m = {}


def pooled(F, v, met="false_admission_rate"):
    return float(np.mean([F[f][v][met][0] for f in HELD]))


def pooled_ci(v, kind):
    rng = np.random.default_rng(0)
    per = defaultdict(list)
    for tag, res in A["results"].items():
        if tag.startswith(kind + "/"):
            for cond, x in res.items():
                f = cond.split(":")[0]
                if f in HELD:
                    per[f].append(100 * x["variants"][v]["false_admission_rate"])
    arr = [np.array(x) for x in per.values()]
    b = [np.mean([a[rng.integers(0, len(a), len(a))].mean() for a in arr]) for _ in range(2000)]
    return np.quantile(b, 0.025), np.quantile(b, 0.975)


def seed_cluster_ci(v, kind, B=2000):
    """Cluster bootstrap: resample the 5 seeds (shared model and test cycles) jointly for all families."""
    rng = np.random.default_rng(0)
    per = defaultdict(lambda: defaultdict(list))
    for tag, res in A["results"].items():
        if tag.startswith(kind + "/"):
            seed = int(tag.split("/s")[1])
            for cond, x in res.items():
                f = cond.split(":")[0]
                if f in HELD:
                    per[f][seed].append(100 * x["variants"][v]["false_admission_rate"])
    seeds = sorted({sd for f in per for sd in per[f]})
    b = []
    for _ in range(B):
        pick = rng.choice(seeds, len(seeds))
        b.append(np.mean([np.mean([y for sd in pick for y in per[f].get(sd, [])] or [np.nan]) for f in HELD]))
    b = np.array(b)
    b = b[np.isfinite(b)]
    return np.quantile(b, 0.025), np.quantile(b, 0.975)


for kind, F in [("lr", L), ("hgb", H)]:
    for v, k in [("B0_always_act", "Bzero"), ("B1_confidence", "Bone"), ("B1_sgr", "Bsgr"), ("B2_conformal", "Btwo"), ("B3_anomaly", "Bthree"),
                 ("G_full", "G"), ("G_full_repair", "GR"), ("G_no_C1", "noCone"), ("G_no_C2", "noCtwo"),
                 ("G_no_A3", "noAthree"), ("G_C2_virtual", "virt")]:
        m[f"{kind}{k}HeldFA"] = f1(pooled(F, v))
        m[f"{kind}{k}HeldCov"] = f1(pooled(F, v, "coverage"))
        m[f"{kind}{k}HeldUD"] = f1(pooled(F, v, "unnecessary_rejection_rate"))
        m[f"{kind}{k}CleanFA"] = f1(F["clean"][v]["false_admission_rate"][0])
        m[f"{kind}{k}CleanCov"] = f1(F["clean"][v]["coverage"][0])
        m[f"{kind}{k}CleanUD"] = f1(F["clean"][v]["unnecessary_rejection_rate"][0])
    for v, k in [("G_full_repair", "GR"), ("B2_conformal", "Btwo")]:
        lo, hi = pooled_ci(v, "logreg" if kind == "lr" else "hgb")
        m[f"{kind}{k}HeldLo"], m[f"{kind}{k}HeldHi"] = f1(lo), f1(hi)
        lo, hi = seed_cluster_ci(v, "logreg" if kind == "lr" else "hgb")
        m[f"{kind}{k}HeldSeedLo"], m[f"{kind}{k}HeldSeedHi"] = f1(lo), f1(hi)
    m[f"{kind}Acc"] = f1(F["clean"]["B0_always_act"]["task_accuracy"][0])
for fam, k in [("adv_offset", "adv"), ("novel_severity", "nov"), ("shift_unstable", "unst"), ("time_shift", "ts"),
               ("stuck", "stuck"), ("two", "two"), ("offset", "off"), ("spike", "spike")]:
    for v, kk in [("B2_conformal", "Btwo"), ("G_full_repair", "GR"), ("G_full", "G"), ("B0_always_act", "Bzero")]:
        m[f"{k}{kk}FA"] = f1(L[fam][v]["false_admission_rate"][0])
        m[f"{k}{kk}Cov"] = f1(L[fam][v]["coverage"][0])
sel = Counter(S["tuning_selected"].values())
m["nSelBoth"] = str(sel.get("cand_c2m1_guard1", 0))
m["nSelGuard"] = str(sel.get("cand_c2m0_guard1", 0))
m["cpuMin"] = f1(C["wall_seconds"] / 60)
m["cpuGB"] = f1(max(C["peak_rss_mib"], C.get("worker_peak_rss_mib", 0)) / 1024)
m["cpuMainMiB"] = f"{C['peak_rss_mib']:.0f}"
m["cpuWorkerMiB"] = f"{C.get('worker_peak_rss_mib', 0):.0f}"
m["smokeS"] = f1(SC["wall_seconds"])
m["smokeMiB"] = f"{SC['peak_rss_mib']:.0f}"
m["records"] = f"{A['invariant']['checked_records']:,}".replace(",", "{,}")
m["viol"] = str(A["invariant"]["violations"])
m["smokeRecords"] = f"{SA['invariant']['checked_records']:,}".replace(",", "{,}")
m["nClaims"] = str(len(R["claims"]))
m["codesha"] = A["code_sha256"][:8]
m["runid"] = R["run_id"]
m["ctwoCov"] = A["checkers"]["logreg/s0"]["C2"]["sensor_coverage"]
c2eq = A["checkers"]["logreg/s0"]["C2"]["equations"]
m["nEq"] = str(len(c2eq))
m["rPower"] = f"{c2eq['power_balance']['r2']:.3f}"
m["erank"] = f1(np.mean([A["interfaces"][t]["A1"]["collapse_diagnostics"]["erank"] for t in A["interfaces"]]))
ff = S["C2_false_flag_by_condition"]["logreg"]
m["ffMax"] = f"{max(ff.values()):.2f}"
fc = S["FA_by_condition"]["logreg"]
m["accFaultGR"] = f1(np.mean([v for k, v in fc["faults|G_full_repair"].items() if k.startswith("accumulator")]))
m["accFaultBtwo"] = f1(np.mean([v for k, v in fc["faults|B2_conformal"].items() if k.startswith("accumulator")]))
m["pumpOneGR"] = f1(fc["faults|G_full_repair"]["pump=1"])
m["pumpOneBtwo"] = f1(fc["faults|B2_conformal"]["pump=1"])
sgr = A["checkers"]["logreg/s0"]["B1_sgr"]
m["sgrCooler"] = f"{sgr['cooler']['theta']:.3f}"

# outcomes after a failed check (stuck sensors) and repair success, from the trace
out, rep = Counter(), Counter()
acc = defaultdict(list)
with gzip.open(EXP / "cpu/trace.jsonl.gz", "rt", encoding="utf-8") as fh:
    for line in fh:
        if '"logreg/' not in line:
            continue
        r = json.loads(line)
        fam = r["cond"].split(":")[0]
        if fam == "clean":
            acc[r["component"]].append(r["claim"] == r["truth"])
        if fam in HELD and r["decision"] == "repair":
            rep["n"] += 1
            if r["repair"]["decision"] == "act":
                rep["act"] += 1
                rep["ok"] += r["repair"]["claim"] == r["truth"]
        if fam == "stuck":
            d = r["decision"]
            out[d if d != "repair" else "repair_" + r["repair"]["decision"]] += 1
n = sum(out.values())
BDR = json.loads((EXP / "cpu/breakdowns.json").read_text())
m["stuckN"] = f"{n:,}".replace(",", "{,}")
m["stuckRepAct"] = f1(BDR["routes"]["stuck"]["repair_act"])
m["stuckHand"] = f1(BDR["routes"]["stuck"]["hand_off"])
m["stuckReq"] = f1(BDR["routes"]["stuck"]["request_evidence"])
m["stuckDefer"] = f1(BDR["routes"]["stuck"]["defer"])
m["stuckRepPrec"] = f1(BDR["repair"]["stuck"]["precision_after_repair"])
m["repTried"] = f"{rep['n']:,}".replace(",", "{,}")
m["repHeldSentShare"] = f1(BDR["repair"]["held_out"]["sent_to_repair"])
m["repHeldActShare"] = f1(BDR["repair"]["held_out"]["acted_after_repair"])
m["repHeldPrec"] = f1(BDR["repair"]["held_out"]["precision_after_repair"])
m["repHeldSuccess"] = f1(BDR["repair"]["held_out"]["repair_success"])
m["repTwoActShare"] = f1(BDR["repair"]["two"]["acted_after_repair"])
m["repTwoPrec"] = f1(BDR["repair"]["two"]["precision_after_repair"])
m["repTwoSuccess"] = f1(BDR["repair"]["two"]["repair_success"])
m["rtHeldPrec"] = f1(BDR["routes"]["held_out"]["precision_of_actions"])

# ---- tables
A2 = {k: [A["interfaces"][t]["A2"] for t in A["interfaces"] if t.startswith(k)] for k in ("logreg", "hgb")}
acc_h = defaultdict(list)
with gzip.open(EXP / "cpu/trace.jsonl.gz", "rt", encoding="utf-8") as fh:
    for line in fh:
        if '"cond":"clean"' in line and '"hgb/' in line:
            r = json.loads(line)
            acc_h[r["component"]].append(r["claim"] == r["truth"])
TASK = json.loads((EXP / "cpu/breakdowns.json").read_text())["task"]
rows = []
for comp in ["cooler", "valve", "pump", "accumulator"]:
    cells = [comp]
    for kind in ("logreg", "hgb"):
        a2 = [x[comp] for x in A2[kind]]
        cells += [f1(TASK[kind][comp]["accuracy"]), f"{np.mean([x['ece'] for x in a2]):.3f}",
                  f"{np.mean([x['nll'] for x in a2]):.2f}", f"{np.mean([x['mean_set_size'] for x in a2]):.2f}"]
    rows.append(" & ".join(cells) + r" \\")
task = [r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
        r" & \multicolumn{4}{c}{Logistic regression} & \multicolumn{4}{c}{Boosted trees} \\",
        r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
        r"Component & Acc. & ECE & NLL & $|\Gamma|$ & Acc. & ECE & NLL & $|\Gamma|$ \\", r"\midrule"] + rows + \
       [r"\bottomrule", r"\end{tabular}"]

lab = {"clean": "Clean", "dropout": "Dropout", "stuck": "Stuck", "gain": "Gain +5\\%", "time_shift": "Time shift",
       "drift": "Drift", "two": "Two sensors", "adv_offset": "Adversarial", "offset": "Offset$^\\dagger$",
       "spike": "Spikes$^\\dagger$", "shift_unstable": "Unstable", "novel_severity": "Novel severity"}
V = ["B0_always_act", "B1_confidence", "B1_sgr", "B2_conformal", "B3_anomaly", "G_full", "G_full_repair"]
pol = [r"\setlength{\tabcolsep}{2.4pt}\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
       r"Condition & B0 & B1 & B1-SGR & B2 & B3 & G & G+R & G+R \\",
       r" & FA & FA/cov & FA/cov & FA/cov & FA/cov & FA/cov & FA/cov & UD \\", r"\midrule"]
for k in ["clean"] + HELD + ["offset", "spike", "shift_unstable", "novel_severity"]:
    c = [lab[k], f1(L[k]["B0_always_act"]["false_admission_rate"][0])]
    for v in V[1:]:
        c.append(f"{f1(L[k][v]['false_admission_rate'][0])}/{L[k][v]['coverage'][0]:.0f}")
    c.append(f1(L[k]["G_full_repair"]["unnecessary_rejection_rate"][0]))
    pol.append(" & ".join(c) + r" \\")
    if k == "adv_offset":
        c = [r"\textbf{Held-out mean}", f1(pooled(L, "B0_always_act"))]
        for v in V[1:]:
            c.append(f"\\textbf{{{f1(pooled(L, v))}}}/{pooled(L, v, 'coverage'):.0f}")
        c.append(f1(pooled(L, "G_full_repair", "unnecessary_rejection_rate")))
        pol += [r"\midrule", " & ".join(c) + r" \\", r"\midrule"]
pol += [r"\bottomrule", r"\end{tabular}"]

det = [r"\setlength{\tabcolsep}{3pt}\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
       r"Fault & C1 & C2 & C2+virt. & B3 \\", r"\midrule"]
for k in ["clean"] + HELD + ["offset", "spike"]:
    d = L[k]["detection"]
    det.append(f"{lab[k] if k != 'clean' else 'Clean (false flag)'} & " +
               " & ".join(f1(d[x][0]) for x in ("C1_any", "C2_any", "C2_virtual_any", "ANOM_any")) + r" \\")
det += [r"\bottomrule", r"\end{tabular}"]

# ---- check ablation over every combination of C1, C2, A3 (scripts/ablate_checks.py)
CA = json.loads((EXP / "cpu/check_ablation.json").read_text())
cl, ch = CA["logreg"], CA["hgb"]
mac = {"C1+C2+A3+R": "GR", "C1+C2+R": "GRnoA", "C1+C2+A3": "G", "C1+C2": "CoCt", "C2+A3": "CtA",
       "C1+A3": "CoA", "C2": "Ct", "C1": "Co", "A3": "A", "none": "None"}
for name, k in mac.items():
    h, fam = cl[name]["held_out"], cl[name]["families"]
    m[f"ab{k}FA"], m[f"ab{k}Cov"] = f1(h["false_admission"]), f1(h["coverage"])
    m[f"ab{k}Miss"], m[f"ab{k}Alarm"] = f1(h["miss_rate"]), f1(h["false_alarm_rate"])
    m[f"ab{k}CleanAlarm"] = f1(fam["clean"]["false_alarm_rate"])
    for fname, fk in [("stuck", "Stuck"), ("spike", "Spike"), ("time_shift", "Ts"), ("adv_offset", "Adv"),
                      ("drift", "Drift"), ("gain", "Gain"), ("two", "Two")]:
        m[f"ab{k}{fk}FA"] = f1(fam[fname]["false_admission"])
    m[f"abHgb{k}FA"] = f1(ch[name]["held_out"]["false_admission"])
ck = lambda b: r"\checkmark" if b else "--"  # noqa: E731
abl = [r"\setlength{\tabcolsep}{2.6pt}\begin{tabular}{@{}ccccrrrrrrr@{}}", r"\toprule",
       r" & & & & \multicolumn{2}{c}{Clean} & \multicolumn{4}{c}{Held-out faults (LR)} & HGB \\",
       r"\cmidrule(lr){5-6}\cmidrule(lr){7-10}\cmidrule(l){11-11}",
       r"C1 & C2 & A3 & Rep. & FA & Cov. & FA & Cov. & Miss & Alarm & FA \\", r"\midrule"]
for name in ["C1+C2+A3+R", "C1+C2+R", "C1+C2+A3", "C1+C2", "C2+A3", "C2", "C1+A3", "C1", "A3", "none"]:
    kept = name.replace("+R", "").split("+")
    c, h = cl[name]["families"]["clean"], cl[name]["held_out"]
    row = [ck("C1" in kept), ck("C2" in kept), ck("A3" in kept), ck(name.endswith("+R")),
           f1(c["false_admission"]), f1(c["coverage"]), f1(h["false_admission"]), f1(h["coverage"]),
           f1(h["miss_rate"]), f1(h["false_alarm_rate"]), f1(ch[name]["held_out"]["false_admission"])]
    bold = name == "C1+C2+A3+R"
    abl.append(" & ".join((r"\textbf{" + x + "}") if bold and i > 3 else x for i, x in enumerate(row)) + r" \\")
    if name in ("C1+C2+R", "A3"):
        abl.append(r"\midrule")
abl += [r"\bottomrule", r"\end{tabular}"]


# ---- confusion matrix (scripts/confusion_matrix.py)
CM = json.loads((EXP / "cpu/confusion_matrix.json").read_text())["logreg"]
names = {"B0": "B0 always", "B1": "B1 conf.", "B1-SGR": "B1-SGR", "B2": "B2 conformal",
         "B3": "B3 anomaly", "G": "G", "G+R": "HydroGate"}
cmk = {"B0": "Bzero", "B1": "Bone", "B1-SGR": "Bsgr", "B2": "Btwo", "B3": "Bthree", "G": "G", "G+R": "GR"}
for cpol, k in cmk.items():
    for g, gk in (("clean", "Clean"), ("held_out", "Held")):
        d = CM[cpol][g]
        for cell in ("TP", "TN", "FP", "FN"):
            m[f"cm{k}{gk}{cell}"] = f"{d['counts'][cell]:,}".replace(",", "{,}")
            m[f"cm{k}{gk}{cell}pct"] = f1(d["share_pct"][cell])
        for r_ in ("TPR", "FNR", "TNR", "FPR"):
            m[f"cm{k}{gk}{r_}"] = f1(d[r_])
m["cmBtwoDeltaFN"] = f"{CM['B2']['held_out']['share_pct']['FN'] - CM['B2']['clean']['share_pct']['FN']:.1f}"
m["cmGRDeltaFN"] = f"{CM['G+R']['held_out']['share_pct']['FN'] - CM['G+R']['clean']['share_pct']['FN']:.1f}"
for cpol_, k_ in (("B2", "Btwo"), ("G+R", "GR"), ("B0", "Bzero")):
    sh_ = CM[cpol_]["held_out"]["share_pct"]
    m[f"cm{k_}HeldWrong"] = f1(sh_["TP"] + sh_["FN"])
m["cpuHoursWorkers"] = f"{C['workers'] * C['wall_seconds'] / 3600:.2f}"
m["budgetWallH"] = f"{C['budget']['wall_seconds'] / 3600:.0f}"
m["budgetGB"] = f"{C['budget']['peak_rss_mib'] / 1024:.0f}"
m["unstGRUD"] = f1(L["shift_unstable"]["G_full_repair"]["unnecessary_rejection_rate"][0])
m["unstCovGap"] = f1(L["shift_unstable"]["B2_conformal"]["coverage"][0] - L["shift_unstable"]["G_full_repair"]["coverage"][0])
m["cmHeldN"] = f"{sum(CM['B2']['held_out']['counts'].values()):,}".replace(",", "{,}")
m["cmCleanN"] = f"{sum(CM['B2']['clean']['counts'].values()):,}".replace(",", "{,}")
conf = [r"\setlength{\tabcolsep}{1.7pt}\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
        r" & \multicolumn{4}{c}{Original data} & \multicolumn{4}{c}{Sensor faults} & \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"Policy & TP & TN & FP & FN & TP & TN & FP & FN & $\Delta$FN \\", r"\midrule"]
for cpol in ["B0", "B1", "B1-SGR", "B2", "B3", "G", "G+R"]:
    c, h = CM[cpol]["clean"]["share_pct"], CM[cpol]["held_out"]["share_pct"]
    row = [names[cpol]] + [f1(c[x]) for x in ("TP", "TN", "FP", "FN")] + [f1(h[x]) for x in ("TP", "TN", "FP", "FN")] + [f"{h['FN'] - c['FN']:+.1f}".replace("-", "$-$")]
    if cpol == "G+R":
        row = [r"\textbf{" + x + "}" for x in row]
    conf.append(" & ".join(row) + r" \\")
conf += [r"\bottomrule", r"\end{tabular}"]

# ---- breakdowns (scripts/breakdowns.py): routes per family, tiers, worked examples
BD = json.loads((EXP / "cpu/breakdowns.json").read_text())
bd_fam = [("clean", "Clean"), ("dropout", "Dropout"), ("stuck", "Stuck"), ("gain", r"Gain $+5\%$"),
          ("time_shift", "Time shift"), ("drift", "Drift"), ("two", "Two sensors"), ("adv_offset", "Adversarial"),
          ("held_out", "Held-out mean"), ("novel_severity", "Novel severity")]
rt = [r"\setlength{\tabcolsep}{2.6pt}\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
      r"Condition & Act & Rep.$\to$act & Evid. & Defer & Hand off & Prec. \\", r"\midrule"]
for fk, label in bd_fam:
    d = BD["routes"][fk]
    cells = [label] + [f1(d[x]) for x in ("act", "repair_act", "request_evidence", "defer", "hand_off")] + [f1(d["precision_of_actions"])]
    if fk == "held_out":
        rt.append(r"\midrule")
        cells = [r"\textbf{" + c + "}" for c in cells]
    rt.append(" & ".join(cells) + r" \\")
    if fk == "held_out":
        rt.append(r"\midrule")
rt += [r"\bottomrule", r"\end{tabular}"]
for fk, _ in bd_fam:
    k = "".join(ch for ch in fk.title() if ch.isalpha())
    d = BD["routes"][fk]
    for x, xk in (("act", "Act"), ("repair_act", "RepAct"), ("request_evidence", "Evid"), ("defer", "Defer"),
                  ("hand_off", "Hand"), ("precision_of_actions", "Prec")):
        m[f"rt{k}{xk}"] = f1(d[x])
tt = [r"\setlength{\tabcolsep}{3pt}\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
      r" & & & \multicolumn{2}{c}{B2} & \multicolumn{2}{c}{HydroGate} \\",
      r"\cmidrule(lr){4-5}\cmidrule(l){6-7}",
      r"Cycles & Tier & Share & FA & Cov. & FA & Cov. \\", r"\midrule"]
for gk, glabel in (("clean", "Clean"), ("held_out", "Held-out")):
    for i, t in enumerate(("medium", "high", "critical")):
        d = BD["tiers"][gk][t]
        tt.append(" & ".join([glabel if i == 0 else "", t, f1(d["share_of_claims"]), f1(d["B2_fa"]), f1(d["B2_cov"]),
                              f1(d["GR_fa"]), f1(d["GR_cov"])]) + r" \\")
        m[f"tier{gk.replace('_', '').title()}{t.title()}BtwoFA"] = f1(d["B2_fa"])
        m[f"tier{gk.replace('_', '').title()}{t.title()}GRFA"] = f1(d["GR_fa"])
        m[f"tier{gk.replace('_', '').title()}{t.title()}GRCov"] = f1(d["GR_cov"])
        m[f"tier{gk.replace('_', '').title()}{t.title()}BtwoCov"] = f1(d["B2_cov"])
    if gk == "clean":
        tt.append(r"\midrule")
tt += [r"\bottomrule", r"\end{tabular}"]
# A1 batch collapse check (re-run on every injected batch; logistic-regression runs, features shared by both models)
a1n, a1f = defaultdict(int), defaultdict(int)
for run, v in A["results"].items():
    if not run.startswith("logreg/"):
        continue
    for cond, d in v.items():
        if isinstance(d, dict) and "detection" in d:
            fam = cond.split(":")[0]
            a1n[fam] += 1
            a1f[fam] += d["detection"]["A1_passed"] == 0
for fam, key in (("dropout", "Drop"), ("stuck", "Stuck"), ("clean", "Clean")):
    m[f"aone{key}Fail"], m[f"aone{key}N"] = str(a1f[fam]), str(a1n[fam])
GRADE = {"pump": {0: "no leak", 1: "weak leak", 2: "severe leak"},
         "cooler": {100: r"100\%", 20: r"20\%", 3: r"3\% (near fail.)"}}
OBL = [("O1_integrity", "O1 C1"), ("O2_physics", "O2 C2"), ("O3_confidence", r"O3 conf.\ $\ge\tau$"),
       ("O4_causal_signature", "O4 A3"), ("O5_conformal_singleton", "O5 one grade")]
ep = BD["examples"]["logreg/s0:stuck:PS1:114:pump"]
ec = BD["examples"]["logreg/s0:stuck:PS1:19:cooler"]
er = ep["repair"]
def gset(comp, grades):   # conformal set written with grade names, not raw label values
    return r"\{" + ", ".join(GRADE[comp][g].replace(" (near fail.)", "") for g in grades) + r"\}"


pf = lambda v: "pass" if v == "PASS" else r"\textbf{FAIL}"  # noqa: E731
ex = [r"\setlength{\tabcolsep}{1.6pt}\begin{tabular}{@{}lccc@{}}", r"\toprule",
      r" & \multicolumn{2}{c}{Pump, PS1 stuck} & Cooler, PS1 stuck \\", r"\cmidrule(lr){2-3}\cmidrule(l){4-4}",
      r" & first pass & after repair & first pass \\", r"\midrule",
      " & ".join(["Claim (critical)", GRADE["pump"][ep["claim"]], GRADE["pump"][er["claim"]], GRADE["cooler"][ec["claim"]]]) + r" \\",
      " & ".join(["True grade", GRADE["pump"][ep["truth"]], GRADE["pump"][ep["truth"]], GRADE["cooler"][ec["truth"]]]) + r" \\",
      " & ".join(["Confidence", f"{ep['conf']:.3f}", f"{er['conf']:.3f}", f"{ec['conf']:.3f}"]) + r" \\",
      " & ".join([r"Set $\Gamma$", gset("pump", ep["set"]), gset("pump", er["set"]), gset("cooler", ec["set"])]) + r" \\",
      r"\midrule"]
for ok_, lab in OBL:
    ex.append(" & ".join([lab, pf(ep["obligations"][ok_]), pf(er["obligations"][ok_]), pf(ec["obligations"][ok_])]) + r" \\")
ex += [r"\midrule", r"Route & repair (drop " + er["dropped"] + r") & \textbf{act: stop} & \textbf{hand off} \\",
       r"Outcome & & correct stop & no wrong stop \\", r"B2 would & stop (right) & & stop (wrong) \\",
       r"\bottomrule", r"\end{tabular}"]
m["exPumpConf"] = f"{ep['conf']:.2f}"
m["exPumpRepConf"] = f"{er['conf']:.3f}"
m["exCoolerConf"] = f"{ec['conf']:.3f}"

# ---- template-structured report: task (F1), per-condition behaviour, injection, coverage, receipt excerpt
FAMLAB = {"clean": "Clean", "dropout": "Dropout", "stuck": "Stuck", "gain": "Gain +5\\%", "time_shift": "Time shift",
          "drift": "Drift", "two": "Two sensors", "adv_offset": "Adversarial", "offset": "Offset$^\\dagger$",
          "spike": "Spikes$^\\dagger$", "shift_unstable": "Unstable", "novel_severity": "Novel severity"}
BD2 = json.loads((EXP / "cpu/breakdowns.json").read_text())
tb = [r"\setlength{\tabcolsep}{2.2pt}\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
      r" & \multicolumn{4}{c}{Logistic regression} & \multicolumn{2}{c}{Boosted trees} \\",
      r"\cmidrule(lr){2-5}\cmidrule(l){6-7}",
      r"Target & Acc. & F1 & Bal. & ECE & Acc. & F1 \\", r"\midrule"]
A2lr = [A["interfaces"][t]["A2"] for t in A["interfaces"] if t.startswith("logreg")]
for comp in ["cooler", "valve", "pump", "accumulator"]:
    a, b = BD2["task"]["logreg"][comp], BD2["task"]["hgb"][comp]
    tb.append(" & ".join([comp, f1(a["accuracy"]), f1(a["macro_f1"]), f1(a["balanced_accuracy"]),
                          f"{np.mean([x[comp]['ece'] for x in A2lr]):.3f}", f1(b["accuracy"]), f1(b["macro_f1"])]) + r" \\")
    m[f"fone{comp.title()}"] = f1(a["macro_f1"])
tb += [r"\bottomrule", r"\end{tabular}"]
cond_fams = [("clean", "Clean")] + [(f, FAMLAB[f]) for f in HELD] + [("held_out", "Held-out mean"),
             ("offset", FAMLAB["offset"]), ("spike", FAMLAB["spike"]), ("shift_unstable", "Unstable"), ("novel_severity", "Novel severity")]
ct = [r"\setlength{\tabcolsep}{3pt}\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
      r"Condition & Act & Defer & Hand. & FA$\downarrow$ & UD$\downarrow$ \\", r"\midrule"]
for fk, label in cond_fams:
    d = BD2["routes"][fk] if fk in BD2["routes"] else None
    if fk == "held_out":
        fa, ud = pooled(L, "G_full_repair"), pooled(L, "G_full_repair", "unnecessary_rejection_rate")
    else:
        fa, ud = L[fk]["G_full_repair"]["false_admission_rate"][0], L[fk]["G_full_repair"]["unnecessary_rejection_rate"][0]
    row = [label, f1(d["act"] + d["repair_act"]), f1(d["request_evidence"] + d["defer"]), f1(d["hand_off"]), f1(fa), f1(ud)]
    if fk == "held_out":
        ct.append(r"\midrule")
        row = [r"\textbf{" + x + "}" for x in row]
    ct.append(" & ".join(row) + r" \\")
    if fk == "held_out":
        ct.append(r"\midrule")
ct += [r"\midrule",
       " & ".join(["No gate (B0), held-out", "100.0", "0.0", "0.0", f1(pooled(L, "B0_always_act")), "0.0"]) + r" \\",
       " & ".join(["B2 conformal, held-out", f1(pooled(L, "B2_conformal", "coverage")), "--", "--",
                   f1(pooled(L, "B2_conformal")), f1(pooled(L, "B2_conformal", "unnecessary_rejection_rate"))]) + r" \\",
       r"\bottomrule", r"\end{tabular}"]
it = [r"\setlength{\tabcolsep}{2.6pt}\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
      r" & \multicolumn{3}{c}{Flagged by} & \multicolumn{2}{c}{Repair} \\", r"\cmidrule(lr){2-4}\cmidrule(l){5-6}",
      r"Fault & C1 & C2 & Either & Sent & Succ. \\", r"\midrule"]
for fk in ["clean"] + HELD + ["offset", "spike", "novel_severity"]:
    d, rp_ = BD2["detection"][fk], BD2["repair"][fk]
    succ = "--" if rp_["repair_success"] is None or rp_["sent_to_repair"] < 1 else f1(rp_["repair_success"])
    it.append(" & ".join([FAMLAB.get(fk, fk) if fk != "clean" else "None (clean)", f1(d["C1"]), f1(d["C2"]), f1(d["either"]),
                          f1(rp_["sent_to_repair"]), succ]) + r" \\")
    k = "".join(ch for ch in fk.title() if ch.isalpha())
    m[f"det{k}Either"], m[f"det{k}Cone"], m[f"det{k}Ctwo"] = f1(d["either"]), f1(d["C1"]), f1(d["C2"])
    m[f"rep{k}Sent"] = f1(rp_["sent_to_repair"])
    if rp_["repair_success"] is not None:
        m[f"rep{k}Succ"] = f1(rp_["repair_success"])
cov = BD2["coverage"]
it += [r"\midrule", r"\multicolumn{6}{@{}l}{Checker coverage: " + str(sum(v["failed"] > 0 for v in cov.values())) + "/"
       + str(len(cov)) + r" obligations fired in testing} \\", r"\bottomrule", r"\end{tabular}"]
m["repHeldSent"] = f1(BD2["repair"]["held_out"]["sent_to_repair"])
m["detHeldEither"] = f1(np.mean([BD2["detection"][f]["either"] for f in HELD]))
P0 = A["data"]["partitions"]["logreg/s0"]
for k_, mk in (("train", "Train"), ("cal", "Cal"), ("test", "Test"), ("novel_severity", "Novel"), ("shift_unstable", "Unstable")):
    m[f"part{mk}"] = str(P0[k_])
m["repHeldSucc"] = f1(BD2["repair"]["held_out"]["repair_success"])
m["covFired"] = str(sum(v["failed"] > 0 for v in cov.values()))
m["covTotal"] = str(len(cov))
m["covAthreeFail"] = f"{cov['O4_causal_signature']['failed']:,}".replace(",", "{,}")
m["udHeldGR"] = f1(pooled(L, "G_full_repair", "unnecessary_rejection_rate"))
m["udCleanGR"] = f1(L["clean"]["G_full_repair"]["unnecessary_rejection_rate"][0])
m["faCleanGR"] = f1(L["clean"]["G_full_repair"]["false_admission_rate"][0])
m["faHeldBzero"] = f1(pooled(L, "B0_always_act"))
m["nTests"] = "11"
m["cpuWorkers"] = str(C["workers"])
m["cpuCount"] = str(C["cpu_count"])
m["cpuHours"] = f"{C['wall_seconds'] / 3600:.2f}"
m["budgetH"] = f1(C["budget"]["wall_seconds"] / 3600)
m["budgetGB"] = f1(C["budget"]["peak_rss_mib"] / 1024)
m["nInjected"] = str(len(R["failures_injected"]))
m["nChecker"] = str(len(R["checker_results"]))
m["nUnwarranted"] = str(len(A["unwarranted_claims"]))
# receipt excerpt for the appendix (real records, copied from receipt.json)
rid = "decision:logreg/s0:dropout:PS1:0:cooler"
exc = {"claim": next(c for c in R["claims"] if c["claim_id"] == rid),
       "action_gate": next(g for g in R["action_gates"] if g["claim_id"] == rid),
       "checker_results": [{k: c[k] for k in ("checker_id", "passed", "scope")} for c in R["checker_results"]
                           if c["checker_id"].startswith(rid + ":O")],
       "repaired_claim": next(c for c in R["claims"] if c["claim_id"] == rid + ":repaired"),
       "repaired_action_gate": next(g for g in R["action_gates"] if g["claim_id"] == rid + ":repaired")}
(OUT.parent / "receipt_excerpt.json").write_text(json.dumps(exc, indent=1, ensure_ascii=False))
(OUT.parent / "compute_cpu.json").write_text(json.dumps(C, indent=1))

o = ["% AUTO-GENERATED by make_numbers.py from the frozen run; do not edit by hand"]
o += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
o.append("\\newcommand{\\taskTable}{%\n" + "\n".join(task) + "}")
o.append("\\newcommand{\\policyTable}{%\n" + "\n".join(pol) + "}")
o.append("\\newcommand{\\detTable}{%\n" + "\n".join(det) + "}")
o.append("\\newcommand{\\ablTable}{%\n" + "\n".join(abl) + "}")
o.append("\\newcommand{\\confTable}{%\n" + "\n".join(conf) + "}")
o.append("\\newcommand{\\routeTable}{%\n" + "\n".join(rt) + "}")
o.append("\\newcommand{\\tierTable}{%\n" + "\n".join(tt) + "}")
o.append("\\newcommand{\\exTable}{%\n" + "\n".join(ex) + "}")
o.append("\\newcommand{\\taskTableB}{%\n" + "\n".join(tb) + "}")
o.append("\\newcommand{\\condTable}{%\n" + "\n".join(ct) + "}")
o.append("\\newcommand{\\injTable}{%\n" + "\n".join(it) + "}")
OUT.write_text("\n".join(o) + "\n")
print(len(m), "macros")
