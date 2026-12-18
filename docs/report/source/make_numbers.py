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


for kind, F in [("lr", L), ("hgb", H)]:
    for v, k in [("B0_always_act", "Bzero"), ("B1_sgr", "Bsgr"), ("B2_conformal", "Btwo"), ("B3_anomaly", "Bthree"),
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
m["stuckN"] = f"{n:,}".replace(",", "{,}")
m["stuckRepAct"] = f1(100 * out["repair_act"] / n)
m["stuckHand"] = f1(100 * (out["hand_off"] + out["repair_hand_off"]) / n)
m["stuckReq"] = f1(100 * out["repair_request_evidence"] / n)
m["stuckDefer"] = f1(100 * (out["defer"] + out["repair_defer"]) / n)
m["repTried"] = f"{rep['n']:,}".replace(",", "{,}")
m["repActShare"] = f1(100 * rep["act"] / rep["n"])
m["repOk"] = f1(100 * rep["ok"] / rep["act"])

# ---- tables
A2 = {k: [A["interfaces"][t]["A2"] for t in A["interfaces"] if t.startswith(k)] for k in ("logreg", "hgb")}
acc_h = defaultdict(list)
with gzip.open(EXP / "cpu/trace.jsonl.gz", "rt", encoding="utf-8") as fh:
    for line in fh:
        if '"cond":"clean"' in line and '"hgb/' in line:
            r = json.loads(line)
            acc_h[r["component"]].append(r["claim"] == r["truth"])
rows = []
for comp in ["cooler", "valve", "pump", "accumulator"]:
    cells = [comp]
    for kind, ac in [("logreg", acc), ("hgb", acc_h)]:
        a2 = [x[comp] for x in A2[kind]]
        cells += [f1(100 * np.mean(ac[comp])), f"{np.mean([x['ece'] for x in a2]):.3f}",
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
V = ["B0_always_act", "B1_sgr", "B2_conformal", "B3_anomaly", "G_full", "G_full_repair"]
pol = [r"\setlength{\tabcolsep}{2.4pt}\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
       r"Condition & B0 & B1-SGR & B2 & B3 & G & G+R & G+R \\",
       r" & FA & FA/cov & FA/cov & FA/cov & FA/cov & FA/cov & UD \\", r"\midrule"]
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
GRADE = {"pump": {0: "no leak", 1: "weak leak", 2: "severe leak"},
         "cooler": {100: r"100\%", 20: r"20\%", 3: r"3\% (near fail.)"}}
OBL = [("O1_integrity", "O1 C1"), ("O2_physics", "O2 C2"), ("O3_confidence", r"O3 conf.\ $\ge\tau$"),
       ("O4_causal_signature", "O4 A3"), ("O5_conformal_singleton", "O5 one grade")]
ep = BD["examples"]["logreg/s0:stuck:PS1:114:pump"]
ec = BD["examples"]["logreg/s0:stuck:PS1:19:cooler"]
er = ep["repair"]
pf = lambda v: "pass" if v == "PASS" else r"\textbf{FAIL}"  # noqa: E731
ex = [r"\setlength{\tabcolsep}{2.4pt}\begin{tabular}{@{}lccc@{}}", r"\toprule",
      r" & \multicolumn{2}{c}{Pump, PS1 stuck} & Cooler, PS1 stuck \\", r"\cmidrule(lr){2-3}\cmidrule(l){4-4}",
      r" & first pass & after repair & first pass \\", r"\midrule",
      " & ".join(["Claim (critical)", GRADE["pump"][ep["claim"]], GRADE["pump"][er["claim"]], GRADE["cooler"][ec["claim"]]]) + r" \\",
      " & ".join(["True grade", GRADE["pump"][ep["truth"]], GRADE["pump"][ep["truth"]], GRADE["cooler"][ec["truth"]]]) + r" \\",
      " & ".join(["Conf.; set", f"{ep['conf']:.3f}; \\{{{ep['set'][0]}\\}}", f"{er['conf']:.3f}; \\{{{er['set'][0]}\\}}",
                  f"{ec['conf']:.3f}; \\{{{ec['set'][0]}\\}}"]) + r" \\", r"\midrule"]
for ok_, lab in OBL:
    ex.append(" & ".join([lab, pf(ep["obligations"][ok_]), pf(er["obligations"][ok_]), pf(ec["obligations"][ok_])]) + r" \\")
ex += [r"\midrule", r"Route & repair (drop " + er["dropped"] + r") & \textbf{act: stop} & \textbf{hand off} \\",
       r"Outcome & & correct stop & no wrong stop \\", r"B2 would & stop (right) & & stop (wrong) \\",
       r"\bottomrule", r"\end{tabular}"]
m["exPumpConf"] = f"{ep['conf']:.2f}"
m["exPumpRepConf"] = f"{er['conf']:.3f}"
m["exCoolerConf"] = f"{ec['conf']:.3f}"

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
OUT.write_text("\n".join(o) + "\n")
print(len(m), "macros")
