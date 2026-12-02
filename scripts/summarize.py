"""Summarize a run's audit.json: means with bootstrap 95% CIs, tuning choices, FA by true condition.

Usage: python scripts/summarize.py experiments/cpu/audit.json
Writes summary.json, summary.md, and the figure fa_vs_cov.png (+ fa_vs_cov.json with the plotted
numbers, see scripts/make_figure.py) next to the audit. Deterministic (fixed bootstrap seed).

Unit of resampling: one (seed, injected channel) run of a fault family; for clean and the natural
partitions, one seed. Fault families used for tuning (config `tuning.families`) are marked; all
other families are held out from every gate setting.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

B = 2000
VARIANTS = ["B0_always_act", "B1_confidence", "B1_sgr", "B2_conformal", "B3_anomaly",
            "G_no_C1", "G_no_C2", "G_no_A3", "G_C2_virtual", "G_full", "G_full_repair"]
METRICS = ["false_admission_rate", "coverage", "unnecessary_rejection_rate", "task_accuracy"]


def boot(x: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    if len(x) == 1:
        return float(x[0]), float(x[0]), float(x[0])
    idx = rng.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def main(path: Path):
    a = json.loads(path.read_text())
    tuning = a["policy"].get("tuning", {})
    tune_fams = set(tuning.get("families", []))
    rng = np.random.default_rng(0)
    out = {"run_id": a["run_id"], "code_sha256": a["code_sha256"], "bootstrap": {"B": B, "seed": 0},
           "tuning_families": sorted(tune_fams), "families": {}, "tuning_selected": {},
           "FA_by_condition": {}, "C2_false_flag_by_condition": {}}
    for tag, t in tuning.get("per_job", {}).items():
        out["tuning_selected"][tag] = t["selected"]
    kinds = sorted({t.split("/")[0] for t in a["results"]})
    for kind in kinds:
        runs = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        fa_cond = defaultdict(lambda: defaultdict(list))
        c2_cond = defaultdict(list)
        for tag, res in a["results"].items():
            if not tag.startswith(kind + "/"):
                continue
            for cond, v in res.items():
                fam = cond.split(":")[0]
                for var in VARIANTS:
                    if var in v["variants"]:
                        for met in METRICS:
                            runs[fam][var][met].append(v["variants"][var][met])
                for var in ("B2_conformal", "G_full_repair"):
                    for k, x in v["variants"][var].get("FA_by_condition", {}).items():
                        fa_cond[f"{'clean' if cond == 'clean' else 'faults' if ':' in cond else cond}|{var}"][k].append(x)
                for k, x in v["detection"].get("C2_false_flag_by_condition", {}).items():
                    c2_cond[k].append(x)
                for d in ("C1_any", "C2_any", "C2_virtual_any", "ANOM_any"):
                    if d in v["detection"]:
                        runs[fam]["detection"][d].append(v["detection"][d])
        fams = {}
        for fam, vv in runs.items():
            fams[fam] = {"tuning_family": fam in tune_fams, "n_runs": len(vv["B0_always_act"]["coverage"]),
                         **{var: {met: [round(100 * z, 2) for z in boot(x, rng)] for met, x in mm.items()}
                            for var, mm in vv.items()}}
        out["families"][kind] = fams
        out["FA_by_condition"][kind] = {k: {c: round(100 * float(np.mean(x)), 2) for c, x in d.items()}
                                        for k, d in fa_cond.items()}
        out["C2_false_flag_by_condition"][kind] = {k: round(100 * float(np.mean(x)), 2) for k, x in c2_cond.items()}
    (path.parent / "summary.json").write_text(json.dumps(out, indent=1, sort_keys=True))

    # Markdown: FA (95% CI) and coverage per family, logistic regression first.
    lines = [f"# Summary of `{a['run_id']}` (code `{a['code_sha256'][:8]}`)", "",
             f"Mean over (seed x channel) runs, bootstrap 95% CI (B={B}). Tuning families: "
             f"{', '.join(sorted(tune_fams)) or 'none'}; all others held out. Values in %.", ""]
    show = ["B0_always_act", "B1_sgr", "B2_conformal", "B3_anomaly", "G_full", "G_full_repair"]
    for kind, fams in out["families"].items():
        lines += [f"## {kind}", "", "| family | n | " + " | ".join(f"{v} FA [CI] / cov" for v in show) + " |",
                  "|---|---|" + "---|" * len(show)]
        for fam in sorted(fams, key=lambda f: (f != "clean", fams[f]["tuning_family"], f)):
            f = fams[fam]
            cells = [f"{f[v]['false_admission_rate'][0]:.1f} [{f[v]['false_admission_rate'][1]:.1f}, "
                     f"{f[v]['false_admission_rate'][2]:.1f}] / {f[v]['coverage'][0]:.1f}" for v in show]
            lines.append(f"| {fam}{' (tuning)' if f['tuning_family'] else ''} | {f['n_runs']} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Tuned configuration per job", ""] + [f"- {k}: {v}" for k, v in out["tuning_selected"].items()]
    (path.parent / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from make_figure import main as make_figure  # noqa: E402
    make_figure(path)


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "experiments/cpu/audit.json"))
