"""Figure: false admission vs. coverage on held-out fault families.

Usage: python scripts/make_figure.py [experiments/cpu/audit.json] [output.png]
Default output: fa_vs_cov.png next to the audit (a .pdf path also works).
Also called by scripts/summarize.py, so every summary run redraws the figure.

Each point is one decision policy (logistic regression): the mean over held-out fault
families of the per-family mean over (seed x channel) runs. Error bars: bootstrap 95% CI
of false admission (B=2000, runs resampled within each family, seed 0). Families used for
tuning (config `tuning.families`) are excluded.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

METHODS = [("B0_always_act", "B0 always act"), ("B1_confidence", "B1 confidence"), ("B1_sgr", "B1 SGR"), ("B2_conformal", "B2 conformal"),
           ("B3_anomaly", "B3 anomaly"), ("G_full", "Gate (no repair)"), ("G_full_repair", "Gate + repair")]
NATURAL = {"clean", "shift_unstable", "novel_severity"}  # not injected faults
LABEL_OFFSET = {"B0_always_act": (-6, 0, "right"), "B1_confidence": (-14, 12, "right"), "B1_sgr": (6, 4, "left"),
                "B2_conformal": (-8, -4, "right"),
                "B3_anomaly": (12, -11, "left"), "G_full": (-2, 24, "left"), "G_full_repair": (7, -6, "left")}
LEADER = {"B3_anomaly", "G_full", "B1_confidence"}  # near-coincident points: label them with leader lines
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"


def points(audit: dict, model: str = "logreg", B: int = 2000) -> dict:
    tune = set(audit["policy"].get("tuning", {}).get("families", []))
    rng = np.random.default_rng(0)
    out = {}
    for v, _ in METHODS:
        per = {}
        for tag, res in audit["results"].items():
            if not tag.startswith(model + "/"):
                continue
            for cond, x in res.items():
                fam = cond.split(":")[0]
                if fam in NATURAL or fam in tune or v not in x["variants"]:
                    continue
                m = x["variants"][v]
                per.setdefault(fam, []).append((100 * m["false_admission_rate"], 100 * m["coverage"]))
        arr = [np.array(a) for a in per.values()]
        fa = float(np.mean([a[:, 0].mean() for a in arr]))
        cov = float(np.mean([a[:, 1].mean() for a in arr]))
        boot = [np.mean([a[rng.integers(0, len(a), len(a)), 0].mean() for a in arr]) for _ in range(B)]
        out[v] = {"coverage": cov, "false_admission": fa, "ci": [float(np.quantile(boot, 0.025)),
                                                                  float(np.quantile(boot, 0.975))],
                  "families": sorted(per)}
    return out


def draw(pts: dict, path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(figsize=(3.35, 2.25), dpi=300)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for v, label in METHODS:
        p = pts[v]
        ours = v.startswith("G_")
        c = BLUE if ours else ORANGE
        fa, (lo, hi) = p["false_admission"], p["ci"]
        hollow = v == "G_full"   # gate without repair: open, unfilled circle, so B3's square shows through it
        ax.errorbar(p["coverage"], fa, yerr=[[fa - lo], [hi - fa]], fmt="o" if ours else "s",
                    ms=7 if hollow else 5.5, color=c, mfc="none" if hollow else c,
                    mec=c if hollow else "white", mew=1.2 if hollow else 1.0,
                    ecolor=c, elinewidth=1.2, capsize=2, zorder=3 if hollow else 4)
        dx, dy, ha = LABEL_OFFSET[v]
        arrow = dict(arrowstyle="-", color=INK2, lw=0.5, shrinkA=0, shrinkB=3) if v in LEADER else None
        ax.annotate(label, (p["coverage"], fa), xytext=(dx, dy), textcoords="offset points", ha=ha,
                    va="center", fontsize=7, color=INK, arrowprops=arrow)
    ax.set_xlim(-3, 105)
    ax.set_ylim(-5, max(45, max(p["ci"][1] for p in pts.values()) + 3))
    ax.set_xlabel("Coverage under held-out faults (%)")
    ax.set_ylabel("False admission (%)")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, mec="white", label="Gate + repair (ours)"),
                       Line2D([], [], marker="o", ls="", color=BLUE, mfc="none", mew=1.2, label="Gate, no repair"),
                       Line2D([], [], marker="s", ls="", color=ORANGE, mec="white", label="Baselines")],
              loc="upper left", frameon=False, fontsize=7, handletextpad=0.2, borderaxespad=0.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def main(audit_path: Path, out: Path | None = None) -> Path:
    audit = json.loads(Path(audit_path).read_text(encoding="utf-8"))
    pts = points(audit)
    out = Path(out) if out else Path(audit_path).parent / "fa_vs_cov.png"
    draw(pts, out)
    out.with_suffix(".json").write_text(json.dumps(pts, indent=1), encoding="utf-8")  # the plotted numbers
    for v, label in METHODS:
        p = pts[v]
        print(f"{label:17s} coverage {p['coverage']:5.1f}%  FA {p['false_admission']:5.1f}% "
              f"[{p['ci'][0]:.1f}, {p['ci'][1]:.1f}]")
    print(f"figure: {out}")
    return out


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "experiments/cpu/audit.json"),
         Path(sys.argv[2]) if len(sys.argv) > 2 else None)
