"""Risk-coverage curves from the decision trace (no rerun needed).

Usage: python scripts/make_curves.py [experiments/cpu/trace.jsonl.gz] [output.png]
Writes risk_coverage.png (+ risk_coverage.json with the plotted points) next to the trace.

Every claim in the trace carries its confidence, conformal set, tier, and the PASS/FAIL result of
every obligation (and of the repaired claim, when repair ran). Sweeping one confidence threshold
tau over all tiers gives, per policy, coverage (share of claims acted on) and selective risk (share
of acted-on claims that are wrong):

  confidence      act if conf >= tau                                   (B1-style)
  conformal       ... and a singleton conformal set at high/critical   (B2-style)
  gate            ... and every non-confidence obligation of the tier  (C1, C2, A3 signature)
  gate + repair   gate, or the repaired claim passes the same checks

Logistic regression; left panel clean test cycles, right panel the held-out fault families
(tuning families offset/spike and the natural partitions excluded).
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

TUNING = {"offset", "spike"}
NATURAL = {"shift_unstable", "novel_severity"}
TAUS = np.r_[0.0, np.linspace(0.30, 0.99, 70), 0.995, 0.999]
POLICIES = [("confidence", "Confidence only (B1)"), ("conformal", "Conformal (B2)"),
            ("gate", "Gate (no repair)"), ("gate_repair", "Gate + repair")]


def load(trace: Path, model: str = "logreg"):
    """Per claim: conf, correct, checks_ok, singleton_ok; and the same for the repaired claim."""
    rows = {"clean": [], "held_out": []}
    with gzip.open(trace, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if not r["id"].startswith(model + "/"):
                continue
            fam = r["cond"].split(":")[0]
            part = "clean" if fam == "clean" else None if fam in TUNING | NATURAL else "held_out"
            if part is None:
                continue

            def unpack(d):
                req = [o for o in (d.get("required") or []) if o != "O3_confidence"]
                ob = d["obligations"]
                checks = all(ob.get(o) == "PASS" for o in req)
                single = d["tier"] == "medium" or ob.get("O5_conformal_singleton") == "PASS"
                return float(d["conf"]), d["claim"] == r["truth"], checks, single

            c, ok, chk, sg = unpack(r)
            rep = r.get("repair")
            rc, rok, rchk = (unpack(rep)[:3] if rep else (0.0, False, False))
            rows[part].append((c, ok, chk, sg, rc, rok, rchk))
    return {k: np.array(v, dtype=float) for k, v in rows.items()}


def curve(a: np.ndarray, policy: str):
    c, ok, chk, sg, rc, rok, rchk = a.T
    pts = []
    for t in TAUS:
        conf = c >= t
        if policy == "confidence":
            act, right = conf, ok
        elif policy == "conformal":
            act, right = conf & (sg > 0), ok
        elif policy == "gate":
            act, right = conf & (chk > 0), ok
        else:  # gate, else the repaired claim through the same checks
            first = conf & (chk > 0)
            second = ~first & (rc >= t) & (rchk > 0)
            act, right = first | second, np.where(first, ok, rok)
        n_act = act.sum()
        cov = n_act / len(c)
        risk = ((act & (right == 0)).sum() / n_act) if n_act else np.nan
        pts.append((float(t), float(cov), float(risk)))
    return pts


def main(trace: Path, out: Path | None = None) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = load(trace)
    res = {part: {p: curve(a, p) for p, _ in POLICIES} for part, a in data.items()}
    out = Path(out) if out else trace.parent / "risk_coverage.png"
    out.with_suffix(".json").write_text(json.dumps({"n_claims": {k: len(v) for k, v in data.items()},
                                                    "points (tau, coverage, selective_risk)": res}, indent=1),
                                        encoding="utf-8")
    colors = {"confidence": "#f47230", "conformal": "#b25a1f", "gate": "#7fb2ee", "gate_repair": "#257de0"}
    styles = {"confidence": "--", "conformal": "-", "gate": "--", "gate_repair": "-"}
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": "#6b6b6b",
                         "xtick.color": "#6b6b6b", "ytick.color": "#6b6b6b"})
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.5), dpi=300, sharey=True)
    for ax, (part, title) in zip(axes, [("clean", "Clean test cycles"), ("held_out", "Held-out sensor faults")]):
        ax.grid(True, color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for p, label in POLICIES:
            pts = np.array(res[part][p])
            m = ~np.isnan(pts[:, 2])
            ax.plot(100 * pts[m, 1], 100 * pts[m, 2], styles[p], color=colors[p], lw=1.6, label=label)
        ax.set_title(f"{title} (n={len(data[part]):,})", fontsize=8.5)
        ax.set_xlabel("Coverage (%)")
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
    axes[0].set_ylabel("Selective risk (%)\n(wrong among acted-on)")
    axes[0].set_ylim(0, 50)
    axes[1].legend(loc="lower right", bbox_to_anchor=(1.0, 0.02), frameon=False, fontsize=7)  # empty corner
    fig.tight_layout(pad=0.4)
    fig.subplots_adjust(wspace=0.14)  # keep the "100" and "0" tick labels of the two panels apart
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    for part in res:
        for p, label in POLICIES:
            pts = np.array(res[part][p])
            i = np.argmin(np.abs(pts[:, 0] - 0.80))
            print(f"{part:9s} {label:22s} tau=0.80: coverage {100 * pts[i, 1]:5.1f}%  risk {100 * pts[i, 2]:5.1f}%")
    print(f"figure: {out}")
    return out


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "experiments/cpu/trace.jsonl.gz"),
         Path(sys.argv[2]) if len(sys.argv) > 2 else None)
