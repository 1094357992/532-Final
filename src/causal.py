"""A3 interface: typed causal claims with executable falsifiers.

Each claim states a signed effect of a component's degradation on a physical
channel. It is *validated* on training data with stratified contrasts (other
components held fixed, which the rig's designed experiment allows) and then
*used* as a per-cycle obligation (O4) for critical-tier claims.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .checkers import cycle_means


@dataclass(frozen=True)
class TypedCausalClaim:
    claim_id: str
    cause: str           # component whose condition grade is intervened on
    effect: str          # channel feature
    sign: int            # +1: higher grade -> higher channel value
    mechanism: str
    scope: str = "UCI-447 test rig, stable cycles, fixed 60 s load profile"
    falsifier: str = "sign disagreement in >10% of strata (other components held fixed)"


CLAIMS = [
    TypedCausalClaim("A3-cooler-CE", "cooler", "CE", +1,
                     "reduced cooler efficiency lowers measured cooling efficiency"),
    TypedCausalClaim("A3-pump-FS1", "pump", "FS1", -1,
                     "internal leakage returns flow to tank, reducing delivered volume flow"),
    TypedCausalClaim("A3-valve-FS1early", "valve", "FS1_early", +1,
                     "switching lag delays flow onset in the first 10 s of the cycle"),
]
OTHERS = ["cooler", "valve", "pump", "accumulator"]


class CausalSignatures:
    def __init__(self, cfg: dict):
        self.min_support = float(cfg.get("min_support", 0.9))
        self.margin = float(cfg.get("interval_margin", 0.05))

    def fit(self, signals, labels: pd.DataFrame):
        m = cycle_means(signals)
        self.validation, self.intervals = {}, {}
        for c in CLAIMS:
            others = [o for o in OTHERS if o != c.cause]
            df = pd.DataFrame({"g": labels[c.cause].to_numpy(), "v": m[c.effect],
                               "k": labels[others].astype(str).agg("-".join, axis=1).to_numpy()})
            agree, total = 0, 0
            for _, grp in df.groupby("k"):
                if grp["g"].nunique() < 2:
                    continue
                rho = spearmanr(grp["g"], grp["v"]).statistic
                total += 1
                agree += int(np.sign(rho) == c.sign)
            support = agree / total if total else 0.0
            self.validation[c.claim_id] = {**asdict(c), "strata": total, "support": round(support, 4),
                                           "status": "SUPPORTED" if support >= self.min_support and total else "UNSUPPORTED"}
            if self.validation[c.claim_id]["status"] == "SUPPORTED":
                iv = {}
                for g, grp in df.groupby("g"):
                    lo, hi = np.quantile(grp["v"], [0.005, 0.995])
                    pad = self.margin * (hi - lo + 1e-9)
                    iv[int(g)] = (float(lo - pad), float(hi + pad))
                self.intervals[c.cause] = (c.effect, iv)
        return self

    def check(self, signals, component: str, grades: np.ndarray, exclude=frozenset()):
        """Per-cycle O4 status: 'PASS' | 'FAIL' | 'NOT_IMPLEMENTED'."""
        n = len(grades)
        if component not in self.intervals:
            return np.array(["NOT_IMPLEMENTED"] * n)
        effect, iv = self.intervals[component]
        base = "FS1" if effect.startswith("FS1") else effect
        if base in exclude:
            return np.array(["NOT_IMPLEMENTED"] * n)
        v = cycle_means(signals)[effect]
        out = []
        for g, x in zip(grades, v):
            lo, hi = iv.get(int(g), (np.inf, -np.inf))
            out.append("PASS" if np.isfinite(x) and lo <= x <= hi else "FAIL")
        return np.array(out)
