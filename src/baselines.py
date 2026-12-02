"""Comparison baselines that use no physics and no checkers.

B1_sgr     Selection with Guaranteed Risk (Geifman & El-Yaniv, 2017): per-component confidence
           threshold chosen on the calibration split so that the selective risk is <= r* with
           probability >= 1 - delta (binomial / Clopper-Pearson bound, bisection with delta / ceil(log2 m)).
B3_anomaly Physics-free anomaly gate: Ledoit-Wolf Mahalanobis distance of the standardized A1 feature
           vector, turned into a split-conformal p-value on clean calibration cycles.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import beta
from sklearn.covariance import LedoitWolf


def _risk_bound(errors: int, m: int, delta: float) -> float:
    """One-sided (1 - delta) Clopper-Pearson upper bound on the error rate."""
    if m == 0:
        return 1.0
    if errors >= m:
        return 1.0
    return float(beta.ppf(1.0 - delta, errors + 1, m - errors))


def sgr_threshold(conf: np.ndarray, correct: np.ndarray, r_star: float, delta: float) -> dict:
    """SGR: the lowest confidence threshold (largest coverage) whose risk bound is <= r_star."""
    order = np.argsort(-conf, kind="stable")
    c, ok = conf[order], correct[order].astype(bool)
    m = len(c)
    steps = max(1, math.ceil(math.log2(max(m, 2))))
    d = delta / steps
    lo, hi, best = 1, m, None  # number of covered calibration points
    for _ in range(steps + 1):
        if lo > hi:
            break
        k = (lo + hi) // 2
        theta = c[k - 1]
        cov = c >= theta
        b = _risk_bound(int((~ok[cov]).sum()), int(cov.sum()), d)
        if b <= r_star:
            best, lo = (theta, int(cov.sum()), b), k + 1
        else:
            hi = k - 1
    if best is None:
        return {"theta": float("inf"), "cal_coverage": 0.0, "risk_bound": 1.0, "r_star": r_star, "delta": delta}
    theta, n_cov, b = best
    return {"theta": float(theta), "cal_coverage": n_cov / m, "risk_bound": b, "r_star": r_star, "delta": delta}


class AnomalyGate:
    name = "B3_anomaly"

    def __init__(self, alpha: float = 0.05):
        self.alpha = float(alpha)

    def fit(self, Z_train: np.ndarray, Z_cal: np.ndarray):
        Z = np.nan_to_num(Z_train)
        self.cov = LedoitWolf().fit(Z)
        self.cal_scores = np.sort(self.score(Z_cal))
        return self

    def score(self, Z: np.ndarray) -> np.ndarray:
        s = np.full(len(Z), np.inf)
        ok = np.isfinite(Z).all(1)
        if ok.any():
            s[ok] = self.cov.mahalanobis(Z[ok])
        return s

    def p_values(self, Z: np.ndarray) -> np.ndarray:
        s = self.score(Z)
        n = len(self.cal_scores)
        ge = n - np.searchsorted(self.cal_scores, s, side="left")
        return (1.0 + ge) / (n + 1.0)

    def passes(self, Z: np.ndarray) -> np.ndarray:
        return self.p_values(Z) > self.alpha  # non-finite features -> p = 1/(n+1) -> FAIL

    def summary(self) -> dict:
        return {"baseline": self.name, "alpha": self.alpha, "shrinkage": float(self.cov.shrinkage_),
                "n_cal": int(len(self.cal_scores))}
