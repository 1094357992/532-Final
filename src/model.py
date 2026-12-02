"""A2 interface: per-component classifiers with split-conformal calibration."""
from __future__ import annotations

import hashlib
import pickle

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _make(kind: str, mcfg: dict, seed: int):
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(
            C=float(mcfg.get("C", 1.0)), max_iter=int(mcfg.get("max_iter", 2000)), random_state=seed))
    if kind == "hgb":
        return HistGradientBoostingClassifier(max_iter=int(mcfg.get("hgb_iter", 200)), random_state=seed)
    raise ValueError(kind)


class ComponentModel:
    """Classifier + LAC split-conformal set for one component."""

    def __init__(self, kind: str, mcfg: dict, alpha: float, seed: int, keep: np.ndarray | None = None):
        self.kind, self.alpha, self.seed = kind, alpha, seed
        self.clf = _make(kind, mcfg, seed)
        self.keep = keep  # boolean column mask (repair models drop a sensor)
        self.mu = None

    def _prep(self, F):
        F = F if self.keep is None else F[:, self.keep]
        F = np.where(np.isfinite(F), F, np.nan)
        return np.where(np.isnan(F), self.mu, F)  # naive mean imputation (baseline behaviour)

    def fit(self, F, y, F_cal, y_cal):
        Fk = F if self.keep is None else F[:, self.keep]
        self.mu = np.nanmean(Fk, axis=0)
        self.clf.fit(self._prep(F), y)
        self.classes_ = self.clf.classes_
        p = self.proba(F_cal)
        idx = np.searchsorted(self.classes_, y_cal)
        scores = 1.0 - p[np.arange(len(y_cal)), idx]
        n = len(scores)
        q = min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n)
        self.qhat = float(np.quantile(scores, q, method="higher"))
        self.cal = calibration_summary(p, idx, self.qhat)
        return self

    def proba(self, F):
        return self.clf.predict_proba(self._prep(F))

    def predict(self, F):
        p = self.proba(F)
        sets = p >= 1.0 - self.qhat
        return p, sets

    def digest(self) -> str:
        return hashlib.sha256(pickle.dumps(self.clf)).hexdigest()[:16]


def calibration_summary(p, idx, qhat, bins: int = 15) -> dict:  # B=15 as in A2
    conf = p.max(1)
    correct = p.argmax(1) == idx
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    nll = float(-np.mean(np.log(np.clip(p[np.arange(len(idx)), idx], 1e-12, 1))))
    sets = p >= 1 - qhat
    return {"interface": "A2.CalibratedEvidence", "ece_bins": bins, "ece": float(ece), "nll": nll, "qhat": qhat,
            "cal_coverage": float(sets[np.arange(len(idx)), idx].mean()),
            "mean_set_size": float(sets.sum(1).mean())}
