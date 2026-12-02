"""Two independent executable checkers.

C1 (IntegrityChecker): per-channel signal integrity. Uses each sensor in isolation;
    knows nothing about the classifier or other sensors.
C2 (PhysicsChecker): cross-modal physical consistency. Linear balance relations
    between electrical, hydraulic, flow, and thermal channels, fit on training cycles.
Both return per-cycle PASS/FAIL plus the sensors they implicate (used for repair).
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.linear_model import LinearRegression

from .data import SENSORS


def cycle_means(signals: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    m = {s: signals[s].astype(np.float64).mean(1) for s in SENSORS}
    fs1_up = np.repeat(signals["FS1"].astype(np.float64), 10, axis=1)
    m["HP"] = (signals["PS1"].astype(np.float64) * fs1_up).mean(1)  # hydraulic power proxy p*Q
    m["FS1_early"] = signals["FS1"][:, :100].astype(np.float64).mean(1)
    return m


# (name, target, inputs, sensors involved)
EQUATIONS = [
    ("power_balance", "EPS1", ["PS1", "FS1", "HP", "TS1"], ["EPS1", "PS1", "FS1", "TS1"]),
    ("efficiency", "SE", ["FS1", "PS1", "EPS1"], ["SE", "FS1", "PS1", "EPS1"]),
    ("thermal_TS1", "TS1", ["TS2", "TS3", "TS4"], ["TS1", "TS2", "TS3", "TS4"]),
    ("thermal_TS2", "TS2", ["TS1", "TS3", "TS4"], ["TS1", "TS2", "TS3", "TS4"]),
    ("thermal_TS3", "TS3", ["TS1", "TS2", "TS4"], ["TS1", "TS2", "TS3", "TS4"]),
    ("thermal_TS4", "TS4", ["TS1", "TS2", "TS3"], ["TS1", "TS2", "TS3", "TS4"]),
    ("cooling_eff", "CE", ["TS1", "TS2", "TS3", "TS4"], ["CE", "TS1", "TS2", "TS3", "TS4"]),
    ("cooling_pow", "CP", ["TS1", "TS2", "TS3", "TS4", "CE"], ["CP", "TS1", "TS2", "TS3", "TS4", "CE"]),
    ("pressure_PS2", "PS2", ["PS1"], ["PS1", "PS2"]),
    ("pressure_PS1", "PS1", ["PS2"], ["PS1", "PS2"]),
    ("pressure_PS5", "PS5", ["PS6"], ["PS5", "PS6"]),
    ("pressure_PS6", "PS6", ["PS5"], ["PS5", "PS6"]),
    ("flow_FS2", "FS2", ["PS5", "TS1"], ["FS2", "PS5", "TS1"]),
]


class IntegrityChecker:
    name = "C1_integrity"

    def __init__(self, cfg: dict):
        self.margin = float(cfg.get("range_margin", 0.10))
        self.flat_rel = float(cfg.get("flatline_rel", 0.5))
        self.spike = float(cfg.get("spike_factor", 2.0))

    def fit(self, signals):
        self.p = {}
        for s in SENSORS:
            x = signals[s].astype(np.float64)
            lo, hi = float(x.min()), float(x.max())
            pad = self.margin * (hi - lo)
            self.p[s] = dict(lo=lo - pad, hi=hi + pad,
                             std_floor=float(np.quantile(x.std(1), 0.001)) * self.flat_rel,
                             jump_ceiling=float(np.quantile(np.abs(np.diff(x, axis=1)).max(1), 0.999)) * self.spike)
        return self

    def check(self, signals) -> np.ndarray:
        """Return bool array (n_cycles, n_sensors): True = sensor FAILS integrity."""
        out = []
        for s in SENSORS:
            x = signals[s].astype(np.float64)
            p = self.p[s]
            finite = np.isfinite(x).all(1)
            with np.errstate(invalid="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows are flagged via ~finite
                bad = (~finite) | (np.nanmin(x, 1) < p["lo"]) | (np.nanmax(x, 1) > p["hi"])
                bad |= x.std(1) < p["std_floor"]
                bad |= np.nanmax(np.abs(np.diff(x, axis=1)), 1) > p["jump_ceiling"]
            out.append(bad | ~finite)
        return np.stack(out, 1)

    def summary(self):
        return {"checker": self.name, "tests": ["non_finite", "range", "flatline", "jump"],
                "sensor_coverage": f"{len(SENSORS)}/{len(SENSORS)}",
                "flatline_blind_sensors": [s for s, p in self.p.items() if p["std_floor"] == 0.0]}


VIRTUAL = {"CE", "CP", "SE"}  # computed by the rig from physical sensors, not measured


class PhysicsChecker:
    name = "C2_physics"

    def __init__(self, cfg: dict, exclude_virtual: bool | None = None):
        self.q = float(cfg.get("residual_quantile", 0.995))
        self.slack = float(cfg.get("slack", 1.5))
        self.coh_margin = float(cfg.get("coherence_margin", 0.05))
        xv = cfg.get("exclude_virtual", False) if exclude_virtual is None else exclude_virtual
        # Relations on virtual channels are circular (CE/CP/SE are functions of measured signals).
        self.eqs = [e for e in EQUATIONS if not (xv and set(e[3]) & VIRTUAL)]
        self.exclude_virtual = bool(xv)

    def fit(self, signals):
        m = cycle_means(signals)
        self.models, self.r2 = {}, {}
        for name, tgt, ins, _ in self.eqs:
            A = np.column_stack([m[i] for i in ins])
            r = LinearRegression().fit(A, m[tgt])
            res = np.abs(m[tgt] - r.predict(A))
            self.models[name] = (r, float(np.quantile(res, self.q)) * self.slack)
            self.r2[name] = float(r.score(A, m[tgt]))
        coh = self._coherence(signals)
        lo, hi = np.quantile(coh, [0.0025, 0.9975])
        self.coh_band = (float(lo) - self.coh_margin, float(hi) + self.coh_margin)
        return self

    @staticmethod
    def _coherence(signals):
        a = signals["PS1"].astype(np.float64)
        b = signals["PS2"].astype(np.float64)
        a = a - a.mean(1, keepdims=True)
        b = b - b.mean(1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))

    def check(self, signals, exclude: set[str] = frozenset()):
        """Return (fail[n, n_eq] bool, evaluated[n_eq] bool, implicated list[set])."""
        m = cycle_means(signals)
        names = [e[0] for e in self.eqs] + ["coherence_PS1_PS2"]
        sens = [set(e[3]) for e in self.eqs] + [{"PS1", "PS2"}]
        n = len(next(iter(m.values())))
        fail = np.zeros((n, len(names)), bool)
        evaluated = np.array([not (s & set(exclude)) for s in sens])
        for j, (name, tgt, ins, _) in enumerate(self.eqs):
            r, bound = self.models[name]
            A = np.column_stack([m[i] for i in ins])
            ok = np.isfinite(A).all(1) & np.isfinite(m[tgt])
            res = np.full(n, np.inf)
            if ok.any():
                res[ok] = np.abs(m[tgt][ok] - r.predict(A[ok]))
            fail[:, j] = ~(res <= bound)  # NaN/inf -> fail (fail closed)
        coh = self._coherence(signals)
        fail[:, -1] = ~((coh >= self.coh_band[0]) & (coh <= self.coh_band[1]))
        fail[:, ~evaluated] = False
        implicated = []
        for i in range(n):
            f = fail[i] & evaluated
            if not f.any():
                implicated.append(set())
                continue
            score = {}
            for j in range(len(names)):
                if not evaluated[j]:
                    continue
                for s in sens[j]:
                    score[s] = score.get(s, 0) + (1 if f[j] else -1)
            best = max(score.values())
            implicated.append({s for s, v in score.items() if v == best and v > 0})
        return fail, evaluated, implicated

    def summary(self):
        covered = sorted(set().union(*[set(e[3]) for e in self.eqs]))
        return {"checker": self.name, "exclude_virtual": self.exclude_virtual, "equations": {k: {"r2": round(self.r2[k], 5), "bound": round(b, 6)}
                                                     for k, (_, b) in self.models.items()},
                "coherence_band": [round(v, 6) for v in self.coh_band],
                "sensor_coverage": f"{len(covered)}/{len(SENSORS)}",
                "uncovered_sensors": sorted(set(SENSORS) - set(covered))}
