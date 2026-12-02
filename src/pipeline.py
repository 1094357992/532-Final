"""End-to-end CPU pipeline: evidence -> typed claims -> obligations -> gate -> policy -> receipt."""
from __future__ import annotations

import gzip
import io
import json
import os
import sys
import platform
import time
from pathlib import Path

import numpy as np
import scipy
import sklearn

from . import __version__
from .causal import CausalSignatures
from .checkers import IntegrityChecker, PhysicsChecker, cycle_means
from .data import MODALITY, SENSORS, TARGETS, blocked_split, load, sha256_file, sha256_json
from .features import collapse_diagnostics, extract, representation_evidence, sensor_columns
from .baselines import AnomalyGate, sgr_threshold
from .gate import ALL_OBLIGATIONS, OBLIGATIONS, OUTCOMES, TIER, UNWARRANTED, Claim, gate, obligations_with, route
from .inject import inject
from .model import ComponentModel
from .receipt import build_course_receipt

TIERS = ("medium", "high", "critical")


def _same(obl):
    return {t: list(obl) for t in TIERS}


def _drop(omap, o):
    return {t: [x for x in v if x != o] for t, v in omap.items()}


def _keep(omap, keep):
    return {t: [x for x in v if x in keep] for t, v in omap.items()}


def _add(omap, o):
    return {t: v + [o] for t, v in omap.items()}


def _swap(omap, a, b):
    return {t: [b if x == a else x for x in v] for t, v in omap.items()}


def variant_specs(final: dict, candidates: dict) -> dict:
    """name -> (tier obligation map, repair allowed, repair guard). Baselines first, then the
    gate (ablations derive from the tuned final map), then every tuning candidate."""
    omap = obligations_with(final["c2_medium"])
    specs = {
        "B0_always_act": (_same([]), False, False),
        "B1_confidence": (_same(["O3_confidence"]), False, False),
        "B1_sgr": (_same(["SGR_threshold"]), False, False),
        # B2/B3 keep the gate's tier structure for the uncertainty checks (singleton set at high and
        # critical), so B2 is exactly the gate without C1, C2, and the A3 signature.
        "B2_conformal": (_keep(OBLIGATIONS, {"O3_confidence", "O5_conformal_singleton"}), False, False),
        "B3_anomaly": (_add(_keep(OBLIGATIONS, {"O3_confidence", "O5_conformal_singleton"}), "ANOM_conformal"),
                       False, False),
        "G_no_C1": (_drop(omap, "O1_integrity"), False, False),
        "G_no_C2": (_drop(omap, "O2_physics"), False, False),
        "G_no_A3": (_drop(omap, "O4_causal_signature"), False, False),
        "G_C2_virtual": (_swap(omap, "O2_physics", "O2_physics_virtual"), False, False),
        "G_full": (omap, False, False),
        "G_full_repair": (omap, True, final["repair_guard"]),
    }
    for name, c in candidates.items():
        specs[name] = (obligations_with(c["c2_medium"]), True, c["repair_guard"])
    return specs


def candidate_grid(cfg) -> dict:
    g = cfg.get("tuning", {}).get("candidates", {"c2_medium": [False], "repair_guard": [False]})
    return {f"cand_c2m{int(m)}_guard{int(r)}": {"c2_medium": bool(m), "repair_guard": bool(r)}
            for m in g["c2_medium"] for r in g["repair_guard"]}


def _r(x, d=6):
    return float(round(float(x), d))


class System:
    def __init__(self, cfg, kind, seed, train, cal, provenance):
        self.cfg, self.kind, self.seed = cfg, kind, seed
        fc = cfg["features"]
        self.sensors = fc.get("sensors") or list(SENSORS)
        self.seg = int(fc.get("segments", 6))
        F_tr, self.names = extract(train.signals, self.sensors, self.seg)
        F_ca, _ = extract(cal.signals, self.sensors, self.seg)
        self.rep = representation_evidence(F_tr, self.names, self.sensors, self.seg)
        # A1 interface: collapse diagnostics on the frozen representation (train = reference).
        with np.errstate(all="ignore"):
            self.f_mu = np.nan_to_num(np.nanmean(F_tr, axis=0))
            sd = np.nanstd(F_tr, axis=0)
        self.f_ref_std = np.where(np.isfinite(sd), sd, 0.0)
        self.f_sd = np.where(self.f_ref_std > 0, self.f_ref_std, 1.0)
        a1 = cfg.get("a1", {})
        self.a1_drift = float(a1.get("drift_ratio", 0.5))
        diag = collapse_diagnostics(F_tr, self.f_mu, self.f_sd)
        floor = float(a1.get("erank_floor_frac", 0.1)) * diag["dim"]
        self.rep.update({
            "artifact_id": f"features/{self.rep['spec_version']}/{self.rep['feature_names_sha256'][:12]}",
            "provenance": {"data_manifest_sha256": provenance["manifest_sha256"], "split": "train", "seed": seed},
            "representation_config": {"spec": self.rep["spec_version"], "segments": self.seg,
                                      "stats": ["seg_mean x6", "std", "min", "max", "slope"],
                                      "diagnostic_normalization": "train z-score, then row l2 (A1 convention)"},
            "collapse_diagnostics": {k: (_r(v, 6) if isinstance(v, float) else v) for k, v in diag.items()},
            "checker": {"erank_floor": _r(floor, 3), "passed": bool(diag["erank"] >= floor and diag["dead_dims"] == 0)},
            "supported_claim": "frozen 170-d per-cycle statistics retain multi-dimensional structure on train cycles",
            "bounded_conditions": ["UCI-447 rig, 60 s cycles", "train-split reference statistics",
                                   f"{diag['constant_in_reference']} feature(s) constant in train are excluded from dead-dim test"],
        })
        self.rep["disposition"] = "act" if self.rep["checker"]["passed"] else "defer"
        self.a1_erank_ref = diag["erank"]
        alpha = float(cfg["calibration"]["alpha"])
        self.models, self.repair = {}, {}
        for c in TARGETS:
            self.models[c] = ComponentModel(kind, cfg["model"], alpha, seed).fit(
                F_tr, train.labels[c].to_numpy(), F_ca, cal.labels[c].to_numpy())
        if cfg["policy"].get("repair", True):
            for s in self.sensors:
                keep = ~sensor_columns(self.names, s)
                for c in TARGETS:
                    self.repair[(c, s)] = ComponentModel(kind, cfg["model"], alpha, seed, keep).fit(
                        F_tr, train.labels[c].to_numpy(), F_ca, cal.labels[c].to_numpy())
        self.c1 = IntegrityChecker(cfg["checkers"]["integrity"]).fit(train.signals)
        self.c2 = PhysicsChecker(cfg["checkers"]["physics"]).fit(train.signals)
        self.c2v = PhysicsChecker(cfg["checkers"]["physics"], exclude_virtual=False).fit(train.signals)  # comparison
        # Baselines B1_sgr (selective guaranteed risk) and B3_anomaly, fit on train/cal only.
        bcfg = cfg.get("baselines", {})
        scfg = bcfg.get("sgr", {"target_risk": 0.05, "delta": 0.05})
        self.sgr = {}
        for c, m in self.models.items():
            pc = m.proba(F_ca)
            ok = m.classes_[pc.argmax(1)] == cal.labels[c].to_numpy()
            self.sgr[c] = sgr_threshold(pc.max(1), ok, float(scfg["target_risk"]), float(scfg["delta"]))
        self.anom = AnomalyGate(bcfg.get("anomaly", {}).get("alpha", 0.05)).fit(
            (F_tr - self.f_mu) / self.f_sd, (F_ca - self.f_mu) / self.f_sd)
        self.candidates = candidate_grid(cfg)
        self.final = next(iter(self.candidates.values()))  # replaced by tune()
        self.specs = variant_specs(self.final, self.candidates)
        self.a3 = CausalSignatures(cfg["checkers"].get("causal", {})).fit(train.signals, train.labels)
        self.tau = cfg["policy"]["tau"]
        self.prov = {"data_manifest": provenance["manifest_sha256"][:16], "feature_spec": self.rep["spec_version"],
                     "modalities": sorted({MODALITY[s] for s in self.sensors})}
        self.sidx = {s: i for i, s in enumerate(SENSORS)}

    def _obligations(self, comp, model, F, signals, c1fail, c2fail, c2vfail, anom_ok, exclude=frozenset()):
        p, sets = model.predict(F)
        k = p.argmax(1)
        pred = model.classes_[k]
        conf = p.max(1)
        used = [self.sidx[s] for s in self.sensors if s not in exclude]
        o1 = ~c1fail[:, used].any(1)
        o2 = ~c2fail.any(1)
        o2v = ~c2vfail.any(1)
        theta = self.sgr[comp]["theta"]
        o4 = self.a3.check(signals, comp, pred, exclude)
        rows = []
        for i in range(len(pred)):
            tier = TIER.get((comp, int(pred[i])))
            rows.append(dict(pred=int(pred[i]), conf=float(conf[i]), set=[int(g) for g in model.classes_[sets[i]]],
                             tier=tier, results={
                                 "O1_integrity": "PASS" if o1[i] else "FAIL",
                                 "O2_physics": "PASS" if o2[i] else "FAIL",
                                 "O3_confidence": "PASS" if tier and conf[i] >= self.tau[tier] else "FAIL",
                                 "O4_causal_signature": str(o4[i]),
                                 "O5_conformal_singleton": "PASS" if sets[i].sum() == 1 and sets[i][k[i]] else "FAIL",
                                 "O2_physics_virtual": "PASS" if o2v[i] else "FAIL",
                                 "SGR_threshold": "PASS" if conf[i] >= theta else "FAIL",
                                 "ANOM_conformal": "PASS" if anom_ok[i] else "FAIL"}))
        return rows

    def evaluate(self, cond, signals, labels, trace, seed_tag):
        """Every variant decides on the same claims; only the final (tuned) system writes the trace."""
        F, _ = extract(signals, self.sensors, self.seg)
        c1fail = self.c1.check(signals)
        c2fail, _, impl2 = self.c2.check(signals)
        c2vfail, _, _ = self.c2v.check(signals)
        with np.errstate(invalid="ignore"):
            anom_ok = self.anom.passes((F - self.f_mu) / self.f_sd)
        repair_cache = {}
        final_name = "G_full_repair"
        out = {v: [] for v in self.specs}
        for comp, model in self.models.items():
            truth = labels[comp].to_numpy()
            rows = self._obligations(comp, model, F, signals, c1fail, c2fail, c2vfail, anom_ok)
            for i, r in enumerate(rows):
                claim = Claim(f"{seed_tag}:{cond}:{i}:{comp}", i, comp, r["pred"], r["conf"], r["set"],
                              provenance={**self.prov, "model": model.digest()})
                correct = r["pred"] == truth[i]
                true_t3 = TIER.get((comp, int(truth[i]))) == "critical"
                c1_bad = sorted(s for s in SENSORS if c1fail[i, self.sidx[s]])
                # C1 localizes single-channel faults directly; otherwise use C2's localization.
                implicated = c1_bad if c1_bad else sorted(impl2[i])
                repairable = bool(self.repair) and len(implicated) == 1 and implicated[0] in self.sensors
                # Guard: C1 alone isolates exactly one sensor and C2 does not point elsewhere.
                guarded = repairable and len(c1_bad) == 1 and (not impl2[i] or c1_bad[0] in impl2[i])
                rr = None
                if repairable:
                    s = implicated[0]
                    if (s, comp) not in repair_cache:
                        c2f, _, _ = self.c2.check(signals, exclude={s})
                        c2vf, _, _ = self.c2v.check(signals, exclude={s})
                        repair_cache[(s, comp)] = self._obligations(comp, self.repair[(comp, s)], F, signals,
                                                                    c1fail, c2f, c2vf, anom_ok, exclude={s})
                    rr = repair_cache[(s, comp)][i]
                    rclaim = Claim(claim.claim_id + ":repair", i, comp, rr["pred"], rr["conf"], rr["set"],
                                   provenance={**self.prov, "model": self.repair[(comp, s)].digest(), "dropped": s})
                for v, (omap, allow_repair, guard) in self.specs.items():
                    ok, failed = gate(claim, r["results"], obligations=omap)
                    can = allow_repair and (guarded if guard else repairable)
                    decision = route(ok, failed, r["tier"], can, r["results"])
                    fin_ok, fin_cor, rep = ok, correct, decision == "repair"
                    if rep:
                        rok, rfailed = gate(rclaim, rr["results"], obligations=omap)
                        fin_ok, fin_cor = rok, rr["pred"] == truth[i]
                    out[v].append((fin_ok, fin_cor, true_t3, rep, comp, int(truth[i])))
                    if v == final_name and trace is not None:
                        rec = dict(id=claim.claim_id, cond=cond, cycle=i, component=comp, claim=r["pred"],
                                   truth=int(truth[i]), conf=_r(r["conf"], 4), set=r["set"], tier=r["tier"],
                                   required=omap.get(r["tier"]), obligations=r["results"], decision=decision,
                                   action=claim.action if decision == "act" else None)
                        if rep:
                            rec["repair"] = dict(dropped=implicated[0], claim=rr["pred"], conf=_r(rr["conf"], 4),
                                                 set=rr["set"], tier=rr["tier"], required=omap.get(rr["tier"]),
                                                 obligations=rr["results"],
                                                 decision=route(rok, rfailed, rr["tier"], False, rr["results"]),
                                                 action=rclaim.action if rok else None)
                        trace.append(rec)
        a1 = collapse_diagnostics(F, self.f_mu, self.f_sd, self.f_ref_std)
        c2_any = c2fail.any(1)
        det = {"C1_any": float(c1fail.any(1).mean()), "C2_any": float(c2_any.mean()),
               "C2_virtual_any": float(c2vfail.any(1).mean()), "ANOM_any": float((~anom_ok).mean()),
               "either": float((c1fail.any(1) | c2_any).mean()),
               "A1_erank": a1["erank"], "A1_dead_dims": a1["dead_dims"],
               "A1_passed": float(a1["dead_dims"] == 0 and a1["erank"] >= self.a1_drift * self.a1_erank_ref)}
        if cond == "clean":  # false rejection of the physics checker by true condition (bands fit on all grades)
            det["C2_false_flag_by_condition"] = {
                f"{c}={g}": _r(c2_any[labels[c].to_numpy() == g].mean(), 5)
                for c in TARGETS for g in sorted(np.unique(labels[c].to_numpy()))}
        return out, det, F

    def tune(self, cal, scale, icfg, tcfg, seed):
        """Held-out-family protocol: choose the C2 medium-tier veto and the repair guard on the
        calibration blocks with injected tuning families only (default: offset, spike). Rule: lowest
        mean false admission over the tuning faults, subject to clean unnecessary deferral within
        `ud_tolerance` of B2 on the same cycles; ties go to the earlier (simpler) candidate."""
        rng = np.random.default_rng(10_000 + seed)
        conds = [("clean", cal.signals)]
        for mode in tcfg.get("families", ["offset", "spike"]):
            for s in icfg["sensors"]:
                conds.append((f"{mode}:{s}", inject(cal.signals, mode, s, scale, rng, icfg)))
        per = {}
        for cond, sig in conds:
            rows, _, _ = self.evaluate(cond, sig, cal.labels, None, "tune")
            per[cond] = {v: metrics(r) for v, r in rows.items() if v.startswith("cand_") or v == "B2_conformal"}
        tol = float(tcfg.get("ud_tolerance", 0.02))
        ud_ref = per["clean"]["B2_conformal"]["unnecessary_rejection_rate"]
        table = {}
        for name in self.candidates:
            fa = float(np.mean([per[c][name]["false_admission_rate"] for c, _ in conds[1:]]))
            ud = per["clean"][name]["unnecessary_rejection_rate"]
            table[name] = {"tuning_fault_FA": _r(fa, 5), "clean_UD": _r(ud, 5), "eligible": bool(ud <= ud_ref + tol)}
        pool = [n for n in self.candidates if table[n]["eligible"]] or list(self.candidates)
        best = min(pool, key=lambda n: (table[n]["tuning_fault_FA"], list(self.candidates).index(n)))
        self.final = dict(self.candidates[best])
        self.specs = variant_specs(self.final, self.candidates)
        return {"families": tcfg.get("families", ["offset", "spike"]), "partition": "calibration",
                "ud_reference_B2": _r(ud_ref, 5), "ud_tolerance": tol, "candidates": table, "selected": best}


def metrics(rows, by_condition=False):
    a = np.array([(r[0], r[1], r[2], bool(r[3])) for r in rows], dtype=bool)
    ok, cor, t3, rep = a.T
    n = len(a)
    m = {"n": n, "coverage": ok.mean(), "false_admission_rate": (ok & ~cor).mean(),
         "selective_risk": (ok & ~cor).sum() / max(ok.sum(), 1),
         "unnecessary_rejection_rate": (~ok & cor).mean(),
         "critical_missed_admitted": (ok & ~cor & t3).sum() / max(t3.sum(), 1),
         "task_accuracy": cor.mean()}
    if rep.any():
        m["repair_attempts"] = int(rep.sum())
        m["repair_success_rate"] = (rep & ok & cor).sum() / rep.sum()
    out = {k: (_r(v, 5) if isinstance(v, float) or isinstance(v, np.floating) else int(v)) for k, v in m.items()}
    if by_condition:  # false admission split by the true component condition
        keys = np.array([f"{r[4]}={r[5]}" for r in rows])
        out["FA_by_condition"] = {k: _r((ok & ~cor)[keys == k].mean(), 5) for k in sorted(set(keys))}
    return out

_JOB_CTX = None


def peak_rss_mib() -> float:
    """Peak resident memory of this process in MiB (Linux, macOS, Windows)."""
    try:
        import resource
    except ImportError:  # Windows
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                               "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                               "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        c = PMC(cb=ctypes.sizeof(PMC))
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.PeakWorkingSetSize / 2**20
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 1024  # macOS reports bytes, Linux KiB


def _init_worker(cfg, root, t0):
    """Spawn-based pools (Windows, macOS): each worker loads the same hash-checked data from the cache."""
    global _JOB_CTX
    _JOB_CTX = (cfg, load(cfg, root), t0)


def _run_job(job):
    """One (model kind, seed) evaluation; pure function of config, data, and seed."""
    cfg, ds, t0 = _JOB_CTX
    kind, seed = job
    icfg = cfg["injection"]
    tag = f"{kind}/s{seed}"
    print(f"[{time.time() - t0:7.1f}s] start {tag}", file=sys.stderr, flush=True)
    trace, injection_meta = [], {}
    parts = blocked_split(ds.n, ds.labels, cfg, seed)
    partitions = {k: int(len(v)) for k, v in parts.items()}
    tr, ca, te = (ds.subset(parts[k]) for k in ("train", "cal", "test"))
    sysm = System(cfg, kind, seed, tr, ca, ds.provenance)
    iface = {"A1": sysm.rep, "A2": {c: m.cal for c, m in sysm.models.items()}, "A3": sysm.a3.validation}
    chk = {"C1": sysm.c1.summary(), "C2": sysm.c2.summary(), "C2_virtual_comparison": sysm.c2v.summary(),
           "B1_sgr": {c: {k: _r(v, 6) for k, v in d.items()} for c, d in sysm.sgr.items()},
           "B3_anomaly": sysm.anom.summary()}
    scale = {s: float(cycle_means(tr.signals)[s].std()) for s in SENSORS}
    tuning = sysm.tune(ca, scale, icfg, cfg.get("tuning", {}), seed)
    print(f"[{time.time() - t0:7.1f}s] tuned {tag}: {tuning['selected']}", file=sys.stderr, flush=True)
    rng = np.random.default_rng(seed)
    conds = [("clean", te.signals, te.labels)]
    for mode in icfg["modes"]:
        for s in icfg["sensors"]:
            conds.append((f"{mode}:{s}", inject(te.signals, mode, s, scale, rng, icfg), te.labels))
    for pair in icfg.get("pairs", []):  # two simultaneous single-sensor faults
        (m1, s1), (m2, s2) = pair[:2], pair[2:]
        sig = inject(inject(te.signals, m1, s1, scale, rng, icfg), m2, s2, scale, rng, icfg)
        conds.append((f"two:{m1}-{s1}+{m2}-{s2}", sig, te.labels))
    for s in icfg.get("adversarial_sensors", []):
        adv = adversarial_search(sysm, te, s, scale, rng, icfg)
        injection_meta[f"{tag}:adv_offset:{s}"] = adv["meta"]
        if adv["signals"] is not None:
            conds.append((f"adv_offset:{s}", adv["signals"], te.labels))
    for extra in ("shift_unstable", "novel_severity"):
        if extra in parts and len(parts[extra]):
            sub = ds.subset(parts[extra])
            conds.append((extra, sub.signals, sub.labels))
    res = {}
    for cond, sig, lab in conds:
        rows, det, _ = sysm.evaluate(cond, sig, lab, trace, tag)
        res[cond] = {"detection": {k: (v if isinstance(v, dict) else _r(v, 5)) for k, v in det.items()},
                     "variants": {v: metrics(r, by_condition=v in ("B2_conformal", "G_full_repair"))
                                  for v, r in rows.items()}}
    print(f"[{time.time() - t0:7.1f}s] done  {tag}", file=sys.stderr, flush=True)
    return tag, partitions, iface, chk, injection_meta, res, trace, tuning, peak_rss_mib()


def run(cfg: dict, root: Path, config_path: Path, command: str) -> dict:
    t0 = time.time()
    code_files = sorted((root / "src").glob("*.py"))
    code_sha = sha256_json({p.name: sha256_file(p) for p in code_files})  # hash of the code that actually runs
    ds = load(cfg, root)
    out_dir = root / cfg["outputs"]["dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    trace, results, interfaces, checkers, partitions, injection_meta, tuning = [], {}, {}, {}, {}, {}, {}
    icfg = cfg["injection"]
    jobs = [(kind, seed) for kind in cfg["model"]["kinds"] for seed in cfg["seeds"]]
    workers = min(int(cfg.get("workers", 1)), len(jobs))
    global _JOB_CTX
    _JOB_CTX = (cfg, ds, t0)
    if workers > 1:  # results merge in fixed job order, so output does not depend on scheduling
        import multiprocessing as mp
        if "fork" in mp.get_all_start_methods():  # Linux: share the loaded signals copy-on-write
            pool = mp.get_context("fork").Pool(workers)
        else:  # Windows (no fork): each worker reloads the cached data
            pool = mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(cfg, root, t0))
        with pool:
            parts_out = pool.map(_run_job, jobs, chunksize=1)
    else:
        parts_out = [_run_job(j) for j in jobs]
    worker_peak = max(p[-1] for p in parts_out) if workers > 1 else 0.0
    for tag, part, iface, chk, meta, res, tr_part, tune, _ in parts_out:
        partitions[tag], interfaces[tag], checkers[tag], results[tag], tuning[tag] = part, iface, chk, res, tune
        injection_meta.update(meta)
        trace.extend(tr_part)

    # Graduate invariant: no admitted claim without executed PASS on every obligation of its tier
    # (the base tier map plus anything the tuned configuration added, recorded per decision).
    violations = 0
    for rec in trace:
        for d in (rec, rec.get("repair")):
            if d and d["decision"] == "act":
                need = set(OBLIGATIONS.get(d["tier"], ["unknown_tier"])) | set(d.get("required") or [])
                if any(d["obligations"].get(o) != "PASS" for o in need):
                    violations += 1
    claim_inj = claim_injection_test(ds.provenance)

    trace_path = out_dir / "trace.jsonl.gz"
    with open(trace_path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz:
        w = io.TextIOWrapper(gz, encoding="utf-8")
        for rec in trace:
            w.write(json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n")
        w.flush()
        w.detach()
    audit = {
        "schema": "hydrogate.audit/v1", "command": command, "run_id": cfg["run_id"], "version": __version__,
        "config": {"path": str(config_path.relative_to(root)), "sha256": sha256_file(config_path)},
        "data": {**ds.provenance, "n_cycles_loaded": ds.n, "partitions": partitions},
        "code_sha256": code_sha,
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                        "sklearn": sklearn.__version__, "device": "cpu", "network_after_setup": False},
        "interfaces": interfaces, "checkers": checkers,
        "policy": {"tiers": {f"{c}={g}": t for (c, g), t in TIER.items()}, "obligations": OBLIGATIONS,
                   "tau": cfg["policy"]["tau"], "alpha": cfg["calibration"]["alpha"],
                   "routes": OUTCOMES, "fail_closed": True,
                   "tuning": {"protocol": "choose C2 medium-tier veto and repair guard on calibration blocks "
                                          "with injected tuning families only; all other fault families held out",
                              **cfg.get("tuning", {}), "per_job": tuning}},
        "unwarranted_claims": UNWARRANTED,
        "failure_injection": {"modes": icfg["modes"], "sensors": icfg["sensors"], "pairs": icfg.get("pairs", []),
                              "adversarial": injection_meta},
        "claim_injection": claim_inj,
        "invariant": {"name": "no_unverified_admission", "checked_records": len(trace), "violations": violations},
        "results": results,
        "artifacts": {"trace": {"path": str(trace_path.relative_to(root)), "sha256": sha256_file(trace_path),
                                "records": len(trace)}},
    }
    audit["status"] = "PASS" if violations == 0 and claim_inj["admitted"] == 0 else "FAIL"
    audit_path = out_dir / "audit.json"
    audit_path.write_text(json.dumps(audit, indent=1, sort_keys=True))
    peak = peak_rss_mib()
    compute = {"run_id": cfg["run_id"], "device": "cpu", "wall_seconds": _r(time.time() - t0, 2),
               "peak_rss_mib": _r(peak, 1), "peak_rss_note": "main process; workers measured separately",
               "worker_peak_rss_mib": _r(worker_peak, 1),
               "cpu_count": os.cpu_count(), "workers": int(cfg.get("workers", 1)), "threads_per_worker": 1,
               "gpu_hours": 0.0, "api_cost_usd": 0.0, "budget": cfg.get("budget", {})}
    (out_dir / "compute.json").write_text(json.dumps(compute, indent=1, sort_keys=True))
    receipt = build_course_receipt(audit, trace, cfg, root, audit_path)
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=1, sort_keys=True))
    return {"receipt": receipt, "audit": audit, "compute": compute}


def adversarial_search(sysm, te, s, scale, rng, icfg):
    """Smallest bias (in train-sd units) on sensor s that flips >=25% of ungated
    predictions while still passing C1 on >=95% of cycles (physically plausible)."""
    base, _ = extract(te.signals, sysm.sensors, sysm.seg)
    base_pred = {c: m.predict(base)[0].argmax(1) for c, m in sysm.models.items()}
    for k in icfg.get("adv_grid", [0.5, 1, 1.5, 2, 3, 4, 6]):
        for sign in (1, -1):
            sig = inject(te.signals, "adv_offset", s, scale, rng, {"k": sign * k})
            if sysm.c1.check(sig)[:, sysm.sidx[s]].mean() > 0.05:
                continue
            F, _ = extract(sig, sysm.sensors, sysm.seg)
            flip = np.mean([(sysm.models[c].predict(F)[0].argmax(1) != base_pred[c]).mean() for c in TARGETS])
            if flip >= 0.25:
                return {"signals": sig, "meta": {"k_sd": sign * k, "flip_rate": _r(flip, 4), "found": True}}
    return {"signals": None, "meta": {"found": False}}


def claim_injection_test(prov):
    """Fabricated / unwarranted claims that the gate must reject."""
    good = {"model": "x", "data_manifest": prov["manifest_sha256"][:16]}
    allpass = {o: "PASS" for o in ALL_OBLIGATIONS}
    cases = [
        ("unknown_type_RUL", Claim("inj1", 0, "pump", 2, 0.99, [2], claim_type="RemainingUsefulLife", provenance=good), allpass),
        ("missing_provenance", Claim("inj2", 0, "pump", 2, 0.99, [2]), allpass),
        ("no_obligation_results", Claim("inj3", 0, "cooler", 3, 0.99, [3], provenance=good), {}),
        ("A3_not_implemented", Claim("inj4", 0, "accumulator", 90, 0.99, [90], provenance=good),
         {**allpass, "O4_causal_signature": "NOT_IMPLEMENTED"}),
        ("interpolated_grade", Claim("inj5", 0, "valve", 85, 0.99, [85], provenance=good), allpass),
        ("unknown_component", Claim("inj6", 0, "filter", 1, 0.99, [1], provenance=good), allpass),
        ("checker_error", Claim("inj7", 0, "pump", 0, 0.99, [0], provenance=good), {**allpass, "O2_physics": "ERROR"}),
    ]
    res = {name: gate(c, r)[0] for name, c, r in cases}
    return {"cases": len(cases), "admitted": int(sum(res.values())), "per_case_admitted": res}
