import numpy as np

from src.baselines import AnomalyGate, sgr_threshold
from src.gate import Claim, gate, obligations_with


def test_sgr_certifies_only_what_the_bound_allows():
    conf = np.linspace(0.5, 1.0, 400)
    perfect = sgr_threshold(conf, np.ones(400, bool), r_star=0.05, delta=0.05)
    assert perfect["cal_coverage"] == 1.0 and perfect["risk_bound"] <= 0.05
    hopeless = sgr_threshold(conf, np.zeros(400, bool), r_star=0.05, delta=0.05)
    assert hopeless["theta"] == float("inf") and hopeless["cal_coverage"] == 0.0
    # errors only at low confidence: SGR keeps the confident part
    mixed = sgr_threshold(conf, conf > 0.75, r_star=0.05, delta=0.05)
    assert 0.3 < mixed["cal_coverage"] < 0.55 and mixed["theta"] > 0.74 and mixed["risk_bound"] <= 0.05


def test_anomaly_gate_is_calibrated_and_fails_closed():
    rng = np.random.default_rng(0)
    tr, ca, te = (rng.normal(size=(n, 10)) for n in (500, 400, 2000))
    g = AnomalyGate(alpha=0.05).fit(tr, ca)
    assert abs((~g.passes(te)).mean() - 0.05) < 0.03
    bad = te[:5].copy()
    bad[:, 3] = np.nan
    assert not g.passes(bad).any()
    assert not g.passes(te[:5] + 50).any()


def test_c2_medium_veto_is_enforced():
    claim = Claim("c", 0, "pump", 1, 0.99, [1], provenance={"model": "m", "data_manifest": "d"})  # medium tier
    res = {"O1_integrity": "PASS", "O2_physics": "FAIL", "O3_confidence": "PASS"}
    assert gate(claim, res, obligations=obligations_with(False))[0]
    ok, failed = gate(claim, res, obligations=obligations_with(True))
    assert not ok and failed == ["O2_physics"]
