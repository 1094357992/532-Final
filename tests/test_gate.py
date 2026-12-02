import itertools

from src.gate import ALL_OBLIGATIONS, OBLIGATIONS, TIER, Claim, gate, route

PROV = {"model": "m", "data_manifest": "d"}
STATUSES = ["PASS", "FAIL", "ERROR", "NOT_IMPLEMENTED", None]


def test_fail_closed_exhaustive():
    """Invariant: admitted <=> every obligation of the claim's tier is an executed PASS."""
    for (comp, grade), tier in TIER.items():
        claim = Claim("c", 0, comp, grade, 0.99, [grade], provenance=PROV)
        req = OBLIGATIONS[tier]
        for combo in itertools.product(STATUSES, repeat=len(req)):
            results = {o: s for o, s in zip(req, combo) if s is not None}
            ok, failed = gate(claim, results)
            assert ok == all(s == "PASS" for s in combo)
            assert set(failed) == {o for o, s in zip(req, combo) if s != "PASS"}


def test_rejects_unknown_type_grade_and_missing_provenance():
    allpass = {o: "PASS" for o in ALL_OBLIGATIONS}
    assert not gate(Claim("a", 0, "pump", 2, 1, [2], claim_type="RemainingUsefulLife", provenance=PROV), allpass)[0]
    assert not gate(Claim("b", 0, "valve", 85, 1, [85], provenance=PROV), allpass)[0]
    assert not gate(Claim("c", 0, "pump", 2, 1, [2]), allpass)[0]


def test_routes():
    assert route(True, [], "critical", True) == "act"
    assert route(False, ["O1_integrity"], "high", True, {"O1_integrity": "FAIL"}) == "repair"
    assert route(False, ["O3_confidence"], "high", False, {"O3_confidence": "FAIL"}) == "request_evidence"
    assert route(False, ["O3_confidence"], "critical", False, {"O3_confidence": "FAIL"}) == "hand_off"
    assert route(False, ["O4_causal_signature"], "critical", True, {"O4_causal_signature": "FAIL"}) == "hand_off"
    assert route(False, ["O4_causal_signature"], "critical", False,
                 {"O4_causal_signature": "NOT_IMPLEMENTED"}) == "defer"      # unavailable -> fail closed
    assert route(False, ["unknown_claim_type_or_tier"], None, True) == "defer"
