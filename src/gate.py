"""Typed claims, risk tiers, obligations, the fail-closed gate, and the action policy."""
from __future__ import annotations

from dataclasses import dataclass, field

# Risk tier (course schema 1.0 vocabulary) = consequence of wrongly admitting the claim.
#   medium  : moderate degradation -> SCHEDULE_MAINTENANCE (cost: an unneeded inspection)
#   high    : healthy -> CONTINUE unattended (cost: a missed fault)
#   critical: near failure -> STOP_AND_SERVICE (cost: halt / safety)
# ("low" is reserved for informational records such as A1 diagnostics.)
TIER = {
    ("cooler", 100): "high", ("cooler", 20): "medium", ("cooler", 3): "critical",
    ("valve", 100): "high", ("valve", 90): "medium", ("valve", 80): "medium", ("valve", 73): "critical",
    ("pump", 0): "high", ("pump", 1): "medium", ("pump", 2): "critical",
    ("accumulator", 130): "high", ("accumulator", 115): "medium", ("accumulator", 100): "medium",
    ("accumulator", 90): "critical",
}
ACTION = {"medium": "SCHEDULE_MAINTENANCE", "high": "CONTINUE", "critical": "STOP_AND_SERVICE"}
OBLIGATIONS = {
    "medium": ["O1_integrity", "O3_confidence"],
    "high": ["O1_integrity", "O2_physics", "O3_confidence", "O5_conformal_singleton"],
    "critical": ["O1_integrity", "O2_physics", "O3_confidence", "O4_causal_signature", "O5_conformal_singleton"],
}
ALL_OBLIGATIONS = sorted({o for v in OBLIGATIONS.values() for o in v})
# Course ActionOutcome vocabulary (schema 1.0).
OUTCOMES = ["act", "repair", "request_evidence", "hand_off", "defer"]
CLAIM_TYPES = {"ComponentCondition"}
UNCERTAINTY = {"O3_confidence", "O5_conformal_singleton"}

# Claims the system is explicitly NOT permitted to make (declared unwarranted).
UNWARRANTED = [
    "remaining useful life or time-to-failure of any component",
    "fault diagnosis for components other than cooler, valve, pump, accumulator",
    "condition grades not present in training (e.g. interpolated severities)",
    "any claim about plants or rigs other than the UCI-447 test rig",
    "root-cause attribution among simultaneously degraded components",
    "claims on cycles whose evidence failed integrity without repair",
]


@dataclass
class Claim:
    claim_id: str
    cycle: int
    component: str
    value: int
    confidence: float
    pred_set: list
    claim_type: str = "ComponentCondition"
    provenance: dict = field(default_factory=dict)

    @property
    def tier(self):
        return TIER.get((self.component, self.value))

    @property
    def action(self):
        return ACTION.get(self.tier)


def obligations_with(c2_medium: bool = False) -> dict[str, list[str]]:
    """Tier obligations; c2_medium adds the C2 physics veto to medium-tier claims."""
    obl = {t: list(v) for t, v in OBLIGATIONS.items()}
    if c2_medium:
        obl["medium"] = ["O1_integrity", "O2_physics", "O3_confidence"]
    return obl


def gate(claim: Claim, results: dict[str, str], enforced: set[str] | None = None,
         obligations: dict[str, list[str]] | None = None) -> tuple[bool, list[str]]:
    """Fail closed: admit only if every required obligation has an executed PASS.

    `obligations` replaces the default tier map (baselines, ablations, tuned variants);
    `enforced` restricts it to a subset. Unknown tiers, missing results, or any error reject."""
    try:
        if claim.claim_type not in CLAIM_TYPES or claim.tier is None:
            return False, ["unknown_claim_type_or_tier"]
        if not claim.provenance.get("model") or not claim.provenance.get("data_manifest"):
            return False, ["missing_provenance"]
        omap = OBLIGATIONS if obligations is None else obligations
        required = [o for o in omap[claim.tier] if enforced is None or o in enforced]
        failed = [o for o in required if results.get(o) != "PASS"]
        return (len(failed) == 0), failed
    except Exception as e:  # any error is a rejection
        return False, [f"gate_error:{type(e).__name__}"]


def route(admitted: bool, failed: list[str], tier: str | None, can_repair: bool,
          results: dict[str, str] | None = None) -> str:
    """Map a gate result to a course ActionOutcome.

    act              every obligation passed
    repair           C1/C2 localized one faulty channel; re-derive evidence without it
    request_evidence only uncertainty obligations failed on a medium/high claim; observe the next cycle
    defer            a required check was unavailable (not implemented, errored, missing) or the claim is
                     not well-formed; fail closed, as in the course evaluate_gate
    hand_off         anything else (e.g. critical uncertainty, causal-signature mismatch): technician
    """
    if admitted:
        return "act"
    if can_repair and any(f.startswith(("O1_integrity", "O2_physics")) for f in failed):
        return "repair"
    results = results or {}
    if any(not f.startswith("O") for f in failed) or any(results.get(f) not in ("PASS", "FAIL") for f in failed):
        return "defer"
    if set(failed) <= UNCERTAINTY and tier in ("medium", "high"):
        return "request_evidence"
    return "hand_off"
