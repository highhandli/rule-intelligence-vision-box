"""Evidence-graded falsification channel for activated generated rules."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import re
import time
from typing import Any

from .control_plane import ControlPlane
from .core import FailureRecord
from .generator import TARGET_SPECS
from .learning import CrystallizationGate, NegativeWitness, Proposal, ProposalOrigin, ReplayCase, ShadowLog
from .core import ResponseStatus

_NUMBER = r"(-?\d+(?:\.\d+)?)"
_UNIT_PATTERN = r"(m/s|m|s|W|J)"


@dataclass(frozen=True)
class RebuttalAssessment:
    grade: str
    original_text: str
    correct_value: int | float | None = None
    correct_unit: str | None = None
    counterexample: str | None = None


class FalsificationError(RuntimeError):
    pass


def _norm_number(text: str) -> int | float:
    value = float(text)
    return int(value) if value.is_integer() else value


def rebuttal_original(evidence_text: str) -> str:
    if "反驳原文：" in evidence_text:
        return evidence_text.rsplit("反驳原文：", 1)[1].strip()
    return evidence_text.strip()


def extract_original_input(evidence_text: str) -> str | None:
    match = re.search(r"原输入：([^\n]+)", evidence_text)
    return match.group(1).strip() if match else None


def extract_reporter_claim(text: str) -> str | None:
    tagged = re.search(r"(?:署名|reporter)\s*[:：]\s*([\u4e00-\u9fa5A-Za-z0-9_-]+)", text, re.IGNORECASE)
    if tagged:
        return tagged.group(1)
    speaker = re.search(r"我是([\u4e00-\u9fa5A-Za-z0-9_-]{1,16})[，,：:]", text)
    return speaker.group(1) if speaker else None


def assess_rebuttal(evidence_text: str, expected_unit: str | None = None) -> RebuttalAssessment:
    original = rebuttal_original(evidence_text)
    correct = re.search(rf"(?:应该|应当|应是|应为|正确值|正确答案)\s*(?:是|为)?\s*{_NUMBER}\s*{_UNIT_PATTERN}", original)
    if correct:
        value = _norm_number(correct.group(1))
        unit = correct.group(2)
        if expected_unit is None or unit == expected_unit:
            return RebuttalAssessment("correct_value", original, correct_value=value, correct_unit=unit)
    division = re.search(rf"那\s*{_NUMBER}\s*/\s*{_NUMBER}\s*呢", original)
    if division:
        return RebuttalAssessment("reproducible_counterexample", original, counterexample=division.group(0))
    shaped = re.search(r"那(.+?)(?:呢|？|\?)?$", original)
    if shaped and len(re.findall(_NUMBER, shaped.group(1))) >= 2 and any(label in shaped.group(1) for label in ("求速度", "求路程", "求功率")):
        return RebuttalAssessment("reproducible_counterexample", original, counterexample=shaped.group(1).strip())
    return RebuttalAssessment("bare", original)


class FalsificationService:
    def __init__(self, control_plane: ControlPlane, shadow: ShadowLog, gate: CrystallizationGate | None = None) -> None:
        self.control_plane = control_plane
        self.shadow = shadow
        self.gate = gate
        self.event_recorder: Any = None

    @staticmethod
    def _ensure_audit(registration: dict[str, Any]) -> None:
        registration.setdefault("rebuttals", [])
        registration.setdefault("bare_reporter_counts", {})
        registration.setdefault("status_history", [])
        if not registration["status_history"]:
            registration["status_history"].append(
                {"action": "active", "actor": "approver", "timestamp": time.time(), "note": "activated through crystallization gate"}
            )

    @staticmethod
    def _history(registration: dict[str, Any], action: str, actor: str, note: str = "") -> None:
        registration["status_history"].append({"action": action, "actor": actor, "timestamp": time.time(), "note": note})

    def _record_regression(self, rule_id: str, evidence_text: str, reporter: str, grade: str) -> Any:
        return self.shadow.record_failure(
            FailureRecord(
                subject=evidence_text,
                path=("active_rule", rule_id, "explicit_falsification", grade),
                insertion_point="regression",
                reason=f"{grade} rebuttal reported by {reporter}",
            ),
            evidence_text,
            channel="regression",
        )

    @staticmethod
    def _disable(registration: dict[str, Any], actor: str, note: str) -> None:
        handler = registration["handler"]
        handler.disabled = True
        handler.disabled_but_visible = True
        registration["status"] = "disabled_but_visible"
        registration["disabled_at"] = time.time()
        registration["disabled_by"] = actor
        FalsificationService._history(registration, "disabled_but_visible", actor, note)

    def _queue_repair_material(self, rule_id: str, registration: dict[str, Any], assessment: RebuttalAssessment, evidence_text: str, reporter: str) -> str | None:
        if self.gate is None or assessment.correct_value is None:
            return None
        original_input = extract_original_input(evidence_text)
        if original_input is None:
            return None
        original_proposal = registration.get("proposal")
        if original_proposal is None:
            return None
        payload = deepcopy(original_proposal.payload)
        payload["repair_of"] = rule_id
        payload["falsification_correct_value"] = {"value": assessment.correct_value, "unit": assessment.correct_unit}
        payload["repair_source"] = "correct_value_falsification"
        digest = hashlib.sha256(f"{rule_id}|{evidence_text}|{time.time()}".encode("utf-8")).hexdigest()[:10]
        proposal = Proposal(
            proposal_id=f"regression-repair-{digest}",
            kind="regression_repair",
            payload=payload,
            source="falsification_service",
            insertion_point="regression",
            positive_cases=[
                ReplayCase(
                    input=original_input,
                    expected_status=ResponseStatus.ANSWERED.value,
                    expected=assessment.correct_value,
                    note=f"falsification-corrected regression replay sample; reporter={reporter}",
                )
            ],
            negative_witnesses=[NegativeWitness(text=evidence_text, observed_status="answered", note="unmodified falsification evidence")],
            origin_class=ProposalOrigin.GENERATED_NOT_SIGNED,
        )
        self.gate.submit(proposal)
        return proposal.proposal_id

    def _queue_downgrade_proposal(self, rule_id: str, registration: dict[str, Any]) -> str | None:
        if self.gate is None or registration.get("downgrade_proposal_id") in self.gate.pending:
            return registration.get("downgrade_proposal_id")
        counts = dict(registration["bare_reporter_counts"])
        digest = hashlib.sha256(f"{rule_id}|bare|{sum(counts.values())}".encode("utf-8")).hexdigest()[:10]
        proposal = Proposal(
            proposal_id=f"bare-rebuttal-downgrade-{digest}",
            kind="rule_downgrade",
            payload={
                "action": "disable_rule",
                "target_rule_id": rule_id,
                "reason": "bare rebuttal frequency reached 2; named approval required",
                "reporter_counts": counts,
                "unique_reporter_count": len(counts),
            },
            source="falsification_arbitration",
            insertion_point="regression",
            origin_class=ProposalOrigin.GENERATED_NOT_SIGNED,
        )
        self.gate.submit(proposal)
        registration["downgrade_proposal_id"] = proposal.proposal_id
        self._history(registration, "downgrade_proposed", "falsification", "bare rebuttal frequency threshold reached")
        return proposal.proposal_id

    def falsify(self, rule_id: str, evidence_text: str, reporter: str) -> dict[str, Any]:
        if not reporter.strip():
            raise FalsificationError("falsification requires a named reporter")
        registration = self.control_plane.generated_rule_registry.get(rule_id)
        if registration is None:
            raise FalsificationError(f"unknown generated rule {rule_id}")
        self._ensure_audit(registration)
        handler = registration["handler"]
        expected_unit = getattr(handler, "output_unit", None)
        assessment = assess_rebuttal(evidence_text, expected_unit=expected_unit)
        if self.event_recorder is not None:
            self.event_recorder(
                "falsification",
                {
                    "rule_id": rule_id,
                    "reporter": reporter,
                    "grade": assessment.grade,
                    "original_text": assessment.original_text,
                },
            )
        event = self._record_regression(rule_id, evidence_text, reporter, assessment.grade)
        proposal_payload = (getattr(handler, "proposal", None).payload if getattr(handler, "proposal", None) is not None else {})
        witness_family = proposal_payload.get("structural_group_key") or proposal_payload.get("rule_type") or "rule_prediction"
        lifecycle_review = None
        lifecycle_witness = None
        if hasattr(self.control_plane, "rule_lifecycle"):
            lifecycle_witness = self.control_plane.rule_lifecycle.record_witness(
                rule_id,
                evidence_text,
                polarity="negative",
                family=witness_family,
                severity=assessment.grade,
                structural_key=proposal_payload.get("structural_group_key", ""),
                note="explicit falsification channel witness",
            )
            lifecycle_review = self.control_plane.rule_lifecycle.review_negative_witness(
                rule_id,
                lifecycle_witness,
                reviewer=reporter,
                review_scope="witnesses sharing the rule structural family",
            )
        record = {
            "reporter": reporter,
            "timestamp": time.time(),
            "original_text": assessment.original_text,
            "grade": assessment.grade,
            "signature_kind": "anonymous_self_claim_not_identity",
        }
        if assessment.correct_value is not None:
            record["correct_value"] = assessment.correct_value
            record["correct_unit"] = assessment.correct_unit
        if assessment.counterexample is not None:
            record["counterexample"] = assessment.counterexample
        registration["rebuttals"].append(record)
        registration["falsification_evidence"] = evidence_text

        repair_proposal_id = None
        downgrade_proposal_id = None
        if assessment.grade in {"correct_value", "reproducible_counterexample"}:
            self._disable(registration, reporter, f"evidence-graded falsification:{assessment.grade}")
            if assessment.grade == "correct_value":
                repair_proposal_id = self._queue_repair_material(rule_id, registration, assessment, evidence_text, reporter)
        else:
            counts = registration["bare_reporter_counts"]
            counts[reporter] = counts.get(reporter, 0) + 1
            registration["bare_rebuttal_total"] = sum(counts.values())
            if registration["status"] == "active":
                registration["status"] = "challenged"
                registration["challenge_open"] = True
                self._history(registration, "challenged", reporter, "bare rebuttal recorded; rule remains in service")
            if registration["bare_rebuttal_total"] >= 2 and registration["status"] != "disabled_but_visible":
                downgrade_proposal_id = self._queue_downgrade_proposal(rule_id, registration)

        return {
            "rule_id": rule_id,
            "status": registration["status"],
            "grade": assessment.grade,
            "reporter": reporter,
            "reporter_counts": dict(registration.get("bare_reporter_counts", {})),
            "shadow_event": event,
            "repair_proposal_id": repair_proposal_id,
            "downgrade_proposal_id": downgrade_proposal_id,
            "lifecycle_witness": lifecycle_witness.as_dict() if lifecycle_witness is not None else None,
            "lifecycle_review": lifecycle_review,
            "registry_entry_visible": registration,
        }

    def exonerate(self, rule_id: str, approver: str, reason: str = "") -> dict[str, Any]:
        if not approver.strip():
            raise FalsificationError("exoneration requires a named approver")
        registration = self.control_plane.generated_rule_registry.get(rule_id)
        if registration is None:
            raise FalsificationError(f"unknown generated rule {rule_id}")
        self._ensure_audit(registration)
        old_status = registration["status"]
        if old_status not in {"challenged", "disabled_but_visible"}:
            raise FalsificationError(f"rule status {old_status} is not under falsification review")
        handler = registration["handler"]
        handler.disabled = False
        handler.disabled_but_visible = False
        registration["status"] = "active"
        registration["challenge_open"] = False
        for record in registration.get("rebuttals", []):
            if record.get("grade") == "bare":
                record["quashed_by"] = approver
        registration["bare_reporter_counts"] = {}
        registration["bare_rebuttal_total"] = 0
        downgrade_id = registration.get("downgrade_proposal_id")
        if self.gate is not None and downgrade_id in self.gate.pending:
            self.gate.reject(downgrade_id, reason=f"rule exonerated by {approver}; downgrade proposal moot")
        registration.pop("downgrade_proposal_id", None)
        registration["exonerated_by"] = approver
        registration["exonerated_at"] = time.time()
        self._history(registration, "exonerated_active", approver, f"restored_from={old_status}; {reason}")
        if hasattr(self.control_plane, "rule_lifecycle"):
            lifecycle_record = self.control_plane.rule_lifecycle.records.get(rule_id)
            if lifecycle_record is not None and lifecycle_record.state.value in {"under_review", "quarantined"}:
                self.control_plane.rule_lifecycle.exonerate_rule(rule_id, actor=approver, reason=reason or f"restored_from={old_status}")
        return {"rule_id": rule_id, "status": "active", "restored_from": old_status, "approver": approver}
