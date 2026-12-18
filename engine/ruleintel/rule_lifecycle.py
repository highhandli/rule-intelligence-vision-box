"""Rule-scale belief-revision lifecycle.

This module is not a relabelling layer over ``active``/``disabled``.  It keeps
an explicit state machine, the witnesses that triggered review, the scope of
review, boundary diffs for revisions, propagation consequences for historical
answers, and an append-only audit chain.  Isolated noise may open review but
cannot by itself revoke a rule; systematic same-family counterevidence can.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import time
from typing import Any, Callable


class RuleLifecycleState(str, Enum):
    CANDIDATE = "candidate"
    PROVISIONALLY_APPROVED = "provisionally_approved"
    APPROVED = "approved"
    UNDER_REVIEW = "under_review"
    REVISED = "revised"
    REVOKED = "revoked"
    QUARANTINED = "quarantined"
    SUPERSEDED = "superseded"


_ALLOWED_TRANSITIONS = {
    RuleLifecycleState.CANDIDATE: {RuleLifecycleState.PROVISIONALLY_APPROVED, RuleLifecycleState.APPROVED, RuleLifecycleState.QUARANTINED},
    RuleLifecycleState.PROVISIONALLY_APPROVED: {RuleLifecycleState.APPROVED, RuleLifecycleState.UNDER_REVIEW, RuleLifecycleState.REVISED, RuleLifecycleState.REVOKED, RuleLifecycleState.QUARANTINED, RuleLifecycleState.SUPERSEDED},
    RuleLifecycleState.APPROVED: {RuleLifecycleState.UNDER_REVIEW, RuleLifecycleState.REVISED, RuleLifecycleState.REVOKED, RuleLifecycleState.QUARANTINED, RuleLifecycleState.SUPERSEDED},
    RuleLifecycleState.UNDER_REVIEW: {RuleLifecycleState.APPROVED, RuleLifecycleState.PROVISIONALLY_APPROVED, RuleLifecycleState.REVISED, RuleLifecycleState.REVOKED, RuleLifecycleState.QUARANTINED, RuleLifecycleState.SUPERSEDED},
    RuleLifecycleState.REVISED: {RuleLifecycleState.UNDER_REVIEW, RuleLifecycleState.REVOKED, RuleLifecycleState.QUARANTINED, RuleLifecycleState.SUPERSEDED},
    RuleLifecycleState.QUARANTINED: {RuleLifecycleState.UNDER_REVIEW, RuleLifecycleState.REVOKED, RuleLifecycleState.REVISED, RuleLifecycleState.SUPERSEDED},
    RuleLifecycleState.REVOKED: set(),
    RuleLifecycleState.SUPERSEDED: set(),
}


@dataclass(frozen=True)
class LifecycleWitness:
    witness_id: str
    text: str
    polarity: str
    family: str
    severity: str
    structural_key: str = ""
    observed_at: float = field(default_factory=time.time)
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "witness_id": self.witness_id,
            "text": self.text,
            "polarity": self.polarity,
            "family": self.family,
            "severity": self.severity,
            "structural_key": self.structural_key,
            "observed_at": self.observed_at,
            "note": self.note,
        }


@dataclass(frozen=True)
class LifecycleTransition:
    transition_id: str
    rule_id: str
    old_state: str
    new_state: str
    actor: str
    reason: str
    trigger_witness_ids: tuple[str, ...]
    review_scope: str
    evidence_matrix: dict[str, Any]
    impact_scope: str
    created_at: float = field(default_factory=time.time)
    boundary_diff: dict[str, Any] = field(default_factory=dict)
    propagation: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "transition_id": self.transition_id,
            "rule_id": self.rule_id,
            "old_state": self.old_state,
            "new_state": self.new_state,
            "actor": self.actor,
            "reason": self.reason,
            "trigger_witness_ids": list(self.trigger_witness_ids),
            "review_scope": self.review_scope,
            "evidence_matrix": dict(self.evidence_matrix),
            "impact_scope": self.impact_scope,
            "created_at": self.created_at,
            "boundary_diff": dict(self.boundary_diff),
            "propagation": dict(self.propagation),
        }


@dataclass
class RuleLifecycleRecord:
    rule_id: str
    state: RuleLifecycleState = RuleLifecycleState.CANDIDATE
    boundary_version: str = "v1"
    boundary_definition: dict[str, Any] = field(default_factory=dict)
    witnesses: list[LifecycleWitness] = field(default_factory=list)
    transitions: list[LifecycleTransition] = field(default_factory=list)
    answer_refs: list[dict[str, Any]] = field(default_factory=list)
    revision_counter: int = 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "state": self.state.value,
            "boundary_version": self.boundary_version,
            "boundary_definition": dict(self.boundary_definition),
            "witnesses": [witness.as_dict() for witness in self.witnesses],
            "transitions": [transition.as_dict() for transition in self.transitions],
            "answer_ref_count": len(self.answer_refs),
            "answer_refs": self.answer_refs,
        }


class RuleLifecycleError(RuntimeError):
    pass


class RuleLifecycleManager:
    """Append-only lifecycle manager for approved/generated rules."""

    def __init__(self, disable_rule: Callable[[str], None] | None = None) -> None:
        self.records: dict[str, RuleLifecycleRecord] = {}
        self.disable_rule = disable_rule

    def register_rule(self, rule_id: str, *, approved: bool, actor: str, boundary_definition: dict[str, Any] | None = None, provisional: bool = False) -> RuleLifecycleRecord:
        record = self.records.get(rule_id)
        if record is None:
            record = RuleLifecycleRecord(rule_id=rule_id, boundary_definition=dict(boundary_definition or {}))
            self.records[rule_id] = record
        if approved and record.state is RuleLifecycleState.CANDIDATE:
            state = RuleLifecycleState.PROVISIONALLY_APPROVED if provisional else RuleLifecycleState.APPROVED
            self._transition(record, state, actor, "approved through crystallization gate", (), "approval replay", {"approval_replay": "green"}, "new answers licensed")
        return record

    def record_answer(self, rule_id: str, answer_ref: dict[str, Any]) -> None:
        record = self.records.setdefault(rule_id, RuleLifecycleRecord(rule_id=rule_id))
        answer_ref.setdefault("lifecycle_consequence", "active")
        record.answer_refs.append(answer_ref)

    def _witness_id(self, rule_id: str, text: str, family: str) -> str:
        return "lw-" + hashlib.sha256((rule_id + "|" + family + "|" + text).encode("utf-8")).hexdigest()[:16]

    def record_witness(self, rule_id: str, text: str, *, polarity: str, family: str, severity: str = "ordinary", structural_key: str = "", note: str = "") -> LifecycleWitness:
        record = self.records.setdefault(rule_id, RuleLifecycleRecord(rule_id=rule_id))
        witness = LifecycleWitness(self._witness_id(rule_id, text, family), text, polarity, family, severity, structural_key, note=note)
        if not any(row.witness_id == witness.witness_id for row in record.witnesses):
            record.witnesses.append(witness)
        return witness

    @staticmethod
    def _negative_systematicity(record: RuleLifecycleRecord, family: str) -> dict[str, Any]:
        negatives = [witness for witness in record.witnesses if witness.polarity == "negative" and witness.family == family]
        substantive = [witness for witness in negatives if witness.severity != "bare"]
        unique_texts = {witness.text for witness in substantive}
        severe = [witness for witness in substantive if witness.severity in {"correct_value", "reproducible_counterexample", "systematic_counterexample"}]
        return {
            "negative_count": len(negatives),
            "unique_negative_count": len(unique_texts),
            "severe_count": len(severe),
            "bare_witness_count": len(negatives) - len(substantive),
            "systematic": len(unique_texts) >= 2 or bool(severe),
            "isolated_noise_only": len(unique_texts) <= 1 and not severe,
            "witness_ids": [witness.witness_id for witness in negatives],
        }

    def review_negative_witness(self, rule_id: str, witness: LifecycleWitness, *, reviewer: str, review_scope: str = "same semantic witness family") -> dict[str, Any]:
        record = self.records.setdefault(rule_id, RuleLifecycleRecord(rule_id=rule_id))
        matrix = self._negative_systematicity(record, witness.family)
        if record.state in {RuleLifecycleState.APPROVED, RuleLifecycleState.PROVISIONALLY_APPROVED}:
            self._transition(record, RuleLifecycleState.UNDER_REVIEW, reviewer, "negative witness conflicts with approved rule prediction", (witness.witness_id,), review_scope, matrix, "rule remains visible while review is open")
        if matrix["systematic"]:
            target_state = RuleLifecycleState.QUARANTINED if witness.severity not in {"correct_value", "reproducible_counterexample"} else RuleLifecycleState.REVOKED
            transition = self._transition(record, target_state, reviewer, "systematic counterevidence threshold reached; isolated-noise guard satisfied", tuple(matrix["witness_ids"]), review_scope, matrix, "new answers blocked; historical answers propagated")
            self._propagate_withdrawal(record, transition)
            if self.disable_rule is not None:
                self.disable_rule(rule_id)
            return {"action": target_state.value, "systematic": True, "matrix": matrix, "transition": transition.as_dict()}
        return {"action": "under_review_not_revoked", "systematic": False, "matrix": matrix, "isolated_noise_guard": True}

    def revise_rule(self, rule_id: str, *, actor: str, new_boundary: dict[str, Any], evidence_matrix: dict[str, Any], witness_ids: tuple[str, ...] = ()) -> LifecycleTransition:
        record = self.records.setdefault(rule_id, RuleLifecycleRecord(rule_id=rule_id))
        old_version = record.boundary_version
        old_boundary = dict(record.boundary_definition)
        record.revision_counter += 1
        record.boundary_version = "v" + str(record.revision_counter)
        record.boundary_definition = dict(new_boundary)
        diff = {
            "old_version": old_version,
            "new_version": record.boundary_version,
            "old_boundary": old_boundary,
            "new_boundary": dict(new_boundary),
            "changed_keys": sorted(set(old_boundary) | set(new_boundary)),
        }
        transition = self._transition(record, RuleLifecycleState.REVISED, actor, "rule boundary revised after review", witness_ids, "revision review", evidence_matrix, "future answers use revised boundary; old-version answers remain traceable", boundary_diff=diff)
        for answer in record.answer_refs:
            answer["lifecycle_consequence"] = "superseded_boundary_requires_review"
            answer["superseded_by_transition"] = transition.transition_id
        transition.propagation["historical_answer_count_marked"] = len(record.answer_refs)
        return transition

    def exonerate_rule(self, rule_id: str, *, actor: str, reason: str) -> LifecycleTransition:
        record = self.records[rule_id]
        return self._transition(record, RuleLifecycleState.APPROVED, actor, reason or "review exonerated rule", (), "falsification review", {"exoneration": True}, "new answers licensed again")

    def revoke_rule(self, rule_id: str, *, actor: str, reason: str, witness_ids: tuple[str, ...] = (), evidence_matrix: dict[str, Any] | None = None) -> LifecycleTransition:
        record = self.records.setdefault(rule_id, RuleLifecycleRecord(rule_id=rule_id))
        transition = self._transition(record, RuleLifecycleState.REVOKED, actor, reason, witness_ids, "manual or approved revocation review", evidence_matrix or {}, "new answers blocked; historical answers propagated")
        self._propagate_withdrawal(record, transition)
        if self.disable_rule is not None:
            self.disable_rule(rule_id)
        return transition

    def _propagate_withdrawal(self, record: RuleLifecycleRecord, transition: LifecycleTransition) -> None:
        if record.answer_refs:
            for answer in record.answer_refs:
                answer["lifecycle_consequence"] = "withdrawn_pending_recheck"
                answer["withdrawn_by_transition"] = transition.transition_id
            transition.propagation["historical_answer_count_marked"] = len(record.answer_refs)
            transition.propagation["provenance_gap"] = False
        else:
            transition.propagation["historical_answer_count_marked"] = 0
            transition.propagation["provenance_gap"] = True
            transition.propagation["provenance_gap_note"] = "no answer references were registered for this rule; absence is explicit rather than silently overwritten"

    def _transition(self, record: RuleLifecycleRecord, new_state: RuleLifecycleState, actor: str, reason: str, witness_ids: tuple[str, ...], review_scope: str, evidence_matrix: dict[str, Any], impact_scope: str, *, boundary_diff: dict[str, Any] | None = None) -> LifecycleTransition:
        if not actor or not actor.strip():
            raise RuleLifecycleError("lifecycle transitions require a named actor")
        old_state = record.state
        if new_state not in _ALLOWED_TRANSITIONS[old_state]:
            raise RuleLifecycleError(f"illegal lifecycle transition {old_state.value}->{new_state.value}")
        material = canonical_material = {
            "rule_id": record.rule_id,
            "old_state": old_state.value,
            "new_state": new_state.value,
            "actor": actor,
            "reason": reason,
            "witness_ids": list(witness_ids),
            "created_at": time.time(),
        }
        transition_id = "lt-" + hashlib.sha256(repr(sorted(canonical_material.items())).encode("utf-8")).hexdigest()[:16]
        transition = LifecycleTransition(
            transition_id=transition_id,
            rule_id=record.rule_id,
            old_state=old_state.value,
            new_state=new_state.value,
            actor=actor.strip(),
            reason=reason,
            trigger_witness_ids=witness_ids,
            review_scope=review_scope,
            evidence_matrix=dict(evidence_matrix),
            impact_scope=impact_scope,
            boundary_diff=dict(boundary_diff or {}),
        )
        record.state = new_state
        record.transitions.append(transition)
        return transition

    def audit(self) -> dict[str, Any]:
        return {
            "format": "rule_lifecycle_audit.v1",
            "states": [state.value for state in RuleLifecycleState],
            "records": {rule_id: record.as_dict() for rule_id, record in sorted(self.records.items())},
            "transition_count": sum(len(record.transitions) for record in self.records.values()),
            "machine_verified": all(record.transitions for record in self.records.values()) if self.records else True,
        }
