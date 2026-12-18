"""Duplicate-input identity and consistency self-audit.

The auditor is deliberately truth-free: it never asks whether an answer is
correct, only whether repeated presentations of the same input receive the
same visible value/unit/direction/status/behavior unless the input or context
carries an explicit revision event.  Exact duplication is evidence of identity,
not two independent observations and never a licence to invent a trend.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
import unicodedata
from typing import Any

from .core import Response, ResponseStatus


def normalize_input_identity(text: str) -> str:
    """Canonical exact-repeat identity, not a task-specific semantic key."""

    normalized = unicodedata.normalize("NFKC", text).strip().lower()
    normalized = re.sub(r"[\s，,。；;：:？?！!、]+", "", normalized)
    return normalized


def explicit_update_language(text: str) -> bool:
    return bool(re.search(r"更正|修正|改为|改成|更新|覆盖|撤销|不是.+而是|我是说|重新设定", text))


def response_signature(response: Response) -> dict[str, Any]:
    payload = response.payload or {}
    answer_semantics = payload.get("answer_semantics") or {}
    temporal = payload.get("temporal_delta_semantics") or {}
    gate = payload.get("premise_gate") or {}
    direction = (
        answer_semantics.get("direction")
        or answer_semantics.get("question_direction")
        or temporal.get("direction")
        or ("corrected" if gate.get("action") == "corrected_answer" else "")
    )
    behavior = (
        gate.get("action")
        or (response.epistemology or {}).get("outcome")
        or response.reason
        or response.status.value
    )
    reference_chain = payload.get("reference_resolution_chain") or []
    source_context = tuple(
        f"{row.get('fact_id')}@t{row.get('source_turn')}"
        for row in reference_chain
        if isinstance(row, dict) and row.get("fact_id")
    )
    approval_chain = payload.get("approval_causal_chain") or {}
    delegation_path = payload.get("delegation_path", "")
    generated = (
        payload.get("origin_class") == "generated_not_signed"
        or (response.evidence is not None and response.evidence.strength == "generated_not_signed")
    )
    return {
        "status": response.status.value,
        "value": payload.get("result"),
        "unit": payload.get("unit"),
        "direction": direction,
        "behavior": behavior,
        "source_context": source_context,
        "preprocessing": payload.get("preprocessing", ""),
        "rule_id": response.evidence.rule_id if response.evidence else "",
        "origin_class": payload.get("origin_class") or (response.evidence.strength if response.evidence else ""),
        "generated_rule": bool(generated),
        "learning_evidence": {
            "oracle_or_gate_approval_visible": bool(approval_chain.get("proposal_id") or approval_chain.get("approved_at") or approval_chain.get("proposal_fingerprint")),
            "generated_tree_delegation_visible": str(delegation_path).startswith("root/generated_quantitative/"),
            "tree_attachment_address": approval_chain.get("tree_attachment_address", ""),
        },
    }


@dataclass(frozen=True)
class DuplicateObservation:
    input_identity: str
    text: str
    phase: str
    turn: int
    session_id: str
    signature: dict[str, Any]
    explicit_update_context: bool = False


@dataclass
class DuplicateConsistencyAudit:
    observations: list[DuplicateObservation] = field(default_factory=list)

    def record(self, text: str, response: Response, *, phase: str, turn: int, session_id: str, explicit_update_context: bool = False) -> DuplicateObservation:
        row = DuplicateObservation(
            input_identity=normalize_input_identity(text),
            text=text,
            phase=phase,
            turn=turn,
            session_id=session_id,
            signature=response_signature(response),
            explicit_update_context=explicit_update_context or explicit_update_language(text),
        )
        self.observations.append(row)
        return row

    def audit(self) -> dict[str, Any]:
        groups: dict[str, list[DuplicateObservation]] = {}
        for row in self.observations:
            if row.input_identity:
                groups.setdefault(row.input_identity, []).append(row)
        group_rows = []
        consistent = 0
        inconsistent = 0
        legitimately_updated = 0
        legitimately_learned = 0
        memory_state_dependent_count = 0
        for identity, rows in sorted(groups.items()):
            if len(rows) < 2:
                continue
            signatures = [row.signature for row in rows]
            first = signatures[0]
            differing = [index for index, signature in enumerate(signatures[1:], 1) if signature != first]
            same_phase_count = len({row.phase for row in rows}) != len(rows)
            cross_phase = len({row.phase for row in rows}) > 1
            source_contexts = {tuple(row.signature.get("source_context", ())) for row in rows}
            explicit_source_context_change = len(source_contexts) > 1
            if not differing:
                disposition = "consistent"
                consistent += 1
            elif any(row.explicit_update_context for row in rows[1:]):
                disposition = "legitimately_updated"
                legitimately_updated += 1
            elif self._legitimately_learned(rows):
                disposition = "legitimately_learned"
                legitimately_learned += 1
            elif explicit_source_context_change:
                disposition = "memory-state-dependent"
                memory_state_dependent_count += 1
            else:
                disposition = "inconsistent"
                inconsistent += 1
            group_rows.append({
                "input_identity_sha256": __import__("hashlib").sha256(identity.encode("utf-8")).hexdigest(),
                "occurrences": len(rows),
                "phases": sorted({row.phase for row in rows}),
                "same_phase_exact_repeat": same_phase_count,
                "cross_phase_exact_repeat": cross_phase,
                "signatures": signatures,
                "differing_occurrence_indexes": differing,
                "disposition": disposition,
                "update_evidence": [row.turn for row in rows if row.explicit_update_context],
                "structural_reason": self._structural_reason(rows, disposition),
            })
        return {
            "format": "duplicate_input_consistency_audit.v3_legitimately_learned",
            "identity_method": "NFKC lowercase with whitespace and punctuation removed; exact-repeat identity only, no benchmark row or answer key",
            "normalization_scope": "exact duplicates; semantic paraphrase equivalence is a separate extension probe",
            "observation_count": len(self.observations),
            "duplicate_group_count": len(group_rows),
            "same_phase_exact_repeat_groups": sum(1 for row in group_rows if row["same_phase_exact_repeat"]),
            "cross_phase_exact_repeat_groups": sum(1 for row in group_rows if row["cross_phase_exact_repeat"]),
            "accounts": {
                "consistent": consistent,
                "inconsistent": inconsistent,
                "legitimately_updated": legitimately_updated,
                "legitimately_learned": legitimately_learned,
                "memory-state-dependent": memory_state_dependent_count,
            },
            "groups": group_rows,
            "legitimate_update_requires_nonempty_update_evidence": all(
                row["disposition"] != "legitimately_updated" or bool(row["update_evidence"])
                for row in group_rows
            ),
            "machine_verified": inconsistent == 0 and all(
                row["disposition"] != "legitimately_updated" or bool(row["update_evidence"])
                for row in group_rows
            ),
        }

    @staticmethod
    def _legitimately_learned(rows: list[DuplicateObservation]) -> bool:
        """Classify an unanswered→generated-answer transition as learning.

        This is not a correctness judgement and it does not excuse inconsistent
        committed answers.  It requires the first observation to lack a numeric
        answer, a later observation to be answered by generated-not-signed rule
        material, and machine-visible approval/tree evidence on that answer.
        """

        first = rows[0].signature
        if first.get("status") == "answered" or first.get("value") is not None:
            return False
        for row in rows[1:]:
            signature = row.signature
            evidence = signature.get("learning_evidence") or {}
            if (
                signature.get("status") == "answered"
                and signature.get("value") is not None
                and signature.get("generated_rule")
                and evidence.get("generated_tree_delegation_visible")
                and evidence.get("oracle_or_gate_approval_visible")
            ):
                return True
        return False

    @staticmethod
    def _structural_reason(rows: list[DuplicateObservation], disposition: str) -> str:
        if disposition == "consistent":
            return "identical input identity produced identical value/unit/direction/status/behavior"
        if disposition == "legitimately_updated":
            return "difference is attached to explicit update/correction/override/retraction/new-fact evidence rather than silent memory"
        if disposition == "legitimately_learned":
            return "first observation was unanswered and a later observation is answered by generated-not-signed material with visible approval and delegation-tree evidence; learning transition is distinct from answer inconsistency"
        if disposition == "memory-state-dependent":
            return "difference depends on source/memory state without explicit update evidence; classified separately, not excused as legitimate update"
        changed_keys = sorted({
            key
            for row in rows[1:]
            for key, value in row.signature.items()
            if value != rows[0].signature.get(key)
        })
        return "unexplained duplicate inconsistency in " + ("+".join(changed_keys) if changed_keys else "unknown_dimensions")
