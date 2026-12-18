"""Oracle-detail release helpers for post-approval replay.

Oracle review produces large evidentiary objects: hypothesis spaces, witness
bindings, review matrices and explicit row citations.  Those objects are
necessary while the oracle decision is made, but they are not runtime semantic
state.  This module compacts them after they have been durably written to
artifacts, while preserving the small runtime projection needed by activated
hypothesis handlers.
"""
from __future__ import annotations

import copy
from dataclasses import replace
import hashlib
from typing import Any

from .evidence_stream import canonical_bytes, hash_json_items, json_safe, sha256_bytes


RUNTIME_PAYLOAD_KEYS = (
    "rule_type",
    "space_schema_version",
    "space_version_lineage",
    "target_key",
    "canonical_target_key",
    "cluster_signature",
    "structural_group_key",
    "tree_attachment_parent",
    "tree_attachment_address",
    "attachment_address",
    "structural_compatible_keys",
    "structural_roles",
    "structural_legacy_role_aliases",
    "role_binding_mode",
    "selected_hypothesis",
    "space_size",
    "uncertainty_type",
    "semantic_negative_structure",
    "operation_space_audit",
)


def _hash_list(value: Any) -> dict[str, Any]:
    rows = value if isinstance(value, list) else []
    return hash_json_items(rows)


def compact_review_basis(review_basis: dict[str, Any] | None) -> dict[str, Any] | None:
    """Replace explicit row-id arrays with counts/digests while preserving citations.

    New r25 artifacts normally use the compact Cartesian citation format.  This
    function also handles older explicit ``selected_rows``/``rejected_rows``
    bases so release does not silently keep those arrays resident.
    """

    if review_basis is None:
        return None
    compact = copy.deepcopy(review_basis)
    for key in ("selected_rows", "rejected_rows"):
        rows = compact.get(key)
        if isinstance(rows, list):
            compact[key + "_count"] = len(rows)
            compact[key + "_sha256"] = hash_json_items(rows)["sha256"]
            compact.pop(key, None)
    compact["detail_residency"] = "row ids released; counts and hashes retained, full rows live in JSONL matrix shards"
    return compact


def compact_oracle_selection_audit(audit: dict[str, Any] | None) -> dict[str, Any] | None:
    if audit is None:
        return None
    compact = copy.deepcopy(audit)
    compact["review_basis"] = compact_review_basis(compact.get("review_basis"))
    rows = compact.get("review_matrix_rows_cited")
    if isinstance(rows, list):
        compact["review_matrix_rows_cited_count"] = len(rows)
        compact["review_matrix_rows_cited_sha256"] = hash_json_items(rows)["sha256"]
        compact.pop("review_matrix_rows_cited", None)
    return compact


def compact_oracle_rejection_audit(audit: dict[str, Any] | None) -> dict[str, Any] | None:
    if audit is None:
        return None
    compact = copy.deepcopy(audit)
    compact["review_basis"] = compact_review_basis(compact.get("review_basis"))
    rows = compact.get("review_matrix_rows_cited")
    if isinstance(rows, list):
        compact["review_matrix_rows_cited_count"] = len(rows)
        compact["review_matrix_rows_cited_sha256"] = hash_json_items(rows)["sha256"]
        compact.pop("review_matrix_rows_cited", None)
    return compact


def release_proposal_oracle_details(proposal: Any, artifact_refs: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compact one proposal after its oracle detail has been durably sharded.

    The small runtime projection intentionally retains the selected hypothesis,
    structural compatibility keys and role aliases: those fields are part of
    active rule behavior.  Large witnesses, replay cases, hypothesis spaces and
    witness-binding detail are replaced by counts, hashes and artifact refs.
    """

    original = proposal.payload if isinstance(proposal.payload, dict) else {}
    original_copy = copy.deepcopy(original)
    hypothesis_space = original_copy.get("hypothesis_space") or []
    binding_evidence = original_copy.get("binding_evidence") or {}
    structural_grouping = binding_evidence.get("structural_grouping") or {}
    witness_bindings = structural_grouping.get("witness_bindings") or []
    semantic_negative = original_copy.get("semantic_negative_evidence") or {}
    semantic_negative_rows = semantic_negative.get("witness_binding_rows") or []

    detail_digests = {
        "payload_sha256": sha256_bytes(canonical_bytes(original_copy)),
        "hypothesis_space": hash_json_items(hypothesis_space),
        "negative_witnesses": hash_json_items(proposal.negative_witnesses),
        "positive_cases": hash_json_items(proposal.positive_cases),
        "negative_cases": hash_json_items(proposal.negative_cases),
        "witness_binding_rows": hash_json_items(witness_bindings),
        "semantic_negative_witness_binding_rows": hash_json_items(semantic_negative_rows),
    }

    runtime_payload = {
        key: copy.deepcopy(original_copy[key])
        for key in RUNTIME_PAYLOAD_KEYS
        if key in original_copy
    }
    if "oracle_selection_audit" in original_copy:
        runtime_payload["oracle_selection_audit"] = compact_oracle_selection_audit(original_copy.get("oracle_selection_audit"))
    if "oracle_rejection_audit" in original_copy:
        runtime_payload["oracle_rejection_audit"] = compact_oracle_rejection_audit(original_copy.get("oracle_rejection_audit"))
    runtime_payload["hypothesis_space_summary"] = {
        "row_count": len(hypothesis_space),
        "hypothesis_ids": [row.get("hypothesis_id") for row in hypothesis_space],
        "operation_counts": _counts(row.get("operation") for row in hypothesis_space),
        "sha256": detail_digests["hypothesis_space"]["sha256"],
        "detail_residency": "released to JSONL proposal shard",
    }
    runtime_payload["oracle_detail_release"] = {
        "released": True,
        "format": "oracle_detail_release.v1",
        "detail_digests": detail_digests,
        "artifact_refs": dict(artifact_refs or {}),
        "runtime_projection_policy": "selected hypothesis, structural keys and role aliases retained; witnesses, replay cases, full hypothesis rows, review matrices and witness bindings are shard-resident",
    }
    proposal.payload = runtime_payload
    positive_count = len(proposal.positive_cases)
    negative_count = len(proposal.negative_cases)
    witness_count = len(proposal.negative_witnesses)
    proposal.positive_cases = []
    proposal.negative_cases = []
    proposal.negative_witnesses = []
    return {
        "proposal_id": proposal.proposal_id,
        "status": proposal.status.value if hasattr(proposal.status, "value") else str(proposal.status),
        "active": proposal.active,
        "released": True,
        "detail_digests": detail_digests,
        "released_counts": {
            "hypothesis_space_rows": len(hypothesis_space),
            "negative_witnesses": witness_count,
            "positive_cases": positive_count,
            "negative_cases": negative_count,
            "witness_binding_rows": len(witness_bindings),
        },
        "artifact_refs": dict(artifact_refs or {}),
    }


def _counts(values) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        key = str(value)
        counts[key] = counts.get(key, 0) + 1
    return counts


def compact_gate_approval_records(gate: Any) -> int:
    compacted_approvals = []
    for record in gate.approvals:
        compacted_approvals.append(replace(record, oracle_selection=compact_oracle_selection_audit(record.oracle_selection)))
    gate.approvals[:] = compacted_approvals
    return len(compacted_approvals)


def release_gate_oracle_details(gate: Any, artifact_refs_by_proposal: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Release detail for every proposal reachable through the gate."""

    artifact_refs_by_proposal = artifact_refs_by_proposal or {}
    unique: dict[str, Any] = {}
    for collection in (gate.approved_proposals, gate.rejected_proposals, gate.pending):
        unique.update(collection)
    rows = []
    for proposal_id, proposal in sorted(unique.items()):
        rows.append(release_proposal_oracle_details(proposal, artifact_refs_by_proposal.get(proposal_id)))

    compacted_count = compact_gate_approval_records(gate)
    return {
        "format": "gate_oracle_detail_release.v1",
        "proposal_count": len(rows),
        "rows": rows,
        "approval_records_compacted": compacted_count,
    }


def oracle_residency_audit(gate: Any) -> dict[str, Any]:
    """Count large oracle detail still reachable through gate-held proposals."""

    unique: dict[str, Any] = {}
    for collection in (gate.approved_proposals, gate.rejected_proposals, gate.pending):
        unique.update(collection)
    audit = {
        "proposal_objects": len(unique),
        "hypothesis_space_rows_resident": 0,
        "negative_witnesses_resident": 0,
        "positive_cases_resident": 0,
        "negative_cases_resident": 0,
        "witness_binding_rows_resident": 0,
        "explicit_review_row_ids_resident": 0,
        "review_matrix_objects_resident": 0,
    }
    for proposal in unique.values():
        payload = proposal.payload if isinstance(proposal.payload, dict) else {}
        audit["hypothesis_space_rows_resident"] += len(payload.get("hypothesis_space") or [])
        audit["negative_witnesses_resident"] += len(proposal.negative_witnesses)
        audit["positive_cases_resident"] += len(proposal.positive_cases)
        audit["negative_cases_resident"] += len(proposal.negative_cases)
        binding = (payload.get("binding_evidence") or {}).get("structural_grouping") or {}
        audit["witness_binding_rows_resident"] += len(binding.get("witness_bindings") or [])
        for audit_key in ("oracle_selection_audit", "oracle_rejection_audit"):
            oracle_audit = payload.get(audit_key) or {}
            basis = oracle_audit.get("review_basis") or {}
            audit["explicit_review_row_ids_resident"] += len(basis.get("selected_rows") or [])
            audit["explicit_review_row_ids_resident"] += len(basis.get("rejected_rows") or [])
            audit["explicit_review_row_ids_resident"] += len(oracle_audit.get("review_matrix_rows_cited") or [])
        audit["review_matrix_objects_resident"] += len(payload.get("review_matrix") or [])
    return audit


def compact_matrix_citation(
    *,
    hypothesis_ids: list[str],
    witness_count: int,
    matrix_row_count: int,
    selected_hypothesis_id: str | None,
    matrix_dimensions_exact: bool,
    rationale: str,
) -> dict[str, Any]:
    """Machine-readable citation of hypothesis-by-witness matrix rows.

    Row identifiers remain deterministic (``hN@wM``).  Instead of duplicating a
    potentially million-row list in memory and in every approval object, the
    citation compactly identifies Cartesian hypothesis/witness slices.  Every
    individual row is still present in the matrix JSONL shard.
    """

    hypothesis_ids = list(hypothesis_ids)
    selected = [selected_hypothesis_id] if selected_hypothesis_id else []
    rejected = [hypothesis_id for hypothesis_id in hypothesis_ids if hypothesis_id != selected_hypothesis_id]
    return {
        "format": "cartesian_hypothesis_witness_citation.v1",
        "row_id_format": "{hypothesis_id}@w{zero_based_witness_index}",
        "witness_index_start": 0,
        "witness_index_end_inclusive": witness_count - 1,
        "witness_count": witness_count,
        "matrix_row_count": matrix_row_count,
        "matrix_dimensions_exact": matrix_dimensions_exact,
        "selected_slices": [{"hypothesis_ids": selected, "witness_index_start": 0, "witness_index_end_inclusive": witness_count - 1}] if selected else [],
        "rejected_slices": [{"hypothesis_ids": rejected, "witness_index_start": 0, "witness_index_end_inclusive": witness_count - 1}] if rejected else [],
        "selected_row_count": len(selected) * witness_count,
        "rejected_row_count": len(rejected) * witness_count,
        "cited_row_count": (len(selected) + len(rejected)) * witness_count,
        "citation_covers_every_matrix_row": (len(selected) + len(rejected)) * witness_count == matrix_row_count,
        "row_citation_policy": "compact Cartesian slices cite every hypothesis-by-witness row; row-level detail is in JSONL matrix shards and need not be memory-resident",
        "rationale": rationale,
    }


def citation_digest(citation: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_bytes(json_safe(citation))).hexdigest()
