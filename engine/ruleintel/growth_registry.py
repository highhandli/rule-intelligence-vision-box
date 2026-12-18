"""Append-only growth-node registry and routing-effect event log.

The registry is evidence infrastructure, not a correctness oracle.  It gives
stable machine-resolvable identities to persistent session/growth/boundary
nodes and records creation-before-use routing causality on one monotonic
timeline.
"""
from __future__ import annotations

import hashlib
from typing import Any

from .core import canonical_json


def _jsonable_slow(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable_slow(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable_slow(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "as_dict"):
        return _jsonable_slow(value.as_dict())
    if hasattr(value, "__dict__"):
        return _jsonable_slow(vars(value))
    return str(value)


class GrowthNodeRegistry:
    """Append-only node/event log with hash chaining.

    Re-registering an existing path is idempotent and returns the original
    record.  Node metadata in the live tree may be enriched, but registry rows
    are never rewritten; corrections must be new nodes or new events.
    """

    def __init__(self) -> None:
        self.nodes_by_path: dict[str, dict[str, Any]] = {}
        self.nodes_by_id: dict[str, dict[str, Any]] = {}
        self.routing_effect_events: list[dict[str, Any]] = []
        self._hash_chain = "GENESIS"

    @staticmethod
    def _content_hash(row: dict[str, Any]) -> str:
        return hashlib.sha256(canonical_json(row).encode("utf-8")).hexdigest()

    def register_node(
        self,
        *,
        path: str,
        parent_path: str = "",
        creation_turn: int = 0,
        creation_kind: str = "control",
        provenance_ref: dict[str, Any] | None = None,
        persistence_scope: str = "session_persistent",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        normalized = str(path).strip("/")
        if normalized in self.nodes_by_path:
            existing = self.nodes_by_path[normalized]
            row = dict(existing)
            row["already_registered"] = True
            return row
        index = len(self.nodes_by_path) + 1
        node_id = "gn-%06d" % index
        body = {
            "node_id": node_id,
            "path": normalized,
            "parent_path": str(parent_path or "").strip("/"),
            "creation_turn": int(creation_turn or 0),
            "creation_kind": creation_kind,
            "provenance_ref": _jsonable_slow(provenance_ref or {}),
            "persistence_scope": persistence_scope,
            "append_only_index": index,
            "metadata": _jsonable_slow(metadata or {}),
        }
        body["node_hash"] = self._content_hash(body)
        body["chain_prev"] = self._hash_chain
        self._hash_chain = hashlib.sha256((self._hash_chain + ":" + body["node_hash"]).encode("utf-8")).hexdigest()
        body["chain_hash"] = self._hash_chain
        self.nodes_by_path[normalized] = body
        self.nodes_by_id[node_id] = body
        row = dict(body)
        row["already_registered"] = False
        return row

    def node_for_path(self, path: str) -> dict[str, Any] | None:
        return self.nodes_by_path.get(str(path or "").strip("/"))

    def node_id_for_path(self, path: str) -> str:
        row = self.node_for_path(path)
        return row["node_id"] if row else ""

    def ids_for_delegation_path(self, delegation_path: str) -> list[str]:
        pieces = [piece for piece in str(delegation_path or "").strip("/").split("/") if piece]
        ids: list[str] = []
        for end in range(1, len(pieces) + 1):
            prefix = "/".join(pieces[:end])
            node_id = self.node_id_for_path(prefix)
            if node_id and node_id not in ids:
                ids.append(node_id)
        return ids

    def refs_for_delegation_path(self, delegation_path: str) -> list[dict[str, Any]]:
        pieces = [piece for piece in str(delegation_path or "").strip("/").split("/") if piece]
        rows: list[dict[str, Any]] = []
        for end in range(1, len(pieces) + 1):
            prefix = "/".join(pieces[:end])
            row = self.node_for_path(prefix)
            if row:
                rows.append({
                    "node_id": row["node_id"],
                    "path": prefix,
                    "creation_kind": row["creation_kind"],
                    "creation_turn": row["creation_turn"],
                    "append_only_index": row["append_only_index"],
                })
        return rows

    def record_routing_effect(
        self,
        *,
        node_id: str,
        creation_turn: int,
        use_turn: int,
        effect_type: str,
        counterfactual_or_prior_route: Any,
        selected_route: str,
        row_id: str | None = None,
        provenance_ref: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        index = len(self.routing_effect_events) + 1
        metadata = dict(metadata or {})
        row = {
            "event_id": "re-%06d" % index,
            "format": "routing_effect_event.v1",
            "node_id": node_id,
            "creation_turn": int(creation_turn or 0),
            "use_turn": int(use_turn or 0),
            "row_id": row_id,
            "effect_type": effect_type,
            "counterfactual_or_prior_route": _jsonable_slow(counterfactual_or_prior_route),
            "selected_route": selected_route,
            "prior_route_evidence_kind": metadata.get("prior_route_evidence_kind") or "constructed_counterfactual_route",
            "measured_prior_route_ref": _jsonable_slow(metadata.get("measured_prior_route_ref") or {}),
            "provenance_ref": _jsonable_slow(provenance_ref or {}),
            "metadata": _jsonable_slow(metadata),
            "append_only_index": index,
        }
        row["creation_before_use"] = row["creation_turn"] < row["use_turn"]
        row["event_hash"] = self._content_hash(row)
        self.routing_effect_events.append(row)
        return dict(row)

    def audit(self) -> dict[str, Any]:
        kind_counts: dict[str, int] = {}
        for row in self.nodes_by_path.values():
            kind_counts[row["creation_kind"]] = kind_counts.get(row["creation_kind"], 0) + 1
        valid_events = [row for row in self.routing_effect_events if row.get("creation_before_use")]
        return {
            "format": "growth_node_registry_audit.v1",
            "node_count": len(self.nodes_by_path),
            "creation_kind_counts": kind_counts,
            "routing_effect_event_count": len(self.routing_effect_events),
            "creation_before_use_event_count": len(valid_events),
            "distinct_effect_node_count": len({row["node_id"] for row in valid_events}),
            "hash_chain_head": self._hash_chain,
            "append_only": True,
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "format": "growth_node_registry.v1",
            "schema": {
                "node_required_fields": ["node_id", "parent_path", "creation_turn", "creation_kind", "provenance_ref", "persistence_scope", "append_only_index", "node_hash"],
                "event_required_fields": ["event_id", "node_id", "creation_turn", "use_turn", "row_id", "effect_type", "counterfactual_or_prior_route", "selected_route", "prior_route_evidence_kind"],
                "creation_turn_semantics": "monotonic control-plane input timeline; source input turn remains inside provenance_ref when different",
            },
            "audit": self.audit(),
            "nodes": list(self.nodes_by_path.values()),
            "routing_effect_events": list(self.routing_effect_events),
        }
