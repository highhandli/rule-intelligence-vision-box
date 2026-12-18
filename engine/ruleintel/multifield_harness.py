"""Feature-gated multi-field conversation harness prototype.

This module is a mechanism prototype, not the production single-line harness.
It models explicit field boundaries, compressed field state (slots, value gaps,
lineage), and layer-aware inheritance.  State crosses a field boundary only as
an explicit slot injection with provenance; historical text is never concatenated
and treated as memory.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import time
from typing import Any


class HarnessMemoryLayer(str, Enum):
    MUST_DIE = "must_die"
    PENDING_REVIEW = "pending_review"
    MUST_LIVE = "must_live"


@dataclass(frozen=True)
class SlotProvenance:
    kind: str  # input / confirmed_inheritance / explicit_injection
    source_field: str
    source_turn: int
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "source_field": self.source_field, "source_turn": self.source_turn, "note": self.note}


@dataclass
class FieldSlot:
    name: str
    value: Any
    unit: str
    layer: HarnessMemoryLayer
    provenance: SlotProvenance
    position: int
    active: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "layer": self.layer.value,
            "position": self.position,
            "active": self.active,
            "provenance": self.provenance.as_dict(),
        }


@dataclass
class CompressedFieldState:
    field_id: str
    opened_at_turn: int
    slots: dict[str, FieldSlot] = field(default_factory=dict)
    value_gaps: list[str] = field(default_factory=list)
    lineage: list[dict[str, Any]] = field(default_factory=list)
    closed_at_turn: int | None = None

    @property
    def alive(self) -> bool:
        return self.closed_at_turn is None

    def compressed(self) -> dict[str, Any]:
        return {
            "format": "compressed_field_state.v1",
            "field_id": self.field_id,
            "slots": {name: slot.as_dict() for name, slot in sorted(self.slots.items()) if slot.active},
            "value_gaps": list(self.value_gaps),
            "lineage": [dict(row) for row in self.lineage],
            "opened_at_turn": self.opened_at_turn,
            "closed_at_turn": self.closed_at_turn,
            "alive": self.alive,
        }


@dataclass(frozen=True)
class HarnessProbeResponse:
    status: str  # answered / need_input / refused
    text: str
    value: Any = None
    unit: str = ""
    reason: str = ""
    reference_chain: tuple[dict[str, Any], ...] = ()
    payload: dict[str, Any] = field(default_factory=dict)


class MultiFieldConversationHarness:
    """Small explicit-state harness used by r28 mechanism probes.

    The harness is disabled by default so it cannot pollute the production
    single-line runner.  All mutation methods fail closed while disabled.
    """

    schema_version = "multifield_harness.prototype.v1"

    def __init__(self, *, enabled: bool = False) -> None:
        self.enabled = enabled
        self.turn = 0
        self.fields: dict[str, CompressedFieldState] = {}
        self.active_field_id: str | None = None
        self.pending_review_memory: dict[str, FieldSlot] = {}
        self.must_live_memory: dict[str, FieldSlot] = {}
        self.inheritance_receipts: list[dict[str, Any]] = []

    def _require_enabled(self) -> None:
        if not self.enabled:
            raise RuntimeError("multi-field harness prototype is feature-gated and disabled")

    def _tick(self) -> int:
        self.turn += 1
        return self.turn

    def open_field(self, field_id: str) -> CompressedFieldState:
        self._require_enabled()
        turn = self._tick()
        if field_id in self.fields and self.fields[field_id].alive:
            raise ValueError(f"field {field_id} is already open")
        state = CompressedFieldState(field_id=field_id, opened_at_turn=turn)
        state.lineage.append({"event": "field_opened", "turn": turn, "field_id": field_id})
        self.fields[field_id] = state
        self.active_field_id = field_id
        return state

    def close_field(self, field_id: str) -> CompressedFieldState:
        self._require_enabled()
        state = self.fields[field_id]
        turn = self._tick()
        died = [name for name, slot in state.slots.items() if slot.layer is HarnessMemoryLayer.MUST_DIE]
        for name in died:
            state.slots.pop(name, None)
        state.closed_at_turn = turn
        state.lineage.append({"event": "field_closed", "turn": turn, "must_die_slots_physically_destroyed": died})
        if self.active_field_id == field_id:
            self.active_field_id = None
        return state

    def _field(self, field_id: str | None = None) -> CompressedFieldState:
        key = field_id or self.active_field_id
        if key is None or key not in self.fields:
            raise ValueError("no active explicit field")
        state = self.fields[key]
        if not state.alive:
            raise ValueError(f"field {key} is closed")
        return state

    def declare_temporary_fact(self, name: str, value: Any, unit: str = "", *, field_id: str | None = None, position: int | None = None) -> FieldSlot:
        self._require_enabled()
        state = self._field(field_id)
        turn = self._tick()
        slot = FieldSlot(name, value, unit, HarnessMemoryLayer.MUST_DIE, SlotProvenance("input", state.field_id, turn, "same-field temporary fact"), len(state.slots) if position is None else position)
        state.slots[name] = slot
        state.lineage.append({"event": "slot_bound", "turn": turn, "slot": name, "layer": slot.layer.value, "provenance": slot.provenance.as_dict()})
        return slot

    def propose_longterm_fact(self, name: str, value: Any, unit: str = "", *, field_id: str | None = None) -> FieldSlot:
        self._require_enabled()
        state = self._field(field_id)
        turn = self._tick()
        slot = FieldSlot(name, value, unit, HarnessMemoryLayer.PENDING_REVIEW, SlotProvenance("input", state.field_id, turn, "unconfirmed long-term candidate"), len(state.slots), active=False)
        self.pending_review_memory[name] = slot
        state.lineage.append({"event": "pending_review_memory_proposed", "turn": turn, "slot": name, "active": False})
        return slot

    def confirm_longterm_fact(self, name: str, *, actor: str) -> FieldSlot:
        self._require_enabled()
        if not actor.strip():
            raise ValueError("must-live promotion requires a named confirmation actor")
        slot = self.pending_review_memory.pop(name, None)
        if slot is None:
            raise ValueError("no pending-review fact with that name")
        turn = self._tick()
        confirmed = FieldSlot(
            slot.name,
            slot.value,
            slot.unit,
            HarnessMemoryLayer.MUST_LIVE,
            SlotProvenance("confirmed_inheritance", slot.provenance.source_field, turn, f"confirmed by {actor}"),
            slot.position,
            active=True,
        )
        self.must_live_memory[name] = confirmed
        receipt = {"event": "must_live_confirmed", "turn": turn, "slot": name, "actor": actor, "source_field": slot.provenance.source_field}
        self.inheritance_receipts.append(receipt)
        return confirmed

    def inject_slot(self, target_field_id: str, slot: FieldSlot, *, reason: str) -> FieldSlot:
        self._require_enabled()
        state = self._field(target_field_id)
        if slot.layer is HarnessMemoryLayer.MUST_DIE and slot.provenance.source_field != target_field_id:
            raise ValueError("must-die memory cannot cross a field boundary")
        if slot.layer is HarnessMemoryLayer.PENDING_REVIEW or not slot.active:
            raise ValueError("pending-review memory has no silent inheritance authority")
        turn = self._tick()
        injected = FieldSlot(
            slot.name,
            slot.value,
            slot.unit,
            slot.layer,
            SlotProvenance("explicit_injection", slot.provenance.source_field, turn, reason or "explicit cross-field slot injection"),
            len(state.slots),
            active=True,
        )
        state.slots[slot.name] = injected
        state.lineage.append({"event": "slot_injected", "turn": turn, "slot": slot.name, "layer": slot.layer.value, "provenance": injected.provenance.as_dict()})
        self.inheritance_receipts.append({"event": "slot_injected", "turn": turn, "target_field": target_field_id, "slot": slot.name, "reason": reason})
        return injected

    def inherit_must_live(self, name: str, target_field_id: str, *, actor: str, reason: str = "") -> FieldSlot:
        self._require_enabled()
        if not actor.strip():
            raise ValueError("cross-field inheritance requires a named actor")
        slot = self.must_live_memory.get(name)
        if slot is None or not slot.active:
            raise ValueError("only confirmed must-live memory can be inherited")
        return self.inject_slot(target_field_id, slot, reason=reason or f"explicit must-live inheritance approved by {actor}")

    def compressed_state(self, field_id: str) -> dict[str, Any]:
        self._require_enabled()
        return self.fields[field_id].compressed()

    def _reference_candidates(self, state: CompressedFieldState, token: str) -> list[FieldSlot]:
        active = sorted((slot for slot in state.slots.values() if slot.active), key=lambda slot: slot.position)
        if token == "它":
            return active[-1:] if len(active) == 1 else []
        if token == "前者":
            return active[:1] if len(active) >= 2 else []
        if token == "后者":
            return active[1:2] if len(active) >= 2 else []
        return []

    def resolve_bare_reference(self, token: str, *, field_id: str | None = None) -> HarnessProbeResponse:
        self._require_enabled()
        state = self._field(field_id)
        candidates = self._reference_candidates(state, token)
        if not candidates:
            state.lineage.append({"event": "reference_rejected", "turn": self._tick(), "token": token, "reason": "no legal same-field injected antecedent"})
            return HarnessProbeResponse(
                "need_input",
                f"“{token}”没有合法的同场注入先行词；不得跨场乱绑",
                reason="bare_reference_without_injected_antecedent",
                payload={"compressed_state": state.compressed()},
            )
        slot = candidates[0]
        chain = ({"slot": slot.name, "value": slot.value, "unit": slot.unit, "layer": slot.layer.value, "provenance": slot.provenance.as_dict()},)
        state.lineage.append({"event": "reference_resolved", "turn": self._tick(), "token": token, "slot": slot.name, "chain": list(chain)})
        return HarnessProbeResponse(
            "answered",
            f"“{token}”合法绑定到同场槽位{slot.name}",
            value=slot.value,
            unit=slot.unit,
            reference_chain=chain,
            payload={"compressed_state": state.compressed()},
        )

    def freeze_manifest(self) -> dict[str, Any]:
        body = {
            "schema_version": self.schema_version,
            "enabled": self.enabled,
            "field_count": len(self.fields),
            "pending_review_count": len(self.pending_review_memory),
            "must_live_count": len(self.must_live_memory),
            "inheritance_receipt_count": len(self.inheritance_receipts),
        }
        encoded = json.dumps(body, ensure_ascii=False, sort_keys=True).encode("utf-8")
        body["manifest_sha256"] = hashlib.sha256(encoded).hexdigest()
        return body
