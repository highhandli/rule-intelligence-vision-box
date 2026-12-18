"""Shared contracts for the rule-intelligence system.

The module deliberately keeps the public envelope small: status, evidence,
missing slots and failure reason travel together.  Payloads may differ by
component; the audit envelope may not.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import time
from typing import Any, Iterable, Mapping


class ResponseStatus(str, Enum):
    ANSWERED = "answered"
    NEED_INPUT = "need_input"
    NO_EVIDENCE = "no_evidence"
    NOT_APPLICABLE = "not_applicable"


@dataclass(frozen=True)
class Span:
    turn: int
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Provenance:
    """Where a value came from.

    kind is one of ``input``, ``inherited``, ``derived``, ``revised``,
    ``simulated`` or ``approved``.  Derived values never pretend to be input
    quotations; they carry the rule and upstream bindings that produced them.
    """

    kind: str
    span: Span | None = None
    rule_id: str | None = None
    parents: tuple[str, ...] = ()
    note: str = ""


@dataclass(frozen=True)
class SlotBinding:
    name: str
    value: Any
    unit: str | None = None
    provenance: Provenance = field(default_factory=lambda: Provenance("input"))

    def key(self) -> str:
        return self.name


@dataclass
class Evidence:
    rule_id: str | None = None
    rule_version: str | None = None
    bindings: dict[str, SlotBinding] = field(default_factory=dict)
    steps: list[str] = field(default_factory=list)
    approval: str | None = None
    strength: str = "committed"

    def as_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "rule_version": self.rule_version,
            "bindings": {
                k: {
                    "value": v.value,
                    "unit": v.unit,
                    "provenance": {
                        "kind": v.provenance.kind,
                        "rule_id": v.provenance.rule_id,
                        "parents": list(v.provenance.parents),
                        "note": v.provenance.note,
                        "span": None
                        if v.provenance.span is None
                        else {
                            "turn": v.provenance.span.turn,
                            "start": v.provenance.span.start,
                            "end": v.provenance.span.end,
                            "text": v.provenance.span.text,
                        },
                    },
                }
                for k, v in self.bindings.items()
            },
            "steps": list(self.steps),
            "approval": self.approval,
            "strength": self.strength,
        }


@dataclass
class Response:
    status: ResponseStatus
    text: str = ""
    missing: list[str] = field(default_factory=list)
    evidence: Evidence = field(default_factory=Evidence)
    reason: str = ""
    domain: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    footnotes: list[str] = field(default_factory=list)
    trace: list[str] = field(default_factory=list)
    premise_truth: dict[str, Any] | None = None
    epistemology: dict[str, Any] | None = None

    @property
    def answered(self) -> bool:
        return self.status is ResponseStatus.ANSWERED

    def with_footnote(self, note: str) -> "Response":
        if note and note not in self.footnotes:
            self.footnotes.append(note)
        return self

    def render(self) -> str:
        body = self.text or self.status.value
        if self.missing and self.status is ResponseStatus.NEED_INPUT:
            def visible_slot(slot: str) -> str:
                semantic_labels = {
                    "partwhole_part": "部分量",
                    "partwhole_whole": "整体量",
                    "cmp_ratio_numerator": "倍比分子",
                    "cmp_ratio_denominator": "倍比分母",
                    "cmp_asserted_greater": "较大量",
                    "cmp_asserted_lesser": "较小量",
                    "change_start": "变化前端点量",
                    "change_end": "变化后端点量",
                }
                label = slot.rsplit("@", 1)[-1] if "@" in slot else slot
                if label in semantic_labels:
                    return semantic_labels[label]
                for prefix, description in (
                    ("aggregate_operand_pos", "第{}个可聚合数量"),
                    ("change_sequence_value_pos", "第{}个变化序列数量"),
                    ("difference_operand_pos", "第{}个差值操作数"),
                    ("operation_operand_pos", "第{}个运算数量"),
                    ("numeric_operand_pos", "第{}个数量"),
                ):
                    if label.startswith(prefix) and label[len(prefix):].isdigit():
                        return description.format(label[len(prefix):])
                return label if label and not label.startswith("u:") else "必要数量槽"
            body += "；还需要：" + "、".join(visible_slot(slot) for slot in self.missing)
        for note in self.footnotes:
            body += f"\n（{note}）"
        return body


@dataclass(frozen=True)
class FailureRecord:
    subject: str
    path: tuple[str, ...]
    insertion_point: str
    reason: str
    missing: tuple[str, ...] = ()
    dead_edge: str | None = None
    parent_node: str = ""
    unclaimed_reason: str = ""
    attachment_address: str = ""
    created_at: float = field(default_factory=time.time)


def canonical_json(value: Any) -> str:
    def default(obj: Any) -> Any:
        if hasattr(obj, "__dict__"):
            return obj.__dict__
        if isinstance(obj, (set, tuple)):
            return list(obj)
        return str(obj)

    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=default)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fingerprint(value: Any) -> str:
    return sha256_text(canonical_json(value))


@dataclass(frozen=True)
class OriginalDataset:
    """Seed/instinct dataset.

    It is immutable by type, not by convention.  An upgrade is a replacement
    object with explicit lineage; the old object remains an unaltered archive.
    """

    name: str
    entries: tuple[tuple[str, str], ...]
    generation: int = 1
    parent_fingerprint: str | None = None

    @staticmethod
    def create(entries: Mapping[str, str], name: str = "seed") -> "OriginalDataset":
        return OriginalDataset(name=name, entries=tuple(sorted(entries.items())))

    def as_dict(self) -> dict[str, str]:
        return dict(self.entries)

    def fingerprint(self) -> str:
        return fingerprint({"name": self.name, "entries": self.entries, "generation": self.generation})

    def upgraded(self, additions: Mapping[str, str], name: str | None = None) -> "OriginalDataset":
        merged = self.as_dict()
        merged.update(additions)
        return OriginalDataset(
            name=name or self.name,
            entries=tuple(sorted(merged.items())),
            generation=self.generation + 1,
            parent_fingerprint=self.fingerprint(),
        )


@dataclass(frozen=True)
class Receipt:
    operation: str
    object_identity: str
    layer: str
    old_value: Any = None
    new_value: Any = None
    changed: bool = True
    note: str = ""

    def render(self) -> str:
        state = "状态已变更" if self.changed else "状态未变更"
        pieces = [f"{self.operation}：{self.object_identity}", f"层级：{self.layer}", state]
        if self.old_value is not None:
            pieces.append(f"原值：{self.old_value}")
        if self.new_value is not None:
            pieces.append(f"新值：{self.new_value}")
        if self.note:
            pieces.append(self.note)
        return "；".join(pieces)


def now() -> float:
    return time.time()


def missing_list(required: Iterable[str], bindings: Mapping[str, SlotBinding]) -> list[str]:
    return [name for name in required if name not in bindings or bindings[name].value is None]
