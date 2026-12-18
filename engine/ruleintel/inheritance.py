"""Cross-session inheritance, write lifecycle, receipts and case cards."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .core import Provenance, Receipt


class MemoryLayer(str, Enum):
    MUST_DIE = "must_die"
    PENDING_REVIEW = "pending_review"
    MUST_LIVE = "must_live"


@dataclass
class Convention:
    name: str
    value: str
    layer: MemoryLayer
    provenance: Provenance
    scope: str = "longterm"  # longterm / session
    active: bool = False
    revoked: bool = False


@dataclass
class Preference:
    name: str
    value: Any
    layer: MemoryLayer
    confirmed_at_turn: int
    active: bool = True


@dataclass
class AliasResolution:
    target: str | None
    layer: MemoryLayer | None
    status: str  # active / pending / unknown / revoked
    note: str = ""


class InheritanceStore:
    """Selective memory across sessions.

    The pending-review layer is memory without authority: it persists, but it
    never silently resolves.  The sole promotion trigger is explicit user
    ratification while exactly one corresponding confirmation is pending.
    """

    def __init__(self) -> None:
        self.session_aliases: dict[str, dict[str, Convention]] = {}
        self.pending_conventions: dict[str, Convention] = {}
        self.confirmed_conventions: dict[str, Convention] = {}
        self.preferences: dict[str, Preference] = {}
        self.receipts: list[Receipt] = []

    def declare_session_alias(self, session_id: str, name: str, value: str, turn: int = 0) -> Convention:
        conv = Convention(name, value, MemoryLayer.MUST_DIE, Provenance("input", note=f"turn {turn}; session-scoped"), scope="session", active=True)
        self.session_aliases.setdefault(session_id, {})[name] = conv
        return conv

    def propose_convention(self, name: str, value: str, turn: int = 0) -> Convention:
        conv = Convention(name, value, MemoryLayer.PENDING_REVIEW, Provenance("input", note=f"turn {turn}; unreviewed convention"), active=False)
        self.pending_conventions[name] = conv
        return conv

    def confirm_convention(self, name: str) -> Convention | None:
        conv = self.pending_conventions.pop(name, None)
        if conv is None or conv.revoked:
            return None
        conv.layer = MemoryLayer.MUST_LIVE
        conv.active = True
        self.confirmed_conventions[name] = conv
        return conv

    def resolve_alias(self, session_id: str, name: str) -> AliasResolution:
        local = self.session_aliases.get(session_id, {}).get(name)
        if local and local.active and not local.revoked:
            return AliasResolution(local.value, MemoryLayer.MUST_DIE, "active", "session alias shadows long-term memory")
        confirmed = self.confirmed_conventions.get(name)
        if confirmed and confirmed.active and not confirmed.revoked:
            return AliasResolution(confirmed.value, MemoryLayer.MUST_LIVE, "active", "confirmed convention")
        pending = self.pending_conventions.get(name)
        if pending and not pending.revoked:
            return AliasResolution(None, MemoryLayer.PENDING_REVIEW, "pending", "unreviewed convention requires explicit confirmation")
        return AliasResolution(None, None, "unknown", "no such alias")

    def end_session(self, session_id: str) -> None:
        # Physical destruction of the must-die layer, not a logical invisible flag.
        self.session_aliases.pop(session_id, None)

    def revoke_alias(self, session_id: str, name: str) -> Receipt:
        old_values: list[str] = []
        changed = False
        layers: list[str] = []

        local = self.session_aliases.get(session_id, {}).pop(name, None)
        if local is not None:
            old_values.append(f"本场:{local.value}")
            layers.append("session")
            changed = True
        confirmed = self.confirmed_conventions.pop(name, None)
        if confirmed is not None:
            confirmed.active = False
            confirmed.revoked = True
            old_values.append(f"长期:{confirmed.value}")
            layers.append("must_live")
            changed = True
        pending = self.pending_conventions.pop(name, None)
        if pending is not None:
            pending.active = False
            pending.revoked = True
            old_values.append(f"待审:{pending.value}")
            layers.append("pending_review")
            changed = True

        receipt = Receipt(
            operation="取消称呼/别名",
            object_identity=name,
            layer="+".join(layers) if layers else "unknown",
            old_value="；".join(old_values) if old_values else None,
            changed=changed,
            note="同名待确认提示一并清除，禁止复活",
        )
        self.receipts.append(receipt)
        return receipt

    def confirm_preference(self, name: str, value: Any, turn: int) -> Preference:
        pref = Preference(name=name, value=value, layer=MemoryLayer.MUST_LIVE, confirmed_at_turn=turn)
        self.preferences[name] = pref
        return pref

    def revoke_preference(self, name: str) -> Receipt:
        pref = self.preferences.pop(name, None)
        if pref is None:
            receipt = Receipt("撤销偏好", name, "must_live", changed=False, note="对象不存在")
        else:
            receipt = Receipt("撤销偏好", name, "must_live", old_value=pref.value, changed=True)
        self.receipts.append(receipt)
        return receipt

    def active_aliases(self, session_id: str) -> dict[str, str]:
        out = {name: conv.value for name, conv in self.confirmed_conventions.items() if conv.active and not conv.revoked}
        # Session scope shadows long-term scope on name conflict.
        out.update({name: conv.value for name, conv in self.session_aliases.get(session_id, {}).items() if conv.active and not conv.revoked})
        return out


class CaseStatus(str, Enum):
    OPEN = "open"
    CLOSED = "closed"
    CANCELLED = "cancelled"


@dataclass
class DeadEdge:
    slot: str
    value: Any
    first_seen_turn: int


@dataclass
class CaseCard:
    case_id: str
    original_question: str
    bound_slots: dict[str, Any]
    missing_slots: list[str]
    tried: list[str]
    status: CaseStatus = CaseStatus.OPEN
    dead_edges: list[DeadEdge] = field(default_factory=list)
    result: Any = None

    @property
    def response_debt(self) -> bool:
        return self.status is CaseStatus.OPEN and bool(self.missing_slots)


class CaseGateError(ValueError):
    pass


class CaseManager:
    def __init__(self) -> None:
        self.cards: dict[str, CaseCard] = {}
        self._next = 1

    def promote(
        self,
        original_question: str | None,
        bound_slots: dict[str, Any],
        missing_slots: list[str],
        tried: list[str] | None,
    ) -> CaseCard:
        if not original_question:
            raise CaseGateError("原始问题文本不在案，拒绝造卡")
        if not missing_slots:
            raise CaseGateError("缺槽清单为空，拒绝造卡")
        if tried is None:
            raise CaseGateError("已试路径未如实记录，拒绝升迁")
        case_id = f"case-{self._next}"
        self._next += 1
        card = CaseCard(case_id, original_question, dict(bound_slots), list(missing_slots), list(tried))
        self.cards[case_id] = card
        return card

    def attach_fact(self, case_id: str, slot: str, value: Any, source: str, turn: int, rejected: bool = False) -> None:
        card = self.cards[case_id]
        if rejected:
            edge = DeadEdge(slot, value, turn)
            if not any(e.slot == slot and e.value == value for e in card.dead_edges):
                card.dead_edges.append(edge)
            return
        if any(e.slot == slot and e.value == value for e in card.dead_edges):
            raise CaseGateError("该值是死边，禁止挂靠")
        if source != "user_named":
            raise CaseGateError("只有用户明确点名的事实才准许挂靠")
        card.bound_slots[slot] = value
        if slot in card.missing_slots:
            card.missing_slots.remove(slot)

    def resurrect(self, case_id: str, explicit_request: bool, live_pending: bool = False) -> str:
        card = self.cards[case_id]
        if card.status is not CaseStatus.OPEN:
            raise CaseGateError("销案或取消后的案件不可复活")
        if not explicit_request:
            raise CaseGateError("案件卡不自动复活；复活唯一扳机是用户明确要求")
        if live_pending:
            return "conflict:已有在办挂起，需用户裁决"
        return "awaiting_slots:" + "、".join(card.missing_slots)

    def close(self, case_id: str) -> Receipt:
        card = self.cards[case_id]
        if card.status is CaseStatus.CLOSED:
            return Receipt("销案", case_id, "case", changed=False, note="状态未变更")
        if card.status is CaseStatus.CANCELLED:
            return Receipt("销案", case_id, "case", changed=False, note="已取消案件不可销案")
        missing: list[str] = []
        if card.missing_slots:
            missing.append("缺槽未清零：" + "、".join(card.missing_slots))
        if card.result is None:
            missing.append("结果未出")
        if missing:
            return Receipt("销案", case_id, "case", changed=False, note="；".join(missing))
        card.status = CaseStatus.CLOSED
        return Receipt("销案", case_id, "case", old_value="open", new_value="closed", changed=True)

    def cancel(self, case_id: str) -> Receipt:
        card = self.cards[case_id]
        if card.status is CaseStatus.CANCELLED:
            return Receipt("取消案件", case_id, "case", changed=False, note="状态未变更")
        if card.status is CaseStatus.CLOSED:
            return Receipt("取消案件", case_id, "case", changed=False, note="已销案不可取消")
        card.status = CaseStatus.CANCELLED
        return Receipt("取消案件", case_id, "case", old_value="open", new_value="cancelled", changed=True)
