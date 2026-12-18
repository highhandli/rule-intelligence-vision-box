"""Conversation engine: compressed state, topic cuts and bounded reference.

The formal engine receives structure, not re-generated prose.  Every remembered
slot carries provenance, scope and a reason for existing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from .conversation_memory import ConversationQuantityMemory, QuantityMemoryFact
from .core import Provenance, Receipt, Response, ResponseStatus, SlotBinding, Span
from .domains import PhysicsSolver, GreenhouseService


@dataclass
class ConversationEntry:
    slot: str
    value: Any
    state: str = "bound"  # bound / pending
    lineage: Provenance = field(default_factory=lambda: Provenance("input"))
    scope: str = "session"
    domain: str | None = None


@dataclass
class PendingIssue:
    domain: str
    original_question: str
    bindings: dict[str, SlotBinding]
    missing_slots: list[str]
    tried: list[str] = field(default_factory=list)
    active: bool = True
    result: Any = None
    target_slot: str | None = None
    relation_id: str | None = None

    def receipt_identity(self) -> str:
        return f"{self.domain}:{'/'.join(self.missing_slots) or 'complete'}"


@dataclass
class PendingConfirmation:
    kind: str
    name: str
    value: Any
    question: str


@dataclass
class PreparedInput:
    text: str
    context: dict[str, Any] = field(default_factory=dict)
    footnotes: list[str] = field(default_factory=list)
    control_response: Response | None = None
    topic_action: str = "none"  # none / continue / cut / revise / cancel


@dataclass
class SessionState:
    session_id: str
    turn: int = 0
    entries: dict[str, ConversationEntry] = field(default_factory=dict)
    pending: PendingIssue | None = None
    pending_confirmation: PendingConfirmation | None = None
    recent_entities: list[tuple[str, int]] = field(default_factory=list)
    closed_topics: set[str] = field(default_factory=set)
    quantity_facts: list[QuantityMemoryFact] = field(default_factory=list)
    quantity_conflicts: list[dict[str, Any]] = field(default_factory=list)
    quantity_duplicate_observations: list[dict[str, Any]] = field(default_factory=list)


class ConversationEngine:
    def __init__(self, reference_window: int = 2, enable_seed_relations: bool = True) -> None:
        self.reference_window = reference_window
        self.physics = PhysicsSolver(enable_seed_relations=enable_seed_relations)
        self.greenhouse = GreenhouseService()
        self.quantity_memory = ConversationQuantityMemory()

    def new_state(self, session_id: str) -> SessionState:
        return SessionState(session_id=session_id)

    @staticmethod
    def is_ack_noise(text: str) -> bool:
        return text.strip() in {"嗯", "哦", "啊", "呃", "额", "是", "好"}

    @staticmethod
    def has_composite_intent(text: str) -> bool:
        return "再" in text and ("，" in text or "," in text) and any(x in text for x in ("关", "开", "查"))

    def strip_prefix(self, text: str) -> tuple[str, str | None]:
        m = re.match(r"^([^：:]{1,12})[:：](.+)$", text, flags=re.DOTALL)
        if not m:
            return text, None
        prefix, rest = m.group(1), m.group(2).strip()
        forbidden = any(x in prefix for x in ("忘掉", "不要", "取消", "不是")) or re.search(r"\d|kg|m/s|质量|加速度|合力", prefix)
        if forbidden:
            return text, None
        if any(x in prefix for x in ("换题", "另起一道", "帮我想一下", "那我完整重述", "先查别的")):
            return rest, prefix
        return text, None

    def is_self_contained_intent(self, text: str) -> bool:
        if self.has_composite_intent(text):
            return True
        if self.physics.wants_force_relation(text):
            return True
        if "天气" in text and ("怎么样" in text or "如何" in text or "?" in text or "？" in text):
            return True
        gid, _ = self.greenhouse.greenhouse_id(text)
        return gid is not None and any(x in text for x in ("湿度", "温度", "多湿", "气温"))

    @staticmethod
    def has_independent_quantitative_structure(text: str) -> bool:
        """Detect a new structurally complete quantity input without domain vocabulary.

        This is not a claim that the input is answerable.  It only distinguishes
        a standalone quantitative topic from a bare fragment that may legally
        continue a pending slot-filling exchange.
        """

        try:
            from .hypothesis_induction import extract_numeric_slots
            slots = extract_numeric_slots(text)
        except Exception:
            return False
        if len(slots) < 2:
            return False
        return any(marker in text for marker in ("多少", "几", "比", "相差", "一共", "总共", "合计", "占", "倍", "上升", "下降", "变化", "净", "累计"))

    def can_fill_pending(self, pending: PendingIssue, text: str, allow_slot_revision: bool = False) -> dict[str, SlotBinding]:
        stripped = text.strip()
        if pending.domain == "physics":
            parsed = self.physics.parse(stripped)
            # A bare quantity continuation is legal only when it names no new target.
            if parsed and not self.physics.wants_force_relation(stripped):
                if allow_slot_revision:
                    return parsed
                return {k: v for k, v in parsed.items() if k in pending.missing_slots or k not in pending.bindings}
        if pending.domain == "greenhouse" and "greenhouse" in pending.missing_slots:
            compact = stripped.replace("号", "").replace("大棚", "").replace("棚", "")
            digits = {"一": "1", "二": "2", "两": "2", "三": "3", "四": "4", "五": "5", "六": "6", "七": "7", "八": "8", "九": "9"}
            if compact in digits or compact.isdigit():
                gid = digits.get(compact, compact)
                return {
                    "greenhouse": SlotBinding(
                        "greenhouse",
                        gid,
                        provenance=Provenance("input", span=Span(0, 0, len(stripped), stripped)),
                    )
                }
        return {}

    def resolve_reference(self, state: SessionState, text: str) -> tuple[str, Response | None]:
        if "它们" in text:
            return text, None
        if "它" not in text:
            return text, None
        if not state.recent_entities:
            return text, Response(ResponseStatus.NEED_INPUT, text="“它”没有可解析的先行词", missing=["先行词"])
        distinct = []
        for entity, turn in reversed(state.recent_entities):
            if entity not in distinct:
                distinct.append(entity)
        if len(state.recent_entities) > self.reference_window and len(distinct) > 1:
            return text, Response(
                ResponseStatus.NEED_INPUT,
                text="“它”的候选超出有界窗口，请重新点名",
                missing=[f"哪个棚（候选：{'、'.join(distinct[:3])}）"],
            )
        entity = distinct[0]
        return text.replace("它", f"{entity}号棚"), None

    def remember_entities(self, state: SessionState, text: str) -> None:
        gid, _ = self.greenhouse.greenhouse_id(text)
        if gid is not None:
            state.recent_entities.append((gid, state.turn))

    def prepare(self, state: SessionState, raw_text: str) -> PreparedInput:
        state.turn += 1
        text = raw_text.strip()
        footnotes: list[str] = []
        context: dict[str, Any] = {"turn": state.turn}

        if not text:
            return PreparedInput(text, control_response=Response(ResponseStatus.NO_EVIDENCE, text="空输入无法处理"))

        # Bare acknowledgement is noise, not confirmation, unless a unique
        # yes/no question is pending.  Even then this method only marks it; the
        # inheritance layer performs the actual write.
        if self.is_ack_noise(text):
            if state.pending_confirmation is not None:
                return PreparedInput(text, context={"confirm_pending": True}, topic_action="confirm")
            return PreparedInput(text, control_response=Response(ResponseStatus.NO_EVIDENCE, text="应答词不构成业务输入"))

        if text in {"算了", "取消"}:
            if state.pending is not None and state.pending.active:
                pending = state.pending
                pending.active = False
                state.pending = None
                receipt = Receipt("取消挂起", pending.receipt_identity(), "session", old_value="open", new_value="cancelled")
                return PreparedInput(text, control_response=Response(ResponseStatus.ANSWERED, text=receipt.render()), topic_action="cancel")
            return PreparedInput(
                text,
                control_response=Response(ResponseStatus.ANSWERED, text="无场域挂起可取消；长期偏好与约定未受影响"),
                topic_action="cancel",
            )

        stripped, prefix = self.strip_prefix(text)
        if prefix is not None:
            text = stripped
            if prefix == "先查别的" or "行" in prefix:
                footnotes.append(f"前半句『{prefix}』未作确认处理。")

        # Revision applies only inside the live topic.  It may not reach across
        # a topic boundary and rewrite a finished slot.
        revision = re.match(r"^(?:不对[，,]?)?我是说(.+)$", text)
        if revision and state.pending is not None and state.pending.active:
            fragment = revision.group(1).strip()
            fills = self.can_fill_pending(state.pending, fragment, allow_slot_revision=True)
            if fills:
                for key, binding in fills.items():
                    revised = SlotBinding(
                        binding.name,
                        binding.value,
                        binding.unit,
                        Provenance("revised", span=binding.provenance.span, note="revision pattern"),
                    )
                    state.pending.bindings[key] = revised
                context["prefilled_bindings"] = dict(state.pending.bindings)
                context["pending_domain"] = state.pending.domain
                context["physics_target"] = state.pending.target_slot
                context["physics_relation_id"] = state.pending.relation_id
                return PreparedInput(fragment, context, footnotes, topic_action="revise")
            return PreparedInput(
                text,
                control_response=Response(ResponseStatus.NO_EVIDENCE, text="修订片段无法绑定到当前挂起槽位"),
                topic_action="revise",
            )
        elif revision:
            return PreparedInput(
                text,
                control_response=Response(ResponseStatus.NO_EVIDENCE, text="当前没有可修订的在办话题"),
                topic_action="revise",
            )

        self.quantity_memory.observe(state, text)
        text, memory_context, memory_response = self.quantity_memory.resolve(state, text)
        context.update(memory_context)
        if memory_response is not None:
            return PreparedInput(text, context, footnotes, control_response=memory_response)

        if not memory_context.get("quantity_reference_resolution"):
            text, reference_response = self.resolve_reference(state, text)
            if reference_response is not None:
                return PreparedInput(text, context, footnotes=footnotes, control_response=reference_response)

        if self.has_composite_intent(text):
            if state.pending is not None:
                state.pending.active = False
            return PreparedInput(text, context, footnotes, topic_action="cut")

        if state.pending is not None and state.pending.active:
            fills = self.can_fill_pending(state.pending, text)
            if fills and not self.is_self_contained_intent(text):
                merged = dict(state.pending.bindings)
                merged.update(fills)
                state.pending.bindings = merged
                context["prefilled_bindings"] = merged
                context["pending_domain"] = state.pending.domain
                context["physics_target"] = state.pending.target_slot
                context["physics_relation_id"] = state.pending.relation_id
                return PreparedInput(text, context, footnotes, topic_action="continue")
            if self.is_self_contained_intent(text) or self.has_independent_quantitative_structure(text):
                # A complete new intention cuts the topic.  The old pending is
                # not silently overwritten; it is preserved as inactive session
                # residue rather than poisoning the new parse.
                state.pending.active = False
                return PreparedInput(text, context, footnotes, topic_action="cut")
            # Non-filling input is not evidence for the pending slot.  Route it
            # independently instead of letting one missing slot capture the rest
            # of the conversation.  The pending issue remains active, so a later
            # bare legitimate fragment may still complete it.
            context["pending_not_targeted"] = {
                "domain": state.pending.domain,
                "missing_slots": list(state.pending.missing_slots),
                "policy": "pending_is_input_local_not_session_global",
            }
            return PreparedInput(text, context, footnotes, topic_action="independent_while_pending")

        self.remember_entities(state, text)
        return PreparedInput(text, context, footnotes, topic_action="cut" if self.is_self_contained_intent(text) else "none")

    def absorb_response(self, state: SessionState, prepared: PreparedInput, response: Response) -> None:
        """Persist compressed state after formal-domain handling."""
        if response.domain == "physics":
            bindings = response.payload.get("bindings")
            if response.status is ResponseStatus.NEED_INPUT:
                missing = list(response.payload.get("missing_slots", []))
                state.pending = PendingIssue(
                    domain="physics",
                    original_question=prepared.text,
                    bindings=dict(bindings or {}),
                    missing_slots=missing,
                    tried=list(response.trace),
                    target_slot=response.payload.get("target_slot") or response.payload.get("solved_slot"),
                    relation_id=response.payload.get("relation_id"),
                )
            elif response.status is ResponseStatus.ANSWERED:
                if state.pending and state.pending.domain == "physics":
                    state.pending.result = response.payload.get("result")
                    state.pending.missing_slots = []
                    state.pending = None
                for key, binding in (bindings or {}).items():
                    state.entries[f"physics.{key}"] = ConversationEntry(
                        slot=key,
                        value=binding.value,
                        lineage=binding.provenance,
                        domain="physics",
                    )
        elif response.domain == "greenhouse":
            if response.status is ResponseStatus.ANSWERED and state.pending and state.pending.domain == "greenhouse":
                state.pending.result = response.payload.get("value")
                state.pending.missing_slots = []
                state.pending = None
            gid = response.payload.get("greenhouse")
            if gid:
                state.entries["greenhouse.id"] = ConversationEntry(
                    slot="greenhouse",
                    value=gid,
                    lineage=Provenance("input", note="greenhouse query"),
                    domain="greenhouse",
                )
                if not state.recent_entities or state.recent_entities[-1] != (str(gid), state.turn):
                    state.recent_entities.append((str(gid), state.turn))
            if response.status is ResponseStatus.NEED_INPUT:
                bindings: dict[str, SlotBinding] = {}
                if response.payload.get("metric"):
                    bindings["metric"] = SlotBinding("metric", response.payload["metric"], provenance=Provenance("input", note="metric from original question"))
                if response.payload.get("greenhouse"):
                    bindings["greenhouse"] = SlotBinding("greenhouse", response.payload["greenhouse"], provenance=Provenance("input", note="greenhouse from original question"))
                state.pending = PendingIssue(
                    domain="greenhouse",
                    original_question=prepared.text,
                    bindings=bindings,
                    missing_slots=list(response.payload.get("missing_slots", [])),
                    tried=list(response.trace),
                )
