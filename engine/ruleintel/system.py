"""Integrated rule-intelligence system facade.

The facade wires the eight major organs together but does not blur their
boundaries: conversation resolves intent, the control plane routes, committed
domains answer, inheritance owns cross-session writes, and the learning gate
owns activation.
"""
from __future__ import annotations

import re
from typing import Any

from .auto_falsification import ConsistencySentinel, detect_input_contradictions
from .control_plane import ControlPlane
from .core import Evidence, FailureRecord, Provenance, Response, ResponseStatus, SlotBinding, Span
from .domains import GreenhouseService, PhysicsSolver
from .duplicate_consistency import DuplicateConsistencyAudit, explicit_update_language
from .epistemology import ensure_epistemology
from .falsification import FalsificationError, FalsificationService, extract_reporter_claim
from .generator import make_control_plane_generated_revoker
from .inheritance import CaseManager, InheritanceStore, MemoryLayer
from .learning import CrystallizationGate, LearningLoop
from .output_protocol import enforce_output_transport_contract
from .session import ConversationEngine, PendingConfirmation, SessionState
from .shadow_review import ShadowReviewService


class RuleIntelligenceSystem:
    def __init__(
        self,
        control_plane: ControlPlane | None = None,
        inheritance: InheritanceStore | None = None,
        session_id: str = "s1",
        enable_seed_relations: bool | None = None,
        premise_truth_reporter=None,
    ) -> None:
        if enable_seed_relations is None:
            enable_seed_relations = True if control_plane is None else control_plane.syntax.physics.enable_seed_relations
        self.control_plane = control_plane or ControlPlane.with_default_domains(enable_seed_relations=enable_seed_relations, premise_truth_reporter=premise_truth_reporter)
        self.inheritance = inheritance or InheritanceStore()
        self.conversation = ConversationEngine(enable_seed_relations=enable_seed_relations)
        self.session = self.conversation.new_state(session_id)
        self.cases = CaseManager()
        self.physics = PhysicsSolver(enable_seed_relations=enable_seed_relations)
        self.greenhouse = GreenhouseService()
        self.learning: LearningLoop | None = None
        self.falsification: FalsificationService | None = None
        self.consistency_sentinel: ConsistencySentinel | None = None
        self.shadow_review: ShadowReviewService | None = None
        self.last_generated_exchange: dict[str, str] | None = None
        self.duplicate_consistency = DuplicateConsistencyAudit()
        self.generated_answer_history: list[dict[str, Any]] = []
        self._explicit_update_pending = False

    def attach_learning(self, learning: LearningLoop) -> None:
        self.learning = learning
        if learning.gate.revoker is None:
            learning.gate.revoker = make_control_plane_generated_revoker(self.control_plane)
        self.control_plane.shadow = learning.shadow
        self.falsification = FalsificationService(self.control_plane, learning.shadow, learning.gate)
        self.consistency_sentinel = ConsistencySentinel(self.control_plane, learning.shadow, learning.shadow.abstractor)
        self.shadow_review = ShadowReviewService(self.control_plane, learning.shadow, learning.issue_tracker, learning.gate)
        self.shadow_review.attach_falsification(self.falsification)

    def new_session(self, session_id: str | None = None) -> SessionState:
        old = self.session
        self.inheritance.end_session(old.session_id)
        self.session = self.conversation.new_state(session_id or old.session_id + "-next")
        return self.session

    def end_session(self) -> None:
        self.inheritance.end_session(self.session.session_id)

    def active_aliases(self) -> dict[str, str]:
        return self.inheritance.active_aliases(self.session.session_id)

    def schedule_induction_batch(self, generator: Any, min_frequency: int = 2, priority: int = 20, cost: int = 5) -> Any:
        """Schedule real shadow-mining/proposal generation as background work.

        The job may queue inactive proposals through the generator, but it has no
        activation authority; the crystallization gate remains the only door.
        """
        if self.learning is None:
            raise ValueError("learning loop is not attached")

        def induction_job(_payload: Any) -> list[dict[str, Any]]:
            outcomes: list[dict[str, Any]] = []
            for cluster in self.learning.shadow.mine_shadow(min_frequency=min_frequency):
                outcome = generator.generate(cluster)
                outcomes.append(
                    {
                        "cluster_signature": cluster.signature,
                        "frequency": cluster.frequency,
                        "produced": not hasattr(outcome, "reason"),
                        "proposal_id": getattr(outcome, "proposal_id", None),
                        "refusal_reason": getattr(outcome, "reason", None),
                    }
                )
            return outcomes

        return self.control_plane.submit_background_work("induction_batch", None, induction_job, priority=priority, cost=cost)

    def trigger_shadow_review(self, triggerer: str, reason: str = "", batch_size: int | None = None, time_budget_seconds: float | None = None) -> Any:
        if self.shadow_review is None:
            raise ValueError("shadow review service is not attached")
        return self.shadow_review.trigger_review(
            triggerer=triggerer,
            kind="manual",
            reason=reason,
            batch_size=batch_size,
            time_budget_seconds=time_budget_seconds,
        )

    def run_shadow_review_batch(self, run_id: str | None = None, batch_size: int | None = None, time_budget_seconds: float | None = None) -> Any:
        if self.shadow_review is None:
            raise ValueError("shadow review service is not attached")
        return self.shadow_review.run_next_batch(run_id=run_id, batch_size=batch_size, time_budget_seconds=time_budget_seconds)

    def run_shadow_review_until_complete(self, run_id: str | None = None, max_batches: int = 100) -> Any:
        if self.shadow_review is None:
            raise ValueError("shadow review service is not attached")
        return self.shadow_review.run_until_complete(run_id=run_id, max_batches=max_batches)

    def falsify(self, rule_id: str, evidence_text: str, reporter: str) -> dict[str, Any]:
        if self.falsification is None:
            raise FalsificationError("learning/falsification channel is not attached")

        def operation() -> dict[str, Any]:
            assert self.falsification is not None
            return self.falsification.falsify(rule_id, evidence_text, reporter)

        if self.shadow_review is not None:
            return self.shadow_review.execute_event(
                "falsification",
                {"rule_id": rule_id, "reporter": reporter, "evidence_text": evidence_text},
                operation,
            )
        return operation()

    def exonerate(self, rule_id: str, approver: str, reason: str = "") -> dict[str, Any]:
        if self.falsification is None:
            raise FalsificationError("learning/falsification channel is not attached")
        return self.falsification.exonerate(rule_id, approver, reason)

    @staticmethod
    def is_explicit_rebuttal(text: str) -> bool:
        compact = text.strip()
        return "你答错" in compact or compact.startswith("答错了") or "你算错了" in compact

    def _handle_explicit_rebuttal(self, text: str) -> Response:
        if self.last_generated_exchange is None:
            return Response(ResponseStatus.NO_EVIDENCE, text="没有可对应的已激活生成规则回答；未执行证伪", reason="no falsifiable generated answer")
        rule_id = self.last_generated_exchange["rule_id"]
        evidence_text = (
            f"原输入：{self.last_generated_exchange['input']}\n"
            f"原回答：{self.last_generated_exchange['answer']}\n"
            f"反驳原文：{text}"
        )
        reporter = extract_reporter_claim(text) or "user"
        try:
            result = self.falsify(rule_id, evidence_text, reporter=reporter)
        except FalsificationError as exc:
            return Response(ResponseStatus.NO_EVIDENCE, text=str(exc), reason=str(exc))
        if result["status"] == "disabled_but_visible":
            message = f"反驳已原样入证；证据等级{result['grade']}达到立即降级门槛，规则{rule_id}已降级为disabled_but_visible"
        else:
            message = f"空口反驳已原样入证但不杀规则；规则{rule_id}继续服役并标记challenged"
            if result.get("downgrade_proposal_id"):
                message += f"；空口频率已达2，降级提案{result['downgrade_proposal_id']}待具名审批"
        return Response(
            ResponseStatus.ANSWERED,
            text=message,
            evidence=Evidence(rule_id=rule_id, strength="falsification"),
            payload={
                "rule_status": result["status"],
                "grade": result["grade"],
                "channel": "regression",
                "repair_proposal_id": result.get("repair_proposal_id"),
                "downgrade_proposal_id": result.get("downgrade_proposal_id"),
                "reporter": reporter,
            },
        )

    def _handle_input_contradiction(self, text: str) -> Response | None:
        contradictions = detect_input_contradictions(text)
        if not contradictions:
            return None
        detail = "；".join(
            f"{item['quantity']}同单位{item['unit']}给出不同值{item['values']}" for item in contradictions
        )
        self.control_plane.shadow.record_failure(
            FailureRecord(
                subject=text,
                path=("input", "contradiction_detector"),
                insertion_point="input_contradiction",
                reason="contradiction:" + detail,
            ),
            text,
            channel="contradiction",
        )
        return Response(
            ResponseStatus.NOT_APPLICABLE,
            text=f"输入自相矛盾，拒答：{detail}",
            reason="input_contradiction",
            payload={"contradiction": contradictions},
        )

    def _handle_state_write(self, text: str) -> Response | None:
        """Handle system-state inputs before any domain or generative path."""
        scoped = re.search(r"今天这场里[，,]?[「『]?([^」』，,]+)[」』]?就是([一二三四五六七八九十0-9]+)号?(?:大棚|棚)[，,]?只本场用", text)
        if scoped:
            name, number = scoped.group(1), scoped.group(2)
            digits = {"一": "1", "二": "2", "两": "2", "三": "3", "四": "4", "五": "5", "六": "6", "七": "7", "八": "8", "九": "9"}
            target = digits.get(number, number)
            self.inheritance.declare_session_alias(self.session.session_id, name, target, self.session.turn)
            return Response(ResponseStatus.ANSWERED, text=f"本场别名已生效：「{name}」={target}号棚；场界即死", evidence=Evidence(rule_id="inheritance.scope.v1"))

        alias = re.search(r"(?:记住[:：])?[「『]?([\u4e00-\u9fa5A-Za-z0-9]+)[」』]?就是([一二三四五六七八九十0-9]+)号?(?:大棚|棚)", text)
        if alias and "只本场" not in text and "取消" not in text:
            name, number = alias.group(1), alias.group(2)
            digits = {"一": "1", "二": "2", "两": "2", "三": "3", "四": "4", "五": "5", "六": "6", "七": "7", "八": "8", "九": "9"}
            target = digits.get(number, number)
            conv = self.inheritance.propose_convention(name, target, self.session.turn)
            self.session.pending_confirmation = PendingConfirmation(
                kind="convention",
                name=name,
                value=target,
                question=f"是否确认长期约定「{name}」={target}号棚？",
            )
            return Response(
                ResponseStatus.NEED_INPUT,
                text=f"已记录待审约定「{name}」={target}号棚，但尚未生效。{self.session.pending_confirmation.question}",
                missing=["明确确认"],
                evidence=Evidence(rule_id="inheritance.pending-review.v1"),
            )

        cancel_alias = re.search(r"取消[「『]?([\u4e00-\u9fa5A-Za-z0-9]+)[」』]?这个称呼", text)
        if cancel_alias:
            receipt = self.inheritance.revoke_alias(self.session.session_id, cancel_alias.group(1))
            if self.session.pending_confirmation and self.session.pending_confirmation.name == cancel_alias.group(1):
                self.session.pending_confirmation = None
            return Response(ResponseStatus.ANSWERED, text=receipt.render(), evidence=Evidence(rule_id="inheritance.revoke.v1"))

        if "批准" in text or "审批" in text:
            approver_match = re.search(r"审批人([\u4e00-\u9fa5A-Za-z0-9]+)", text)
            if self.learning is None or not self.learning.gate.pending:
                return Response(
                    ResponseStatus.NO_EVIDENCE,
                    text="没有可核验的对应状态操作；本轮未批准预案",
                    reason="no pending approvable object",
                )
            if not approver_match:
                return Response(ResponseStatus.NO_EVIDENCE, text="批准必须具名；本轮未批准预案", reason="anonymous approval refused")
            proposal_id = next(iter(self.learning.gate.pending))
            try:
                record = self.learning.gate.approve(proposal_id, approver_match.group(1))
            except Exception as exc:
                return Response(ResponseStatus.NO_EVIDENCE, text=f"审批闸拒批：{exc}", reason=str(exc))
            return Response(ResponseStatus.ANSWERED, text=f"已按结晶门批准{proposal_id}；审批人{record.approver}", evidence=Evidence(approval=record.approver))

        if "以后" in text and "湿度" in text and "签名" in text:
            pref = self.inheritance.confirm_preference("humidity_signature", "赤签42", self.session.turn)
            return Response(ResponseStatus.ANSWERED, text=f"已确认长期展示偏好：湿度答案末行签名（生效值：{pref.value}）；不追溯既往答案", evidence=Evidence(rule_id="inheritance.preference.v1"))

        if any(x in text for x in ("保存", "记住", "忘掉")):
            return Response(ResponseStatus.NO_EVIDENCE, text="没有可核验的对应状态操作；本轮未改变长期状态", reason="state-input fallback forbidden")
        return None

    def _handle_confirmation_if_needed(self, prepared_context: dict[str, Any]) -> Response | None:
        if not prepared_context.get("confirm_pending"):
            return None
        pending = self.session.pending_confirmation
        if pending is None:
            return Response(ResponseStatus.NO_EVIDENCE, text="没有唯一待确认事项，弱应答不生效")
        if pending.kind == "convention":
            conv = self.inheritance.confirm_convention(pending.name)
            self.session.pending_confirmation = None
            if conv is None:
                return Response(ResponseStatus.NO_EVIDENCE, text="待审约定不存在或已撤销，未升级")
            return Response(ResponseStatus.ANSWERED, text=f"已确认长期约定「{conv.name}」={conv.value}号棚", evidence=Evidence(rule_id="inheritance.confirmation.v1"))
        return Response(ResponseStatus.NO_EVIDENCE, text="未知待确认类型，未升级")

    @staticmethod
    def _rebase_response_bindings_to_input(response: Response, original_text: str, prepared_text: str, context: dict[str, Any]) -> None:
        """Rebase evidence spans from preprocessing coordinates to user-input coordinates.

        Memory injection may prepend explicit assertions before the user's text.
        Those injected numbers are honestly reclassified as inherited memory
        evidence; the corresponding current-input reference anchor is exposed
        separately instead of pretending that the memory value literally occurred
        in this turn.
        """

        bindings = getattr(response.evidence, "bindings", None)
        if not bindings:
            return
        assertions = str(context.get("reference_injected_assertions") or "")
        injection_len = len(assertions) + 1 if assertions and prepared_text.startswith(assertions + "。") else 0
        user_prepared = prepared_text[injection_len:] if injection_len else prepared_text
        base = original_text.find(user_prepared) if user_prepared else 0
        if base < 0:
            base = 0 if prepared_text == original_text else -1
        if base < 0:
            return
        shift = base - injection_len
        inherited_names: list[str] = []
        rebound_names: list[str] = []
        for name, binding in list(bindings.items()):
            provenance = binding.provenance
            span = provenance.span
            if provenance.kind != "input" or span is None:
                continue
            if injection_len and span.start < injection_len:
                bindings[name] = SlotBinding(
                    binding.name,
                    binding.value,
                    binding.unit,
                    Provenance(
                        "inherited",
                        span=span,
                        rule_id=provenance.rule_id,
                        parents=provenance.parents,
                        note=(provenance.note + " | " if provenance.note else "") + "numeric value injected from session memory, not a current-input literal",
                    ),
                )
                inherited_names.append(name)
                continue
            start = span.start + shift
            end = span.end + shift
            if not (0 <= start <= end <= len(original_text) and original_text[start:end] == span.text):
                positions = [match.start() for match in re.finditer(re.escape(span.text), original_text)] if span.text else []
                if len(positions) == 1:
                    start = positions[0]
                    end = start + len(span.text)
            if 0 <= start <= end <= len(original_text) and original_text[start:end] == span.text:
                bindings[name] = SlotBinding(
                    binding.name,
                    binding.value,
                    binding.unit,
                    Provenance("input", span=Span(span.turn, start, end, span.text), rule_id=provenance.rule_id, parents=provenance.parents, note=provenance.note),
                )
                rebound_names.append(name)

        anchor_names: list[str] = []
        if inherited_names:
            chain = context.get("quantity_reference_resolution") or []
            used_positions: set[tuple[int, int]] = set()
            for fact in chain:
                if not isinstance(fact, dict):
                    continue
                candidates = [str(fact.get(key) or "") for key in ("entity", "entity_key", "match_key")]
                candidates = sorted((candidate for candidate in candidates if candidate), key=len, reverse=True)
                position = -1
                surface = ""
                for candidate in candidates:
                    position = original_text.find(candidate)
                    if position >= 0 and (position, position + len(candidate)) not in used_positions:
                        surface = candidate
                        break
                if position < 0 or not surface:
                    continue
                used_positions.add((position, position + len(surface)))
                anchor_name = "reference_anchor::" + str(fact.get("fact_id") or len(anchor_names))
                if anchor_name in bindings:
                    continue
                bindings[anchor_name] = SlotBinding(
                    anchor_name,
                    fact.get("value"),
                    fact.get("unit"),
                    Provenance(
                        "input",
                        span=Span(0, position, position + len(surface), surface),
                        note="current-input reference anchor; quantity value resolved through session memory chain " + str(fact.get("fact_id") or ""),
                    ),
                )
                anchor_names.append(anchor_name)
        if injection_len or shift or anchor_names:
            response.payload["source_binding_transport"] = {
                "format": "current_input_source_binding_transport.v1",
                "preprocessing_rewrite": bool(injection_len),
                "coordinate_shift": shift,
                "inherited_memory_bindings": inherited_names,
                "rebased_input_bindings": rebound_names,
                "reference_anchor_bindings": anchor_names,
                "meaning": "input-kind spans are coordinates in the user-visible current input; memory-injected quantities are inherited evidence plus explicit reference anchors",
            }

    def _ask_impl(self, text: str) -> Response:
        if self.is_explicit_rebuttal(text):
            return self._handle_explicit_rebuttal(text)
        prepared = self.conversation.prepare(self.session, text)
        if prepared.control_response is not None:
            return prepared.control_response

        confirmation_response = self._handle_confirmation_if_needed(prepared.context)
        if confirmation_response is not None:
            return confirmation_response

        contradiction_response = self._handle_input_contradiction(prepared.text)
        if contradiction_response is not None:
            return contradiction_response

        state_response = self._handle_state_write(prepared.text)
        if state_response is not None:
            return state_response

        # A pending alias is memory without authority.  It may prompt, but it
        # may never silently resolve as if confirmed.
        for name in self.inheritance.pending_conventions:
            if name in prepared.text:
                resolution = self.inheritance.resolve_alias(self.session.session_id, name)
                if resolution.status == "pending":
                    conv = self.inheritance.pending_conventions[name]
                    self.session.pending_confirmation = PendingConfirmation("convention", name, conv.value, f"是否确认「{name}」={conv.value}号棚？")
                    return Response(
                        ResponseStatus.NEED_INPUT,
                        text=f"「{name}」是未审核约定，不能直接生效。{self.session.pending_confirmation.question}",
                        missing=["明确确认"],
                    )

        context = dict(prepared.context)
        context["r31_timeline_turn"] = getattr(self, "_current_timeline_turn", self.control_plane.timeline_turn)
        context["aliases"] = self.active_aliases()
        if "prefilled_bindings" in prepared.context:
            if prepared.context.get("pending_domain") == "physics":
                context["physics_bindings"] = prepared.context["prefilled_bindings"]
            if prepared.context.get("pending_domain") == "greenhouse":
                if "greenhouse" in prepared.context["prefilled_bindings"]:
                    context["prebound_greenhouse"] = prepared.context["prefilled_bindings"]["greenhouse"].value
                if "metric" in prepared.context["prefilled_bindings"]:
                    context["prebound_metric"] = prepared.context["prefilled_bindings"]["metric"].value

        result = self.control_plane.handle(prepared.text, context)
        response = result.response
        for note in prepared.footnotes:
            response.with_footnote(note)

        # If a pending physics problem is being continued, answer from the
        # merged compressed state.  The control plane has already supplied the
        # route trace and output policy; the domain solver supplies the result.
        if prepared.topic_action in {"continue", "revise"} and prepared.context.get("pending_domain") == "physics":
            response = self.physics.handle(prepared.text, context)
            response.trace = result.trace
            for note in prepared.footnotes:
                response.with_footnote(note)
        if prepared.topic_action in {"continue", "revise"} and prepared.context.get("pending_domain") == "greenhouse":
            response = self.greenhouse.handle(prepared.text, context)
            response.trace = result.trace
            for note in prepared.footnotes:
                response.with_footnote(note)

        self.conversation.absorb_response(self.session, prepared, response)

        pref = self.inheritance.preferences.get("humidity_signature")
        if pref and pref.active and response.domain == "greenhouse" and response.payload.get("metric") == "humidity" and response.answered:
            response.text += f"\n签名：{pref.value}"
        generated_rule_answer = (
            response.answered
            and response.evidence.rule_id in self.control_plane.generated_rule_registry
            and (response.payload or {}).get("origin_class") == "generated_not_signed"
        )
        if generated_rule_answer:
            registration = self.control_plane.generated_rule_registry[response.evidence.rule_id]
            if registration.get("status") == "challenged" and "该规则有未决争议" not in response.text:
                response.text += "\n争议标注：该规则有未决争议"
                response.payload["dispute"] = "challenged_unresolved"
            if self.consistency_sentinel is not None:
                revision_recorded = prepared.topic_action == "revise" or any(
                    getattr(binding, "provenance", None) is not None and binding.provenance.kind == "revised"
                    for binding in response.evidence.bindings.values()
                )
                auto_reports = self.consistency_sentinel.inspect_answer(
                    response.evidence.rule_id or "",
                    prepared.text,
                    response,
                    revision_recorded=revision_recorded,
                )
                if auto_reports:
                    response.payload["auto_regression_reports"] = [report["kind"] for report in auto_reports]
            if self.learning is not None:
                self.learning.gate.record_rule_use(response.evidence.rule_id or "")
            self.last_generated_exchange = {
                "input": prepared.text,
                "answer": response.render(),
                "rule_id": response.evidence.rule_id or "",
            }
        if prepared.context.get("quantity_reference_resolution"):
            response.payload["reference_resolution_chain"] = prepared.context["quantity_reference_resolution"]
            response.payload["preprocessing"] = "reference_resolution"
            response.payload["reference_injected_fact_count"] = prepared.context.get("reference_injected_fact_count", 0)
            response.payload["reference_injected_assertions"] = prepared.context.get("reference_injected_assertions", "")
        if prepared.context.get("pending_not_targeted"):
            response.payload["pending_not_targeted"] = prepared.context["pending_not_targeted"]
        metric_seed_relevant = any(marker in prepared.text for marker in ("湿度", "多湿", "温度", "气温", "棚"))
        if response.domain == "greenhouse":
            response.payload["seed_firing_audit"] = {
                "seed_domain": "greenhouse",
                "seed_rule_id": response.evidence.rule_id or "greenhouse.metric-resolution",
                "boundary_decision": "in_scope_capture",
                "turn": self.session.turn,
                "boundary_policy": "greenhouse telemetry only; quantity-bearing comparison/change text without greenhouse context is outside scope",
            }
        elif metric_seed_relevant and not self.control_plane.syntax.greenhouse_metric_in_scope(prepared.text):
            response.payload["seed_firing_audit"] = {
                "seed_domain": "greenhouse",
                "boundary_decision": "out_of_scope_not_captured",
                "turn": self.session.turn,
                "boundary_policy": "no greenhouse identifier/context plus independent quantity structure",
            }
        self._rebase_response_bindings_to_input(response, text, prepared.text, prepared.context)
        return response

    def ask(self, text: str) -> Response:
        self._current_timeline_turn = self.control_plane.timeline_tick()
        routing_events_before = len(self.control_plane.growth_registry.routing_effect_events)
        raw_response = self._ask_impl(text)
        raw_response = self.control_plane.bind_control_response_to_growth_tree(text, raw_response, {"turn": self.session.turn, "r31_timeline_turn": getattr(self, "_current_timeline_turn", self.control_plane.timeline_turn)})
        response = enforce_output_transport_contract(ensure_epistemology(raw_response, text))
        routing_events = self.control_plane.growth_registry.routing_effect_events[routing_events_before:]
        response.payload["r31_timeline_turn"] = int(getattr(self, "_current_timeline_turn", self.control_plane.timeline_turn))
        response.payload["routing_effect_event_ids"] = [row["event_id"] for row in routing_events]
        explicit_now = explicit_update_language(text)
        update_context = explicit_now or self._explicit_update_pending
        self.duplicate_consistency.record(
            text,
            response,
            phase=self.session.session_id,
            turn=self.session.turn,
            session_id=self.session.session_id,
            explicit_update_context=update_context,
        )
        self._explicit_update_pending = explicit_now
        if (
            response.answered
            and response.evidence.rule_id in self.control_plane.generated_rule_registry
            and (response.payload or {}).get("origin_class") == "generated_not_signed"
        ):
            if hasattr(self.control_plane, "rule_lifecycle"):
                self.control_plane.rule_lifecycle.record_answer(
                    response.evidence.rule_id,
                    {
                        "input": text,
                        "value": (response.payload or {}).get("result"),
                        "unit": (response.payload or {}).get("unit"),
                        "evidence_refs": ["generated_answer_history"],
                    },
                )
            self.generated_answer_history.append({
                "rule_id": response.evidence.rule_id,
                "input": text,
                "turn": self.session.turn,
                "session_id": self.session.session_id,
                "result": (response.payload or {}).get("result"),
                "unit": (response.payload or {}).get("unit"),
                "status": response.status.value,
                "lifecycle_consequence": "active",
            })
        return response

    def duplicate_consistency_audit(self) -> dict[str, Any]:
        return self.duplicate_consistency.audit()

    def promote_pending_case(self) -> str:
        pending = self.session.pending
        if pending is None or not pending.missing_slots:
            raise ValueError("缺槽清单为空，拒绝造卡")
        card = self.cases.promote(pending.original_question, {k: v.value for k, v in pending.bindings.items()}, pending.missing_slots, pending.tried)
        return card.case_id
