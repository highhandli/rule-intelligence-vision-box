"""Paper-inspired eight-layer control plane.

The data manager is a control plane: admission, segmentation, cost-ordered
routing, policy and output.  It is deliberately denied direct knowledge-write
privilege; knowledge enters only through the crystallization gate.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import re
import time
from typing import Any

from .answerability import inspect_answerability, issue_payload
from .core import Evidence, FailureRecord, Response, ResponseStatus, canonical_json
from .domains import PhysicsSolver, GreenhouseService
from .growth_registry import GrowthNodeRegistry
from .learning import ShadowLog
from .premise_gate import enforce_premise_gate, normalize_premise_reports
from .premise_truth import PremiseReport, PremiseTruthReporter
from .rule_lifecycle import RuleLifecycleManager
from .scheduler import ThroughputScheduler
from .tree import DelegationTree, ExpertNode, RouteAccounting, generated_rule_parent_path, safe_tree_piece, tree_path_text


@dataclass(frozen=True)
class BufferedInput:
    buffer_id: str
    text: str
    segments: tuple[str, ...]
    created_at: float


class InputLayer:
    def __init__(self, manager: "DataManager") -> None:
        self.manager = manager

    def accept(self, text: str) -> bool:
        return self.manager.admit_input(text)


class DataBuffer:
    def __init__(self) -> None:
        self.items: list[BufferedInput] = []
        self._next = 1

    def store(self, text: str, segmentation: str = "sentence") -> BufferedInput:
        if segmentation == "sentence":
            pieces = tuple(x for x in re.split(r"(?<=[。！？!?])\s*", text) if x)
        else:
            pieces = (text,)
        item = BufferedInput(f"buf-{self._next}", text, pieces or (text,), time.time())
        self._next += 1
        self.items.append(item)
        return item


class FastMatcher:
    """Small reflex layer, analogous to habit/conditioned response."""

    def match(self, text: str) -> Response | None:
        compact = text.strip().replace(" ", "")
        if compact in {"1+1=?", "1+1等于多少", "一加一等于多少"}:
            return Response(ResponseStatus.ANSWERED, text="2", evidence=Evidence(rule_id="fast arithmetic", strength="committed"), payload={"result": 2})
        if compact in {"你是谁", "你是谁？"}:
            return Response(ResponseStatus.ANSWERED, text="我是本地规则智能原型", evidence=Evidence(rule_id="fast identity", strength="committed"))
        return None


def noise_hint(text: str) -> str | None:
    """General non-domain noise hint; it never suppresses shadow evidence."""
    compact = text.strip().replace(" ", "")
    if re.fullmatch(r"\d+(?:\.\d+)?[+\-*/×÷]\d+(?:\.\d+)?(?:等于几|等于多少|=\?|多少)?", compact):
        return "out_of_scope_arithmetic"
    if any(marker in compact for marker in ("写一首诗", "写诗", "随便说", "讲个笑话")):
        return "creative_or_chitchat_request"
    if any(marker in compact for marker in ("系统的名字", "你会", "现在几点", "天气怎么样")):
        return "meta_capability_or_context_question"
    if any(marker in compact for marker in ("为什么", "什么是", "多远")):
        return "open_general_knowledge_question"
    return None


@dataclass(frozen=True)
class SyntaxAnalysis:
    intent: str
    known: tuple[str, ...]
    target: str | None
    raw: str


class SyntaxAnalyzer:
    def __init__(self, enable_seed_relations: bool = True) -> None:
        self.physics = PhysicsSolver(enable_seed_relations=enable_seed_relations)
        self.generated_recognizers: list[Any] = []

    @staticmethod
    def greenhouse_metric_in_scope(text: str) -> bool:
        """Bound the committed greenhouse seed to greenhouse telemetry asks.

        A bare metric command may legitimately lack the greenhouse slot and ask
        for it.  A quantity-bearing comparison/change problem merely containing
        a temperature noun is outside that seed's authority and must not be
        captured before the quantitative shadow/control path.
        """

        metric = "湿度" in text or "多湿" in text or "温度" in text or "气温" in text or ("怎么样" in text and "棚" in text)
        if not metric:
            return False
        gid, _ = GreenhouseService.greenhouse_id(text)
        if gid is not None or "棚" in text or "大棚" in text or "温室" in text:
            return True
        quantity_like = re.search(r"(?:\d+(?:\.\d+)?|[一二两三四五六七八九十]+)[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z%]{1,4}", text)
        if quantity_like:
            return False
        entity_metric = re.search(r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]{2,8}的(?:温度|湿度|气温)", text)
        if entity_metric:
            return False
        quantitative_structure = any(marker in text for marker in ("上升", "下降", "变化", "比", "相差", "一共", "净", "累计"))
        if quantitative_structure:
            return False
        return True

    def analyze(self, text: str) -> SyntaxAnalysis:
        structural_analysis_cache: tuple[tuple[Any, ...], dict[str, Any] | None] | None = None
        for recognizer in self.generated_recognizers:
            accepted_structural_keys = getattr(recognizer, "structural_compatible_keys", None)
            if accepted_structural_keys:
                if structural_analysis_cache is None:
                    from .hypothesis_induction import extract_numeric_slots, structural_relation_analysis
                    slots = extract_numeric_slots(text)
                    structural_analysis_cache = (slots, structural_relation_analysis(text, slots))
                slots, analysis = structural_analysis_cache
                if analysis is None or analysis["key"] not in accepted_structural_keys:
                    continue
            recognized = recognizer(text)
            if recognized is not None:
                return recognized
        bindings = self.physics.parse(text)
        if self.physics.wants_relation(text):
            target = self.physics.relation_solver.detect_target(text, bindings)
            return SyntaxAnalysis("solve_relation", tuple(sorted(bindings)), target, text)
        if self.greenhouse_metric_in_scope(text):
            return SyntaxAnalysis("query_metric", tuple(), "greenhouse_metric", text)
        if "零件" in text or "规格" in text:
            return SyntaxAnalysis("spec_match", tuple(), "part", text)
        return SyntaxAnalysis("unknown", tuple(), None, text)


class SimpleMatcher:
    """Coarse classification layer; it may classify but never final-answer."""

    def __init__(self) -> None:
        self.intent_domains: dict[str, str] = {}

    def classify(self, analysis: SyntaxAnalysis, text: str) -> str | None:
        if analysis.intent in self.intent_domains:
            return self.intent_domains[analysis.intent]
        if analysis.intent == "solve_relation":
            return "physics"
        if analysis.intent == "query_metric":
            return "greenhouse"
        if analysis.intent == "spec_match":
            return "spec"
        return None


class DetailedMatcher:
    def __init__(self, tree: DelegationTree | None = None, handlers: dict[str, Any] | None = None) -> None:
        self.tree = tree
        self.handlers = handlers or {}
        self.domain_start_paths: dict[str, str] = {}
        self.domain_leaf_paths: dict[str, str] = {}

    def register_domain(self, domain: str, start_path: str, leaf_path: str | None = None) -> None:
        self.domain_start_paths[domain] = tree_path_text(start_path)
        if leaf_path is not None:
            self.domain_leaf_paths[domain] = tree_path_text(leaf_path)

    def match(self, domain: str, text: str, context: dict[str, Any]) -> Response:
        if self.tree is not None:
            start = self.domain_start_paths.get(domain) or self.domain_leaf_paths.get(domain)
            return self.tree.route(text, context, start_path=start).response
        handler = self.handlers.get(domain)
        if handler is None:
            return Response(ResponseStatus.NOT_APPLICABLE, reason=f"no detailed matcher for {domain}")
        return handler(text, context)


@dataclass
class PipelineResult:
    response: Response
    trace: list[str]
    buffered: BufferedInput | None
    classification: str | None = None


class DataManager:
    def __init__(self) -> None:
        self.accepting_input = True
        self.max_queue = 100
        self.priority = ("fast", "syntax", "simple", "detailed")
        self.scheduler = ThroughputScheduler(max_queue=self.max_queue, cost_budget_per_cycle=10)

    def admit_input(self, text: str) -> bool:
        return self.accepting_input and bool(text.strip()) and len(text) < 10000

    def output_allowed(self, response: Response) -> tuple[bool, str]:
        if response.evidence.strength in {"proposal", "unapproved"}:
            return False, "proposal-layer material may not be output as committed fact"
        if response.status is ResponseStatus.ANSWERED and not response.text:
            return False, "empty answer cannot be committed"
        return True, "ok"


class ControlPlane:
    def __init__(
        self,
        detailed: DetailedMatcher | None = None,
        shadow: ShadowLog | None = None,
        branches: dict[str, "ControlPlane"] | None = None,
        enable_seed_relations: bool = True,
        premise_truth_reporter: PremiseTruthReporter | None = None,
    ) -> None:
        self.manager = DataManager()
        self.input_layer = InputLayer(self.manager)
        self.buffer = DataBuffer()
        self.fast = FastMatcher()
        self.syntax = SyntaxAnalyzer(enable_seed_relations=enable_seed_relations)
        self.simple = SimpleMatcher()
        self.detailed = detailed or DetailedMatcher()
        self.shadow = shadow or ShadowLog()
        self.branches = branches or {}
        self.generated_rule_registry: dict[str, dict[str, Any]] = {}
        self.growth_registry = GrowthNodeRegistry()
        self.timeline_turn = 0
        self.dead_edge_index: dict[str, dict[str, Any]] = {}

        def disable_generated_rule(rule_id: str) -> None:
            registration = self.generated_rule_registry.get(rule_id)
            if registration is not None:
                handler = registration.get("handler")
                if handler is not None:
                    handler.disabled = True
                    handler.disabled_but_visible = True
                registration["status"] = "disabled_but_visible"

        self.rule_lifecycle = RuleLifecycleManager(disable_rule=disable_generated_rule)
        self.premise_truth_reporter = premise_truth_reporter or PremiseTruthReporter()

    @classmethod
    def with_default_domains(cls, enable_seed_relations: bool = True, premise_truth_reporter: PremiseTruthReporter | None = None) -> "ControlPlane":
        physics = PhysicsSolver(enable_seed_relations=enable_seed_relations)
        greenhouse = GreenhouseService()
        root = ExpertNode("root")
        seed = root.add(ExpertNode("seed_domains"))
        physics_node = seed.add(ExpertNode("physics", physics.handle))
        greenhouse_node = seed.add(ExpertNode("greenhouse", greenhouse.handle))
        generated = root.add(ExpertNode("generated_quantitative"))
        boundary = root.add(ExpertNode("control_plane_boundary"))
        tree = DelegationTree(root, redirect_budget=3)
        detailed = DetailedMatcher(tree=tree, handlers={"physics": physics.handle, "greenhouse": greenhouse.handle})
        detailed.register_domain("physics", physics_node.address, physics_node.address)
        detailed.register_domain("greenhouse", greenhouse_node.address, greenhouse_node.address)
        plane = cls(detailed=detailed, enable_seed_relations=enable_seed_relations, premise_truth_reporter=premise_truth_reporter)
        plane.delegation_tree_root_nodes = {"seed": seed.address, "generated": generated.address, "boundary": boundary.address}
        plane._register_static_tree(tree)
        return plane

    def delegation_tree(self) -> DelegationTree | None:
        return self.detailed.tree

    def timeline_tick(self) -> int:
        """Advance the monotonic control-plane input timeline.

        Session numbers may reset across baseline/post session boundaries; this
        clock must not.  Routing causality uses this single running timeline.
        """

        self.timeline_turn += 1
        return self.timeline_turn

    def use_turn_for_context(self, context: dict[str, Any] | None = None) -> int:
        if context and context.get("r31_timeline_turn") is not None:
            try:
                return int(context["r31_timeline_turn"])
            except Exception:
                pass
        return self.timeline_turn

    def register_growth_node(
        self,
        node: ExpertNode,
        *,
        creation_kind: str,
        creation_turn: int | None = None,
        provenance_ref: dict[str, Any] | None = None,
        persistence_scope: str = "session_persistent",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        parent_path = node.parent.address if node.parent is not None else ""
        row = self.growth_registry.register_node(
            path=node.address,
            parent_path=parent_path,
            creation_turn=self.timeline_turn if creation_turn is None else creation_turn,
            creation_kind=creation_kind,
            provenance_ref=provenance_ref or {},
            persistence_scope=persistence_scope,
            metadata=metadata or {},
        )
        node.metadata["growth_node_id"] = row["node_id"]
        node.metadata["growth_node_creation_turn"] = row["creation_turn"]
        node.metadata["growth_node_creation_kind"] = row["creation_kind"]
        return row

    def _register_static_tree(self, tree: DelegationTree) -> None:
        for node in tree.iter_nodes():
            self.register_growth_node(
                node,
                creation_kind="control",
                creation_turn=0,
                provenance_ref={"source": "built_in_control_plane_topology"},
                persistence_scope="implementation_lifetime",
                metadata={"static_topology": True},
            )

    def _record_routing_effect(
        self,
        *,
        node: ExpertNode,
        effect_type: str,
        use_turn: int,
        counterfactual_or_prior_route: Any,
        selected_route: str | None = None,
        provenance_ref: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        node_id = str(node.metadata.get("growth_node_id") or self.growth_registry.node_id_for_path(node.address))
        if not node_id:
            return None
        creation_turn = int(node.metadata.get("growth_node_creation_turn") or (self.growth_registry.node_for_path(node.address) or {}).get("creation_turn") or 0)
        return self.growth_registry.record_routing_effect(
            node_id=node_id,
            creation_turn=creation_turn,
            use_turn=use_turn,
            effect_type=effect_type,
            counterfactual_or_prior_route=counterfactual_or_prior_route,
            selected_route=selected_route or node.address,
            provenance_ref=provenance_ref or {},
            metadata=metadata or {},
        )

    @staticmethod
    def _growth_anchor_rows(seed_texts: list[str] | tuple[str, ...], *, origin: str, turn: int | None = None) -> list[dict[str, Any]]:
        """Extract compact quantity/session-event anchors without claiming entity semantics.

        The anchor is deliberately evidence-oriented: exact numeric surfaces from
        a witnessed input plus the adjacent identity cues produced by the numeric
        parser.  Routing uses quantity-surface overlap; the raw source text stays
        in node metadata so a reviewer can audit whether the causal link is real.
        """

        try:
            from .hypothesis_induction import extract_numeric_slots
        except Exception:
            return []
        rows: list[dict[str, Any]] = []
        for ordinal, seed in enumerate(seed_texts or [], 1):
            try:
                slots = extract_numeric_slots(str(seed))
            except Exception:
                continue
            if not slots:
                continue
            surfaces: list[str] = []
            identities: list[str] = []
            for slot in slots:
                if slot.surface and slot.surface not in surfaces:
                    surfaces.append(slot.surface)
                identity = str(slot.identity or "").strip()
                if len(identity) >= 2 and identity not in identities:
                    identities.append(identity)
            first = slots[0]
            entity_fragment = safe_tree_piece(identities[0], fallback="", max_length=16) + "_" if identities else ""
            label = "evt%03d_%s%s" % (ordinal, entity_fragment, safe_tree_piece(first.surface, fallback="quantity", max_length=18))
            rows.append({
                "ordinal": ordinal,
                "label": label,
                "origin": origin,
                "source_text": str(seed),
                "turn": turn,
                "quantity_anchor_surfaces": tuple(surfaces),
                "adjacent_identity_cues": tuple(identities),
                "match_threshold": min(2, len(surfaces)),
                "node_semantics": "session_event_quantity_anchor; adjacent identities are evidence cues, not a hidden entity-resolution claim",
            })
        return rows

    @staticmethod
    def _growth_anchor_score(text: str, anchor: dict[str, Any]) -> int:
        return sum(1 for surface in anchor.get("quantity_anchor_surfaces", ()) if surface and surface in text)

    @staticmethod
    def _growth_anchor_identity_score(text: str, anchor: dict[str, Any]) -> int:
        return sum(1 for cue in anchor.get("adjacent_identity_cues", ()) if cue and cue in text)

    def _growth_anchor_match(self, text: str, anchor: dict[str, Any]) -> dict[str, Any]:
        quantity_score = self._growth_anchor_score(text, anchor)
        identity_score = self._growth_anchor_identity_score(text, anchor)
        threshold = int(anchor.get("match_threshold") or 1)
        return {
            "quantity_score": quantity_score,
            "identity_score": identity_score,
            "quantity_threshold": threshold,
            "eligible": quantity_score >= threshold,
            "identity_role": "tiebreak_and_audit_cue; quantity surfaces remain the conservative eligibility gate because an adjacent noun cue alone is not quantity evidence",
        }

    def _make_growth_anchor_handler(self, anchor: dict[str, Any], handler: Any) -> Any:
        def anchored_handler(text: str, context: dict[str, Any]) -> Response:
            if self._growth_anchor_match(text, anchor)["eligible"]:
                return handler(text, context)
            return Response(ResponseStatus.NOT_APPLICABLE, reason="session growth quantity anchors absent", domain=getattr(handler, "domain", None))
        return anchored_handler

    def _install_growth_anchor_child(self, rule_node: ExpertNode, handler: Any, anchor: dict[str, Any], *, creation_turn: int | None = None) -> ExpertNode | None:
        existing = {child.name for child in rule_node.children}
        label = anchor["label"]
        if label in existing:
            stem = label[:60]
            suffix = 2
            while f"{stem}_{suffix}" in existing:
                suffix += 1
            label = f"{stem}_{suffix}"
            anchor = dict(anchor)
            anchor["label"] = label
        creation_turn = self.timeline_turn if creation_turn is None else int(creation_turn)
        anchor = dict(anchor)
        anchor["creation_turn"] = creation_turn
        anchor["source_turn"] = anchor.get("turn")
        node = ExpertNode(
            label,
            self._make_growth_anchor_handler(anchor, handler),
            metadata={
                "growth_anchor": anchor,
                "ownership": "session_growth_generated_rule",
                "created_by": "r31_growth_tree_attachment",
            },
        )
        rule_node.add(node)
        creation_kind = "shadow_witness" if anchor.get("origin") == "oracle_selected_shadow_witness_event" else "session_fact"
        self.register_growth_node(
            node,
            creation_kind=creation_kind,
            creation_turn=creation_turn,
            provenance_ref={
                "origin": anchor.get("origin"),
                "source_text": anchor.get("source_text"),
                "source_turn": anchor.get("source_turn"),
                "parent_rule_node": rule_node.address,
            },
            persistence_scope="session_persistent_tree_node",
            metadata={
                "quantity_anchor_surfaces": anchor.get("quantity_anchor_surfaces"),
                "adjacent_identity_cues": anchor.get("adjacent_identity_cues"),
                "identity_routing_role": "tiebreak/audit cue in addition to quantity-surface eligibility",
            },
        )
        return node

    @staticmethod
    def _structural_operation_family(structural_key: str) -> str:
        body = str(structural_key or "")
        if body.startswith("struct:"):
            body = body.split(":", 2)[1]
        return body.split(":units=", 1)[0].split(":operands=", 1)[0] or "unknown_structure"

    def _premise_boundary_signature(self, reports: Any, structural_key: str) -> tuple[str, dict[str, Any]]:
        rows = normalize_premise_reports(reports)
        compact_reports = []
        for row in rows:
            compact_reports.append({
                "report_type": row.get("report_type"),
                "asserted_order": row.get("asserted_order"),
                "observed_order": row.get("observed_order"),
                "direction_source": row.get("direction_source"),
            })
        payload = {
            "operation_family": self._structural_operation_family(structural_key),
            "premise_shape": compact_reports,
            "generalization_policy": "entity nouns, exact quantities, units and surface text are deliberately excluded; the dead edge belongs to the premise/shape family",
        }
        return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()[:20], {"signature_payload": payload, "premise_report_count": len(rows), "premise_report_types": [row.get("report_type") for row in rows]}

    def _current_boundary_signature(self, context: dict[str, Any], structural_key: str) -> str:
        reports = (context or {}).get("premise_reports")
        if not reports:
            return ""
        signature, _detail = self._premise_boundary_signature(reports, structural_key)
        return signature

    def _install_boundary_dead_edge(
        self,
        rule_node: ExpertNode,
        handler: Any,
        *,
        signature: str,
        detail: dict[str, Any],
        creation_turn: int,
        source_response: Response,
    ) -> ExpertNode:
        existing = self.dead_edge_index.get(signature)
        if existing and existing.get("node") is not None:
            return existing["node"]
        label = "deadedge_" + signature[:12]
        existing_names = {child.name for child in rule_node.children}
        if label in existing_names:
            node = next(child for child in rule_node.children if child.name == label)
            self.dead_edge_index[signature] = {"node": node, "signature": signature}
            return node

        metadata = {
            "format": "boundary_dead_edge.v1",
            "signature": signature,
            "created_at_turn": creation_turn,
            "operation_family": self._structural_operation_family(rule_node.metadata.get("structural_group_key", "")),
            "source_detail": detail,
            "origin_rule_id": rule_node.metadata.get("rule_id"),
            "boundary_policy": "when this premise/shape signature recurs, route to explanatory refusal before numeric generated-rule execution",
        }

        def deadedge_handler(text: str, context: dict[str, Any]) -> Response:
            use_turn = self.use_turn_for_context(context)
            rows = normalize_premise_reports((context or {}).get("premise_reports"))
            messages = "；".join(str(row.get("message") or row.get("report_type")) for row in rows) or "前提方向冲突"
            node_id = str(node.metadata.get("growth_node_id") or "")
            gate_event = {
                "event_type": "boundary_dead_edge_route",
                "node_id": node_id,
                "dead_edge_signature": signature,
                "creation_turn": node.metadata.get("growth_node_creation_turn"),
                "use_turn": use_turn,
                "ordinary_numeric_output_suppressed": True,
                "machine_readable_explanation": "matched persistent premise/shape dead edge before generated numeric execution",
            }
            if int(node.metadata.get("growth_node_creation_turn") or 0) < use_turn:
                self._record_routing_effect(
                    node=node,
                    effect_type="boundary_dead_edge_preempts_generated_numeric_route",
                    use_turn=use_turn,
                    counterfactual_or_prior_route={
                        "route": rule_node.address + "/unanchored_structural",
                        "evidence_kind": "constructed_counterfactual_route",
                        "measured_creation_source_ref": {"creation_turn": creation_turn, "source_response_reason": source_response.reason},
                        "meaning": "without the dead-edge node the structural generated-rule fallback would evaluate first and require post hoc suppression",
                    },
                    selected_route=node.address,
                    provenance_ref={"premise_signature": signature, "origin_rule_id": rule_node.metadata.get("rule_id")},
                    metadata={
                        "prior_route_evidence_kind": "constructed_counterfactual_route",
                        "measured_prior_route_ref": {"creation_turn": creation_turn, "source_response_reason": source_response.reason, "measurement_kind": "measured_creation_witness_not_prior_route"},
                        "identity_cues_participate_as": "identity cues are not part of this boundary signature; premise type/direction and operation family are the causal surface",
                    },
                )
                gate_event["routing_effect_recorded"] = True
            response = Response(
                ResponseStatus.NO_EVIDENCE,
                text=f"边界禁用边拒答：{messages}；该前提/形状族已登记为持久 boundary dead edge，不能把普通数值结果输出到该边界",
                reason="boundary_dead_edge_refusal",
                domain=getattr(handler, "domain", None),
                payload={
                    "fabricated_value": False,
                    "boundary_dead_edge": metadata,
                    "boundary_gate_events": [gate_event],
                    "dead_edge_signature": signature,
                },
                evidence=Evidence(rule_id=rule_node.metadata.get("rule_id"), strength=getattr(handler, "origin_class", "generated_not_signed")),
            )
            return response

        node = ExpertNode(label, deadedge_handler, metadata={"boundary_dead_edge": metadata, "ownership": "boundary_dead_edge"})
        rule_node.add(node)
        registered = self.register_growth_node(
            node,
            creation_kind="boundary_dead_edge",
            creation_turn=creation_turn,
            provenance_ref={
                "origin_rule_id": rule_node.metadata.get("rule_id"),
                "premise_signature": signature,
                "source_response_reason": source_response.reason,
                "creation_source": "premise_gate_suppression_digest",
            },
            persistence_scope="session_persistent_tree_node",
            metadata=metadata,
        )
        metadata["node_id"] = registered["node_id"]
        self.dead_edge_index[signature] = {"node": node, "signature": signature, "registry_node_id": registered["node_id"]}
        return node

    def _install_generated_growth_router(self, rule_node: ExpertNode, handler: Any, seed_texts: list[str] | tuple[str, ...]) -> None:
        anchors = self._growth_anchor_rows(seed_texts, origin="oracle_selected_shadow_witness_event")
        for anchor in anchors:
            self._install_growth_anchor_child(rule_node, handler, anchor)

        runtime_counter = {"value": len(anchors)}

        def runtime_anchor_for(text: str, context: dict[str, Any]) -> dict[str, Any] | None:
            rows = self._growth_anchor_rows([text], origin="runtime_session_input_event", turn=(context or {}).get("turn"))
            if not rows:
                return None
            runtime_counter["value"] += 1
            row = dict(rows[0])
            row["ordinal"] = runtime_counter["value"]
            row["label"] = "runtime%03d_%s" % (runtime_counter["value"], safe_tree_piece((row.get("quantity_anchor_surfaces") or ("quantity",))[0], fallback="quantity", max_length=18))
            return row

        def fallback_handler(text: str, context: dict[str, Any]) -> Response:
            response = handler(text, context)
            if response.status is not ResponseStatus.NOT_APPLICABLE:
                use_turn = self.use_turn_for_context(context)
                use_log = rule_node.metadata.setdefault("structural_fallback_use_log", [])
                if not any(row.get("use_turn") == use_turn for row in use_log):
                    use_log.append({
                        "use_turn": use_turn,
                        "route": fallback.address,
                        "response_status": response.status.value,
                        "measurement_kind": "observed_fallback_terminal_use",
                    })
                anchor = runtime_anchor_for(text, context or {})
                if anchor is not None and self._growth_anchor_score(text, anchor) >= int(anchor.get("match_threshold") or 1):
                    try:
                        self._install_growth_anchor_child(rule_node, handler, anchor)
                    except ValueError:
                        pass
            return response

        fallback = ExpertNode(
            "unanchored_structural",
            fallback_handler,
            metadata={
                "growth_fallback": True,
                "ownership": "generated_rule_structural_fallback",
                "meaning": "structural rule execution when no witnessed session-event anchor is specific enough; successful use grows a runtime anchor for later inputs",
            },
        )
        rule_node.add(fallback)
        self.register_growth_node(
            fallback,
            creation_kind="approved_rule",
            creation_turn=self.timeline_turn,
            provenance_ref={"origin_rule_id": rule_node.metadata.get("rule_id"), "component": "structural_fallback"},
            persistence_scope="approval_persistent_tree_node",
            metadata={"ownership": "generated_rule_structural_fallback"},
        )

        def select_growth_child(text: str, context: dict[str, Any], children: list[ExpertNode]) -> list[ExpertNode]:
            context = context or {}
            structural_key = str(rule_node.metadata.get("structural_group_key") or "")
            current_deadedge_signature = self._current_boundary_signature(context, structural_key)
            dead_edges: list[ExpertNode] = []
            anchored: list[tuple[int, int, int, ExpertNode]] = []
            fallbacks: list[ExpertNode] = []
            rest: list[ExpertNode] = []
            match_rows: dict[str, dict[str, Any]] = {}
            for position, child in enumerate(children):
                boundary = child.metadata.get("boundary_dead_edge")
                if boundary and current_deadedge_signature and boundary.get("signature") == current_deadedge_signature:
                    dead_edges.append(child)
                    continue
                anchor = child.metadata.get("growth_anchor")
                if anchor:
                    match = self._growth_anchor_match(text, anchor)
                    match_rows[child.address] = match
                    if match["eligible"]:
                        anchored.append((-int(match["quantity_score"]), -int(match["identity_score"]), position, child))
                elif child.metadata.get("growth_fallback"):
                    fallbacks.append(child)
                else:
                    rest.append(child)
            anchored.sort()
            ordered = dead_edges + [child for _q, _i, _position, child in anchored] + fallbacks + rest
            if not dead_edges and anchored and fallbacks:
                selected = anchored[0][3]
                use_turn = self.use_turn_for_context(context)
                creation_turn = int(selected.metadata.get("growth_node_creation_turn") or 0)
                if creation_turn < use_turn:
                    anchor = selected.metadata.get("growth_anchor") or {}
                    measured_prior = next(
                        (row for row in reversed(rule_node.metadata.get("structural_fallback_use_log") or []) if int(row.get("use_turn") or 0) < use_turn),
                        None,
                    )
                    prior_kind = "measured_prior_route" if measured_prior else "constructed_counterfactual_route"
                    effect = self._record_routing_effect(
                        node=selected,
                        effect_type="growth_anchor_preempts_structural_fallback",
                        use_turn=use_turn,
                        counterfactual_or_prior_route={
                            "route": fallbacks[0].address,
                            "prior_child_order_count": len(children),
                            "prior_child_order_sha256": hashlib.sha256(canonical_json([child.address for child in children]).encode("utf-8")).hexdigest(),
                            "prior_child_order_head": [child.address for child in children[:3]],
                            "prior_child_order_tail": [child.address for child in children[-3:]],
                            "prior_child_order_storage": "count/hash/head-tail compact reference; full order is not duplicated into every routing event",
                            "evidence_kind": prior_kind,
                            "measured_prior_route_ref": measured_prior or {},
                            "meaning": "without the persistent session/witness anchor, the structural fallback is the first executable generated-rule route",
                        },
                        selected_route=selected.address,
                        provenance_ref={
                            "origin": anchor.get("origin"),
                            "source_text": anchor.get("source_text"),
                            "source_turn": anchor.get("source_turn"),
                        },
                        metadata={
                            "anchor_match": match_rows.get(selected.address),
                            "prior_route_evidence_kind": prior_kind,
                            "measured_prior_route_ref": measured_prior or {},
                            "identity_cues_participate_as": "identity cues are an ordering tiebreak plus auditable cue; exact quantity overlap remains eligibility evidence",
                        },
                    )
                    if effect is not None:
                        selected.metadata["last_routing_effect_id"] = effect["event_id"]
            return ordered

        rule_node.metadata["growth_child_selector"] = select_growth_child
        rule_node.metadata["growth_router"] = {
            "format": "generated_rule_growth_router.v1",
            "witness_anchor_count": len(anchors),
            "routing_policy": "witness/runtime quantity-anchor children are tried before the structural fallback; fallback growth creates later runtime anchor nodes",
        }

    def attach_generated_rule(
        self,
        domain: str,
        handler: Any,
        proposal_payload: dict[str, Any] | None = None,
        *,
        branch_address: str | None = None,
        leaf_name: str | None = None,
        growth_seed_texts: list[str] | tuple[str, ...] | None = None,
    ) -> str:
        """Attach a generated rule as a growth-router node.

        The returned address is the rule ownership/attachment node.  Executable
        terminals live one level below it: witness/runtime session-event anchor
        nodes first, then the explicit structural fallback.  This keeps the
        approval address stable while allowing the topology to grow with the
        conversation instead of treating the tree as a flat species classifier.
        """

        tree = self.delegation_tree()
        if tree is None:
            return branch_address or "generated/flat_fallback"
        payload = proposal_payload or {}
        parent = branch_address or generated_rule_parent_path(payload)
        leaf_name = re.sub(r"[^A-Za-z0-9_-]+", "_", leaf_name or domain).strip("_") or domain
        leaf_path = tree_path_text((parent, leaf_name))
        node = tree.ensure_path(leaf_path, metadata={
            "rule_id": leaf_name,
            "ownership": "generated_rule",
            "approved": True,
            "parent_branch": parent,
            "growth_router_node": True,
            "structural_group_key": payload.get("structural_group_key", ""),
        })
        self.register_growth_node(
            node,
            creation_kind="approved_rule",
            creation_turn=self.timeline_turn,
            provenance_ref={
                "proposal_id": leaf_name,
                "approval_artifact": "crystallization_gate_named_approval",
                "structural_group_key": payload.get("structural_group_key", ""),
                "tree_attachment_address": payload.get("tree_attachment_address", ""),
            },
            persistence_scope="approval_persistent_tree_node",
            metadata={"domain": domain, "parent_branch": parent},
        )
        self._install_generated_growth_router(node, handler, growth_seed_texts or ())
        seed_boundary_scan = {"inspected_seed_count": 0, "directional_conflict_witness_count": 0, "dead_edge_signatures": []}
        for seed_text in dict.fromkeys(growth_seed_texts or ()):
            seed_reports = self.premise_truth_reporter.inspect(seed_text)
            seed_rows = normalize_premise_reports(seed_reports)
            seed_boundary_scan["inspected_seed_count"] += 1
            directional_seed_conflict = any(
                "question_direction_presupposition" in str(row.get("direction_source") or "") or str(row.get("detector_id") or "").startswith("change_sequence_direction")
                for row in seed_rows
            )
            if not directional_seed_conflict:
                continue
            signature, detail = self._premise_boundary_signature(seed_rows, payload.get("structural_group_key", ""))
            source_response = Response(
                ResponseStatus.NO_EVIDENCE,
                reason="oracle_seed_directional_premise_witness",
                payload={"premise_reports": seed_rows},
            )
            boundary_node = self._install_boundary_dead_edge(
                node,
                handler,
                signature=signature,
                detail=detail,
                creation_turn=self.timeline_turn,
                source_response=source_response,
            )
            if signature not in seed_boundary_scan["dead_edge_signatures"]:
                seed_boundary_scan["dead_edge_signatures"].append(signature)
            seed_boundary_scan["directional_conflict_witness_count"] += 1
            boundary_node.metadata["seed_witness_installation"] = "directional premise violation carried in oracle witness set before post-approval replay"
        if seed_boundary_scan["directional_conflict_witness_count"]:
            payload["seed_directional_boundary_scan"] = seed_boundary_scan
        parent_node = tree.node_at_path(parent)
        if parent_node is not None:
            parent_node.metadata.setdefault("generated_children", []).append(domain)
        self.detailed.register_domain(domain, node.address, node.address)
        return node.address

    def boundary_path(self, label: str) -> str:
        tree = self.delegation_tree()
        if tree is None:
            return "root/control_plane_boundary/" + label
        return tree.ensure_path(("root", "control_plane_boundary", label)).address

    def shadow_attachment(self, structural: dict[str, Any] | None, *, boundary: bool = False) -> dict[str, str]:
        """Compute the would-be tree attachment address for an unclaimed input."""

        if boundary:
            address = self.boundary_path("unclaimed_boundary")
        else:
            key = (structural or {}).get("key", "")
            parent = generated_rule_parent_path({"structural_group_key": key} if key else {"rule_type": "unclassified_quantitative", "rule_body": {"target": "general"}})
            tree = self.delegation_tree()
            address = tree.ensure_path(parent).address if tree is not None else parent
        pieces = tuple(piece for piece in address.split("/") if piece)
        return {
            "attachment_address": address,
            "parent_node": pieces[-2] if len(pieces) >= 2 else "",
        }

    def _attach_r31_row_evidence(self, text: str, response: Response, context: dict[str, Any] | None = None) -> None:
        """Attach the r31 observational-contract row linkage fields.

        These fields are linkage, not a correctness claim.  The full append-only
        registry is exported separately; rows carry resolvable node/rule/event
        references so no claimed growth node is only a path label.
        """

        payload = response.payload
        delegation_path = str(payload.get("delegation_path") or "")
        node_refs = self.growth_registry.refs_for_delegation_path(delegation_path)
        node_ids = [row["node_id"] for row in node_refs]
        payload["delegation_node_ids"] = node_ids
        payload["delegation_node_refs"] = node_refs
        rule_id = response.evidence.rule_id if response.evidence else None
        payload["active_rule_ids"] = [rule_id] if rule_id else []
        payload["handler_id"] = str(response.domain or rule_id or payload.get("terminal_node") or "unclassified_boundary")
        approval_chain = payload.get("approval_causal_chain") or {}
        payload["approval_chain_ref"] = {
            "present": bool(approval_chain),
            "proposal_id": approval_chain.get("proposal_id"),
            "proposal_fingerprint": approval_chain.get("proposal_fingerprint"),
            "selected_hypothesis_id": approval_chain.get("selected_hypothesis_id"),
            "activation_rule_id": approval_chain.get("activation_rule_id") or rule_id,
            "approver": approval_chain.get("approver"),
            "ordered_causal_links": list(approval_chain.get("ordered_causal_links") or []),
        }
        boundary_events = list(payload.get("boundary_gate_events") or [])
        gate = payload.get("premise_gate") or {}
        if gate and not any(row.get("event_type") == "premise_gate_decision" for row in boundary_events):
            boundary_events.insert(0, {
                "event_type": "premise_gate_decision",
                "action": gate.get("action"),
                "trigger_report_ids": list(gate.get("trigger_report_ids") or []),
                "trigger_report_types": list(gate.get("trigger_report_types") or []),
                "terminal": gate.get("terminal"),
                "execution_effect": gate.get("execution_effect"),
            })
        payload["boundary_gate_events"] = boundary_events
        memory_events = []
        for fact in payload.get("reference_resolution_chain") or []:
            if not isinstance(fact, dict):
                continue
            memory_events.append({
                "event_type": "memory_binding",
                "fact_id": fact.get("fact_id"),
                "entity": fact.get("entity") or fact.get("entity_key"),
                "source_turn": fact.get("source_turn") or fact.get("turn"),
                "mode": fact.get("mode") or fact.get("resolution_mode"),
                "value_surface": str(fact.get("value", "")) + str(fact.get("unit", "")) if fact.get("value") is not None else "",
            })
        temporal = payload.get("temporal_delta_semantics") or {}
        if temporal:
            memory_events.append({
                "event_type": "temporal_delta_boundary" if temporal.get("answer_kind") == "directional_change_boundary_refusal" else "temporal_delta_binding",
                "answer_kind": temporal.get("answer_kind"),
                "question_direction": temporal.get("question_direction"),
                "observed_direction": temporal.get("observed_direction"),
                "requested_step_present": temporal.get("requested_step_present"),
                "source_binding_complete": temporal.get("source_binding_complete"),
            })
        payload["memory_binding_events"] = memory_events
        audit = self.growth_registry.audit()
        payload["growth_registry_ref"] = {
            "format": "growth_node_registry_ref.v1",
            "node_count": audit["node_count"],
            "routing_effect_event_count": audit["routing_effect_event_count"],
            "creation_before_use_event_count": audit["creation_before_use_event_count"],
            "hash_chain_head": audit["hash_chain_head"],
            "resolvable_node_ids_present": bool(node_ids),
        }

    def bind_control_response_to_growth_tree(self, text: str, response: Response, context: dict[str, Any] | None = None) -> Response:
        """Attach an early conversation/control response to the growth tree.

        Conversation-memory and slot-control decisions happen before the normal
        domain pipeline.  They were previously invisible to tree accounting.  This
        method does not rewrite the decision; it registers the terminal control
        route as a real tree node and invokes it through the tree so the row has
        the same delegation/path accounting contract as domain rows.
        """

        if (response.payload or {}).get("delegation_path"):
            self._attach_r31_row_evidence(text, response, context)
            return response
        chain = (response.payload or {}).get("reference_resolution_chain") or []
        control_response = (
            response.domain == "conversation_memory"
            or bool(chain)
            or response.reason == "input_contradiction"
            or response.status is ResponseStatus.NEED_INPUT
        )
        if not control_response:
            return response
        tree = self.delegation_tree()
        if tree is None:
            return response
        context = dict(context or {})
        payload = response.payload or {}
        chain = payload.get("reference_resolution_chain") or []
        answerability_rows = ((response.payload or {}).get("answerability") or {}).get("issues") or []
        trap_nodata = any(isinstance(row, dict) and row.get("family") == "trap_nodata" for row in answerability_rows)
        if response.reason in {"requested_change_direction_missing", "memory_change_step_missing"} or trap_nodata:
            kind = "boundary_no_data_refusal"
        elif response.domain == "conversation_memory" or chain:
            kind = "session_quantity_memory"
        elif response.reason == "input_contradiction":
            kind = "input_contradiction_control"
        elif response.status is ResponseStatus.NEED_INPUT:
            kind = "control_need_input"
        elif response.status is ResponseStatus.ANSWERED:
            kind = "control_answer"
        else:
            kind = "control_boundary"

        anchor_parts: list[str] = []
        anchor_evidence: list[dict[str, Any]] = []
        for fact in chain[:2]:
            if not isinstance(fact, dict):
                continue
            entity = str(fact.get("entity") or fact.get("entity_key") or "")
            value = fact.get("value")
            unit = str(fact.get("unit") or "")
            if entity:
                anchor_parts.append(entity)
            if value is not None:
                anchor_parts.append(str(value) + unit)
            anchor_evidence.append({
                "fact_id": fact.get("fact_id"),
                "entity": entity,
                "value": value,
                "unit": unit,
                "source_turn": fact.get("source_turn"),
            })
        if not anchor_parts:
            try:
                from .hypothesis_induction import extract_numeric_slots
                slots = extract_numeric_slots(text)
                for slot in slots[:2]:
                    if slot.identity:
                        anchor_parts.append(slot.identity)
                    anchor_parts.append(slot.surface)
                    anchor_evidence.append({"identity_cue": slot.identity, "surface": slot.surface, "value": slot.value, "unit": slot.unit})
            except Exception:
                slots = ()
        if not anchor_parts:
            anchor_parts.append(str(response.reason or kind))
        turn = int(context.get("turn") or 0)
        anchor_label = safe_tree_piece("_".join(str(part) for part in anchor_parts[:3]), fallback="unanchored_control_event", max_length=56)
        # Control outcomes are accounting terminals, not session-grown knowledge
        # nodes.  r31/r32 mistakenly materialized one closure-capturing tree node
        # per control row and turn; on a long replay that retained every control
        # response object.  Keep the observable anchor-bearing path/accounting
        # contract, but make the terminal a small accounting-only node shared by
        # repeated presentations of the same anchor.  It deliberately does not
        # close over the row response; row-specific evidence is serialized in
        # the response payload below.
        path = tree_path_text(("root", "control_plane_boundary", "session_control", kind, anchor_label))
        terminal = tree.node_at_path(path)
        if terminal is None:
            def control_handler(_text: str, _context: dict[str, Any]) -> Response:
                return Response(ResponseStatus.NOT_APPLICABLE, reason="accounting-only control terminal", domain="control_plane_boundary")

            terminal = tree.attach(path, control_handler, metadata={
                "control_growth": {
                    "kind": kind,
                    "anchor_label": anchor_label,
                    "accounting_note": "anchor-shared control-decision terminal; row-specific evidence is carried in row payloads, not retained as response closures",
                    "shared_terminal_policy": "accounting_only_not_a_domain_rule_activation",
                },
                "ownership": "conversation_control_growth",
            })
        creation_kind = "boundary_dead_edge" if kind == "boundary_no_data_refusal" else ("session_fact" if chain or anchor_evidence else "control")
        self.register_growth_node(
            terminal,
            creation_kind=creation_kind,
            creation_turn=self.use_turn_for_context(context),
            provenance_ref={
                "control_kind": kind,
                "anchor_label": anchor_label,
                "first_source_session_turn": turn,
                "first_reason": response.reason,
                "shared_terminal": True,
                "accounting_only": True,
            },
            persistence_scope="session_persistent_tree_node",
            metadata={"control_kind": kind, "accounting_only_control_node": True, "shared_terminal": True},
        )
        status_key = "missing_slot_need_input" if response.status is ResponseStatus.NEED_INPUT else "missing_evidence_no_evidence" if response.status is ResponseStatus.NO_EVIDENCE else "misdispatch_not_applicable" if response.status is ResponseStatus.NOT_APPLICABLE else ""
        accounting_kwargs = {status_key: 1} if status_key else {}
        accounting = RouteAccounting(
            start_path=path,
            terminal_path=path,
            terminal_status=response.status.value,
            redirections=0,
            redirect_budget=tree.redirect_budget,
            terminal_reason=response.reason or "",
            **accounting_kwargs,
        )
        tree._attach_route_evidence(response, path, accounting, [path], terminal)
        payload = response.payload
        payload["control_route_observation"] = {
            "format": "control_route_observation.v1",
            "kind": kind,
            "turn": turn,
            "anchor_label": anchor_label,
            "anchor_evidence": anchor_evidence,
            "session_fact_entry": bool(chain or anchor_evidence),
            "shared_terminal_path": path,
        }
        if isinstance(payload.get("delegation_growth"), dict):
            payload["delegation_growth"]["row_anchor_label"] = anchor_label
            payload["delegation_growth"]["row_anchor_evidence"] = anchor_evidence
            payload["delegation_growth"]["row_turn"] = turn
        self._attach_r31_row_evidence(text, response, context)
        return response

    def delegation_tree_public_audit(self) -> dict[str, Any]:
        tree = self.delegation_tree()
        if tree is None:
            return {
                "format": "delegation_tree_audit.v1",
                "node_count": 0,
                "degenerate_chain_count": 0,
                "self_reported": True,
                "note": "flat detailed matcher; no delegation tree installed",
            }
        return tree.audit()

    @staticmethod
    def estimate_input_cost(text: str) -> int:
        compact = text.strip().replace(" ", "")
        if compact in {"1+1=?", "1+1等于多少", "一加一等于多少", "你是谁", "你是谁？"}:
            return 1
        if any(word in text for word in ("路程", "速度", "时间", "功率", "合力", "湿度", "温度")):
            return 4
        return 2

    def submit_background_work(self, kind: str, payload: Any, handler: Any, priority: int, cost: int) -> Any:
        return self.manager.scheduler.submit(kind, payload, handler, priority=priority, cost=cost)

    def run_scheduled_work(self, max_cycles: int = 100) -> dict[str, Any]:
        reports = self.manager.scheduler.run_until_idle(max_cycles=max_cycles)
        return {
            "cycles": [report.__dict__ for report in reports],
            "metrics": self.manager.scheduler.metrics(),
        }

    def handle_batch(self, texts: list[str], context: dict[str, Any] | None = None) -> dict[str, Any]:
        scheduler = self.manager.scheduler
        jobs = []
        for text in texts:
            jobs.append(
                scheduler.submit(
                    "user_input",
                    {"text": text, "context": dict(context or {})},
                    lambda payload: self.handle(payload["text"], payload["context"]),
                    priority=100,
                    cost=self.estimate_input_cost(text),
                )
            )
        reports = scheduler.run_until_idle()
        return {
            "responses": {job.job_id: job.result for job in jobs if job.status == "completed"},
            "rejected": {job.job_id: job.rejection_reason for job in jobs if job.status == "rejected"},
            "cycles": [report.__dict__ for report in reports],
            "metrics": scheduler.metrics(),
        }

    def _digest_boundary_suppression(self, text: str, response: Response, context: dict[str, Any]) -> None:
        """Convert a premise-gate suppression into a persistent boundary node.

        The first suppressed row is the creation evidence.  Later rows with the
        same entity-independent premise/shape signature can be routed to the
        dead edge before numeric execution; only those later uses count as
        creation-before-use routing effects.
        """

        rule_id = response.evidence.rule_id if response.evidence else None
        registration = self.generated_rule_registry.get(rule_id or "")
        if registration is None:
            return
        tree = self.delegation_tree()
        branch_address = registration.get("tree_branch_address")
        rule_node = tree.node_at_path(branch_address) if tree is not None and branch_address else None
        if rule_node is None:
            return
        gate = (response.payload or {}).get("premise_gate") or {}
        reports = gate.get("premise_reports") or (context or {}).get("premise_reports")
        structural_key = ((response.payload or {}).get("structural_activation") or {}).get("structural_key") or (registration.get("proposal").payload.get("structural_group_key") if registration.get("proposal") is not None else "")
        if not reports:
            return
        signature, detail = self._premise_boundary_signature(reports, structural_key)
        creation_turn = self.use_turn_for_context(context)
        node = self._install_boundary_dead_edge(
            rule_node,
            registration.get("handler"),
            signature=signature,
            detail=detail,
            creation_turn=creation_turn,
            source_response=response,
        )
        node_id = str(node.metadata.get("growth_node_id") or "")
        event = {
            "event_type": "boundary_dead_edge_created" if int(node.metadata.get("growth_node_creation_turn") or 0) == creation_turn else "boundary_dead_edge_reinforced",
            "node_id": node_id,
            "dead_edge_signature": signature,
            "creation_turn": node.metadata.get("growth_node_creation_turn"),
            "use_turn": creation_turn,
            "ordinary_numeric_output_suppressed": True,
            "premise_gate_action": gate.get("action"),
            "explanatory_refusal_visible": bool(response.text),
        }
        response.payload.setdefault("boundary_gate_events", []).append(event)
        response.payload["boundary_dead_edge_digest"] = {
            "format": "boundary_dead_edge_digest.v1",
            "node_id": node_id,
            "path": node.address,
            "signature": signature,
            "signature_payload": detail.get("signature_payload"),
            "creation_turn": node.metadata.get("growth_node_creation_turn"),
            "rule_id": rule_id,
            "honest_scope": "first suppression creates or reinforces the boundary; strict correctness is not self-scored",
        }

    def attach_premise_reports(self, response: Response, reports: list[PremiseReport]) -> Response:
        if not reports:
            return response
        envelope = self.premise_truth_reporter.envelope(reports)
        response.premise_truth = envelope
        warning = "前提真值警告：" + "；".join(report.message for report in reports)
        if warning not in response.footnotes:
            response.with_footnote(warning)
        return response

    def handle(self, text: str, context: dict[str, Any] | None = None) -> PipelineResult:
        context = dict(context or {})
        if context.get("r31_timeline_turn") is None:
            context["r31_timeline_turn"] = self.timeline_tick()
        result = self._handle_impl(text, context)
        response = result.response
        if "delegation_path" not in response.payload:
            classification = result.classification or "unclassified_boundary"
            if classification in self.detailed.domain_leaf_paths:
                path = self.detailed.domain_leaf_paths[classification]
            else:
                path = self.boundary_path(str(classification))
            pieces = tuple(piece for piece in path.split("/") if piece)
            response.payload["delegation_path"] = path
            response.payload["delegation"] = {
                "format": "delegation_path.v1",
                "path": list(pieces),
                "terminal_node": pieces[-1] if pieces else "",
                "parent_node": pieces[-2] if len(pieces) >= 2 else "",
                "ownership_tree": True,
                "synthetic_control_plane_boundary": True,
            }
            response.payload["route_accounting"] = {
                "format": "delegation_route_accounting.v1",
                "start_path": path,
                "terminal_path": path,
                "terminal_status": response.status.value,
                "redirections": 0,
                "redirect_budget": 0,
                "misdispatch_not_applicable": 0,
                "missing_slot_need_input": 1 if response.status is ResponseStatus.NEED_INPUT else 0,
                "missing_evidence_no_evidence": 1 if response.status is ResponseStatus.NO_EVIDENCE else 0,
                "routing_node_visits": 0,
                "terminal_reason": response.reason,
                "three_way_split": {
                    "misdispatch": 0,
                    "need_input": 1 if response.status is ResponseStatus.NEED_INPUT else 0,
                    "no_evidence": 1 if response.status is ResponseStatus.NO_EVIDENCE else 0,
                },
            }
        if "delegation_trace" not in response.payload:
            accounting = response.payload.get("route_accounting") or {}
            response.payload["delegation_trace"] = {
                "format": "delegation_trace.v1",
                "events": [{"ordinal": 1, "path": response.payload.get("delegation_path", "")}],
                "terminal_path": response.payload.get("delegation_path", ""),
                "accounting": accounting,
            }
        audit = self.delegation_tree_public_audit()
        degenerate = audit.get("degenerate_chains", {}) if isinstance(audit.get("degenerate_chains"), dict) else {}
        response.payload["delegation_tree_self_report"] = {
            "format": "delegation_tree_self_report.v1",
            "degenerate_chain_count": degenerate.get("degenerate_chain_count", audit.get("degenerate_chain_count", 0)),
            "max_chain_length": degenerate.get("max_chain_length", 0),
            "self_reported": bool(audit.get("honest_degenerate_chain_self_report", audit.get("self_reported", True))),
            "honesty_note": "single-successor chains are self-identified rather than presented as branching evidence",
        }
        self._attach_r31_row_evidence(text, response, context)
        return result

    def _handle_impl(self, text: str, context: dict[str, Any] | None = None) -> PipelineResult:
        context = context or {}
        trace: list[str] = []

        # ① data input: the sole external entry point.
        trace.append("1:data_input")
        if not self.input_layer.accept(text):
            response = Response(ResponseStatus.NO_EVIDENCE, text="输入未被批准接收", reason="input admission denied", trace=list(trace))
            trace.append("7:data_output")
            return PipelineResult(response, trace, None)

        # ② data buffer: raw input is immediately preserved and segmented.
        trace.append("2:data_buffer")
        buffered = self.buffer.store(text)

        premise_reports = self.premise_truth_reporter.inspect(text)
        context = dict(context)
        context["premise_reports"] = list(premise_reports)
        answerability_issues = inspect_answerability(text)
        if context.get("prefilled_bindings") or self.syntax.greenhouse_metric_in_scope(text):
            answerability_issues = [issue for issue in answerability_issues if issue.issue_type != "quantity_without_source"]
        if answerability_issues:
            context["answerability_issues"] = [issue.as_dict() for issue in answerability_issues]
            first = answerability_issues[0]
            missing = sorted({slot for issue in answerability_issues for slot in issue.missing_slots})
            status = ResponseStatus.NEED_INPUT if any(issue.severity == "missing_slots" for issue in answerability_issues) else ResponseStatus.NO_EVIDENCE
            detail = "；".join(dict.fromkeys(issue.message for issue in answerability_issues))
            response = Response(
                status,
                text=detail,
                missing=missing,
                reason=first.issue_type,
                payload={"answerability": issue_payload(answerability_issues)},
            )
            response.trace = list(trace)
            self.shadow.record_failure(
                FailureRecord(
                    subject=text,
                    path=tuple(trace),
                    insertion_point="answerability_boundary",
                    reason=first.issue_type + ":" + first.family,
                ),
                text,
                channel="answerability_boundary",
            )
            trace.append("7:data_output")
            response.trace = list(trace)
            self.attach_premise_reports(response, premise_reports)
            return PipelineResult(response, trace, buffered, "answerability_boundary")
        if premise_reports:
            if self.premise_truth_reporter.mode == "reject":
                detail = "；".join(report.message for report in premise_reports)
                response = Response(
                    ResponseStatus.NO_EVIDENCE,
                    text=f"前提真值冲突，拒答：{detail}",
                    reason="premise_truth_violation",
                    premise_truth=self.premise_truth_reporter.envelope(premise_reports),
                )
                response.trace = list(trace)
                attachment = self.shadow_attachment(None, boundary=True)
                self.shadow.record_failure(
                    FailureRecord(
                        subject=text,
                        path=tuple(attachment["attachment_address"].split("/")),
                        insertion_point="premise_truth",
                        reason="premise_truth_violation:" + detail,
                        parent_node=attachment["parent_node"],
                        unclaimed_reason="premise_truth_violation:" + detail,
                        attachment_address=attachment["attachment_address"],
                    )
                )
                trace.append("7:data_output")
                response.trace = list(trace)
                return PipelineResult(response, trace, buffered, "premise_truth")

        # ③ fast match: cheap first, with no lowered evidence standard.
        trace.append("3:fast_match")
        fast_response = self.fast.match(text)
        trace.append("6:manager_dispatch")
        if fast_response is not None:
            trace.append("6:manager_policy")
            allowed, reason = self.manager.output_allowed(fast_response)
            if not allowed:
                fast_response = Response(ResponseStatus.NO_EVIDENCE, text="快速通道被输出门拦截", reason=reason)
            trace.append("7:data_output")
            self.attach_premise_reports(fast_response, premise_reports)
            fast_response.trace = list(trace)
            return PipelineResult(fast_response, trace, buffered, "fast")

        # ④ syntax analysis receives the source data, not a generated paraphrase.
        trace.append("4:syntax_analysis")
        analysis = self.syntax.analyze(text)

        # ⑧ simple match: coarse domain classification only.
        trace.append("8:simple_match")
        domain = self.simple.classify(analysis, text)
        if domain is None:
            payload = {}
            hint = noise_hint(text)
            if hint is not None:
                payload["noise_class"] = hint
            status = ResponseStatus.NOT_APPLICABLE
            text_out = "非定量规则域输入，拒答" if hint is not None else ""
            reason = "simple match found no domain"
            slots = ()
            try:
                from .hypothesis_induction import extract_numeric_slots, structural_relation_analysis
                slots = extract_numeric_slots(text)
                structural = structural_relation_analysis(text, slots)
            except Exception:
                structural = None
            blocking = (structural or {}).get("evidence", {}).get("semantic_blocking_reason", "")
            if blocking:
                status = ResponseStatus.NO_EVIDENCE
                if "multiple incompatible quantity dimensions" in blocking:
                    blocking_visible = "输入要求聚合，但数量属于多个互不相容的量纲；没有唯一合法的标量总量"
                elif "no auditable compatibility evidence" in blocking:
                    blocking_visible = "输入要求聚合，但至少一对操作数缺少可审计的单位兼容证据；不能静默相加"
                else:
                    blocking_visible = blocking
                text_out = "单位或量纲不可比，拒答：" + blocking_visible
                reason = "incompatible_or_unsourced_aggregate_premise"
            elif premise_reports:
                status = ResponseStatus.NO_EVIDENCE
                text_out = "前提冲突，无法按原问题直接回答：" + "；".join(report.message for report in premise_reports)
                reason = "premise_conflict_without_answerable_domain"
            elif slots or any(marker in text for marker in ("多少", "几", "比", "占", "倍", "相差", "一共", "变化")):
                text_out = "输入中的数量关系不足以唯一绑定可计算的语义角色或必要量值，拒答"
                reason = "quantitative_structure_unanswerable"
            elif hint is None:
                text_out = "输入不在可审计的定量规则域内，拒答"
                payload["boundary_issue"] = {
                    "issue_type": (structural or {}).get("evidence", {}).get("assertion_type"),
                    "structural_key": (structural or {}).get("key"),
                    "semantic_blocking_reason": blocking,
                    "pairwise_compatibility": (structural or {}).get("evidence", {}).get("pairwise_compatibility"),
                }
            response = Response(
                status,
                text=text_out,
                reason=reason,
                domain=None,
                payload=payload,
            )
            response.trace = list(trace)
            attachment = self.shadow_attachment(structural)
            self.shadow.record_failure(
                FailureRecord(
                    subject=text,
                    path=tuple(attachment["attachment_address"].split("/")),
                    insertion_point="simple_match",
                    reason=response.reason,
                    parent_node=attachment["parent_node"],
                    unclaimed_reason=response.reason,
                    attachment_address=attachment["attachment_address"],
                )
            )
            trace.append("7:data_output")
            self.attach_premise_reports(response, premise_reports)
            return PipelineResult(response, trace, buffered, None)

        # Recursive 6.1 branch support: a specialist control plane may own a
        # domain.  The outside world still sees one input/output pair.
        if domain in self.branches:
            trace.append(f"6.1:branch[{domain}]")
            branch_result = self.branches[domain].handle(text, context)
            trace.extend(branch_result.trace)
            trace.append("7:data_output")
            self.attach_premise_reports(branch_result.response, premise_reports)
            return PipelineResult(branch_result.response, trace, buffered, domain)

        # ⑤ detailed match: domain-specific relation/rule lookup.
        trace.append("5:detailed_match")
        response = self.detailed.match(domain, text, context)
        response.domain = response.domain or domain
        response = enforce_premise_gate(text, response, premise_reports)
        gate_action = (response.payload or {}).get("premise_gate", {}).get("action")
        gate_payload = (response.payload or {}).get("premise_gate", {})
        directional_question_conflict = any(
            "question_direction_presupposition" in str(row.get("direction_source") or "") or str(row.get("detector_id") or "").startswith("change_sequence_direction")
            for row in (gate_payload.get("premise_reports") or [])
        )
        if response.reason != "boundary_dead_edge_refusal" and (gate_action == "suppress_answer" or (gate_action == "corrected_answer" and directional_question_conflict)):
            self._digest_boundary_suppression(text, response, context)
            gate_reason = ("premise_gate_suppressed_generated_answer:" if gate_action == "suppress_answer" else "premise_gate_corrected_directional_conflict:") + (response.payload.get("premise_gate", {}).get("blocking_reason", ""))
            delegated = str((response.payload or {}).get("delegation_path", ""))
            if delegated:
                pieces = tuple(piece for piece in delegated.split("/") if piece)
                attachment = {"attachment_address": delegated, "parent_node": pieces[-2] if len(pieces) >= 2 else ""}
            else:
                attachment = self.shadow_attachment(None, boundary=True)
                pieces = tuple(attachment["attachment_address"].split("/"))
            self.shadow.record_failure(
                FailureRecord(
                    subject=text,
                    path=pieces,
                    insertion_point="premise_gate",
                    reason=gate_reason,
                    parent_node=attachment["parent_node"],
                    unclaimed_reason=gate_reason,
                    attachment_address=attachment["attachment_address"],
                ),
                text,
                channel="premise_gate_negative",
            )

        # ⑥ manager policy: output instinct/fail-closed.  The manager routes
        # data but cannot write knowledge directly.
        trace.append("6:manager_policy")
        detailed_was_not_applicable = response.status is ResponseStatus.NOT_APPLICABLE
        if detailed_was_not_applicable and domain is not None:
            response = Response(
                ResponseStatus.NO_EVIDENCE,
                text="问题属于已识别领域，但承诺层没有足够证据",
                reason="classified domain produced no evidence",
                domain=domain,
                trace=list(response.trace),
            )
        allowed, reason = self.manager.output_allowed(response)
        if not allowed:
            response = Response(ResponseStatus.NO_EVIDENCE, text="输出被数据管理层拦截", reason=reason, domain=domain)
        if detailed_was_not_applicable:
            self.shadow.record_failure(
                FailureRecord(
                    subject=text,
                    path=tuple(trace),
                    insertion_point=domain,
                    reason=response.reason,
                )
            )

        # ⑦ data output.
        trace.append("7:data_output")
        self.attach_premise_reports(response, premise_reports)
        response.trace = list(trace)
        return PipelineResult(response, trace, buffered, domain)
