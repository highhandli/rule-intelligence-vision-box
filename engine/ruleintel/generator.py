"""Candidate generation from shape-abstracted shadow clusters.

The generator is deliberately weak in authority and narrow in heuristic scope.
It may draft and queue a proposal; only the crystallization gate may activate it.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import re
import time
from typing import Any, Callable

from .control_plane import ControlPlane, SyntaxAnalysis
from .core import Evidence, Provenance, Response, ResponseStatus, SlotBinding, Span
from .learning import CrystallizationGate, NegativeWitness, Proposal, ProposalOrigin, ReplayCase, ShadowCluster
from .shape import ShapeAbstractor
from .tree import generated_rule_parent_path, tree_path_text

_NUMBER = r"(-?\d+(?:\.\d+)?)"

UNIT_ALIASES = {
    "秒": "s",
    "分钟": "min",
    "米": "m",
    "焦耳": "J",
    "瓦": "W",
}

QUANTITY_SPECS = {
    "velocity": {"label": "速度", "units": ("m/s",), "canonical_unit": "m/s", "dimension": "L/T"},
    "time": {"label": "时间", "units": ("s", "秒", "min", "分钟"), "canonical_unit": "s", "dimension": "T"},
    "distance": {"label": "路程", "units": ("m", "米"), "canonical_unit": "m", "dimension": "L"},
    "work": {"label": "功", "units": ("J", "焦耳"), "canonical_unit": "J", "dimension": "M*L²/T²"},
}

TARGET_SPECS = {
    "distance": {"label": "路程", "unit": "m", "dimension": "L"},
    "velocity": {"label": "速度", "unit": "m/s", "dimension": "L/T"},
    "time": {"label": "时间", "unit": "s", "dimension": "T"},
    "power": {"label": "功率", "unit": "W", "dimension": "M*L²/T³"},
}

DIMENSION_VECTORS = {
    "1": (0, 0, 0),
    "L": (1, 0, 0),
    "T": (0, 1, 0),
    "M": (0, 0, 1),
    "L/T": (1, -1, 0),
    "L/T²": (1, -2, 0),
    "M*L/T²": (1, -2, 1),
    "M*L²/T²": (2, -2, 1),
    "M*L²/T³": (2, -3, 1),
}


def _dim_add(left: tuple[int, int, int], right: tuple[int, int, int]) -> tuple[int, int, int]:
    return tuple(a + b for a, b in zip(left, right))  # type: ignore[return-value]


def _dim_sub(left: tuple[int, int, int], right: tuple[int, int, int]) -> tuple[int, int, int]:
    return tuple(a - b for a, b in zip(left, right))  # type: ignore[return-value]


def formula_tokens(formula: str) -> list[str]:
    return re.findall(r"[A-Za-z_]+|\d+(?:\.\d+)?|[*/]", formula.replace(" ", ""))


def formula_dimension(formula: str, slot_dimensions: dict[str, str]) -> tuple[int, int, int] | None:
    tokens = formula_tokens(formula)
    if not tokens:
        return None

    def token_dimension(token: str) -> tuple[int, int, int] | None:
        if token not in {"*", "/"} and re.fullmatch(r"\d+(?:\.\d+)?", token):
            return (0, 0, 0)
        dim = slot_dimensions.get(token)
        return DIMENSION_VECTORS.get(dim or "")

    current = token_dimension(tokens[0])
    if current is None:
        return None
    index = 1
    while index < len(tokens):
        if index + 1 >= len(tokens) or tokens[index] not in {"*", "/"}:
            return None
        right = token_dimension(tokens[index + 1])
        if right is None:
            return None
        current = _dim_add(current, right) if tokens[index] == "*" else _dim_sub(current, right)
        index += 2
    return current


def formula_dimensionally_matches(formula: str, rule_body: dict[str, Any]) -> bool:
    slot_dimensions = {key: spec["dimension"] for key, spec in rule_body["required_slots"].items()}
    actual = formula_dimension(formula, slot_dimensions)
    expected = DIMENSION_VECTORS[rule_body.get("output_dimension") or TARGET_SPECS[rule_body["target"]]["dimension"]]
    return actual == expected


def evaluate_formula(formula: str, bindings: dict[str, SlotBinding]) -> tuple[int | float, tuple[str, ...]] | None:
    tokens = formula_tokens(formula)
    if not tokens:
        return None

    def token_value(token: str) -> float | None:
        if token not in {"*", "/"} and re.fullmatch(r"\d+(?:\.\d+)?", token):
            return float(token)
        binding = bindings.get(token)
        return None if binding is None else float(binding.value)

    current = token_value(tokens[0])
    if current is None:
        return None
    used = tuple(token for token in tokens if token in bindings)
    index = 1
    while index < len(tokens):
        if index + 1 >= len(tokens) or tokens[index] not in {"*", "/"}:
            return None
        right = token_value(tokens[index + 1])
        if right is None or (tokens[index] == "/" and right == 0):
            return None
        current = current * right if tokens[index] == "*" else current / right
        index += 2
    return _norm_number(str(current)), used


def _norm_number(text: str) -> int | float:
    value = float(text)
    return int(value) if value.is_integer() else value


def _format_number(value: int | float) -> str:
    return str(int(value)) if isinstance(value, (int, float)) and float(value).is_integer() else str(value)


def parse_labeled_quantity(text: str, label: str, units: tuple[str, ...]) -> tuple[int | float, Span, str] | None:
    unit_pattern = "|".join(re.escape(unit) for unit in sorted(units, key=len, reverse=True))
    labeled = re.compile(rf"{label}(?:是|为|等于)?\s*{_NUMBER}\s*({unit_pattern})")
    bare = re.compile(rf"{_NUMBER}\s*({unit_pattern})")
    match = labeled.search(text) or bare.search(text)
    if match is None:
        return None
    number_text = match.group(1)
    unit = UNIT_ALIASES.get(match.group(2), match.group(2))
    return _norm_number(number_text), Span(0, match.start(), match.end(), text[match.start() : match.end()]), unit


@dataclass(frozen=True)
class GenerationRefusal:
    cluster_signature: str
    reason: str

    @property
    def produced(self) -> bool:
        return False


@dataclass(frozen=True)
class ThroughputCycle:
    cycle: int
    limit: int
    processed: int
    generated: int
    refused: int
    deferred: int
    results: tuple[Proposal | GenerationRefusal, ...]


class CandidateThroughputScheduler:
    """Bound proposal-generation bursts and round-robin insertion-point lanes."""

    def __init__(self, generator: "CandidateGenerator", per_cycle_limit: int = 4) -> None:
        if per_cycle_limit < 1:
            raise ValueError("per_cycle_limit must be at least 1")
        self.generator = generator
        self.per_cycle_limit = per_cycle_limit
        self._lanes: dict[str, deque[tuple[tuple[str, str, tuple[str, ...]], ShadowCluster]]] = {}
        self._lane_order: list[str] = []
        self._cursor = 0
        self._queued_keys: set[tuple[str, str, tuple[str, ...]]] = set()
        self._seen_keys: set[tuple[str, str, tuple[str, ...]]] = set()
        self.cycles = 0
        self.processed = 0
        self.generated = 0
        self.refused = 0
        self.max_queue_depth = 0

    @property
    def queued(self) -> int:
        return sum(len(lane) for lane in self._lanes.values())

    def enqueue(self, clusters: list[ShadowCluster] | tuple[ShadowCluster, ...]) -> int:
        added = 0
        for cluster in clusters:
            key = (
                cluster.insertion_point,
                cluster.signature,
                tuple(event.text for event in cluster.events),
            )
            if key in self._seen_keys:
                continue
            self._seen_keys.add(key)
            self._queued_keys.add(key)
            if cluster.insertion_point not in self._lanes:
                self._lanes[cluster.insertion_point] = deque()
                self._lane_order.append(cluster.insertion_point)
            self._lanes[cluster.insertion_point].append((key, cluster))
            added += 1
        self.max_queue_depth = max(self.max_queue_depth, self.queued)
        return added

    def dispatch_cycle(self, limit: int | None = None) -> ThroughputCycle:
        cycle_limit = self.per_cycle_limit if limit is None else min(limit, self.per_cycle_limit)
        if cycle_limit < 1:
            raise ValueError("cycle limit must be at least 1")
        self.cycles += 1
        results: list[Proposal | GenerationRefusal] = []
        generated = 0
        refused = 0
        while self.queued and len(results) < cycle_limit:
            lane_name = self._next_nonempty_lane()
            key, cluster = self._lanes[lane_name].popleft()
            self._queued_keys.discard(key)
            result = self.generator.generate(cluster)
            results.append(result)
            if isinstance(result, Proposal):
                generated += 1
            else:
                refused += 1
        self.processed += len(results)
        self.generated += generated
        self.refused += refused
        return ThroughputCycle(
            cycle=self.cycles,
            limit=cycle_limit,
            processed=len(results),
            generated=generated,
            refused=refused,
            deferred=self.queued,
            results=tuple(results),
        )

    def _next_nonempty_lane(self) -> str:
        for offset in range(len(self._lane_order)):
            index = (self._cursor + offset) % len(self._lane_order)
            lane_name = self._lane_order[index]
            if self._lanes[lane_name]:
                self._cursor = (index + 1) % len(self._lane_order)
                return lane_name
        raise RuntimeError("scheduler has queued work but no non-empty lane")


class GeneratedKinematicsRuleHandler:
    """Executable generated rule body for a narrow linear kinematics relation.

    This class is intentionally distinct from hand-signed domain services.  Its
    responses carry generated_not_signed in both evidence strength and payload.
    """

    generated_rule = True

    def __init__(self, proposal: Proposal) -> None:
        self.proposal = proposal
        self.rule_id = proposal.proposal_id
        self.origin_class = ProposalOrigin.GENERATED_NOT_SIGNED.value
        body = proposal.payload["rule_body"]
        self.target = body["target"]
        self.formula = body["formula"]
        self.required_slots = tuple(body["required_slots"].keys())
        self.output_unit = body["output_unit"]
        self.domain = f"generated_kinematics_{self.target}"
        self.disabled = False
        self.disabled_but_visible = False

    def parse(self, text: str) -> dict[str, SlotBinding]:
        out: dict[str, SlotBinding] = {}
        for name in ("velocity", "time", "distance", "work"):
            spec = QUANTITY_SPECS[name]
            parsed = parse_labeled_quantity(text, spec["label"], spec["units"])
            if parsed is not None:
                value, span, unit = parsed
                out[name] = SlotBinding(name, value, unit, Provenance("input", span=span))
        return out

    def evaluate(self, bindings: dict[str, SlotBinding]) -> tuple[int | float, tuple[str, ...]] | None:
        return evaluate_formula(self.formula, bindings)

    def __call__(self, text: str, context: dict[str, Any] | None = None) -> Response:
        if self.disabled:
            return Response(ResponseStatus.NOT_APPLICABLE, reason="generated rule disabled_but_visible", domain=self.domain)
        target_label = TARGET_SPECS[self.target]["label"]
        if target_label not in text:
            return Response(ResponseStatus.NOT_APPLICABLE, reason=f"不是生成{target_label}关系域", domain=self.domain)
        bindings = self.parse(text)
        missing = [QUANTITY_SPECS[key]["label"] for key in self.required_slots if key not in bindings]
        if missing:
            return Response(
                ResponseStatus.NEED_INPUT,
                text=f"求{target_label}还需要补充已知量",
                missing=missing,
                domain=self.domain,
                evidence=Evidence(rule_id=self.rule_id, bindings=bindings, strength=self.origin_class),
            )
        body = self.proposal.payload["rule_body"]
        for key in self.required_slots:
            expected_unit = body["required_slots"][key]["unit"]
            if bindings[key].unit != expected_unit:
                return Response(
                    ResponseStatus.NO_EVIDENCE,
                    text=f"单位{bindings[key].unit}与{expected_unit}未登记换算，拒算",
                    reason="unregistered unit conversion",
                    domain=self.domain,
                    evidence=Evidence(rule_id=self.rule_id, bindings=bindings, strength=self.origin_class),
                )
        if not formula_dimensionally_matches(self.formula, body):
            return Response(
                ResponseStatus.NO_EVIDENCE,
                text="生成规则量纲与目标不一致，拒算",
                reason="generated formula dimension mismatch",
                domain=self.domain,
                evidence=Evidence(rule_id=self.rule_id, bindings=bindings, strength=self.origin_class),
            )
        evaluated = self.evaluate(bindings)
        if evaluated is None:
            return Response(
                ResponseStatus.NO_EVIDENCE,
                text="生成规则无法由已绑槽位求值，拒算",
                reason="generated formula not evaluable",
                domain=self.domain,
                evidence=Evidence(rule_id=self.rule_id, bindings=bindings, strength=self.origin_class),
            )
        result, operands = evaluated
        bindings["result"] = SlotBinding(
            "result",
            result,
            self.output_unit,
            Provenance("derived", rule_id=self.rule_id, parents=operands, note=self.formula),
        )
        return Response(
            ResponseStatus.ANSWERED,
            text=f"{target_label}={_format_number(result)}{self.output_unit}（{self.formula}）",
            domain=self.domain,
            payload={
                "result": result,
                "unit": self.output_unit,
                "solved_slot": self.target,
                "formula": self.formula,
                "origin_class": self.origin_class,
                "approval_causal_chain": {
                    "format": "approval_to_answer_causal_chain.v1",
                    "proposal_id": self.proposal.proposal_id,
                    "gate_status": self.proposal.status.value if hasattr(self.proposal.status, "value") else str(self.proposal.status),
                    "proposal_active": bool(self.proposal.active),
                    "activation_rule_id": self.rule_id,
                    "tree_attachment_address": self.proposal.payload.get("tree_attachment_address", ""),
                    "owning_branch_address": self.proposal.payload.get("tree_attachment_parent", ""),
                    "ordered_causal_links": [
                        "shadow_negative_witness_cluster",
                        "generated_rule_proposal",
                        "named_gate_approval_replay",
                        "generated_recognizer_activation",
                        "runtime_slot_binding",
                        "answer",
                    ],
                    "answer_depends_on_prior_approval": True,
                },
            },
            evidence=Evidence(rule_id=self.rule_id, bindings=bindings, strength=self.origin_class),
        )


GeneratedDistanceRuleHandler = GeneratedKinematicsRuleHandler


def build_generated_handler(proposal: Proposal) -> GeneratedKinematicsRuleHandler:
    rule_type = proposal.payload.get("rule_type") if isinstance(proposal.payload, dict) else None
    if rule_type in {"kinematics.distance.v1", "kinematics.velocity.v1", "kinematics.linear.v1", "physics.power.v1"}:
        return GeneratedKinematicsRuleHandler(proposal)
    raise ValueError(f"unsupported generated rule type {rule_type}")


def generated_rule_replay_runner(proposal: Proposal, case: ReplayCase) -> tuple[str, Any]:
    if not formula_dimensionally_matches(proposal.payload["rule_body"]["formula"], proposal.payload["rule_body"]):
        return ResponseStatus.NO_EVIDENCE.value, None
    handler = build_generated_handler(proposal)
    response = handler(str(case.input), {})
    return response.status.value, response.payload.get("result")


@dataclass(frozen=True)
class RelationSpec:
    target: str
    formula: str
    required_slots: tuple[str, ...]
    rule_type: str
    heuristic: str
    template_name: str


@dataclass(frozen=True)
class ShapeTemplate:
    """Explicitly registered generatable shape.

    The strict regex is the conservative full shape.  Markers are the smaller
    core a bold policy may extract from a noisy/mixed adversarial shape.
    """

    name: str
    target: str
    formula: str
    required_slots: tuple[str, ...]
    rule_type: str
    strict_pattern: str
    markers: tuple[str, ...]


_TIME_TOKEN_PATTERN = r"<NUM:time:[^:>]+:T>"
_SHAPE_TEMPLATES = (
    ShapeTemplate(
        name="distance_from_velocity_time",
        target="distance",
        formula="velocity*time",
        required_slots=("velocity", "time"),
        rule_type="kinematics.distance.v1",
        strict_pattern="速度" + re.escape("<NUM:velocity:m/s:L/T>") + "时间" + _TIME_TOKEN_PATTERN + "求路程",
        markers=("<NUM:velocity:m/s:L/T>", "<NUM:time:", "求路程"),
    ),
    ShapeTemplate(
        name="velocity_from_distance_time",
        target="velocity",
        formula="distance/time",
        required_slots=("distance", "time"),
        rule_type="kinematics.velocity.v1",
        strict_pattern="路程" + re.escape("<NUM:length:m:L>") + "时间" + _TIME_TOKEN_PATTERN + "求速度",
        markers=("<NUM:length:m:L>", "<NUM:time:", "求速度"),
    ),
    ShapeTemplate(
        name="power_from_work_time",
        target="power",
        formula="work/time",
        required_slots=("work", "time"),
        rule_type="physics.power.v1",
        strict_pattern="功" + re.escape("<NUM:work:J:M*L²/T²>") + "时间" + _TIME_TOKEN_PATTERN + "求功率",
        markers=("<NUM:work:J:M*L²/T²>", "<NUM:time:", "求功率"),
    ),
)


class CandidateGenerator:
    """Turn a frequency-qualified shadow cluster into an inactive queued proposal."""

    def __init__(self, gate: CrystallizationGate, abstractor: ShapeAbstractor | None = None, policy: str = "conservative") -> None:
        if policy not in {"conservative", "bold"}:
            raise ValueError("policy must be conservative or bold")
        self.gate = gate
        self.abstractor = abstractor or ShapeAbstractor()
        self.policy = policy

    @staticmethod
    def time_unit_in_shape(shaped: str) -> str | None:
        match = re.search(r"<NUM:time:([^:>]+):T>", shaped)
        return match.group(1) if match else None

    @classmethod
    def template_for_shape(cls, shaped: str, policy: str = "conservative") -> ShapeTemplate | None:
        for template in _SHAPE_TEMPLATES:
            if policy == "bold":
                if all(marker in shaped for marker in template.markers):
                    return template
            elif re.fullmatch(template.strict_pattern, shaped):
                return template
        return None

    @classmethod
    def relation_for_shape(cls, shaped: str, policy: str = "conservative") -> RelationSpec | GenerationRefusal:
        template = cls.template_for_shape(shaped, policy)
        if template is None:
            return GenerationRefusal("", "形状无计算结构")
        time_unit = cls.time_unit_in_shape(shaped)
        if policy == "conservative" and "time" in template.required_slots and time_unit != "s":
            return GenerationRefusal("", f"单位不一致：{time_unit or '未知时间单位'}未登记换算，拒产")
        return RelationSpec(
            target=template.target,
            formula=template.formula,
            required_slots=template.required_slots,
            rule_type=template.rule_type,
            heuristic="explicit-template-directional-shape-v1",
            template_name=template.name,
        )

    @staticmethod
    def is_distance_shape(shaped: str) -> bool:
        spec = CandidateGenerator.relation_for_shape(shaped)
        return isinstance(spec, RelationSpec) and spec.target == "distance"

    def generate(self, cluster: ShadowCluster) -> Proposal | GenerationRefusal:
        if cluster.channel != "open":
            return GenerationRefusal(cluster.signature, "regression轨道不可作为普通提案原料")
        if cluster.frequency < 2:
            return GenerationRefusal(cluster.signature, "频率未达标，拒产")
        shapes = {self.abstractor.abstract(event.text) for event in cluster.events}
        if len(shapes) != 1:
            return GenerationRefusal(cluster.signature, "簇内形状不一致，拒产")
        shaped = next(iter(shapes))
        relation = self.relation_for_shape(shaped, self.policy)
        if isinstance(relation, GenerationRefusal):
            return GenerationRefusal(cluster.signature, relation.reason)

        positive_cases: list[ReplayCase] = []
        witnesses: list[NegativeWitness] = []
        parsed_values: list[dict[str, int | float]] = []
        for event in cluster.events:
            values: dict[str, int | float] = {}
            for key in relation.required_slots:
                spec = QUANTITY_SPECS[key]
                parsed = parse_labeled_quantity(event.text, spec["label"], spec["units"])
                if parsed is None:
                    return GenerationRefusal(cluster.signature, "形状槽位无法回填，拒产")
                value, _span, unit = parsed
                expected_unit = spec["canonical_unit"]
                if unit != expected_unit and self.policy == "conservative":
                    return GenerationRefusal(cluster.signature, f"单位不一致：{unit}与{expected_unit}未登记换算，拒产")
                values[key] = value
            evaluated = evaluate_formula(relation.formula, {key: SlotBinding(key, value) for key, value in values.items()})
            if evaluated is None:
                return GenerationRefusal(cluster.signature, "关系无法求值或除零，拒产")
            expected, _operands = evaluated
            parsed_values.append(values)
            positive_cases.append(
                ReplayCase(
                    input=event.text,
                    expected_status=ResponseStatus.ANSWERED.value,
                    expected=expected,
                    note="shadow-derived executable replay sample",
                )
            )
            witnesses.append(NegativeWitness(text=event.text))

        digest = hashlib.sha256(shaped.encode("utf-8")).hexdigest()[:12]
        proposal_id = f"generated-{relation.target}-{digest}"
        tree_parent = generated_rule_parent_path({"rule_type": relation.rule_type, "rule_body": {"target": relation.target}})
        tree_attachment = tree_path_text((tree_parent, proposal_id))
        required = {
            key: {
                "unit": QUANTITY_SPECS[key]["canonical_unit"],
                "dimension": QUANTITY_SPECS[key]["dimension"],
            }
            for key in relation.required_slots
        }
        payload = {
            "rule_type": relation.rule_type,
            "rule_body": {
                "target": relation.target,
                "formula": relation.formula,
                "output_unit": TARGET_SPECS[relation.target]["unit"],
                "output_dimension": TARGET_SPECS[relation.target]["dimension"],
                "required_slots": required,
            },
            "shape": shaped,
            "template_name": relation.template_name,
            "heuristic": relation.heuristic,
            "origin_class": ProposalOrigin.GENERATED_NOT_SIGNED.value,
            "tree_attachment_parent": tree_parent,
            "tree_attachment_address": tree_attachment,
            "attachment_address": tree_attachment,
        }
        proposal = Proposal(
            proposal_id=proposal_id,
            kind="generated_rule",
            payload=payload,
            source="candidate_generator",
            insertion_point=cluster.insertion_point,
            positive_cases=positive_cases,
            negative_witnesses=witnesses,
            origin_class=ProposalOrigin.GENERATED_NOT_SIGNED,
        )
        tracker = getattr(self.gate, "issue_tracker", None)
        if tracker is not None:
            texts = [event.text for event in cluster.events]
            tracker.mark_clustered_by_text(texts, trigger="generator")
        self.gate.submit(proposal)
        if tracker is not None:
            texts = [event.text for event in cluster.events]
            tracker.claim_by_text(texts, trigger="generator")
        return proposal


def make_control_plane_generated_activator(control_plane: ControlPlane) -> Callable[[Proposal], None]:
    """Return the only activation hook; it is invoked by the gate after approval."""

    def activate(proposal: Proposal) -> None:
        if proposal.kind == "rule_downgrade":
            target_rule_id = proposal.payload["target_rule_id"]
            registration = control_plane.generated_rule_registry[target_rule_id]
            target_handler = registration["handler"]
            target_handler.disabled = True
            target_handler.disabled_but_visible = True
            registration["status"] = "disabled_but_visible"
            registration["disabled_at"] = time.time()
            registration["disabled_by"] = "bare-rebuttal-arbitration"
            registration.setdefault("status_history", []).append(
                {
                    "action": "disabled_but_visible",
                    "actor": "approver",
                    "timestamp": time.time(),
                    "note": f"bare rebuttal downgrade approved through {proposal.proposal_id}",
                }
            )
            if hasattr(control_plane, "rule_lifecycle"):
                control_plane.rule_lifecycle.revoke_rule(
                    target_rule_id,
                    actor="approver",
                    reason=f"bare rebuttal downgrade approved through {proposal.proposal_id}",
                    evidence_matrix={"bare_reporter_counts": dict(registration.get("bare_reporter_counts", {}))},
                )
            return
        handler = build_generated_handler(proposal)
        target = handler.target
        target_label = TARGET_SPECS[target]["label"]
        required_labels = tuple(QUANTITY_SPECS[key]["label"] for key in handler.required_slots)
        intent = f"solve_generated_{target}"
        domain = handler.domain

        def recognizer(text: str) -> SyntaxAnalysis | None:
            if handler.disabled:
                return None
            if target_label in text and any(label in text for label in required_labels):
                return SyntaxAnalysis(intent, tuple(), target, text)
            return None

        control_plane.syntax.generated_recognizers.append(recognizer)
        control_plane.simple.intent_domains[intent] = domain
        if control_plane.detailed.tree is None:
            control_plane.detailed.handlers[domain] = handler
        tree_address = control_plane.attach_generated_rule(
            domain,
            handler,
            proposal.payload,
            leaf_name=proposal.proposal_id,
        )
        control_plane.generated_rule_registry[proposal.proposal_id] = {
            "status": "active",
            "tree_branch_address": tree_address,
            "tree_attachment_address": tree_address,
            "owning_branch_address": tree_address.rsplit("/", 1)[0] if "/" in tree_address else tree_address,
            "handler": handler,
            "recognizer": recognizer,
            "domain": domain,
            "intent": intent,
            "proposal": proposal,
            "status_history": [
                {"action": "active", "actor": "approver", "timestamp": time.time(), "note": "activated through crystallization gate"}
            ],
            "rebuttals": [],
            "bare_reporter_counts": {},
        }
        if hasattr(control_plane, "rule_lifecycle"):
            control_plane.rule_lifecycle.register_rule(
                proposal.proposal_id,
                approved=True,
                actor="approver",
                boundary_definition={
                    "rule_type": proposal.payload.get("rule_type"),
                    "formula": (proposal.payload.get("rule_body") or {}).get("formula"),
                    "target": target,
                },
            )

    return activate


def make_control_plane_generated_revoker(control_plane: ControlPlane) -> Callable[[Proposal], None]:
    """Disable, but retain, an activated generated rule after approved retirement."""

    def revoke(proposal: Proposal) -> None:
        registration = control_plane.generated_rule_registry.get(proposal.proposal_id)
        if registration is None:
            raise KeyError(f"generated rule registration not found: {proposal.proposal_id}")
        handler = registration["handler"]
        handler.disabled = True
        handler.disabled_but_visible = True
        registration["status"] = "disabled_but_visible"
        registration["disabled_at"] = time.time()
        registration["disabled_by"] = "named-extinction-review"
        registration.setdefault("status_history", []).append(
            {
                "action": "extinguished",
                "actor": "approver",
                "timestamp": time.time(),
                "note": f"named extinction review approved: {proposal.proposal_id}",
            }
        )
        if hasattr(control_plane, "rule_lifecycle"):
            lifecycle_record = control_plane.rule_lifecycle.records.get(proposal.proposal_id)
            if lifecycle_record is not None and lifecycle_record.state.value not in {"revoked", "superseded"}:
                control_plane.rule_lifecycle.revoke_rule(
                    proposal.proposal_id,
                    actor="approver",
                    reason=f"named extinction review approved: {proposal.proposal_id}",
                    evidence_matrix={"extinction_review": True},
                )

    return revoke
