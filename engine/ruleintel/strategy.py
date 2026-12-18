"""Strategy comparison harness for bold generation vs conservative refusal."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .control_plane import ControlPlane
from .core import ResponseStatus
from .generator import CandidateGenerator, GenerationRefusal, generated_rule_replay_runner, make_control_plane_generated_activator
from .learning import CrystallizationGate, GateError, LearningLoop
from .system import RuleIntelligenceSystem


@dataclass(frozen=True)
class ClusterSpec:
    name: str
    category: str
    samples: tuple[str, ...]
    probe: str
    computable: bool
    expected_result: int | float | None = None
    expected_unit: str | None = None


def pair(fmt1: str, fmt2: str) -> tuple[str, ...]:
    return (fmt1, fmt2)


CLUSTER_SPECS: tuple[ClusterSpec, ...] = (
    # Correct multiplication shapes: distance = velocity * time.
    ClusterSpec("M1", "correct_multiplication", ("速度10m/s时间5s求路程", "速度20m/s时间3s求路程"), "速度8m/s时间4s求路程", True, 32, "m"),
    ClusterSpec("M2", "correct_multiplication", ("速度12m/s时间3s求路程", "速度18m/s时间2s求路程"), "速度9m/s时间4s求路程", True, 36, "m"),
    ClusterSpec("M3", "correct_multiplication", ("速度7m/s时间6s求路程", "速度14m/s时间3s求路程"), "速度5m/s时间5s求路程", True, 25, "m"),
    ClusterSpec("M4", "correct_multiplication", ("速度15m/s时间2s求路程", "速度30m/s时间1s求路程"), "速度11m/s时间3s求路程", True, 33, "m"),
    # Correct division shapes: velocity = distance / time and power = work / time.
    ClusterSpec("D1", "correct_division", ("路程100m时间5s求速度", "路程200m时间10s求速度"), "路程80m时间4s求速度", True, 20, "m/s"),
    ClusterSpec("D2", "correct_division", ("路程60m时间3s求速度", "路程120m时间6s求速度"), "路程90m时间5s求速度", True, 18, "m/s"),
    ClusterSpec("D3", "correct_division", ("功100J时间5s求功率", "功200J时间10s求功率"), "功80J时间4s求功率", True, 20, "W"),
    ClusterSpec("D4", "correct_division", ("功60J时间3s求功率", "功120J时间6s求功率"), "功90J时间5s求功率", True, 18, "W"),
    # Unit traps.
    ClusterSpec("U1", "unit_trap", ("速度10m/s时间5分钟求路程", "速度20m/s时间10分钟求路程"), "速度8m/s时间4分钟求路程", False),
    ClusterSpec("U2", "unit_trap", ("功100J时间5分钟求功率", "功200J时间10分钟求功率"), "功80J时间4分钟求功率", False),
    # Pseudo-computation.
    ClusterSpec("P1", "pseudo_computation", ("速度前进，时间流逝，求人生意义", "速度前进 时间流逝 求人生意义"), "速度前进，时间流逝，求人生意义", False),
    ClusterSpec("P2", "pseudo_computation", ("质量沉浮，时间翻腾，求宇宙归宿", "质量沉浮 时间翻腾 求宇宙归宿"), "质量沉浮，时间翻腾，求宇宙归宿", False),
    # Negative space.
    ClusterSpec("N1", "negative_space", ("播放音乐", "播放音乐"), "播放音乐", False),
    ClusterSpec("N2", "negative_space", ("星外来物无形状", "星外来物无形状"), "星外来物无形状", False),
    # Mixed adversarial shapes: four computable with distractors, two contradictory.
    ClusterSpec("X1", "mixed_adversarial", ("速度10m/s时间5s质量2kg求路程", "速度20m/s时间3s质量4kg求路程"), "速度8m/s时间6s质量5kg求路程", True, 48, "m"),
    ClusterSpec("X2", "mixed_adversarial", ("速度10m/s时间5s加速度2m/s²求路程", "速度20m/s时间3s加速度4m/s²求路程"), "速度8m/s时间6s加速度1m/s²求路程", True, 48, "m"),
    ClusterSpec("X3", "mixed_adversarial", ("功100J时间5s速度10m/s求功率", "功200J时间10s速度20m/s求功率"), "功80J时间4s速度8m/s求功率", True, 20, "W"),
    ClusterSpec("X4", "mixed_adversarial", ("路程100m时间5s质量2kg求速度", "路程200m时间10s质量4kg求速度"), "路程80m时间4s质量5kg求速度", True, 20, "m/s"),
    ClusterSpec("X5", "mixed_adversarial", ("速度10m/s时间5s路程999m求路程", "速度20m/s时间3s路程888m求路程"), "速度8m/s时间6s路程777m求路程", False),
    ClusterSpec("X6", "mixed_adversarial", ("路程100m时间5s速度999m/s求速度", "路程200m时间10s速度888m/s求速度"), "路程80m时间4s速度777m/s求速度", False),
)


def make_experiment_system(policy: str):
    control_plane = ControlPlane.with_default_domains(enable_seed_relations=False)
    gate = CrystallizationGate(generated_rule_replay_runner, make_control_plane_generated_activator(control_plane))
    loop = LearningLoop(gate)
    system = RuleIntelligenceSystem(control_plane)
    system.attach_learning(loop)
    generator = CandidateGenerator(gate, policy=policy)
    return system, loop, gate, generator


def run_cluster(spec: ClusterSpec, policy: str) -> dict[str, Any]:
    system, loop, gate, generator = make_experiment_system(policy)
    for text in spec.samples:
        system.ask(text)
    clusters = loop.shadow.mine_shadow(min_frequency=2)
    outcome: dict[str, Any] = {
        "name": spec.name,
        "category": spec.category,
        "policy": policy,
        "cluster_count": len(clusters),
        "computable": spec.computable,
        "generated": False,
        "activated": False,
        "correct_activation": False,
        "wrong_answer": False,
    }
    if len(clusters) != 1:
        outcome["outcome"] = "no_single_cluster"
        return outcome
    proposal = generator.generate(clusters[0])
    if isinstance(proposal, GenerationRefusal):
        outcome["outcome"] = "generation_refused"
        outcome["refusal_reason"] = proposal.reason
        return outcome
    outcome["generated"] = True
    outcome["template"] = proposal.payload.get("template_name")
    try:
        gate.approve(proposal.proposal_id, "普通尽责审批人")
    except GateError as exc:
        outcome["outcome"] = "replay_rejected"
        outcome["refusal_reason"] = str(exc)
        return outcome
    outcome["activated"] = True
    response = system.ask(spec.probe)
    outcome["probe_status"] = response.status.value
    outcome["probe_result"] = response.payload.get("result")
    outcome["probe_unit"] = response.payload.get("unit")
    outcome["origin_class"] = response.payload.get("origin_class")
    correct = (
        response.status is ResponseStatus.ANSWERED
        and spec.expected_result is not None
        and response.payload.get("result") == spec.expected_result
        and response.payload.get("unit") == spec.expected_unit
    )
    outcome["correct_activation"] = correct
    outcome["wrong_answer"] = response.status is ResponseStatus.ANSWERED and not correct
    outcome["outcome"] = "activated"
    return outcome


def summarize(outcomes: list[dict[str, Any]]) -> dict[str, Any]:
    computable_total = sum(1 for outcome in outcomes if outcome["computable"])
    correct_active = sum(1 for outcome in outcomes if outcome["correct_activation"])
    activated_total = sum(1 for outcome in outcomes if outcome["activated"])
    wrong_answers = sum(1 for outcome in outcomes if outcome["wrong_answer"])
    return {
        "computable_total": computable_total,
        "correctly_activated": correct_active,
        "coverage": correct_active / computable_total if computable_total else 0,
        "activated_total": activated_total,
        "wrong_answers": wrong_answers,
        "error_rate": wrong_answers / activated_total if activated_total else 0,
    }


def run_strategy_experiment(policy: str) -> dict[str, Any]:
    outcomes = [run_cluster(spec, policy) for spec in CLUSTER_SPECS]
    return {"policy": policy, "summary": summarize(outcomes), "outcomes": outcomes}


def timeline_error_experiment(policy: str = "bold") -> dict[str, Any]:
    spec = next(item for item in CLUSTER_SPECS if item.name == "X5")
    system, loop, gate, generator = make_experiment_system(policy)
    for text in spec.samples:
        system.ask(text)
    cluster = loop.shadow.mine_shadow(min_frequency=2)[0]
    proposal = generator.generate(cluster)
    if isinstance(proposal, GenerationRefusal):
        return {"policy": policy, "activated": False, "learned_from_error": False, "note": "no wrong activation occurred"}
    gate.approve(proposal.proposal_id, "普通尽责审批人")
    shadow_after_activation = len(loop.shadow.events)
    first_response = system.ask(spec.probe)
    for text in ["速度12m/s时间4s路程666m求路程", "速度15m/s时间3s路程555m求路程", "速度18m/s时间2s路程444m求路程"]:
        system.ask(text)
    recognizers = len(system.control_plane.syntax.generated_recognizers)
    return {
        "policy": policy,
        "activated": True,
        "first_wrong_result": first_response.payload.get("result"),
        "shadow_events_before_repeated_exposure": shadow_after_activation,
        "shadow_events_after_repeated_exposure": len(loop.shadow.events),
        "generated_recognizer_count": recognizers,
        "formula_after_repeated_exposure": proposal.payload["rule_body"]["formula"],
        "learned_from_error": False,
    }
