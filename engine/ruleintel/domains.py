"""Small committed-domain implementations used by the integrated system.

They are deliberately narrow.  Narrowness is not hidden: outside these
boundaries the correct answer is not_applicable or no_evidence, never a
confident fabrication.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from .core import Evidence, Provenance, Response, ResponseStatus, SlotBinding, Span, missing_list
from .relations import RelationSolver


_NUMBER = r"(-?\d+(?:\.\d+)?)"


def _norm_number(text: str) -> float:
    value = float(text)
    if value.is_integer():
        return int(value)
    return value


@dataclass(frozen=True)
class QuantityRelation:
    relation_id: str
    slots: tuple[str, str, str]
    units: dict[str, str]

    def solve(self, bindings: dict[str, SlotBinding]) -> tuple[str, float, str] | None:
        present = {k for k, v in bindings.items() if v.value is not None}
        a = "mass" in present
        b = "acceleration" in present
        f = "force" in present
        if a and b:
            return ("force", float(bindings["mass"].value) * float(bindings["acceleration"].value), "mass*acceleration")
        if a and f:
            if float(bindings["acceleration" if False else "mass"].value) == 0:
                return None
            return ("acceleration", float(bindings["force"].value) / float(bindings["mass"].value), "force/mass")
        if b and f:
            if float(bindings["acceleration"].value) == 0:
                return None
            return ("mass", float(bindings["force"].value) / float(bindings["acceleration"].value), "force/acceleration")
        return None


class PhysicsSolver:
    """Committed ternary-relation facade.

    The old public name is retained for compatibility, but the implementation
    is now the frozen seed relation library rather than a one-off F=ma branch.
    """

    relation = QuantityRelation(
        relation_id="physics.force.v1",
        slots=("mass", "acceleration", "force"),
        units={"mass": "kg", "acceleration": "m/s²", "force": "N"},
    )

    labels = {"mass": "质量", "acceleration": "加速度", "force": "合力"}

    def __init__(self, enable_seed_relations: bool = True) -> None:
        self.enable_seed_relations = enable_seed_relations
        self.relation_solver = RelationSolver()

    def parse(self, text: str, turn: int = 0) -> dict[str, SlotBinding]:
        return self.relation_solver.parse(text, turn=turn)

    def wants_force_relation(self, text: str) -> bool:
        bindings = self.parse(text)
        return self.relation_solver.detect_target(text, bindings) == "net_force"

    def wants_relation(self, text: str) -> bool:
        if not self.enable_seed_relations:
            return False
        return self.relation_solver.wants_relation(text)

    def handle(self, text: str, context: dict | None = None) -> Response:
        context = context or {}
        turn = int(context.get("turn", 0))
        inherited: dict[str, SlotBinding] = context.get("physics_bindings", {})
        if not self.enable_seed_relations:
            return Response(ResponseStatus.NOT_APPLICABLE, reason="seed quantity relations disabled", domain="physics")
        if not self.wants_relation(text) and not inherited:
            return Response(ResponseStatus.NOT_APPLICABLE, reason="不是已登记三槽数量关系域", domain="physics")

        bindings = dict(inherited)
        bindings.update(self.parse(text, turn=turn))
        target = self.relation_solver.detect_target(text, bindings)
        if target == "net_force" and "velocity" in bindings and re.search(r"(?<!加)速度", text):
            return Response(
                ResponseStatus.NO_EVIDENCE,
                text="已知量含速度；未登记速度参与合力关系的证据，拒算",
                reason="distractor velocity present",
                domain="physics",
                evidence=Evidence(rule_id="dynamics.force", bindings=bindings, strength="committed"),
            )
        response = self.relation_solver.solve(
            text,
            bindings,
            turn=turn,
            target_override=context.get("physics_target"),
            relation_override=context.get("physics_relation_id"),
        )
        response_bindings = response.payload.get("bindings") if response.payload else None
        if response.evidence.bindings.get("net_force") is not None and "force" not in response.evidence.bindings:
            response.evidence.bindings["force"] = response.evidence.bindings["net_force"]
        if response_bindings and response_bindings.get("net_force") is not None and "force" not in response_bindings:
            response_bindings["force"] = response_bindings["net_force"]
        return response


class GreenhouseService:
    """A simulated greenhouse telemetry service.

    Every answer says "模拟" because that qualifier is part of the evidence,
    not decorative wording.
    """

    def __init__(self) -> None:
        self.humidity = {"1": 58, "2": 67, "3": 73}
        self.temperature = {"1": 29, "2": 31, "3": 33}

    @staticmethod
    def greenhouse_id(text: str, aliases: dict[str, str] | None = None) -> tuple[str | None, str | None]:
        aliases = aliases or {}
        for alias, target in aliases.items():
            if alias in text:
                return target, alias
        m = re.search(r"([一二三四五六七八九十0-9]+)\s*(?:号)?\s*(?:大棚|棚)", text)
        if not m:
            return None, None
        raw = m.group(1)
        digits = {"一": "1", "二": "2", "两": "2", "三": "3", "四": "4", "五": "5", "六": "6", "七": "7", "八": "8", "九": "9", "十": "10"}
        return digits.get(raw, raw), None

    def handle(self, text: str, context: dict | None = None) -> Response:
        context = context or {}
        aliases = context.get("aliases", {})
        gid, alias_used = self.greenhouse_id(text, aliases)
        if gid is None and context.get("prebound_greenhouse") is not None:
            gid = str(context["prebound_greenhouse"])
        metric = None
        if "湿度" in text or "多湿" in text:
            metric = "humidity"
        elif "温度" in text or "气温" in text:
            metric = "temperature"
        if metric is None:
            metric = context.get("prebound_metric")
        if metric is None and gid is None:
            return Response(ResponseStatus.NOT_APPLICABLE, reason="不是大棚指标查询", domain="greenhouse")
        if gid is None:
            return Response(
                ResponseStatus.NEED_INPUT,
                text="请补充棚号",
                missing=["棚号"],
                domain="greenhouse",
                payload={"missing_slots": ["greenhouse"], "metric": metric},
            )
        if metric is None:
            return Response(
                ResponseStatus.NEED_INPUT,
                text="请补充要查的指标",
                missing=["指标（湿度/温度）"],
                domain="greenhouse",
                payload={"missing_slots": ["metric"], "greenhouse": gid},
            )
        table = self.humidity if metric == "humidity" else self.temperature
        unit = "%" if metric == "humidity" else "℃"
        label = "湿度" if metric == "humidity" else "温度"
        if gid not in table:
            return Response(ResponseStatus.NO_EVIDENCE, text=f"{gid}号大棚{label}未知", reason="no telemetry evidence", domain="greenhouse")
        value = table[gid]
        evidence_note = "simulated telemetry table"
        lineage = f"（模拟{label}表）"
        alias_note = f"；别名「{alias_used}」={gid}号棚" if alias_used else ""
        return Response(
            ResponseStatus.ANSWERED,
            text=f"{gid}号大棚模拟{label}为{value}{unit}{alias_note}",
            domain="greenhouse",
            payload={"greenhouse": gid, "metric": metric, "value": value, "unit": unit, "simulated": True, "alias_used": alias_used},
            evidence=Evidence(rule_id=f"greenhouse.{metric}.simulated.v1", strength="simulated", steps=[evidence_note + lineage]),
        )


def looks_like_physics_continuation(text: str) -> dict[str, SlotBinding]:
    solver = PhysicsSolver()
    return solver.parse(text)
