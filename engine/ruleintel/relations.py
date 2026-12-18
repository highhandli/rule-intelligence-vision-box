"""Seed ternary quantity relations and Chinese slot extraction.

These relations are committed seed knowledge, not generated candidates.  The
solver is deliberately algebraic and narrow: it solves only registered
three-slot product relations, reports missing slots honestly, and refuses
division by zero or ambiguous input rather than inventing a formula.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from .core import Evidence, Provenance, Response, ResponseStatus, SlotBinding, Span

_NUMBER = r"(?<!\d)(-?\d+(?:\.\d+)?)(?!\d)"


def _norm_number(text: str) -> int | float:
    value = float(text)
    return int(value) if value.is_integer() else value


def _fmt(value: int | float) -> int | float:
    return int(value) if float(value).is_integer() else value


@dataclass(frozen=True)
class QuantitySpec:
    key: str
    label: str
    unit: str
    patterns: tuple[str, ...]


# Pattern order is significant only within one quantity.  Extraction chooses
# the rightmost mention, which is the general revision rule used by the corpus:
# an explicit later correction supersedes the earlier mention of the same slot.
QUANTITY_SPECS: tuple[QuantitySpec, ...] = (
    QuantitySpec("mass", "质量", "kg", (
        rf"质量(?:是|为|等于)?\s*{_NUMBER}\s*(?:kg|千克)",
        rf"{_NUMBER}\s*(?:kg|千克)(?!/m³|/立方米)",
    )),
    QuantitySpec("gravity_acceleration", "重力加速度", "m/s²", (
        rf"重力加速度(?:是|为|等于)?\s*{_NUMBER}\s*(?:m/s²|m/s\^2|米每二次方秒)?",
    )),
    QuantitySpec("acceleration", "加速度", "m/s²", (
        rf"(?<!重力)加速度(?:是|为|等于)?\s*{_NUMBER}\s*(?:m/s²|m/s\^2|米每二次方秒)",
        rf"(?<!重力加速度){_NUMBER}\s*(?:m/s²|m/s\^2|米每二次方秒)",
    )),
    QuantitySpec("velocity", "速度", "m/s", (
        rf"(?<!加)速度(?:是|为|等于)?\s*{_NUMBER}\s*(?:m/s(?!²)|米每秒)",
        rf"{_NUMBER}\s*(?:m/s(?!²)|米每秒)",
    )),
    QuantitySpec("time", "时间", "s", (
        rf"时间(?:是|为|等于)?\s*{_NUMBER}\s*(?:s|秒)",
        rf"{_NUMBER}\s*(?:s|秒)",
    )),
    QuantitySpec("distance", "路程", "m", (
        rf"路程(?:是|为|等于)?\s*{_NUMBER}\s*(?:m|米)(?!²|³)",
        rf"走了\s*{_NUMBER}\s*(?:m|米)(?!²|³)",
        rf"运动\s*{_NUMBER}\s*(?:m|米)(?!²|³)",
    )),
    QuantitySpec("work_distance", "距离", "m", (
        rf"距离(?:是|为|等于)?\s*{_NUMBER}\s*(?:m|米)(?!²|³)",
        rf"推\s*{_NUMBER}\s*(?:m|米)(?!²|³)",
        rf"作用\s*{_NUMBER}\s*(?:m|米)(?!²|³)",
    )),
    QuantitySpec("net_force", "合力", "N", (
        rf"合力(?:是|为|等于)?\s*{_NUMBER}\s*(?:N|牛)(?!·)",
    )),
    QuantitySpec("pressure_force", "压力", "N", (
        rf"压力(?:是|为|等于)?\s*{_NUMBER}\s*(?:N|牛)(?!·)",
        rf"{_NUMBER}\s*牛(?=压)",
    )),
    QuantitySpec("weight", "重力", "N", (
        rf"(?<!重力加速度)重力(?:是|为|等于)?\s*{_NUMBER}\s*(?:N|牛)(?!·)",
    )),
    QuantitySpec("force", "力", "N", (
        rf"(?<!合)(?<!压)(?<!重)力(?:是|为|等于)?\s*{_NUMBER}\s*(?:N|牛)(?!·)",
        rf"(?<!合力)(?<!压力)(?<!重力){_NUMBER}\s*(?:N|牛)(?!·)",
    )),
    QuantitySpec("work", "功", "J", (
        rf"(?<!做)功(?:是|为|等于)?\s*{_NUMBER}\s*(?:J|焦耳)",
        rf"{_NUMBER}\s*(?:J|焦耳)",
    )),
    QuantitySpec("mechanical_power", "功率", "W", (
        rf"(?<!电)功率(?:是|为|等于)?\s*{_NUMBER}\s*(?:W|瓦)",
    )),
    QuantitySpec("electric_power", "电功率", "W", (
        rf"电功率(?:是|为|等于)?\s*{_NUMBER}\s*(?:W|瓦)",
    )),
    QuantitySpec("density", "密度", "kg/m³", (
        rf"密度(?:是|为|等于)?\s*{_NUMBER}\s*(?:kg/m³|千克每立方米)",
    )),
    QuantitySpec("volume", "体积", "m³", (
        rf"体积(?:是|为|等于)?\s*{_NUMBER}\s*(?:m³|立方米)",
        rf"{_NUMBER}\s*(?:m³|立方米)",
    )),
    QuantitySpec("pressure", "压强", "Pa", (
        rf"压强(?:是|为|等于)?\s*{_NUMBER}\s*(?:Pa|帕|帕斯卡)",
    )),
    QuantitySpec("area", "受力面积", "m²", (
        rf"受力面积(?:是|为|等于)?\s*{_NUMBER}\s*(?:m²|平方米)",
        rf"{_NUMBER}\s*(?:m²|平方米)",
    )),
    QuantitySpec("voltage", "电压", "V", (
        rf"电压(?:是|为|等于)?\s*{_NUMBER}\s*(?:V|伏)",
        rf"{_NUMBER}\s*(?:V|伏)",
    )),
    QuantitySpec("current", "电流", "A", (
        rf"电流(?:是|为|等于)?\s*{_NUMBER}\s*(?:A|安培)",
        rf"{_NUMBER}\s*(?:A|安培)",
    )),
    QuantitySpec("resistance", "电阻", "Ω", (
        rf"电阻(?:是|为|等于)?\s*{_NUMBER}\s*(?:Ω|欧姆)",
        rf"{_NUMBER}\s*(?:Ω|欧姆)",
    )),
    QuantitySpec("charge", "电荷量", "C", (
        rf"电荷量(?:是|为|等于)?\s*{_NUMBER}\s*(?:C|库仑)",
        rf"{_NUMBER}\s*(?:C|库仑)",
    )),
    QuantitySpec("torque", "力矩", "N·m", (
        rf"力矩(?:是|为|等于)?\s*{_NUMBER}\s*(?:N·m|牛·米|牛米)",
    )),
    QuantitySpec("lever_arm", "力臂", "m", (
        rf"力臂(?:是|为|等于)?\s*{_NUMBER}\s*(?:m|米)(?!²|³)",
        rf"{_NUMBER}\s*米(?=力臂)",
        rf"{_NUMBER}\s*m(?=力臂)",
    )),
)

QUANTITY_BY_KEY = {spec.key: spec for spec in QUANTITY_SPECS}


@dataclass(frozen=True)
class RelationSpec:
    canonical_id: str
    product_slot: str
    factor_slots: tuple[str, str]
    aliases: dict[str, tuple[str, ...]]

    @property
    def slots(self) -> tuple[str, str, str]:
        return (self.product_slot, self.factor_slots[0], self.factor_slots[1])


# Every row is a frozen seed relation.  Inverse rows share the same equation by
# design; the canonical id selected for evidence follows the requested target.
RELATION_SPECS: tuple[RelationSpec, ...] = (
    RelationSpec("kinematics.speed", "distance", ("velocity", "time"), {}),
    RelationSpec("kinematics.distance", "distance", ("velocity", "time"), {}),
    RelationSpec("dynamics.force", "net_force", ("mass", "acceleration"), {"net_force": ("force",)}),
    RelationSpec("dynamics.acceleration", "net_force", ("mass", "acceleration"), {"net_force": ("force",)}),
    RelationSpec("mechanics.work", "work", ("force", "work_distance"), {}),
    RelationSpec("mechanics.power", "work", ("mechanical_power", "time"), {}),
    RelationSpec("density", "mass", ("density", "volume"), {}),
    RelationSpec("pressure", "pressure_force", ("pressure", "area"), {"pressure_force": ("force",)}),
    RelationSpec("circuits.voltage", "voltage", ("current", "resistance"), {}),
    RelationSpec("circuits.power", "electric_power", ("voltage", "current"), {}),
    RelationSpec("circuits.current", "charge", ("current", "time"), {}),
    RelationSpec("mechanics.torque", "torque", ("force", "lever_arm"), {}),
    RelationSpec("gravity.weight", "weight", ("mass", "gravity_acceleration"), {}),
)

TARGET_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("electric_power", (r"电功率",)),
    ("gravity_acceleration", (r"求重力加速度", r"重力加速度是多少", r"重力加速度多大")),
    ("weight", (r"求重力(?!加速度)", r"重力是多少", r"重力多大", r"的重力(?!加速度)")),
    ("net_force", (r"求合力", r"合力是多少", r"合力多大", r"所受合力", r"合力$")),
    ("pressure_force", (r"求压力", r"压力是多少", r"压力多大")),
    ("mechanical_power", (r"求(?<!电)功率", r"(?<!电)功率是多少", r"(?<!电)功率多大", r"的(?<!电)功率", r"(?<!电)功率$")),
    ("acceleration", (r"求(?<!重力)加速度", r"(?<!重力)加速度是多少", r"(?<!重力)加速度多大", r"(?<!重力)加速度$")),
    ("velocity", (r"求(?<!加)速度", r"(?<!加)速度是多少", r"(?<!加)速度多大", r"(?<!加)速度大小")),
    ("distance", (r"求路程", r"路程是多少", r"路程多大", r"能走多远", r"的路程")),
    ("work", (r"求功", r"做功多少", r"做功是多少", r"功$")),
    ("mechanical_power", (r"(?<!电)功率$",)),
    ("density", (r"求密度", r"密度是多少", r"密度多大", r"密度$")),
    ("pressure", (r"求压强", r"压强是多少", r"压强多大", r"压强$")),
    ("voltage", (r"求电压", r"电压是多少", r"电压多大", r"的电压", r"电压$")),
    ("current", (r"求电流", r"电流是多少", r"电流多大", r"电流$")),
    ("resistance", (r"求电阻", r"电阻是多少", r"电阻多大")),
    ("charge", (r"求电荷量", r"电荷量是多少", r"电荷量多大")),
    ("torque", (r"求力矩", r"力矩是多少", r"力矩多大", r"力矩$")),
    ("lever_arm", (r"求力臂", r"力臂是多少", r"力臂多大")),
    ("work_distance", (r"求距离", r"距离是多少", r"距离多大")),
    ("mass", (r"求质量", r"质量是多少", r"质量多大")),
    ("time", (r"求时间", r"时间是多少", r"时间多长")),
    ("force", (r"求(?<!合)(?<!压)(?<!重)力(?!矩)", r"(?<!合)(?<!压)(?<!重)力是多少(?!矩)", r"(?<!合)(?<!压)(?<!重)力多大(?!矩)")),
    ("volume", (r"求体积", r"体积是多少", r"体积多大")),
    ("area", (r"求受力面积", r"受力面积是多少", r"受力面积多大")),
    ("pressure", (r"求压强",)),
)


class RelationSolver:
    """Committed seed-relation solver."""

    def parse(self, text: str, turn: int = 0) -> dict[str, SlotBinding]:
        bindings: dict[str, SlotBinding] = {}
        for spec in QUANTITY_SPECS:
            matches: list[re.Match[str]] = []
            for pattern in spec.patterns:
                matches.extend(re.finditer(pattern, text))
            if not matches:
                continue
            match = max(matches, key=lambda item: item.start())
            value_text = match.group(1)
            bindings[spec.key] = SlotBinding(
                name=spec.key,
                value=_norm_number(value_text),
                unit=spec.unit,
                provenance=Provenance("input", span=Span(turn, match.start(), match.end(), match.group(0))),
            )
        return bindings

    @staticmethod
    def detect_target(text: str, bindings: dict[str, SlotBinding]) -> str | None:
        best: tuple[int, int, str] | None = None
        for priority, (key, patterns) in enumerate(TARGET_PATTERNS):
            if key in bindings:
                continue
            for pattern in patterns:
                for match in re.finditer(pattern, text):
                    candidate = (match.start(), -priority, key)
                    if best is None or candidate > best:
                        best = candidate
        return None if best is None else best[2]

    @staticmethod
    def _effective_bindings(spec: RelationSpec, bindings: dict[str, SlotBinding]) -> dict[str, SlotBinding]:
        effective: dict[str, SlotBinding] = {}
        for slot in spec.slots:
            binding = bindings.get(slot)
            if binding is None:
                for alias in spec.aliases.get(slot, ()):
                    if alias in bindings:
                        source = bindings[alias]
                        binding = SlotBinding(slot, source.value, source.unit, source.provenance)
                        break
            if binding is not None:
                effective[slot] = binding
        return effective

    def _candidate_specs(self, target: str, bindings: dict[str, SlotBinding]) -> list[tuple[RelationSpec, dict[str, SlotBinding], int]]:
        candidates: list[tuple[RelationSpec, dict[str, SlotBinding], int]] = []
        for spec in RELATION_SPECS:
            if target not in spec.slots:
                continue
            effective = self._effective_bindings(spec, bindings)
            score = sum(1 for slot in spec.slots if slot != target and slot in effective)
            candidates.append((spec, effective, score))
        candidates.sort(key=lambda item: (-item[2], RELATION_SPECS.index(item[0])))
        return candidates

    @staticmethod
    def _direction(spec: RelationSpec, target: str) -> tuple[tuple[str, ...], str]:
        if target == spec.product_slot:
            return spec.factor_slots, "product"
        other_factor = spec.factor_slots[1] if target == spec.factor_slots[0] else spec.factor_slots[0]
        return (spec.product_slot, other_factor), "division"

    def solve(
        self,
        text: str,
        bindings: dict[str, SlotBinding] | None = None,
        turn: int = 0,
        target_override: str | None = None,
        relation_override: str | None = None,
    ) -> Response:
        bindings = dict(bindings or self.parse(text, turn=turn))
        target = target_override or self.detect_target(text, bindings)
        legacy_continuation = False
        if target is None and bindings:
            # Legacy F=ma continuation: a bare slot completion inherits the
            # original pending target rather than opening a new topic.
            target = "net_force"
            legacy_continuation = True
        if target is None:
            return Response(ResponseStatus.NOT_APPLICABLE, reason="no registered quantity-relation target", domain="physics")

        candidates = self._candidate_specs(target, bindings)
        if relation_override is not None:
            candidates = [candidate for candidate in candidates if candidate[0].canonical_id == relation_override]
        if not candidates:
            return Response(ResponseStatus.NOT_APPLICABLE, reason=f"no seed relation contains target {target}", domain="physics")
        spec, effective, score = candidates[0]
        required, direction = self._direction(spec, target)
        missing_slots = [slot for slot in required if slot not in effective]
        if missing_slots:
            labels = [f"{QUANTITY_BY_KEY[slot].label}（{QUANTITY_BY_KEY[slot].unit}）" for slot in missing_slots[:1]]
            return Response(
                ResponseStatus.NEED_INPUT,
                text=f"求{QUANTITY_BY_KEY[target].label}还需要补充已知量",
                missing=labels,
                domain="physics",
                payload={"missing_slots": missing_slots[:1], "bindings": effective, "relation_id": spec.canonical_id, "target_slot": target},
                evidence=Evidence(rule_id=spec.canonical_id, bindings=effective),
            )

        values = {slot: float(effective[slot].value) for slot in required}
        if direction == "product":
            value = values[required[0]] * values[required[1]]
            formula = f"{required[0]}*{required[1]}"
        else:
            product_slot, other_factor = required
            divisor = values[other_factor]
            if divisor == 0:
                return Response(
                    ResponseStatus.NO_EVIDENCE,
                    text="除数为零，拒算",
                    reason="division by zero",
                    domain="physics",
                    evidence=Evidence(rule_id=spec.canonical_id, bindings=effective),
                )
            value = values[product_slot] / divisor
            formula = f"{product_slot}/{other_factor}"

        result = _fmt(value)
        target_spec = QUANTITY_BY_KEY[target]
        derived = SlotBinding(
            name=target,
            value=result,
            unit=target_spec.unit,
            provenance=Provenance("derived", rule_id=spec.canonical_id, parents=tuple(sorted(effective)), note=formula),
        )
        all_bindings = dict(effective)
        all_bindings[target] = derived
        return Response(
            ResponseStatus.ANSWERED,
            text=f"{target_spec.label}={result}{target_spec.unit}（{formula}）",
            domain="physics",
            payload={
                "result": result,
                "unit": target_spec.unit,
                "solved_slot": target,
                "formula": formula,
                "relation_id": spec.canonical_id,
                "bindings": all_bindings,
                "legacy_continuation": legacy_continuation,
            },
            evidence=Evidence(
                rule_id=spec.canonical_id,
                rule_version="seed",
                bindings=all_bindings,
                steps=["bind slots", "select relation by target and slot overlap", f"compute {formula}", "attach derived provenance"],
            ),
        )

    def wants_relation(self, text: str) -> bool:
        bindings = self.parse(text)
        return self.detect_target(text, bindings) is not None

    def relation_catalog(self) -> list[dict[str, Any]]:
        return [
            {
                "canonical_id": spec.canonical_id,
                "slots": {
                    slot: {"label": QUANTITY_BY_KEY[slot].label, "unit": QUANTITY_BY_KEY[slot].unit}
                    for slot in spec.slots
                },
                "product_slot": spec.product_slot,
                "factor_slots": list(spec.factor_slots),
            }
            for spec in RELATION_SPECS
        ]
