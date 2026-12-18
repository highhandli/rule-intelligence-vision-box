"""Automatic contradiction detection and answer-consistency falsification.

The sentinel never deletes or rewrites an answer.  It only moves reproducible
conflict evidence into the regression channel for review.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import time
from typing import Any

from .core import FailureRecord, Response, ResponseStatus
from .shape import ShapeAbstractor

_NUMBER = r"(-?\d+(?:\.\d+)?)"

# Directly checkable scalar quantity classes.  Units are compared only when
# identical; unregistered conversion is not treated as proof of equality or
# contradiction.
CONTRADICTION_QUANTITY_SPECS = {
    "velocity": {"labels": ("速度",), "units": ("m/s", "米每秒")},
    "time": {"labels": ("时间",), "units": ("s", "秒", "min", "分钟")},
    "distance": {"labels": ("路程", "距离"), "units": ("m", "米")},
    "work": {"labels": ("功",), "units": ("J", "焦耳")},
    "power": {"labels": ("功率",), "units": ("W", "瓦")},
    "mass": {"labels": ("质量",), "units": ("kg", "千克")},
    "acceleration": {"labels": ("加速度",), "units": ("m/s²", "米每二次方秒")},
    "net_force": {"labels": ("合力",), "units": ("N", "牛")},
    "force": {"labels": ("力",), "units": ("N", "牛")},
    "pressure_force": {"labels": ("压力",), "units": ("N", "牛")},
    "lever_arm": {"labels": ("力臂",), "units": ("m", "米")},
    "volume": {"labels": ("体积",), "units": ("m³", "立方米")},
    "area": {"labels": ("受力面积",), "units": ("m²", "平方米")},
    "voltage": {"labels": ("电压",), "units": ("V", "伏")},
    "current": {"labels": ("电流",), "units": ("A", "安培")},
    "resistance": {"labels": ("电阻",), "units": ("Ω", "欧姆")},
    "charge": {"labels": ("电荷量",), "units": ("C", "库仑")},
}

UNIT_ALIASES = {
    "秒": "s",
    "分钟": "min",
    "米": "m",
    "焦耳": "J",
    "瓦": "W",
    "千克": "kg",
    "米每秒": "m/s",
    "米每二次方秒": "m/s²",
    "牛": "N",
    "立方米": "m³",
    "平方米": "m²",
    "伏": "V",
    "安培": "A",
    "欧姆": "Ω",
    "库仑": "C",
}

REVISION_MARKERS = ("不是", "不对", "我是说", "改为", "改成", "修正为", "修订为")


def _norm_number(text: str) -> int | float:
    value = float(text)
    return int(value) if value.is_integer() else value


def _scalar_holder_key(text: str, label_start: int) -> str:
    begin = 0
    for mark in "，。；;：:？?！!\n\t":
        position = text.rfind(mark, 0, label_start)
        if position != -1:
            begin = max(begin, position + 1)
    segment = text[begin:label_start].strip()
    if re.search(r"\d", segment):
        return ""
    match = re.search(r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]{1,12}$", segment)
    return match.group(0) if match else ""


def detect_input_contradictions(text: str) -> list[dict[str, Any]]:
    """Detect direct repeated-scalar contradictions in one input.

    Coverage is intentionally narrow: the same labeled scalar repeated with
    different numeric values in the same unit.  Explicit correction language
    (for example “不是100，是150”) is treated as a revision, not a contradiction.
    """
    if any(marker in text for marker in REVISION_MARKERS):
        return []
    contradictions: list[dict[str, Any]] = []
    for quantity, spec in CONTRADICTION_QUANTITY_SPECS.items():
        unit_pattern = "|".join(re.escape(unit) for unit in sorted(spec["units"], key=len, reverse=True))
        occurrences: list[tuple[int | float, str, str, str]] = []
        for label in spec["labels"]:
            if label == "速度":
                label_pattern = r"(?<!加)速度"
            elif label == "加速度":
                label_pattern = r"(?<!重力)加速度"
            elif label == "力":
                label_pattern = r"(?<!合)(?<!压)(?<!重)力"
            else:
                label_pattern = re.escape(label)
            pattern = re.compile(rf"{label_pattern}(?:是|为|等于)?\s*{_NUMBER}\s*({unit_pattern})(?!²)")
            for match in pattern.finditer(text):
                unit = UNIT_ALIASES.get(match.group(2), match.group(2))
                occurrences.append((_norm_number(match.group(1)), unit, match.group(0), _scalar_holder_key(text, match.start())))
        by_unit: dict[str, set[int | float]] = {}
        examples: dict[str, list[str]] = {}
        holders: dict[str, set[str]] = {}
        for value, unit, raw, holder in occurrences:
            by_unit.setdefault(unit, set()).add(value)
            examples.setdefault(unit, []).append(raw)
            holders.setdefault(unit, set()).add(holder)
        for unit, values in by_unit.items():
            holder_values: dict[str, set[int | float]] = {}
            for value, occurrence_unit, _raw, holder in occurrences:
                if occurrence_unit == unit:
                    holder_values.setdefault(holder, set()).add(value)
            same_holder_conflict = any(len(holder_value_set) > 1 for holder_value_set in holder_values.values())
            if len(values) > 1 and same_holder_conflict:
                contradictions.append(
                    {
                        "kind": "duplicate_quantity_value",
                        "quantity": quantity,
                        "unit": unit,
                        "values": sorted(values),
                        "occurrences": examples[unit],
                    }
                )
    return contradictions


@dataclass(frozen=True)
class AnswerRecord:
    rule_id: str
    input_text: str
    result: int | float
    unit: str | None
    answer_text: str
    timestamp: float
    shape: str
    revision_recorded: bool = False


class ConsistencySentinel:
    """Detect repeat-observable answer inconsistencies without a human rebuttal."""

    def __init__(self, control_plane: Any, shadow: Any, abstractor: ShapeAbstractor | None = None) -> None:
        self.control_plane = control_plane
        self.shadow = shadow
        self.abstractor = abstractor or ShapeAbstractor()
        self.records: list[AnswerRecord] = []
        self._records_by_shape: dict[tuple[str, str, str | None], list[AnswerRecord]] = {}
        self.reported_keys: set[tuple[Any, ...]] = set()

    def _record_regression(self, kind: str, old: AnswerRecord, new: AnswerRecord, current_old_result: int | float | None = None) -> dict[str, Any] | None:
        key = (kind, old.rule_id, old.input_text, old.result, new.input_text, new.result, current_old_result)
        if key in self.reported_keys:
            return None
        self.reported_keys.add(key)
        current_line = "" if current_old_result is None else f"当前规则重放旧输入结果：{current_old_result}{old.unit or ''}\n"
        text = (
            f"自动证伪类型：{kind}\n"
            f"旧输入：{old.input_text}\n"
            f"旧答案：{old.result}{old.unit or ''}\n"
            f"新输入：{new.input_text}\n"
            f"新答案：{new.result}{new.unit or ''}\n"
            f"{current_line}"
            "说明：无人反驳；由一致性哨兵自动生成，待审不直接定罪"
        )
        event = self.shadow.record_failure(
            FailureRecord(
                subject=text,
                path=("answer_history", old.rule_id, kind),
                insertion_point="auto_consistency_sentinel",
                reason=f"{kind}; automatic internal regression report",
            ),
            text,
            channel="regression",
        )
        return {"kind": kind, "event": event, "old_input": old.input_text, "new_input": new.input_text}

    def _current_result(self, rule_id: str, input_text: str) -> tuple[int | float, str | None] | None:
        registration = self.control_plane.generated_rule_registry.get(rule_id)
        if registration is None:
            return None
        handler = registration["handler"]
        if getattr(handler, "disabled", False):
            return None
        response = handler(input_text, {})
        if response.status is not ResponseStatus.ANSWERED:
            return None
        return response.payload.get("result"), response.payload.get("unit")

    def inspect_answer(self, rule_id: str, input_text: str, response: Response, revision_recorded: bool = False) -> list[dict[str, Any]]:
        if response.status is not ResponseStatus.ANSWERED or "result" not in response.payload:
            return []
        registration = self.control_plane.generated_rule_registry.get(rule_id)
        if registration is None:
            return []
        new = AnswerRecord(
            rule_id=rule_id,
            input_text=input_text,
            result=response.payload["result"],
            unit=response.payload.get("unit"),
            answer_text=response.text,
            timestamp=time.time(),
            shape=self.abstractor.abstract(input_text),
            revision_recorded=revision_recorded,
        )
        reports: list[dict[str, Any]] = []
        rule_revision_recorded = bool(registration.get("revision_receipts"))
        shape_key = (rule_id, new.shape, new.unit)
        for old in list(self._records_by_shape.get(shape_key, ())):
            if old.input_text == new.input_text:
                if (
                    old.result != new.result
                    and not revision_recorded
                    and not old.revision_recorded
                    and not rule_revision_recorded
                ):
                    report = self._record_regression("same_question_inconsistent_answer", old, new)
                    if report is not None:
                        reports.append(report)
                continue
            current = self._current_result(rule_id, old.input_text)
            if current is not None and current[0] != old.result:
                report = self._record_regression("cross_answer_conflict", old, new, current_old_result=current[0])
                if report is not None:
                    reports.append(report)
        self.records.append(new)
        self._records_by_shape.setdefault(shape_key, []).append(new)
        return reports
