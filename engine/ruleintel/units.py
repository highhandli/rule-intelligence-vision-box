"""Auditable unit ontology and conversion provenance (r17).

The module separates three questions: what dimension a unit has, what conversion
rate was used, and where that rate came from.  Text-local declarations outrank
the built-in table for the declared unit pair; conflicts are disclosed rather
than hidden.  No conversion is applied without a source.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import re
from typing import Any

N = r"(?<!\d)(-?\d+(?:\.\d+)?)(?!\d)"

@dataclass(frozen=True)
class UnitDefinition:
    key: str
    dimension: str
    canonical_unit: str
    factor_to_canonical: float
    source: str = "builtin_unit_library"

@dataclass(frozen=True)
class TextConversion:
    left_value: float
    left_unit: str
    right_value: float
    right_unit: str
    start: int
    end: int
    surface: str
    evidence: str = "text_stated_conversion"

@dataclass(frozen=True)
class ConversionStep:
    source_unit: str
    target_unit: str
    rate: float
    source: str
    dimension: str
    conflicts_with_builtin: bool = False

# factor_to_canonical uses SI-like canonical units: m, kg, l, s, yuan, person, 1.
_BUILTIN_ROWS = (
    ("毫米", "length", "米", 0.001), ("厘米", "length", "米", 0.01), ("米", "length", "米", 1.0), ("千米", "length", "米", 1000.0),
    ("mm", "length", "米", 0.001), ("cm", "length", "米", 0.01), ("m", "length", "米", 1.0), ("km", "length", "米", 1000.0),
    ("克", "mass", "kg", 0.001), ("g", "mass", "kg", 0.001), ("kg", "mass", "kg", 1.0), ("千克", "mass", "kg", 1.0), ("公斤", "mass", "kg", 1.0), ("t", "mass", "kg", 1000.0), ("吨", "mass", "kg", 1000.0),
    ("毫升", "volume", "升", 0.001), ("ml", "volume", "升", 0.001), ("升", "volume", "升", 1.0), ("l", "volume", "升", 1.0),
    ("秒", "time", "秒", 1.0), ("s", "time", "秒", 1.0), ("分钟", "time", "秒", 60.0), ("min", "time", "秒", 60.0), ("小时", "time", "秒", 3600.0), ("h", "time", "秒", 3600.0),
    ("米每秒", "speed", "米每秒", 1.0), ("m/s", "speed", "米每秒", 1.0), ("千米每小时", "speed", "米每秒", 1.0 / 3.6), ("公里每小时", "speed", "米每秒", 1.0 / 3.6), ("km/h", "speed", "米每秒", 1.0 / 3.6),
    ("元", "currency", "yuan", 1.0), ("yuan", "currency", "yuan", 1.0), ("角", "currency", "yuan", 0.1), ("分", "currency", "yuan", 0.01),
)
UNIT_DEFINITIONS = {row[0]: UnitDefinition(*row) for row in _BUILTIN_ROWS}
UNIT_ALIASES = {"公斤": "kg", "千克": "kg", "吨": "t", "人": "person", "个人": "person", "元": "yuan", "度": "degree", "%": "percent", "折": "zhe"}
# Parser-facing unit list.  Longest-first matching is handled by the caller.
PARSER_UNITS = tuple(sorted(set(UNIT_DEFINITIONS) | {"yuan", "degree", "percent", "zhe", "person", "次", "个", "件", "台", "只", "条", "本", "张", "杯", "瓶", "箱", "袋", "岁", "天", "周", "月", "年", "辆", "头", "支", "颗", "粒", "名", "位", "家", "户", "层", "间", "页", "行", "字"}, key=len, reverse=True))

def canonical_unit_key(unit: str) -> str:
    return UNIT_ALIASES.get(unit, unit)

def definition(unit: str) -> UnitDefinition | None:
    return UNIT_DEFINITIONS.get(canonical_unit_key(unit))

def _number(text: str) -> float:
    value = float(text)
    return int(value) if value.is_integer() else value

@lru_cache(maxsize=256)
def extract_text_conversions(text: str, units: tuple[str, ...] = PARSER_UNITS) -> tuple[TextConversion, ...]:
    unit_pattern = "|".join(re.escape(u) for u in sorted(units, key=len, reverse=True))
    patterns = (
        re.compile(rf"{N}\s*({unit_pattern})\s*(?:等于|是|为|=|＝)\s*{N}\s*({unit_pattern})"),
    )
    rows = []
    for pattern in patterns:
        for match in pattern.finditer(text):
            rows.append(TextConversion(float(match.group(1)), canonical_unit_key(match.group(2)), float(match.group(3)), canonical_unit_key(match.group(4)), match.start(), match.end(), match.group(0)))
    return tuple(rows)

class UnitConversionResolver:
    """Resolve conversions with explicit source priority.

    Policy: a text-stated direct pair is task-local and outranks builtin data;
    builtin data is used only when no text direct pair applies.  Conflicts are
    disclosed in the conversion step.  Unknown pairs remain unresolved.
    """

    def __init__(self, text: str = ""):
        self.text_conversions = extract_text_conversions(text) if text else ()

    def _text_rate_rows(self, source: str, target: str) -> list[tuple[TextConversion, float]]:
        source = canonical_unit_key(source); target = canonical_unit_key(target)
        rows = []
        for row in self.text_conversions:
            direct = row.left_unit == source and row.right_unit == target
            inverse = row.left_unit == target and row.right_unit == source
            if direct:
                rows.append((row, row.right_value / row.left_value))
            elif inverse:
                rows.append((row, row.left_value / row.right_value))
        return rows

    def _text_pair_conflicted(self, source: str, target: str) -> bool:
        rates = [rate for _row, rate in self._text_rate_rows(source, target)]
        return any(abs(left - right) > 1e-9 for left in rates for right in rates)

    def _text_step(self, source: str, target: str) -> ConversionStep | None:
        source = canonical_unit_key(source); target = canonical_unit_key(target)
        if self._text_pair_conflicted(source, target):
            return None
        for row, rate in self._text_rate_rows(source, target):
            bd = definition(source); bt = definition(target)
            if bd and bt and bd.dimension != bt.dimension:
                continue
            conflict = bool(bd and bt and bd.dimension == bt.dimension and abs((bd.factor_to_canonical / bt.factor_to_canonical) - rate) > 1e-9)
            dimension = (bd.dimension if bd and bt and bd.dimension == bt.dimension else (bd.dimension if bd and not bt else (bt.dimension if bt and not bd else "text_declared")))
            return ConversionStep(source, target, rate, "text_stated_conversion", dimension, conflict)
        return None

    def step(self, source: str, target: str) -> ConversionStep | None:
        source = canonical_unit_key(source); target = canonical_unit_key(target)
        if source == target:
            dim = definition(source)
            return ConversionStep(source, target, 1.0, "same_unit_no_conversion", dim.dimension if dim else "unknown_or_dimensionless", False)
        if self._text_pair_conflicted(source, target):
            return None
        text_step = self._text_step(source, target)
        if text_step: return text_step
        sd = definition(source); td = definition(target)
        if sd and td and sd.dimension == td.dimension and sd.canonical_unit == td.canonical_unit:
            return ConversionStep(source, target, sd.factor_to_canonical / td.factor_to_canonical, "builtin_unit_library", sd.dimension, False)
        return None

    def dimension(self, unit: str) -> str:
        row = definition(unit)
        if row: return row.dimension
        for conv in self.text_conversions:
            if canonical_unit_key(unit) in {conv.left_unit, conv.right_unit}: return "text_declared"
        return "unknown_or_dimensionless"

    def compatible(self, left: str, right: str) -> bool:
        return self.step(left, right) is not None

    def normalize(self, value: float, source: str, target: str) -> tuple[float, ConversionStep] | None:
        step = self.step(source, target)
        return None if step is None else (value * step.rate, step)

    def canonical_target(self, units: list[str]) -> tuple[str, str] | None:
        defs = [definition(u) for u in units]
        dims = {d.dimension for d in defs if d}
        if len(dims) == 1 and len(defs) == len(units):
            dimension = dims.pop()
            canonical = next(d.canonical_unit for d in defs if d and d.dimension == dimension)
            return canonical, dimension
        if len({canonical_unit_key(u) for u in units}) == 1:
            key = canonical_unit_key(units[0]); d = definition(key)
            return key, d.dimension if d else "unknown_or_dimensionless"
        # Text-declared custom units have no physical canonical base.  Use the
        # deterministic first operand unit, disclosed as such by the caller.
        if len(units) >= 2 and self.compatible(units[0], units[1]): return canonical_unit_key(units[0]), "text_declared"
        return None

    def audit_rows(self) -> list[dict[str, Any]]:
        rows = []
        for row in self.text_conversions:
            data = row.__dict__.copy()
            left = definition(row.left_unit); right = definition(row.right_unit)
            if left and right and left.dimension != right.dimension:
                data["resolution_status"] = "rejected_cross_dimension_builtin_units"
                data["rejection_reason"] = f"builtin dimensions differ: {left.dimension} vs {right.dimension}"
            elif self._text_pair_conflicted(row.left_unit, row.right_unit):
                data["resolution_status"] = "rejected_conflicting_text_declarations"
                data["rejection_reason"] = "multiple text-stated rates for the same unit pair disagree"
            else:
                data["resolution_status"] = "usable_text_stated_direct_conversion"
            rows.append(data)
        return rows
