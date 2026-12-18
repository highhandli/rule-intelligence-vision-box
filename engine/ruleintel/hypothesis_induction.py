"""Oracle-selected hypothesis-space induction (r10).

The machine enumerates a bounded arithmetic hypothesis space. It never marks
one hypothesis as correct before oracle selection; unselected hypotheses remain
as audit-negative evidence.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import copy
import hashlib
import itertools
import re
import time
from typing import Any, Callable

from .control_plane import ControlPlane, SyntaxAnalysis
from .core import Evidence, Provenance, Response, ResponseStatus, SlotBinding, Span
from .learning import CrystallizationGate, NegativeWitness, Proposal, ProposalOrigin, ProposalStatus, ReplayCase, ShadowEvent
from .premise_gate import enforce_premise_gate
from .semantic_orientation import CompositionalPolarityResolver
from .units import PARSER_UNITS, UnitConversionResolver, canonical_unit_key, definition as unit_definition, extract_text_conversions
from .tree import generated_rule_parent_path, tree_path_text

N = r"(?<!\d)(-?\d+(?:\.\d+)?)(?!\d)"
UNIT_ALIASES = {
    "千克": "kg", "公斤": "kg", "吨": "t", "人": "person", "个人": "person",
    "元": "yuan", "度": "degree", "%": "percent", "折": "zhe",
}
UNITS = (
    "米每二次方秒", "米每秒", "平方米", "立方米", "千克", "公斤", "个人", "分钟",
    "折", "元", "度", "人", "吨", "克", "升", "次", "个", "件", "台", "只",
    "条", "本", "张", "杯", "瓶", "箱", "袋", "岁", "天", "周", "月", "年",
    "辆", "头", "支", "颗", "粒", "名", "位", "家", "户", "层", "间", "页",
    "行", "字", "%", "m/s²", "m/s", "kg", "m³", "m²",
    "s", "m", "A", "V", "Ω", "C", "J", "W", "N", "Pa",
) + tuple(unit for unit in PARSER_UNITS if unit not in {
    "米每二次方秒", "米每秒", "平方米", "立方米", "千克", "公斤", "个人", "分钟",
    "折", "元", "度", "人", "吨", "克", "升", "次", "个", "件", "台", "只",
    "条", "本", "张", "杯", "瓶", "箱", "袋", "岁", "天", "周", "月", "年",
    "辆", "头", "支", "颗", "粒", "名", "位", "家", "户", "层", "间", "页",
    "行", "字", "%", "m/s²", "m/s", "kg", "m³", "m²", "s", "m"
})


def num(text: str) -> int | float:
    value = float(text)
    return int(value) if value.is_integer() else value


@dataclass(frozen=True)
class NumericSlot:
    role: str
    value: int | float
    unit: str
    surface: str
    position: int
    identity: str = ""
    identity_source: str = ""


def _compact_identity(text: str) -> str:
    return re.sub(r"[^\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]+", "", text)


LEADING_FUNCTION_WORDS = (
    "已知",
    "是多少", "是什么", "其中", "中含", "共计", "总计", "合计", "总共", "共有", "达到", "约为", "是", "为", "有", "含", "占", "按", "把", "给", "用",
    "买", "卖", "分", "共", "达", "约", "在", "于", "取", "了",
)
TRAILING_FUNCTION_WORDS = (
    "是多少", "是什么", "多少", "溶于", "用于", "分给", "出售", "购买", "买了", "之中", "之内", "共计", "总计", "合计", "总共", "达到", "约为",
    "量出来是", "量出来", "计作", "记为", "取值", "测得", "量得", "占去", "只有", "计",
    "是", "为", "有", "含", "占", "求", "共", "达", "约", "的", "了",
)
EXACT_FUNCTION_CONTEXTS = frozenset(LEADING_FUNCTION_WORDS + TRAILING_FUNCTION_WORDS + ("中", "里", "内"))
MEASURE_PRESENTATION_SUFFIXES = ("高", "低", "长", "宽", "深", "厚", "重")


def _strip_function_affixes(text: str) -> str:
    cleaned = text
    changed = True
    while changed and cleaned:
        changed = False
        for prefix in LEADING_FUNCTION_WORDS:
            if cleaned.startswith(prefix) and len(cleaned) > len(prefix):
                cleaned = cleaned[len(prefix):]
                changed = True
        for suffix in TRAILING_FUNCTION_WORDS:
            if cleaned.endswith(suffix) and len(cleaned) > len(suffix):
                cleaned = cleaned[:-len(suffix)]
                changed = True
    return "" if cleaned in EXACT_FUNCTION_CONTEXTS else cleaned


def _context_identity_detail(text: str, start: int, end: int, unit: str = "", width: int = 4) -> tuple[str, str]:
    """Extract a generic adjacent noun cue without a domain lexicon."""

    before_text = text[:start].rstrip(" \t\r\n:：=＝-—(（[【，。；;？?！!、")
    before_match = re.search(r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]{1,6}$", before_text)
    before = _compact_identity(before_match.group(0)) if before_match else ""
    if unit and before.startswith(unit) and len(before) > len(unit):
        before = before[len(unit):]
    before = _strip_function_affixes(before)
    after_match = re.match(r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]{1,6}", text[end:])
    after = _compact_identity(after_match.group(0)) if after_match else ""
    if any(after.startswith(prefix) for prefix in LEADING_FUNCTION_WORDS):
        after = ""
    else:
        after = _strip_function_affixes(after)
    before_identity = before[-width:] if len(before) > width else before
    after_identity = after[:width] if len(after) > width else after
    before_identity = _strip_function_affixes(before_identity)
    if before_identity.startswith("的") and len(before_identity) > 1:
        before_identity = before_identity[1:]
    after_identity = _strip_function_affixes(after_identity)
    if after_identity and after_identity in MEASURE_PRESENTATION_SUFFIXES:
        after_identity = ""
    if after_identity and not after_identity.startswith(("多少", "什么")):
        return after_identity, "right_adjacent_context"
    if before_identity:
        return before_identity, "left_adjacent_context"
    return "", "no_adjacent_context"


def _context_identity(text: str, start: int, end: int, unit: str = "") -> str:
    return _context_identity_detail(text, start, end, unit)[0]


@dataclass(frozen=True)
class RelationShape:
    signature: str
    target_key: str
    slot_roles: tuple[str, ...]
    canonical_target_key: str = ""
    structural_key: str = ""
    structural_roles: tuple[str, ...] = ()
    structural_role_map: tuple[tuple[str, str], ...] = ()


def _infer_repeated_unit(text: str) -> tuple[str, ...]:
    runs = []
    known_units = sorted(UNITS, key=len, reverse=True)
    for number_match in re.finditer(N, text):
        tail = text[number_match.end():]
        if any(tail.startswith(unit) for unit in known_units):
            continue
        unit_match = re.match(r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]{1,4}", tail)
        if unit_match:
            runs.append(unit_match.group(0))
    if len(runs) < 2:
        return ()
    common = runs[0]
    for run in runs[1:]:
        while common and not run.startswith(common):
            common = common[:-1]
    return (common,) if len(common) >= 2 else ()


def _longest_common_substring(left: str, right: str) -> str:
    best = ""
    for start in range(len(left)):
        for end in range(start + 1, len(left) + 1):
            piece = left[start:end]
            if len(piece) > len(best) and piece in right:
                best = piece
    return best


@lru_cache(maxsize=512)
def _find_change_endpoint_pattern_cached(text: str) -> dict[str, Any] | None:
    """Find a transition-like number pair without a verb whitelist.

    The structural evidence is: two numbers occur in one unpunctuated bridge,
    and predicate material between them is repeated in the following quantity
    question.  Direction semantics are deliberately not decided here.
    """

    matches = list(re.finditer(N, text))
    punctuation = set("，,。；;：:？?！!、\n\t")
    for first, second in zip(matches, matches[1:]):
        between_raw = text[first.end():second.start()]
        if any(mark in between_raw for mark in punctuation):
            continue
        between = re.sub(r"\s+", "", between_raw)
        if not between or len(between) > 14 or not re.search(r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]", between):
            continue
        tail = text[second.end():]
        directional_nominal_marker = r"(?<=[升增涨高扩进盈旺加上减降跌落缩退亏衰滑低少弱下])(?:量|幅度|幅)"
        question = re.search(r"(多少|多大|几多|几何|几|" + directional_nominal_marker + r")", tail)
        bridge_letters = re.sub(r"[^\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]", "", between)
        bridge_orientation = CompositionalPolarityResolver().change(bridge_letters).orientation
        if not question and bridge_orientation == "unknown":
            continue
        question_prefix = re.sub(r"[\s，,。；;：:？?！!、]", "", tail[:question.start()] if question else "")
        if "比" in question_prefix:
            continue
        shared = _longest_common_substring(between, question_prefix) if question else bridge_letters
        structural_evidence = "numeric_endpoint_pair_plus_predicate_repetition" if question else "numeric_endpoint_pair_plus_compositional_change_predicate"
        if (question and (len(shared) >= 2 or (len(shared) == 1 and len(between) <= 4))) or (not question and bridge_orientation != "unknown"):
            return {
                "start_position": first.start(),
                "end_position": second.start(),
                "start_value": num(first.group(1)),
                "end_value": num(second.group(1)),
                "start_number": first.group(1),
                "end_number": second.group(1),
                "start_number_end": first.end(),
                "end_number_end": second.end(),
                "bridge": between,
                "predicate": shared,
                "question_prefix": question_prefix,
                "evidence": structural_evidence,
            }
    return None


def find_change_endpoint_pattern(text: str) -> dict[str, Any] | None:
    return copy.deepcopy(_find_change_endpoint_pattern_cached(text))


@lru_cache(maxsize=1024)
def extract_numeric_slots(text: str) -> tuple[NumericSlot, ...]:
    conversion_rows = extract_text_conversions(text)
    conversion_spans = [(row.start, row.end) for row in conversion_rows]
    def in_conversion_declaration(position: int) -> bool:
        return any(start <= position < end for start, end in conversion_spans)
    inferred_units = _infer_repeated_unit(text)
    unit_pattern = "|".join(sorted((re.escape(unit) for unit in tuple(UNITS) + inferred_units), key=len, reverse=True))
    unit_regex = re.compile(rf"\s*({unit_pattern})") if unit_pattern else None
    change_pattern = find_change_endpoint_pattern(text)
    raw = []
    occupied = []
    for match in re.finditer(rf"{N}\s*({unit_pattern})", text):
        if in_conversion_declaration(match.start()):
            continue
        unit = UNIT_ALIASES.get(match.group(2), match.group(2))
        raw.append((match.start(), num(match.group(1)), unit, match.group(0)))
        occupied.append(match.span())
    for match in re.finditer(rf"{N}\s*([A-Za-zΩ]+(?:/[A-Za-z]+)?[²³]?)", text):
        if in_conversion_declaration(match.start()):
            continue
        if any(start <= match.start() < end for start, end in occupied):
            continue
        unit = UNIT_ALIASES.get(match.group(2), match.group(2))
        raw.append((match.start(), num(match.group(1)), unit, match.group(0)))
        occupied.append(match.span())
    for match in re.finditer(rf"{N}\s*([\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebef])", text):
        if in_conversion_declaration(match.start()):
            continue
        if any(start <= match.start() < end for start, end in occupied):
            continue
        unit = UNIT_ALIASES.get(match.group(2), match.group(2))
        raw.append((match.start(), num(match.group(1)), unit, match.group(0)))

    replace_change_endpoints = False
    endpoint_rows = []
    if change_pattern is not None and unit_regex is not None:
        endpoint_units = []
        explicit_count = 0
        for key in ("start", "end"):
            number_end = change_pattern[f"{key}_number_end"]
            unit_match = unit_regex.match(text, number_end)
            explicit = unit_match.group(1) if unit_match else ""
            explicit = UNIT_ALIASES.get(explicit, explicit)
            endpoint_units.append(explicit)
            explicit_count += int(bool(explicit))
        bridge_letters = re.sub(r"[^\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]", "", change_pattern["bridge"])
        bridge_orientation = CompositionalPolarityResolver().change(bridge_letters).orientation
        strong_predicate_repetition = len(change_pattern["predicate"]) >= 2
        if explicit_count == 0 and (bridge_orientation != "unknown" or strong_predicate_repetition):
            replace_change_endpoints = True
            endpoint_unit = endpoint_units[0] or endpoint_units[1] or "1"
            endpoint_rows = [
                (change_pattern["start_position"], change_pattern["start_value"], endpoint_unit, change_pattern["start_number"] + (endpoint_units[0] if endpoint_units[0] != "1" else "")),
                (change_pattern["end_position"], change_pattern["end_value"], endpoint_unit, change_pattern["end_number"] + (endpoint_units[1] if endpoint_units[1] != "1" else "")),
            ]
            endpoint_positions = {change_pattern["start_position"], change_pattern["end_position"]}
            raw = [row for row in raw if row[0] not in endpoint_positions]
            raw.extend(endpoint_rows)

    role_units = {"kg": "mass", "t": "mass"}
    ordered = sorted(raw)
    base_units = {}
    for _pos, _value, unit, _surface in ordered:
        base_units.setdefault(role_units.get(unit, unit), set()).add(unit)
    colliding_bases = {base for base, units in base_units.items() if len(units) > 1}
    counts = {}
    for _pos, _value, unit, _surface in ordered:
        counts[unit] = counts.get(unit, 0) + 1
    identities = {}
    identity_counts = {}
    duplicate_positions: dict[str, list[tuple[int, str]]] = {}
    for pos, _value, unit, surface in ordered:
        if counts[unit] > 1:
            duplicate_positions.setdefault(unit, []).append((pos, surface))
    for unit, position_rows in duplicate_positions.items():
        chosen_rows = []
        for width in (4, 6):
            rows = []
            for pos, surface in position_rows:
                end = pos + len(surface)
                rows.append((pos, _context_identity_detail(text, pos, end, unit, width)))
            present = [detail[0] for _pos, detail in rows if detail[0]]
            if len(present) >= 2 and len(set(present)) == len(present):
                chosen_rows = rows
                break
        if not chosen_rows:
            chosen_rows = rows
        for pos, detail in chosen_rows:
            identities[pos] = detail
            identity_counts[(unit, detail[0])] = identity_counts.get((unit, detail[0]), 0) + 1

    if replace_change_endpoints:
        identities[change_pattern["start_position"]] = ("change_start", "structural_change_endpoint")
        identities[change_pattern["end_position"]] = ("change_end", "structural_change_endpoint")

    # Possessive dimension labels are presentation detail when collapsing them
    # creates no ambiguity.  Temporal/indexical modifiers are semantic identity
    # and must survive ("原身高" vs "现身高").  If two dimensions on the same
    # entity would collide after collapsing, keep both dimensions visible.
    canonical_identities = {}
    canonical_groups = {}
    for pos, (identity, source) in identities.items():
        proposed = identity
        if "的" in identity:
            head, tail = identity.split("的", 1)
            if head and tail and not tail.startswith(("原", "现", "前", "后", "旧", "新", "昨", "今", "去", "年初", "年末")):
                proposed = head
        canonical_groups.setdefault(proposed, set()).add(identity)
        canonical_identities[pos] = proposed
    ambiguous = {candidate for candidate, originals in canonical_groups.items() if len(originals) > 1}
    if ambiguous:
        for pos, (identity, source) in identities.items():
            if canonical_identities[pos] in ambiguous:
                canonical_identities[pos] = identity
    identities = {pos: (canonical_identities[pos], source + "+possessive_surface_normalized" if canonical_identities[pos] != identities[pos][0] else source) for pos in identities}
    identity_counts = {}
    for pos, (identity, source) in identities.items():
        unit = next(unit for raw_pos, _value, unit, _surface in ordered if raw_pos == pos)
        identity_counts[(unit, identity)] = identity_counts.get((unit, identity), 0) + 1

    seen = {}
    slots = []
    for _pos, value, unit, surface in ordered:
        base = role_units.get(unit, unit)
        if base in colliding_bases:
            base = unit
        seen[unit] = seen.get(unit, 0) + 1
        suffix = f"#{seen[unit]}" if counts[unit] > 1 else ""
        identity, identity_source = identities.get(_pos, ("", "not_duplicate_unit")) if counts[unit] > 1 else ("", "not_duplicate_unit")
        if identity and identity_counts.get((unit, identity)) == 1:
            role = f"u:{base}@{identity}"
        else:
            role = f"u:{base}{suffix}"
        slots.append(NumericSlot(role, value, unit, surface, _pos, identity, identity_source))
    return tuple(slots)


def target_key(text: str, slots: tuple[NumericSlot, ...]) -> str:
    # Target words are legitimate abstraction clues. Generic money questions are
    # normalized only from unit evidence, never from a family name.
    patterns = (
        r"求([^，。？?,]{1,8}?)(?:多少|多大|是多少钱)",
        r"求([^，。？?,]{1,8})",
        r"([^，。？?,]{1,8})(?:多少|多大)(?:[^，。？?,]{0,2})[，。？?,；;！!]*$",
        r"^([^，。？?,]{1,8}?)(?:是多少|是什么)",
        r"的([^，。？?,]{1,8})$",
    )
    leading_comparison = re.match(r"^([^，。？?,]{1,12}?比[^，。？?,]{1,12}?)多少", text)
    if leading_comparison:
        key = leading_comparison.group(1).strip("，。 ?？")
        if key:
            return "target:" + key
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            key = match.group(1).strip("，。 ?？")
            if key.endswith("是"):
                key = key[:-1]
            for prefix in ("请问", "请计算", "计算"):
                if key.startswith(prefix):
                    key = key[len(prefix):]
            if key and key not in {"多少钱", "什么"}:
                if "价" in key and any(slot.unit == "yuan" for slot in slots):
                    return "target:price_like"
                return "target:" + key
    if "多少钱" in text and any(slot.unit == "yuan" for slot in slots):
        return "target:price_like"
    return "target:unknown"


def _canonical_comparison_target(text: str, fallback: str) -> str:
    try:
        from .premise_truth import ComparisonSemanticsExtractor
        semantics = ComparisonSemanticsExtractor().extract(text)
        if len(semantics.comparative_assertions) != 1:
            return fallback
        assertion = semantics.comparative_assertions[0]
        if assertion.asserted_order == "subject_gt_object":
            return "target:cmpmag:" + assertion.subject + "-" + assertion.object
        if assertion.asserted_order == "subject_lt_object":
            return "target:cmpmag:" + assertion.object + "-" + assertion.subject
    except Exception:
        pass
    return fallback


def _structural_unit_token(unit: str) -> str:
    canonical = canonical_unit_key(unit)
    row = unit_definition(canonical)
    return row.dimension if row else canonical


def _structural_unit_pattern(slots: tuple[NumericSlot, ...] | list[NumericSlot], *, dimension_independent: bool = False) -> str:
    tokens = [_structural_unit_token(slot.unit) for slot in slots]
    exact = [canonical_unit_key(slot.unit) for slot in slots]
    if len(set(tokens)) == 1:
        prefix = "sameunit" if len(set(exact)) == 1 else "crossunit"
        if dimension_independent:
            return "compatible_dimension"
        return prefix + "_" + tokens[0]
    return "_".join(tokens)


def _structural_role(unit: str, label: str) -> str:
    semantic_labels = ("cmp_asserted_", "cmp_ratio_", "partwhole_", "change_", "aggregate_operand_", "difference_operand_", "operation_operand_")
    token = "quantity" if label.startswith(semantic_labels) else _structural_unit_token(unit)
    return "u:" + token + "@" + label


def _generic_operation_kind(text: str) -> str:
    ratio_fraction_markers = ("几" + "分之几", "百分" + "之几")
    compact = re.sub(r"[\s，。；;：:？?！!、]", "", text)
    if re.search(r"几倍|多少倍|倍数|占比|比重|比值|比率|比例|份额", compact) or re.search(r"[与和跟][^，。；;]{0,12}比(?:值|率)?(?:是多少|为多少|多少|几何)", compact) or re.search(r"占[^，。；;]{0,16}(?:多少|几何|几多|几)", compact) or any(marker in compact for marker in ratio_fraction_markers):
        return "ratio"
    numeric_count = len(re.findall(r"\d+(?:\.\d+)?", compact))
    compositional_aggregate = numeric_count >= 2 and bool(
        re.search(r"(?:统共|统合|总合|合并|相加|累加|加在一起|共总)[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]{0,3}(?:是多少|为多少|多少|几何)?", compact)
        or re.search(r"(?:之和|总和|合计|共计|加总|求和|汇总)", compact)
    )
    if re.search(r"一共|总共|合计|合起来|共有|共有多|共计|总计|总和|之和|加总|相加|求和|汇总|加起来|加在一起|加到一起|合在一起", compact) or re.search(r"(?:总值|总量)(?:是多少|为多少|多少|几何)", compact) or compositional_aggregate:
        if len(re.findall(r"每", compact)) >= 2:
            return "numeric_collection"
        return "aggregate_sum"
    if re.search(r"还剩|剩余|剩下", compact):
        return "remainder_difference"
    compositional_difference = numeric_count >= 2 and bool(
        re.search(r"(?:差|距)[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]{0,3}(?:是多少|为多少|多少|几何)", compact)
        or re.search(r"(?:差额|落差|间距|距离|差值|差量|差距)(?:是多少|为多少|多少|几何)?", compact)
    )
    if re.search(r"相差|之差|差多少|差几|差值|差量|差距|多多少|少多少|高出|低于|多于|少于|超出|领先|落后|胜过|绝对值", compact) or compositional_difference:
        return "difference"
    return "numeric_collection"


def _binary_dimension_operands(slots: tuple[NumericSlot, ...], resolver: UnitConversionResolver, text: str = "", *, unbounded: bool = False) -> tuple[list[NumericSlot], str] | None:
    dimension_groups: dict[str, list[NumericSlot]] = {}
    for slot in slots:
        dimension = resolver.dimension(slot.unit)
        group_key = "dimension:" + dimension if dimension != "unknown_or_dimensionless" else "surface_unit:" + canonical_unit_key(slot.unit)
        dimension_groups.setdefault(group_key, []).append(slot)
    candidate_rows = [
        (group_key, sorted(group, key=lambda slot: slot.position))
        for group_key, group in dimension_groups.items()
        if (len(group) >= 2 if unbounded else len(group) == 2)
    ]
    question_tail = text[max(slot.position + len(slot.surface) for slot in slots):] if text and slots else ""
    dimension_clues = []
    if re.search(r"时间|时长|分钟|秒|小时", question_tail):
        dimension_clues.append("time")
    if re.search(r"长度|长(?!时间)|宽|深|厚|高|距离", question_tail):
        dimension_clues.append("length")
    if re.search(r"质量|重量|重", question_tail):
        dimension_clues.append("mass")
    if re.search(r"体积|容积|容量|装", question_tail):
        dimension_clues.append("volume")

    def row_matches_question(row: tuple[str, list[NumericSlot]]) -> bool:
        group_key, group_slots = row
        for slot in group_slots:
            canonical = canonical_unit_key(slot.unit)
            if slot.unit and re.search(r"(?:多少|几|几何)" + re.escape(slot.unit), question_tail):
                return True
            if canonical and re.search(r"(?:多少|几|几何)" + re.escape(canonical), question_tail):
                return True
        if group_key.startswith("dimension:"):
            dimension = group_key.split(":", 1)[1]
            return dimension in dimension_clues
        return False

    clue_rows = [row for row in candidate_rows if row_matches_question(row)]
    if len(clue_rows) == 1:
        selected = clue_rows[0]
    elif len(clue_rows) > 1:
        return None
    elif len(candidate_rows) == 1:
        selected = candidate_rows[0]
    else:
        return None
    group_label, operand_slots = selected
    if not all(
        resolver.compatible(left.unit, right.unit)
        for left, right in itertools.combinations(operand_slots, 2)
    ):
        return None
    return operand_slots, group_label


@lru_cache(maxsize=512)
def _structural_relation_analysis_cached(text: str, slots: tuple[NumericSlot, ...]) -> dict[str, Any] | None:
    """Entity-independent structural analysis used only for grouping/activation.

    The legacy exact relation signature is deliberately left untouched.  This
    analysis abstracts entity nouns but preserves semantic or positional roles.
    It is conservative: when a comparative/part-whole/change assertion cannot
    be mapped to numeric slots by position, the input falls back to a generic
    ordered numeric-collection shape rather than guessing entity roles.
    """

    slots = extract_numeric_slots(text) if slots is None else slots
    if len(slots) < 2:
        return None
    by_position = {slot.position: slot for slot in slots}

    def mapped_role(slot: NumericSlot, label: str) -> tuple[str, str]:
        return _structural_role(slot.unit, label), slot.role

    def unmapped_slot_rows(role_map: dict[str, str]) -> list[dict[str, Any]]:
        used = set(role_map.values())
        return [
            {"role": slot.role, "unit": slot.unit, "position": slot.position, "surface": slot.surface, "binding_status": "unbound_context_numeric_slot"}
            for slot in slots
            if slot.role not in used
        ]

    try:
        from .premise_truth import ComparisonSemanticsExtractor
        semantics = ComparisonSemanticsExtractor().extract(text)
    except Exception:
        semantics = None
    ratio_classification = None
    if semantics is not None:
        try:
            from .ratio_semantics import classify_ratio_relation
            ratio_classification = classify_ratio_relation(text, slots, semantics)
        except Exception:
            ratio_classification = None

    if semantics is not None and len(semantics.part_whole_assertions) > 1:
        last_numeric_end = max((slot.position + len(slot.surface) for slot in slots), default=0)
        question_tail = text[last_numeric_end:]
        fraction_needle = "几分之" + "几"
        role_anaphor_share = re.search(
            r"(?:该|此|其|一)?(?:部分|局部|子项|分量)[^，。；;：:？?！!]{0,12}(?:占|相当于|是|为)",
            question_tail,
        ) and re.search(r"多少|几何|几多|百分之几|" + re.escape(fraction_needle), question_tail)
        if role_anaphor_share:
            return None

    if semantics is not None and len(semantics.comparative_assertions) == 1:
        assertion = semantics.comparative_assertions[0]
        ratio_is_part_whole = assertion.asserted_order == "subject_ratio_of_object" and len(semantics.part_whole_assertions) == 1
    else:
        assertion = None
        ratio_is_part_whole = False

    if assertion is not None and not ratio_is_part_whole:
        mentions = {mention.entity: mention for mention in semantics.numeric_mentions}
        subject_mention = mentions.get(assertion.subject)
        object_mention = mentions.get(assertion.object)
        if subject_mention and object_mention:
            subject_slot = by_position.get(subject_mention.position)
            object_slot = by_position.get(object_mention.position)
            if subject_slot and object_slot and subject_slot is not object_slot:
                ratio_question = assertion.asserted_order == "subject_ratio_of_object"
                if ratio_question:
                    first_slot, second_slot = subject_slot, object_slot
                    role_labels = ("cmp_ratio_numerator", "cmp_ratio_denominator")
                elif assertion.asserted_order == "subject_gt_object":
                    first_slot, second_slot = subject_slot, object_slot
                    role_labels = ("cmp_asserted_greater", "cmp_asserted_lesser")
                elif assertion.asserted_order == "subject_lt_object":
                    first_slot, second_slot = object_slot, subject_slot
                    role_labels = ("cmp_asserted_greater", "cmp_asserted_lesser")
                else:
                    first_slot = second_slot = None
                    role_labels = ("cmp_asserted_greater", "cmp_asserted_lesser")
                if first_slot and second_slot:
                    surface = text[assertion.start:assertion.end]
                    operation = "cmpratio" if ratio_question or "倍" in surface or "倍" in assertion.predicate else "cmpdiff"
                    pairs = [
                        mapped_role(first_slot, role_labels[0]),
                        mapped_role(second_slot, role_labels[1]),
                    ]
                    role_map = dict(pairs)
                    key = "struct:{operation}:units={units}".format(
                        operation=operation,
                        units=_structural_unit_pattern((first_slot, second_slot), dimension_independent=True),
                    )
                    return {
                        "key": key,
                        "kind": operation,
                        "roles": tuple(sorted(role_map)),
                        "role_map": role_map,
                        "unmapped_slots": unmapped_slot_rows(role_map),
                        "evidence": {
                            "parse_mode": "semantic_compositional",
                            "assertion_type": "comparative",
                            "asserted_order": assertion.asserted_order,
                            "direction_source": assertion.direction_source,
                            "subject_surface": assertion.subject,
                            "object_surface": assertion.object,
                            "role_labels": role_labels,
                            "semantic_species": (ratio_classification.species.value if ratio_classification is not None and ratio_question else "comparative_difference"),
                            "ratio_surface_form": (ratio_classification.surface_form if ratio_classification is not None and ratio_question else ""),
                            "ratio_binding_direction": (ratio_classification.direction_relative_to_input_order if ratio_classification is not None and ratio_question else ""),
                            "ratio_binding_basis": (ratio_classification.binding_basis if ratio_classification is not None and ratio_question else ""),
                        },
                    }

    if semantics is not None and len(semantics.part_whole_assertions) == 1:
        assertion = semantics.part_whole_assertions[0]
        whole_slot = by_position.get(assertion.start)
        part_slot = by_position.get(assertion.end)
        if whole_slot and part_slot and whole_slot is not part_slot:
            pairs = [
                mapped_role(part_slot, "partwhole_part"),
                mapped_role(whole_slot, "partwhole_whole"),
            ]
            role_map = dict(pairs)
            key = "struct:partwhole_ratio:units={units}".format(
                units=_structural_unit_pattern((part_slot, whole_slot), dimension_independent=True),
            )
            return {
                "key": key,
                "kind": "partwhole_ratio",
                "roles": tuple(sorted(role_map)),
                "role_map": role_map,
            "unmapped_slots": unmapped_slot_rows(role_map),
                "evidence": {
                    "parse_mode": "semantic_compositional",
                    "assertion_type": "part_whole",
                    "whole_surface": assertion.whole,
                    "part_surface": assertion.part,
                    "role_labels": ("partwhole_part", "partwhole_whole"),
                    "semantic_species": (ratio_classification.species.value if ratio_classification is not None else "partwhole_ratio"),
                    "containment_evidence": assertion.evidence,
                    "ratio_binding_direction": (ratio_classification.direction_relative_to_input_order if ratio_classification is not None else ""),
                    "ratio_binding_basis": (ratio_classification.binding_basis if ratio_classification is not None else "partwhole_argument_structure"),
                },
            }

    if _generic_operation_kind(text) == "ratio" and not (semantics is not None and semantics.part_whole_assertions):
        compact = re.sub(r"[\s，。；;：:？?！!、]", "", text)
        compact_ratio_query = bool(re.search(r"问倍数|倍数关系如何|倍数关系|是几倍|几倍", compact))
        fraction_needle = "几分之" + "几"
        percent_needle = "百分之" + "几"
        share_or_partwhole_query = bool(re.search(r"占比|比重|相当于", compact) or fraction_needle in compact or percent_needle in compact)
        if compact_ratio_query and not share_or_partwhole_query:
            binary_operands = _binary_dimension_operands(slots, UnitConversionResolver(text), text)
            if binary_operands:
                operand_slots, group_label = binary_operands
                if len(operand_slots) == 2:
                    first_slot, second_slot = sorted(operand_slots, key=lambda slot: slot.position)
                    pairs = [
                        mapped_role(first_slot, "cmp_ratio_numerator"),
                        mapped_role(second_slot, "cmp_ratio_denominator"),
                    ]
                    role_map = dict(pairs)
                    key = "struct:cmpratio:units={units}".format(
                        units=_structural_unit_pattern((first_slot, second_slot), dimension_independent=True),
                    )
                    return {
                        "key": key,
                        "kind": "cmpratio",
                        "roles": tuple(sorted(role_map)),
                        "role_map": role_map,
                        "unmapped_slots": unmapped_slot_rows(role_map),
                        "evidence": {
                            "parse_mode": "semantic_compositional",
                            "assertion_type": "compact_ratio",
                            "role_labels": ("cmp_ratio_numerator", "cmp_ratio_denominator"),
                            "semantic_species": "pure_ratio",
                            "ratio_surface_form": "ultra_compact_ratio_interrogative",
                            "ratio_binding_direction": "forward",
                            "ratio_binding_basis": "auditable_presentation_order:first_measurement_numerator_second_measurement_denominator",
                            "operand_order_semantics": "compact ratio interrogatives use stable presentation order: first measurement is numerator and second measurement is denominator; order is explicit audit evidence, not a hidden guess",
                            "operand_dimension_group": group_label,
                        },
                    }

    def change_sequence_analysis() -> dict[str, Any] | None:
        if len(slots) < 2:
            return None
        operand_rows = _binary_dimension_operands(slots, UnitConversionResolver(text), text, unbounded=True)
        if not operand_rows:
            return None
        sequence_slots, group_label = operand_rows
        if len(sequence_slots) < 2:
            return None
        ordered_sequence = sorted(sequence_slots, key=lambda slot: slot.position)
        bridges = []
        orientations = []
        transition_kinds = []
        resolver = CompositionalPolarityResolver()
        for left, right in zip(ordered_sequence, ordered_sequence[1:]):
            bridge = text[left.position + len(left.surface):right.position]
            bridges.append(bridge)
            orientation = resolver.change(bridge).orientation
            orientations.append(orientation)
            compact_bridge = re.sub(r"[\s，,。；;、]", "", bridge)
            transition_kinds.append("endpoint_state" if re.search(r"(?:到|至|为)$", compact_bridge) else "directed_step_magnitude")
        if not orientations or any(
            orientation == "unknown" and transition_kinds[index] == "directed_step_magnitude"
            for index, orientation in enumerate(orientations)
        ):
            return None
        initial_orientation = resolver.change(text[:ordered_sequence[0].position]).orientation
        endpoint_count = sum(kind == "endpoint_state" for kind in transition_kinds)
        if endpoint_count == len(transition_kinds) and initial_orientation == "unknown":
            sequence_encoding = "endpoint_states"
        elif endpoint_count:
            sequence_encoding = "hybrid_state_and_directed_steps"
        else:
            sequence_encoding = "directed_step_magnitudes"
        tail = text[ordered_sequence[-1].position + len(ordered_sequence[-1].surface):]
        compact_tail = re.sub(r"[\s，,。；;：:？?！!、]", "", tail)
        question_mode = ""
        cumulative_direction = ""
        net_direction = ""
        terminal_position_morphemes = ("终", "末", "尾", "最后", "最终", "结束", "截止", "截至", "现在", "当前", "目前", "终了", "结尾", "收束", "收尾", "收场", "到头来", "到头", "终局", "结局")
        initial_state_markers = ("起始值", "起始", "初始值", "初始", "起初值", "起初", "起先", "开初", "开头", "开场", "开端", "开局", "一开始", "最初", "原值", "原来", "原先", "先前")

        def terminal_target_question(question_tail: str) -> bool:
            question = re.search(r"(多少|多大|几何|几多|几)", question_tail)
            if question is None:
                return False
            terminal_prefix = question_tail[:question.start()]
            return any(marker in terminal_prefix for marker in terminal_position_morphemes)

        endpoint_comparison_question = (
            re.search(r"相较|比较|较|比", compact_tail) is not None
            and any(marker in compact_tail for marker in terminal_position_morphemes)
            and any(marker in compact_tail for marker in initial_state_markers)
        )
        if re.search(r"净(?:变化|增加|减少|增|减|上升|下降|升高|降低|上涨|下跌|下挫|回落|抬升|升量|升|高)|首尾相抵|最终(?:净)?变化", compact_tail) or endpoint_comparison_question:
            question_mode = "net"
            orientation = resolver.change(compact_tail).orientation
            net_direction = "increase" if orientation == "positive" else ("decrease" if orientation == "inverse" else "")
        elif terminal_target_question(compact_tail):
            question_mode = "final_state"
        elif re.search(r"累计|累积|一共|总共|总(?:计)?", compact_tail):
            orientation = resolver.change(compact_tail).orientation
            if orientation == "positive":
                question_mode = "cumulative"
                cumulative_direction = "increase"
            elif orientation == "inverse":
                question_mode = "cumulative"
                cumulative_direction = "decrease"
        if not question_mode:
            return None
        pairs = [
            mapped_role(slot, "change_sequence_value_pos" + str(index + 1))
            for index, slot in enumerate(ordered_sequence)
        ]
        role_map = dict(pairs)
        if question_mode == "net":
            operation = "change_sequence_net"
            kind = "change_sequence_net"
        elif question_mode == "final_state":
            operation = "change_sequence_final_state"
            kind = "change_sequence_final_state"
        else:
            operation = "change_sequence_cumulative_" + cumulative_direction
            kind = "change_sequence_cumulative"
        key = "struct:{operation}:units={units}".format(
            operation=operation,
            units=_structural_unit_pattern(ordered_sequence, dimension_independent=True),
        )
        return {
            "key": key,
            "kind": kind,
            "roles": tuple(sorted(role_map)),
            "role_map": role_map,
            "unmapped_slots": unmapped_slot_rows(role_map),
            "evidence": {
                "parse_mode": "semantic_compositional",
                "assertion_type": "change_sequence",
                "question_mode": question_mode,
                "cumulative_direction": cumulative_direction,
                "net_direction": net_direction,
                "step_orientations": tuple(orientations),
                "step_bridges": tuple(bridges),
                "transition_kinds": tuple(transition_kinds),
                "initial_step_orientation": initial_orientation if initial_orientation in {"positive", "inverse"} else "",
                "sequence_encoding": sequence_encoding,
                "operand_order_semantics": "positions are semantic temporal order for a change sequence",
                "operand_dimension_group": group_label,
                "role_labels": tuple("change_sequence_value_pos" + str(index + 1) for index in range(len(ordered_sequence))),
            },
        }

    sequence_analysis = change_sequence_analysis()
    if sequence_analysis is not None:
        return sequence_analysis

    if semantics is not None and len(semantics.change_assertions) == 1:
        assertion = semantics.change_assertions[0]
        start_slot = by_position.get(assertion.start)
        end_slot = by_position.get(assertion.end)
        change_credible = False
        if start_slot and end_slot and start_slot is not end_slot:
            bridge = text[start_slot.position + len(start_slot.surface):end_slot.position]
            tail = text[end_slot.position + len(end_slot.surface):]
            question = re.search(r"(多少|多大|几多|几何|几)", tail)
            question_prefix = re.sub(r"[\s，。；;：:？?！!、]", "", tail[:question.start()] if question else "")
            bridge_letters = re.sub(r"[^\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]", "", bridge)
            shared = _longest_common_substring(bridge_letters, question_prefix) if question_prefix else ""
            orientation = CompositionalPolarityResolver().change(bridge_letters).orientation
            change_credible = orientation != "unknown" or len(shared) >= 2
        if start_slot and end_slot and start_slot is not end_slot and change_credible and UnitConversionResolver(text).compatible(start_slot.unit, end_slot.unit):
            pairs = [
                mapped_role(start_slot, "change_start"),
                mapped_role(end_slot, "change_end"),
            ]
            role_map = dict(pairs)
            key = "struct:change_delta:units={units}".format(
                units=_structural_unit_pattern((start_slot, end_slot), dimension_independent=True),
            )
            return {
                "key": key,
                "kind": "change_delta",
                "roles": tuple(sorted(role_map)),
                "role_map": role_map,
            "unmapped_slots": unmapped_slot_rows(role_map),
                "evidence": {
                    "parse_mode": "semantic_compositional",
                    "assertion_type": "change",
                    "asserted_direction": assertion.asserted_direction,
                    "direction_source": assertion.direction_source,
                    "role_labels": ("change_start", "change_end"),
                },
            }

    aggregate_measure_keys: set[str] = set()
    if semantics is not None:
        mention_measure_by_position = {
            mention.position: getattr(mention, "measure_key", "")
            for mention in getattr(semantics, "numeric_mentions", ())
        }
        aggregate_measure_keys = {
            mention_measure_by_position.get(slot.position, "")
            for slot in slots
            if mention_measure_by_position.get(slot.position, "")
        }

    if _generic_operation_kind(text) == "aggregate_sum":
        binary_operands = None if len(aggregate_measure_keys) > 1 else _binary_dimension_operands(slots, UnitConversionResolver(text), text, unbounded=True)
        if binary_operands:
            operand_slots, group_label = binary_operands
            question_tail = ""
            if slots:
                last_end = max(slot.position + len(slot.surface) for slot in slots)
                question_tail = re.sub(r"[\s，,。；;：:？?！!、]", "", text[last_end:])

            def identity_mentioned(slot: NumericSlot) -> bool:
                identity = slot.identity or slot.role.rsplit("@", 1)[-1]
                if not identity or not question_tail:
                    return False
                if identity in question_tail:
                    return True
                for width in range(1, min(4, len(identity) - 1) + 1):
                    base = identity[:-width]
                    if len(base) >= 2 and base in question_tail:
                        return True
                return False

            chinese_counts = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
            count_match = re.search(r"([一二两三四五六七八九十])(?=[个只条袋段艘台件本张杯瓶箱包位名块根层间页行字者])", question_tail)
            arabic_count_match = re.search(r"(?<!\d)(\d{1,2})(?=[个只条袋段艘台件本张杯瓶箱包位名块根层间页行字者])", question_tail)
            declared_count = int(arabic_count_match.group(1)) if arabic_count_match else (chinese_counts.get(count_match.group(1)) if count_match else None)
            collective_count_selects_all = declared_count is not None and declared_count == len(operand_slots)
            mentioned_slots = [slot for slot in operand_slots if identity_mentioned(slot)]
            if not collective_count_selects_all and mentioned_slots and len(mentioned_slots) != len(operand_slots):
                if len(mentioned_slots) < 2:
                    binary_operands = None
                else:
                    operand_slots = sorted(mentioned_slots, key=lambda slot: slot.position)
            if binary_operands and declared_count is not None and len(operand_slots) != declared_count:
                binary_operands = None
        if binary_operands:
            pairs = [
                mapped_role(slot, "aggregate_operand_pos" + str(index + 1))
                for index, slot in enumerate(operand_slots)
            ]
            role_map = dict(pairs)
            key = "struct:aggregate_sum:units={units}".format(
                units=_structural_unit_pattern(operand_slots, dimension_independent=True),
            )
            return {
                "key": key,
                "kind": "aggregate_sum",
                "roles": tuple(sorted(role_map)),
                "role_map": role_map,
                "unmapped_slots": unmapped_slot_rows(role_map),
                "evidence": {
                    "parse_mode": "semantic_compositional",
                    "assertion_type": "aggregate_sum",
                    "role_labels": tuple("aggregate_operand_pos" + str(index + 1) for index in range(len(operand_slots))),
                    "operand_order_semantics": "positions are bookkeeping only because addition is commutative",
                    "operand_dimension_group": group_label,
                },
            }

    if _generic_operation_kind(text) == "aggregate_sum":
        resolver = UnitConversionResolver(text)
        dimension_groups: dict[str, list[NumericSlot]] = {}
        for slot in slots:
            dimension = resolver.dimension(slot.unit)
            group_key = "dimension:" + dimension if dimension != "unknown_or_dimensionless" else "surface_unit:" + canonical_unit_key(slot.unit)
            dimension_groups.setdefault(group_key, []).append(slot)
        measure_key_mismatch = len(aggregate_measure_keys) > 1
        if len(dimension_groups) > 1 or measure_key_mismatch:
            ordered_slots = sorted(slots, key=lambda slot: slot.position)
            pairs = [
                mapped_role(slot, "heterogeneous_quantity_pos" + str(index + 1))
                for index, slot in enumerate(ordered_slots)
            ]
            role_map = dict(pairs)
            operand_tokens = sorted(_structural_unit_token(slot.unit) for slot in ordered_slots)
            operand_rows = []
            for index, slot in enumerate(ordered_slots):
                end = slot.position + len(slot.surface)
                measure_identity, identity_source = _context_identity_detail(text, slot.position, end, slot.unit, width=6)
                operand_rows.append({
                    "structural_role": "heterogeneous_quantity_pos" + str(index + 1),
                    "surface_role": slot.role,
                    "unit": slot.unit,
                    "canonical_unit": canonical_unit_key(slot.unit),
                    "dimension": resolver.dimension(slot.unit),
                    "dimension_group": next(key for key, group in dimension_groups.items() if slot in group),
                    "measure_identity": measure_identity,
                    "identity_source": identity_source,
                    "position": slot.position,
                })
            pair_rows = [
                {
                    "left": left.unit,
                    "right": right.unit,
                    "left_dimension": resolver.dimension(left.unit),
                    "right_dimension": resolver.dimension(right.unit),
                    "compatible": resolver.compatible(left.unit, right.unit),
                }
                for left, right in itertools.combinations(ordered_slots, 2)
            ]
            known_dimensions = {
                resolver.dimension(slot.unit)
                for slot in ordered_slots
                if resolver.dimension(slot.unit) != "unknown_or_dimensionless"
            }
            confirmed_dimension_mismatch = len(known_dimensions) > 1
            if measure_key_mismatch and not confirmed_dimension_mismatch:
                assertion_type = "heterogeneous_aggregate_measure_mismatch"
            else:
                assertion_type = "heterogeneous_aggregate_dimension_mismatch" if confirmed_dimension_mismatch else "aggregate_operand_compatibility_unresolved"
            if measure_key_mismatch and not confirmed_dimension_mismatch:
                blocking_reason = "aggregate addition requires the same measurement property; the input carries distinct measure roles " + "/".join(sorted(aggregate_measure_keys))
            else:
                blocking_reason = (
                    "aggregate addition requires a unique dimensionally compatible operand group; the input carries multiple incompatible quantity dimensions"
                    if confirmed_dimension_mismatch
                    else "aggregate addition requires dimensionally compatible operands; at least one operand unit pair has no auditable compatibility evidence"
                )
            key = "struct:heterogeneous_aggregate:operands={operands}".format(
                operands="+".join(operand_tokens),
            )
            return {
                "key": key,
                "kind": "heterogeneous_aggregate",
                "roles": tuple(sorted(role_map)),
                "role_map": role_map,
                "unmapped_slots": unmapped_slot_rows(role_map),
                "evidence": {
                    "parse_mode": "semantic_negative_compositional",
                    "assertion_type": assertion_type,
                    "aggregate_intent": True,
                    "semantic_blocking_reason": blocking_reason,
                    "operand_rows": tuple(operand_rows),
                    "dimension_groups": {group: len(group_slots) for group, group_slots in sorted(dimension_groups.items())},
                    "pairwise_compatibility": tuple(pair_rows),
                    "role_labels": tuple("heterogeneous_quantity_pos" + str(index + 1) for index in range(len(ordered_slots))),
                    "operand_order_semantics": "positions preserve presentation order only; no arithmetic operand lineage is claimed",
                    "answerability": "no legal scalar aggregate answer is entailed by the stated quantities",
                },
            }

    if _generic_operation_kind(text) == "difference":
        binary_operands = _binary_dimension_operands(slots, UnitConversionResolver(text), text)
        if binary_operands:
            operand_slots, group_label = binary_operands
            pairs = [
                mapped_role(slot, "difference_operand_pos" + str(index + 1))
                for index, slot in enumerate(operand_slots)
            ]
            role_map = dict(pairs)
            key = "struct:difference_magnitude:units={units}".format(
                units=_structural_unit_pattern(operand_slots, dimension_independent=True),
            )
            return {
                "key": key,
                "kind": "difference_magnitude",
                "roles": tuple(sorted(role_map)),
                "role_map": role_map,
                "unmapped_slots": unmapped_slot_rows(role_map),
                "evidence": {
                    "parse_mode": "semantic_compositional",
                    "assertion_type": "difference_magnitude",
                    "role_labels": tuple("difference_operand_pos" + str(index + 1) for index in range(len(operand_slots))),
                    "operand_order_semantics": "positions are bookkeeping only because an unordered magnitude difference is commutative",
                    "operand_dimension_group": group_label,
                },
            }

    ordered = sorted(slots, key=lambda slot: slot.position)
    operation = _generic_operation_kind(text)
    positional_label = "numeric_operand_pos" if operation == "numeric_collection" else "operation_operand_pos"
    pairs = [mapped_role(slot, positional_label + str(index + 1)) for index, slot in enumerate(ordered)]
    role_map = dict(pairs)
    operand_tokens = sorted(_structural_unit_token(slot.unit) for slot in ordered)
    exact_tokens = {canonical_unit_key(slot.unit) for slot in ordered}
    if len(set(operand_tokens)) == 1:
        if operation == "numeric_collection":
            operand_pattern = ("sameunit" if len(exact_tokens) == 1 else "crossunit") + "_" + operand_tokens[0]
        else:
            operand_pattern = "compatible_dimension"
    else:
        operand_pattern = "+".join(operand_tokens)
    key = "struct:{operation}:operands={operands}".format(
        operation=operation,
        operands=operand_pattern,
    )
    return {
        "key": key,
        "kind": operation,
        "roles": tuple(sorted(role_map)),
        "role_map": role_map,
            "unmapped_slots": unmapped_slot_rows(role_map),
        "evidence": {
            "parse_mode": "generic_positional_fallback",
            "fallback_reason": "no unique mappable comparative/ratio/part-whole/change/aggregate semantic operand configuration",
            "assertion_type": "numeric_collection_fallback",
            "role_labels": tuple(positional_label + str(index + 1) for index in range(len(ordered))),
            "note": "fallback is explicit audit evidence, not a semantic role claim; positions preserve operand order",
        },
    }


def structural_relation_analysis(text: str, slots: tuple[NumericSlot, ...] | list[NumericSlot] | None = None) -> dict[str, Any] | None:
    normalized_slots = extract_numeric_slots(text) if slots is None else tuple(slots)
    return copy.deepcopy(_structural_relation_analysis_cached(text, normalized_slots))


def relation_shape(text: str) -> RelationShape | None:
    slots = extract_numeric_slots(text)
    if len(slots) < 2:
        return None
    key = target_key(text, slots)
    roles = tuple(sorted(slot.role for slot in slots))
    digest = hashlib.sha256((key + "|" + "+".join(roles)).encode("utf-8")).hexdigest()[:14]
    canonical = _canonical_comparison_target(text, key)
    structural = _structural_relation_analysis_cached(text, tuple(slots))
    structural_key = structural["key"] if structural else ""
    structural_roles = structural["roles"] if structural else ()
    structural_role_map = tuple(sorted(structural["role_map"].items())) if structural else ()
    return RelationShape(
        f"relshape:{digest}:{key}:" + "+".join(roles),
        key,
        roles,
        canonical,
        structural_key,
        structural_roles,
        structural_role_map,
    )


def targets_compatible(actual: str, expected: str) -> bool:
    return actual == expected or actual == "target:unknown" or expected == "target:unknown"


def _generic_operation_shape_parts(key: str) -> tuple[str, str] | None:
    if not key.startswith("struct:") or ":operands=" not in key:
        return None
    operation = key.split(":", 2)[1]
    operand_pattern = key.rsplit(":operands=", 1)[1]
    return operation, operand_pattern


def _variadic_role_family(roles: tuple[str, ...]) -> str:
    labels = [role.rsplit("@", 1)[-1] for role in roles]
    families = ("aggregate_operand_pos", "change_sequence_value_pos")
    for family in families:
        indexes = []
        matched = True
        for label in labels:
            if not label.startswith(family):
                matched = False
                break
            suffix = label[len(family):]
            if not suffix.isdigit():
                matched = False
                break
            indexes.append(int(suffix))
        if matched and sorted(indexes) == list(range(1, len(indexes) + 1)):
            return family
    return ""


def _shapes_structurally_compatible(left: RelationShape, right: RelationShape) -> bool:
    if not (left.structural_key and left.structural_key == right.structural_key):
        return False
    if left.structural_roles == right.structural_roles:
        return True
    left_family = _variadic_role_family(left.structural_roles)
    return bool(left_family and left_family == _variadic_role_family(right.structural_roles))


def _shapes_generic_operation_compatible(left: RelationShape, right: RelationShape) -> bool:
    """Compatibility for an explicitly generic operation and an unspecified collection.

    `numeric_collection` means the text did not lexicalize an operation kind;
    it is not positive evidence for a different operation.  It may join one
    generic operational shape only when unit pattern and positional roles are
    the same.  Two different lexicalized operations never use this rule.
    """

    left_parts = _generic_operation_shape_parts(left.structural_key)
    right_parts = _generic_operation_shape_parts(right.structural_key)
    if left_parts is None or right_parts is None:
        return False
    operations = {left_parts[0], right_parts[0]}
    if not ("numeric_collection" in operations and len(operations) == 2):
        return False

    def positional_indexes(roles):
        indexes = []
        for role in roles:
            label = role.rsplit("@", 1)[-1]
            if not label.startswith(("numeric_operand_pos", "operation_operand_pos")):
                return None
            match = re.search(r"_pos(\d+)$", label)
            if not match:
                return None
            indexes.append(match.group(1))
        return tuple(sorted(indexes))

    roles_compatible = left.structural_roles == right.structural_roles
    if not roles_compatible:
        left_indexes = positional_indexes(left.structural_roles)
        right_indexes = positional_indexes(right.structural_roles)
        roles_compatible = bool(left_indexes and left_indexes == right_indexes)
    if not roles_compatible:
        return False
    if left_parts[1] == right_parts[1]:
        return True
    unspecified_parts = left_parts if left_parts[0] == "numeric_collection" else right_parts
    explicit_parts = right_parts if left_parts[0] == "numeric_collection" else left_parts
    return bool(
        explicit_parts[1] == "compatible_dimension"
        and unspecified_parts[1].startswith(("sameunit_", "crossunit_"))
    )


def _structural_member_row(shape: RelationShape) -> dict[str, Any]:
    return {
        "exact_signature": shape.signature,
        "exact_target_key": shape.target_key,
        "canonical_target_key": shape.canonical_target_key,
        "structural_key": shape.structural_key,
        "structural_roles": list(shape.structural_roles),
        "structural_role_map": dict(shape.structural_role_map),
        "grouping_components": {
            "relation_operation_kind": shape.structural_key.split(":", 2)[1] if shape.structural_key.startswith("struct:") else "",
            "role_configuration": list(shape.structural_roles),
            "entity_identity_abstracted": True,
        },
    }


def mine_relation_shapes(events: list[ShadowEvent], min_frequency: int = 2) -> list[dict[str, Any]]:
    buckets: dict[str, list[ShadowEvent]] = {}
    shapes: dict[str, RelationShape] = {}
    for event in events:
        if event.channel != "open":
            continue
        shape = relation_shape(event.text)
        if shape is None:
            continue
        # An exact target+slot bucket is not yet a semantic bucket: the same
        # compact numeric scaffold can host difference, ratio, directed
        # comparison, or a mere numeric collection.  Split the exact bucket by
        # the independently computed per-event structural key before any
        # cross-signature merging, while retaining the original exact
        # signature as lineage evidence inside each member row.
        semantic_bucket_key = shape.signature + "|semantic:" + (shape.structural_key or "unstructured")
        buckets.setdefault(semantic_bucket_key, []).append(event)
        shapes[semantic_bucket_key] = shape

    merged: list[dict[str, Any]] = []
    for bucket_key in sorted(buckets):
        shape = shapes[bucket_key]
        signature = shape.signature
        items = buckets[bucket_key]
        target = shape.target_key
        slot_roles = shape.slot_roles
        host = None
        for cluster in merged:
            host_shape = cluster["shape"]
            legacy_compatible = host_shape.slot_roles == slot_roles and (
                targets_compatible(target, host_shape.target_key)
                or (shape.canonical_target_key and shape.canonical_target_key == (host_shape.canonical_target_key or host_shape.target_key))
            )
            structural_compatible = _shapes_structurally_compatible(shape, host_shape)
            if shape.structural_key and host_shape.structural_key:
                compatible = structural_compatible or (_shapes_generic_operation_compatible(shape, host_shape) and legacy_compatible)
            else:
                compatible = legacy_compatible
            if compatible:
                host = cluster
                break
        if host is None:
            merged.append({
                "signature": bucket_key,
                "shape": shape,
                "events": list(items),
                "frequency": len(items),
                "structural_group_key": shape.structural_key,
                "structural_compatible_keys": [shape.structural_key],
                "member_exact_signatures": [signature],
                "structural_member_rows": [_structural_member_row(shape)],
            })
        else:
            host["events"].extend(items)
            host["frequency"] = len(host["events"])
            if signature not in host["member_exact_signatures"]:
                host["member_exact_signatures"].append(signature)
                host["structural_member_rows"].append(_structural_member_row(shape))
            if shape.structural_key not in host["structural_compatible_keys"]:
                host["structural_compatible_keys"].append(shape.structural_key)
            if host["shape"].target_key == "target:unknown" and target != "target:unknown":
                host["shape"] = shape
                host["signature"] = signature

    clusters = []
    for cluster in merged:
        if cluster["frequency"] >= min_frequency:
            cluster["events"].sort(key=lambda event: (event.created_at, event.text))
            clusters.append(cluster)
    clusters.sort(key=lambda item: item["signature"])
    return clusters


def _role_unit(role: str) -> str:
    body = role[2:] if role.startswith("u:") else role
    return re.split(r"[@#]", body, maxsplit=1)[0]


def _compatibility_unit(role_unit: str) -> str:
    # Dimension-labelled structural roles use one representative unit solely
    # for compatibility enumeration.  The handler still normalizes from each
    # slot's actual surface unit and records every conversion provenance row.
    representatives = {"mass": "kg", "length": "米", "volume": "升", "time": "秒", "currency": "yuan"}
    return representatives.get(role_unit, role_unit)


def _additive_units_compatible(left_role: str, right_role: str, witness_texts: tuple[str, ...] = ()) -> bool:
    left_unit = _compatibility_unit(_role_unit(left_role))
    right_unit = _compatibility_unit(_role_unit(right_role))
    if left_unit == right_unit:
        return True
    texts = witness_texts or ("",)
    return any(UnitConversionResolver(text).compatible(left_unit, right_unit) for text in texts)


def enumerate_hypotheses(slot_roles: tuple[str, ...], target: str, witness_texts: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    witness_analyses = [structural_relation_analysis(text) for text in witness_texts]
    witness_analyses = [analysis for analysis in witness_analyses if analysis]
    primary_kind = witness_analyses[0]["kind"] if witness_analyses else ""
    primary_evidence = witness_analyses[0].get("evidence", {}) if witness_analyses else {}
    if primary_kind == "heterogeneous_aggregate":
        # The surface explicitly lexicalizes additive aggregation, while the
        # operand dimensions are incompatible.  That is negative semantic
        # evidence: no arithmetic operator at all is licensed, so an empty
        # versioned space is the auditable representation of rejection.
        return []
    roles = sorted(set(slot_roles))
    hypotheses: list[dict[str, Any]] = []
    scales = [1, 0.1, 0.01, 10, 100]
    for left, right in itertools.combinations(roles, 2):
        for scale in scales:
            for multi_left, multi_right in ((left, right), (right, left)):
                hypotheses.append({"operation": "multiply", "left": multi_left, "right": multi_right, "scale": scale, "required_roles": [left, right], "slot_binding": {"left": multi_left, "right": multi_right, "output": "result"}, "epistemic_status": "unselected_hypothesis", "not_ground_truth": True})
            hypotheses.append({"operation": "divide", "left": left, "right": right, "scale": scale, "required_roles": [left, right], "slot_binding": {"left": left, "right": right, "output": "result"}, "epistemic_status": "unselected_hypothesis", "not_ground_truth": True})
            hypotheses.append({"operation": "divide", "left": right, "right": left, "scale": scale, "required_roles": [left, right], "slot_binding": {"left": right, "right": left, "output": "result"}, "epistemic_status": "unselected_hypothesis", "not_ground_truth": True})
        if _additive_units_compatible(left, right, witness_texts):
            for scale in scales:
                for arranged_left, arranged_right in ((left, right), (right, left)):
                    hypotheses.append({"operation": "subtract", "left": arranged_left, "right": arranged_right, "scale": scale, "required_roles": [left, right], "slot_binding": {"left": arranged_left, "right": arranged_right, "output": "result"}, "epistemic_status": "unselected_hypothesis", "not_ground_truth": True, "operation_space_note": "generic additive extension for dimensionally compatible roles"})
                for arranged_left, arranged_right in ((left, right), (right, left)):
                    hypotheses.append({"operation": "add", "left": arranged_left, "right": arranged_right, "scale": scale, "required_roles": [left, right], "slot_binding": {"left": arranged_left, "right": arranged_right, "output": "result"}, "epistemic_status": "unselected_hypothesis", "not_ground_truth": True, "operation_space_note": "generic additive extension for dimensionally compatible roles"})
            for scale in scales:
                hypotheses.append({"operation": "absdiff", "left": left, "right": right, "scale": scale, "required_roles": [left, right], "slot_binding": {"left": left, "right": right, "output": "result"}, "epistemic_status": "unselected_hypothesis", "not_ground_truth": True, "operation_space_note": "generic undirected difference extension for dimensionally compatible roles", "exchange_invariant": True, "canonical_operand_order": [left, right], "directional_binding_required": False, "binding_review_scope": "role presence, semantic identity quality, and unit compatibility remain auditable; operand order is canonical notation rather than a semantic direction"})
    def variadic_hypothesis(operation: str, prefix: str, minimum_operands: int, scale: float, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        first = roles[0] if roles else ""
        second = roles[1] if len(roles) > 1 else first
        row = {
            "operation": operation,
            "left": first,
            "right": second,
            "scale": scale,
            "required_roles": list(roles),
            "slot_binding": {"left": first, "right": second, "output": "result"},
            "epistemic_status": "unselected_hypothesis",
            "not_ground_truth": True,
            "operation_space_note": "variadic compositional operation over all semantically mapped sequence/aggregate roles; arity is not capped",
            "variadic_role_label_prefix": prefix,
            "minimum_operands": minimum_operands,
            "arity_policy": "unbounded_positions_within_same_structural_relation",
        }
        if extra:
            row.update(extra)
        return row

    if primary_kind == "aggregate_sum":
        for scale in scales:
            hypotheses.append(variadic_hypothesis("add_n", "aggregate_operand_pos", 2, scale))
    elif primary_kind == "change_sequence_net":
        net_direction = primary_evidence.get("net_direction", "")
        for scale in scales:
            hypotheses.append(variadic_hypothesis("sequence_net", "change_sequence_value_pos", 2, scale, {"net_direction": net_direction}))
    elif primary_kind == "change_sequence_final_state":
        for scale in scales:
            hypotheses.append(variadic_hypothesis("sequence_final_state", "change_sequence_value_pos", 2, scale))
    elif primary_kind == "change_sequence_cumulative":
        direction = primary_evidence.get("cumulative_direction", "")
        for scale in scales:
            hypotheses.append(variadic_hypothesis("sequence_cumulative_direction", "change_sequence_value_pos", 2, scale, {"cumulative_direction": direction}))
    for index, hypothesis in enumerate(hypotheses, 1):
        hypothesis["hypothesis_id"] = f"h{index}"
        evidence = []
        involved = {hypothesis["left"], hypothesis["right"]}
        if hypothesis["scale"] == 0.01 and "u:percent" in involved:
            evidence.append("percent unit makes 0.01 an auditable scale candidate, not a silent answer")
        if hypothesis["scale"] == 0.1 and "u:zhe" in involved:
            evidence.append("zhe language unit makes 0.1 an auditable scale candidate, not a silent answer")
        if hypothesis["scale"] == 1:
            evidence.append("no scale conversion claimed")
        if not evidence:
            evidence.append("scale is an explicit unverified enumeration constant")
        hypothesis["scale_evidence"] = evidence
        hypothesis["uncertainty"] = "one enumerable arithmetic possibility; no correctness signal before oracle selection"
    return hypotheses


def ordered_variadic_values(hypothesis: dict[str, Any], values: dict[str, float]) -> list[float]:
    prefix = hypothesis.get("variadic_role_label_prefix", "")

    def position_index(role: str) -> int:
        match = re.search(r"_pos(\d+)$", role.rsplit("@", 1)[-1])
        return int(match.group(1)) if match else 10 ** 9

    return [values[role] for role in sorted(values, key=position_index) if prefix and prefix in role.rsplit("@", 1)[-1]]


def sequence_contributions(ordered: list[float], evidence: dict[str, Any] | None = None) -> list[float] | None:
    evidence = evidence or {}
    transition_kinds = tuple(evidence.get("transition_kinds") or ("endpoint_state",) * max(0, len(ordered) - 1))
    orientations = tuple(evidence.get("step_orientations") or ())
    contributions: list[float] = []
    current_state: float | None = ordered[0] if ordered else None
    if ordered:
        initial_orientation = evidence.get("initial_step_orientation", "")
        if initial_orientation == "positive":
            contributions.append(ordered[0])
            current_state = None
        elif initial_orientation == "inverse":
            contributions.append(-ordered[0])
            current_state = None
    for index, kind in enumerate(transition_kinds):
        if index + 1 >= len(ordered):
            break
        value = ordered[index + 1]
        if kind == "endpoint_state":
            if current_state is None:
                return None
            delta = value - current_state
            contributions.append(delta)
            current_state = value
        else:
            orientation = orientations[index] if index < len(orientations) else ""
            if orientation == "positive":
                delta = value
            elif orientation == "inverse":
                delta = -value
            else:
                return None
            contributions.append(delta)
            if current_state is not None:
                current_state += delta
    return contributions


def evaluate_hypothesis(hypothesis: dict[str, Any], values: dict[str, float], sequence_evidence: dict[str, Any] | None = None) -> int | float | None:
    try:
        operation = hypothesis["operation"]
        if operation == "multiply":
            base = values[hypothesis["left"]] * values[hypothesis["right"]]
        elif operation == "divide":
            base = values[hypothesis["left"]] / values[hypothesis["right"]]
        elif operation == "subtract":
            base = values[hypothesis["left"]] - values[hypothesis["right"]]
        elif operation == "add":
            base = values[hypothesis["left"]] + values[hypothesis["right"]]
        elif operation == "absdiff":
            base = abs(values[hypothesis["left"]] - values[hypothesis["right"]])
        elif operation in {"add_n", "sequence_net", "sequence_cumulative_direction", "sequence_final_state"}:
            ordered = ordered_variadic_values(hypothesis, values)
            minimum = int(hypothesis.get("minimum_operands", 2))
            if len(ordered) < minimum:
                return None
            if operation == "add_n":
                base = sum(ordered)
            elif operation == "sequence_final_state":
                sequence_evidence = sequence_evidence or {}
                if sequence_evidence.get("initial_step_orientation") in {"positive", "inverse"}:
                    return None
                contributions = sequence_contributions(ordered, sequence_evidence)
                if contributions is None:
                    return None
                base = ordered[0] + sum(contributions)
            elif operation == "sequence_net":
                contributions = sequence_contributions(ordered, sequence_evidence)
                if contributions is None:
                    return None
                base = sum(contributions)
                net_direction = sequence_evidence.get("net_direction", hypothesis.get("net_direction", ""))
                if net_direction == "decrease":
                    base = -base
            else:
                direction = hypothesis.get("cumulative_direction", "")
                contributions = sequence_contributions(ordered, sequence_evidence)
                if contributions is None:
                    return None
                if direction == "increase":
                    base = sum(delta for delta in contributions if delta > 0)
                elif direction == "decrease":
                    base = sum(-delta for delta in contributions if delta < 0)
                else:
                    return None
        else:
            return None
        return num(str(base * hypothesis["scale"]))
    except (ZeroDivisionError, KeyError):
        return None


def directional_change_question(text: str) -> tuple[str, str, str]:
    """Resolve the direction convention of a change-magnitude question.

    ``increase`` means the end-minus-start direction is positive in the answer;
    ``decrease`` means the start-minus-end direction is positive.  Neutral or
    unresolved questions return ``unknown`` and no sign convention is imposed.
    """

    pattern = find_change_endpoint_pattern(text)
    if pattern is None:
        return "unknown", "", "no_change_endpoint_pattern"
    question_predicate = pattern.get("question_prefix", "")
    orientation = CompositionalPolarityResolver().change(question_predicate)
    direction = "increase" if orientation.orientation == "positive" else ("decrease" if orientation.orientation == "inverse" else "unknown")
    source = "compositional_change_question_polarity+" + orientation.confidence if direction != "unknown" else "no_directional_change_question"
    return direction, question_predicate, source


def _abstract_operand_role(proposal: Proposal, role: str) -> str:
    structural_roles = set(proposal.payload.get("structural_roles", []))
    if role in structural_roles:
        return role
    return proposal.payload.get("structural_legacy_role_aliases", {}).get(role, "")


def directional_change_answer_adjustment(proposal: Proposal, hypothesis: dict[str, Any], text: str, result: int | float) -> dict[str, Any] | None:
    if not proposal.payload.get("structural_group_key", "").startswith("struct:change_delta"):
        return None
    if hypothesis.get("operation") != "subtract":
        return None
    question_direction, question_predicate, direction_source = directional_change_question(text)
    if question_direction not in {"increase", "decrease"}:
        return None
    left_abstract = _abstract_operand_role(proposal, hypothesis.get("left", ""))
    right_abstract = _abstract_operand_role(proposal, hypothesis.get("right", ""))
    if left_abstract == "u:quantity@change_end" and right_abstract == "u:quantity@change_start":
        hypothesis_orientation = 1
    elif left_abstract == "u:quantity@change_start" and right_abstract == "u:quantity@change_end":
        hypothesis_orientation = -1
    else:
        return None
    desired_orientation = 1 if question_direction == "increase" else -1
    multiplier = desired_orientation * hypothesis_orientation
    adjusted = num(str(float(result) * multiplier))
    return {
        "question_direction": question_direction,
        "question_predicate": question_predicate,
        "direction_source": direction_source,
        "unadjusted_result": result,
        "result": adjusted,
        "sign_multiplier": multiplier,
        "sign_convention": "positive answer denotes magnitude in the direction named by the question; a negative result means the endpoints moved in the opposite direction",
    }


def proposal_structural_analysis(proposal: Proposal, text: str, slots: tuple[NumericSlot, ...]) -> dict[str, Any] | None:
    expected = proposal.payload.get("structural_group_key")
    if not expected:
        return None
    accepted = set(proposal.payload.get("structural_compatible_keys") or (expected,))
    analysis = _structural_relation_analysis_cached(text, tuple(slots))
    if analysis and analysis["key"] in accepted:
        return analysis
    return None


def hypothesis_target_accepted(proposal: Proposal, target_key_actual: str, actual_canonical: str, structural_analysis: dict[str, Any] | None) -> bool:
    expected_structural = proposal.payload.get("structural_group_key")
    if expected_structural:
        # r18 rules are structural rules.  Surface-target equality is not enough
        # when the entity-independent relation shape differs.  Compatible keys
        # are explicit and audited; they cover only the documented unspecified-
        # operation fallback, not arbitrary structure merging.
        accepted = set(proposal.payload.get("structural_compatible_keys") or (expected_structural,))
        return structural_analysis is not None and structural_analysis["key"] in accepted
    expected_canonical = proposal.payload.get("canonical_target_key") or proposal.payload.get("target_key", "")
    expected_target = proposal.payload.get("target_key", "")
    return targets_compatible(target_key_actual, expected_target) or bool(expected_canonical and actual_canonical == expected_canonical)


def _semantic_structural_aliases_enabled(proposal: Proposal) -> bool:
    key = proposal.payload.get("structural_group_key", "")
    return key.startswith(("struct:cmpdiff", "struct:cmpratio", "struct:partwhole_ratio", "struct:change_delta"))


def hypothesis_runtime_roles(hypothesis: dict[str, Any], structural_analysis: dict[str, Any] | None) -> list[str]:
    prefix = hypothesis.get("variadic_role_label_prefix", "")
    if prefix and structural_analysis is not None:
        def position_index(role: str) -> int:
            match = re.search(r"_pos(\d+)$", role.rsplit("@", 1)[-1])
            return int(match.group(1)) if match else 10 ** 9
        roles = [
            role for role in sorted(structural_analysis.get("role_map", {}), key=position_index)
            if prefix in role.rsplit("@", 1)[-1]
        ]
        if len(roles) >= int(hypothesis.get("minimum_operands", 2)):
            return roles
    return list(hypothesis.get("required_roles", []))


def hypothesis_roles_available(proposal: Proposal, hypothesis: dict[str, Any], slots: tuple[NumericSlot, ...], structural_analysis: dict[str, Any] | None) -> bool:
    available = {slot.role for slot in slots}
    if structural_analysis is not None:
        available.update(structural_analysis["role_map"])
        if _semantic_structural_aliases_enabled(proposal):
            aliases = proposal.payload.get("structural_legacy_role_aliases", {})
            for legacy_role, abstract_role in aliases.items():
                concrete_role = structural_analysis["role_map"].get(abstract_role)
                if concrete_role in available:
                    available.add(legacy_role)
    runtime_roles = hypothesis_runtime_roles(hypothesis, structural_analysis)
    minimum = int(hypothesis.get("minimum_operands", 1)) if hypothesis.get("variadic_role_label_prefix") else 1
    return len(runtime_roles) >= minimum and all(role in available for role in runtime_roles)


def _abstract_role_for_boundary(proposal: Proposal, structural_analysis: dict[str, Any], role: str) -> str:
    if role in structural_analysis.get("role_map", {}):
        return role
    aliases = proposal.payload.get("structural_legacy_role_aliases", {})
    if role in aliases:
        return aliases[role]
    reverse = {concrete: abstract for abstract, concrete in structural_analysis.get("role_map", {}).items()}
    return reverse.get(role, role)


def _normalized_pair_for_boundary(resolver: UnitConversionResolver, left_value: float, left_unit: str, right_value: float, right_unit: str) -> tuple[float, float, str] | None:
    if resolver.compatible(left_unit, right_unit):
        if left_unit == right_unit:
            return left_value, right_value, left_unit
        target_info = resolver.canonical_target([left_unit, right_unit])
        if target_info is not None:
            canonical, _dimension = target_info
            left_row = resolver.normalize(float(left_value), left_unit, canonical)
            right_row = resolver.normalize(float(right_value), right_unit, canonical)
            if left_row is not None and right_row is not None:
                return left_row[0], right_row[0], canonical
    return None


def divide_boundary_problem(
    text: str,
    proposal: Proposal,
    hypothesis: dict[str, Any],
    structural_analysis: dict[str, Any] | None,
    grouped: dict[str, NumericSlot],
) -> dict[str, Any] | None:
    """Semantic execution boundary for ratio-like division.

    Division is not licensed by the mere presence of two numbers.  A ratio asks
    for an ordered numerator/denominator binding; a part-whole ratio moreover
    requires containment feasibility.  Positional fallback is explicit evidence
    of *missing* role semantics, not a license to guess operand order.
    """

    if hypothesis.get("operation") != "divide":
        return None
    analysis = structural_analysis or structural_relation_analysis(text)
    kind = (analysis or {}).get("kind", "")
    ratio_intent = kind in {"cmpratio", "partwhole_ratio", "ratio"} or _generic_operation_kind(text) == "ratio"
    if not ratio_intent:
        return None
    resolver = UnitConversionResolver(text)
    left_slot = grouped.get(hypothesis.get("left", ""))
    right_slot = grouped.get(hypothesis.get("right", ""))
    concentration_bound = False
    identity_bound_operands = (
        left_slot is not None
        and right_slot is not None
        and "@" in str(hypothesis.get("left", ""))
        and "@" in str(hypothesis.get("right", ""))
        and "operation_operand_pos" not in str(hypothesis.get("left", ""))
        and "operation_operand_pos" not in str(hypothesis.get("right", ""))
    )
    if not identity_bound_operands and (analysis is None or kind == "ratio" or (analysis.get("evidence") or {}).get("parse_mode") == "generic_positional_fallback"):
        return {
            "issue_type": "ratio_semantic_role_binding_missing",
            "message": "倍比/比例问题缺少可审计的分子-分母语义绑定；不能只按数字出现顺序猜测相除",
            "reason": "ratio semantic role binding missing",
            "family": "divide_boundary",
        }

    left_role = _abstract_role_for_boundary(proposal, analysis or {}, hypothesis.get("left", ""))
    right_role = _abstract_role_for_boundary(proposal, analysis or {}, hypothesis.get("right", ""))
    if left_slot is None or right_slot is None:
        return {
            "issue_type": "ratio_operand_slot_missing",
            "message": "倍比/比例问题缺少完整的分子或分母数值槽，无法合法相除",
            "reason": "ratio operand slot missing",
            "family": "divide_boundary",
        }

    if kind == "partwhole_ratio":
        if not (left_role.endswith("@partwhole_part") and right_role.endswith("@partwhole_whole")):
            return {
                "issue_type": "partwhole_role_order_mismatch",
                "message": "部分-整体占比必须以部分量为分子、整体量为分母；当前绑定方向不符合该语义角色",
                "reason": "part-whole role order mismatch",
                "family": "divide_boundary",
                "left_role": left_role,
                "right_role": right_role,
            }
    elif kind == "cmpratio":
        if not (left_role.endswith("@cmp_ratio_numerator") and right_role.endswith("@cmp_ratio_denominator")):
            return {
                "issue_type": "ratio_role_order_mismatch",
                "message": "倍比问题必须按问题中的语义角色绑定分子与分母；当前绑定方向不符合该关系",
                "reason": "ratio role order mismatch",
                "family": "divide_boundary",
                "left_role": left_role,
                "right_role": right_role,
            }

    semantic_species = str(((analysis or {}).get("evidence") or {}).get("semantic_species", ""))
    normalized = _normalized_pair_for_boundary(resolver, float(left_slot.value), left_slot.unit, float(right_slot.value), right_slot.unit)
    if normalized is None:
        return {
            "issue_type": "ratio_operand_incompatible",
            "message": f"倍比/占比的两个数量缺少可审计共同量纲（{left_slot.unit}与{right_slot.unit}不可比），不能仅因有两个数就相除",
            "reason": "ratio operands incompatible",
            "family": "incompat",
            "semantic_species": semantic_species or "incompatible_dimensions_or_roles",
            "left_unit": left_slot.unit,
            "right_unit": right_slot.unit,
        }
    left_value, right_value, canonical_unit = normalized
    if (kind == "partwhole_ratio" or concentration_bound) and left_value > right_value:
        return {
            "issue_type": "partwhole_part_exceeds_whole_runtime",
            "message": f"部分量{left_value:g}{canonical_unit}大于整体量{right_value:g}{canonical_unit}，包含关系不可能成立；不能输出普通比例数值",
            "reason": "part exceeds whole at divide execution boundary",
            "family": "pw_viol",
            "semantic_species": semantic_species or "partwhole_violation",
            "part_value": left_value,
            "whole_value": right_value,
            "unit": canonical_unit,
        }
    return None


class HypothesisRuleHandler:
    generated_rule = True

    def __init__(self, proposal: Proposal) -> None:
        self.proposal = proposal
        self.rule_id = proposal.proposal_id
        self.origin_class = ProposalOrigin.GENERATED_NOT_SIGNED.value
        self.hypothesis = proposal.payload.get("selected_hypothesis")
        self.target_key = proposal.payload["target_key"]
        self.domain = "generated_hypothesis_" + self.rule_id
        self.disabled = False
        self.disabled_but_visible = False
        self.approval_record = None

    def _apply_premise_gate(self, text: str, response: Response, context: dict[str, Any]) -> Response:
        return enforce_premise_gate(text, response, context.get("premise_reports"))

    def __call__(self, text: str, context: dict[str, Any] | None = None) -> Response:
        if self.disabled or self.hypothesis is None:
            return Response(ResponseStatus.NOT_APPLICABLE, reason="no selected hypothesis or disabled", domain=self.domain)
        context = context or {}
        slots = context["numeric_slots"] if "numeric_slots" in context else extract_numeric_slots(text)
        actual_target = context["actual_target"] if "actual_target" in context else target_key(text, slots)
        actual_canonical = context["actual_canonical"] if "actual_canonical" in context else _canonical_comparison_target(text, actual_target)
        structural_analysis = context["structural_analysis"] if "structural_analysis" in context else proposal_structural_analysis(self.proposal, text, slots)
        if not hypothesis_target_accepted(self.proposal, actual_target, actual_canonical, structural_analysis):
            return Response(
                ResponseStatus.NOT_APPLICABLE,
                reason="target/structural key mismatch",
                domain=self.domain,
                payload={
                    "actual_target_key": actual_target,
                    "expected_target_key": self.target_key,
                    "actual_structural_key": (structural_relation_analysis(text, slots) or {}).get("key"),
                    "expected_structural_key": self.proposal.payload.get("structural_group_key"),
                },
            )
        grouped: dict[str, NumericSlot] = {}
        for slot in slots:
            grouped.setdefault(slot.role, slot)
        if structural_analysis is not None:
            concrete = {slot.role: slot for slot in slots}
            for abstract_role, concrete_role in structural_analysis["role_map"].items():
                if concrete_role in concrete:
                    grouped.setdefault(abstract_role, concrete[concrete_role])
            if _semantic_structural_aliases_enabled(self.proposal):
                for legacy_role, abstract_role in self.proposal.payload.get("structural_legacy_role_aliases", {}).items():
                    concrete_role = structural_analysis["role_map"].get(abstract_role)
                    if concrete_role in concrete:
                        grouped[legacy_role] = concrete[concrete_role]
        runtime_roles = hypothesis_runtime_roles(self.hypothesis, structural_analysis)
        missing = [role for role in runtime_roles if role not in grouped]
        if missing:
            return Response(ResponseStatus.NEED_INPUT, text="缺少假设所需数值槽", missing=missing, domain=self.domain, evidence=Evidence(rule_id=self.rule_id, strength=self.origin_class))
        values = {role: float(grouped[role].value) for role in runtime_roles}
        resolver = UnitConversionResolver(text)
        operation = self.hypothesis["operation"]
        divide_problem = divide_boundary_problem(text, self.proposal, self.hypothesis, structural_analysis, grouped)
        if divide_problem is not None:
            boundary_response = Response(
                ResponseStatus.NO_EVIDENCE,
                text=divide_problem["message"] + "，拒答",
                reason=divide_problem["reason"],
                domain=self.domain,
                payload={"boundary_issue": divide_problem, "fabricated_value": False},
                evidence=Evidence(rule_id=self.rule_id, strength=self.origin_class),
            )
            return self._apply_premise_gate(text, boundary_response, context)
        normalization_rows = []
        normalized_bindings = {}
        original_units = [grouped[role].unit for role in runtime_roles]
        distinct_units = len({canonical_unit_key(unit) for unit in original_units}) > 1
        additive_operation = operation in {"subtract", "add", "absdiff", "add_n", "sequence_net", "sequence_cumulative_direction", "sequence_final_state"}
        ratio_same_dimension = False
        output_unit_override = None
        if distinct_units and additive_operation:
            ordered_units = [grouped[role].unit for role in runtime_roles]
            target_info = resolver.canonical_target(ordered_units)
            if target_info is None:
                return Response(ResponseStatus.NO_EVIDENCE, text="单位性质不兼容或无出处换算，拒算", reason="unit incompatible or conversion provenance missing", domain=self.domain, payload={"unit_error": "incompatible_or_unsourced_conversion", "input_units": original_units}, evidence=Evidence(rule_id=self.rule_id, strength=self.origin_class))
            canonical, dimension = target_info
            normalized_values = {}
            for role in runtime_roles:
                source_unit = grouped[role].unit
                row = resolver.normalize(values[role], source_unit, canonical)
                if row is None:
                    return Response(ResponseStatus.NO_EVIDENCE, text="单位缺少可审计换算出处，拒算", reason="conversion provenance missing", domain=self.domain, payload={"unit_error": "conversion_provenance_missing", "input_units": original_units}, evidence=Evidence(rule_id=self.rule_id, strength=self.origin_class))
                normalized_value, step = row
                normalized_values[role] = normalized_value
                step_row = dict(step.__dict__)
                step_row["role"] = role
                step_row["input_value"] = values[role]
                step_row["normalized_value"] = normalized_value
                normalization_rows.append(step_row)
                normalized_bindings[role + "::normalized"] = SlotBinding(role + "::normalized", normalized_value, canonical, Provenance("derived", rule_id=self.rule_id, parents=(role,), note="unit normalization: " + str(step_row)))
            values = normalized_values
            output_unit_override = canonical
        elif distinct_units and operation == "divide":
            left_unit = grouped[self.hypothesis["left"]].unit
            right_unit = grouped[self.hypothesis["right"]].unit
            probe = resolver.step(left_unit, right_unit)
            if probe is not None and probe.dimension not in {"unknown_or_dimensionless", "text_declared"}:
                # Same physical dimension divided by itself is dimensionless;
                # normalize right into left rather than treating units as a rate.
                row = resolver.normalize(values[self.hypothesis["right"]], right_unit, left_unit)
                if row is not None:
                    normalized_value, step = row
                    values[self.hypothesis["right"]] = normalized_value
                    step_row = dict(step.__dict__)
                    step_row["role"] = self.hypothesis["right"]
                    step_row["input_value"] = grouped[self.hypothesis["right"]].value
                    step_row["normalized_value"] = normalized_value
                    normalization_rows.append(step_row)
                    normalized_bindings[self.hypothesis["right"] + "::normalized"] = SlotBinding(self.hypothesis["right"] + "::normalized", normalized_value, left_unit, Provenance("derived", rule_id=self.rule_id, parents=(self.hypothesis["right"],), note="unit normalization: " + str(step_row)))
                    ratio_same_dimension = True
        result = evaluate_hypothesis(self.hypothesis, values, (structural_analysis or {}).get("evidence", {}))
        if result is not None and normalization_rows:
            result = num(str(round(float(result), 12)))
        answer_semantics = directional_change_answer_adjustment(self.proposal, self.hypothesis, text, result) if result is not None else None
        if answer_semantics is not None:
            result = answer_semantics["result"]
        if result is None:
            return Response(ResponseStatus.NO_EVIDENCE, text="假设不可计算或除数为零，拒算", reason="hypothesis not evaluable", domain=self.domain, evidence=Evidence(rule_id=self.rule_id, strength=self.origin_class))
        if output_unit_override is not None:
            unit = output_unit_override
        elif ratio_same_dimension:
            unit = "percent" if self.hypothesis["scale"] == 100 else "1"
        elif self.hypothesis["operation"] == "divide":
            left_unit = grouped[self.hypothesis["left"]].unit
            right_unit = grouped[self.hypothesis["right"]].unit
            if left_unit == right_unit:
                unit = "percent" if self.hypothesis["scale"] == 100 else "1"
            else:
                unit = left_unit
        elif any(grouped[role].unit == "yuan" for role in runtime_roles):
            unit = "yuan"
        elif runtime_roles:
            unit = grouped[runtime_roles[0]].unit
        else:
            unit = grouped[self.hypothesis["left"]].unit
        display_unit = {"1": "", "percent": "%"}.get(unit, unit)
        if context.get("matrix_light"):
            light_roles = sorted(set(runtime_roles) | set(normalized_bindings) | {"result"})
            light_response = Response(
                ResponseStatus.ANSWERED,
                text=f"假设结果={result}{display_unit}（oracle-selected hypothesis {self.hypothesis['hypothesis_id']}）",
                domain=self.domain,
                payload={"result": result, "unit": unit, "unit_normalization": normalization_rows, "runtime_binding_roles": light_roles},
                evidence=Evidence(rule_id=self.rule_id, strength=self.origin_class),
            )
            return self._apply_premise_gate(text, light_response, context)
        bindings = {
            role: SlotBinding(role, grouped[role].value, grouped[role].unit, Provenance("input", span=Span(0, grouped[role].position, grouped[role].position + len(grouped[role].surface), grouped[role].surface)))
            for role in runtime_roles
        }
        bindings.update(normalized_bindings)
        result_parents = tuple(sorted(normalized_bindings)) if normalized_bindings else tuple(sorted(bindings))
        bindings["result"] = SlotBinding("result", result, unit, Provenance("derived", rule_id=self.rule_id, parents=result_parents, note=str(self.hypothesis)))
        selection_audit = self.proposal.payload.get("oracle_selection_audit") or {}
        approval_record = self.approval_record
        gate_approval = {
            "proposal_fingerprint": getattr(approval_record, "proposal_fingerprint", None),
            "approved_at": getattr(approval_record, "approved_at", None),
            "replay_summary": getattr(approval_record, "replay_summary", None),
        }
        approval_causal_chain = {
            "format": "approval_to_answer_causal_chain.v1",
            "proposal_id": self.proposal.proposal_id,
            "oracle_action": "select" if selection_audit else "missing",
            "approver": selection_audit.get("approver"),
            "proposal_fingerprint": gate_approval.get("proposal_fingerprint"),
            "approved_at": gate_approval.get("approved_at"),
            "approval_replay_summary": gate_approval.get("replay_summary"),
            "gate_status": self.proposal.status.value if hasattr(self.proposal.status, "value") else str(self.proposal.status),
            "proposal_active": bool(self.proposal.active),
            "selected_hypothesis_id": self.hypothesis.get("hypothesis_id"),
            "activation_rule_id": self.rule_id,
            "tree_attachment_address": self.proposal.payload.get("tree_attachment_address", ""),
            "owning_branch_address": self.proposal.payload.get("tree_attachment_parent", ""),
            "ordered_causal_links": [
                "shadow_negative_witness_cluster",
                "hypothesis_space_proposal",
                "oracle_selected_hypothesis_with_row_citations",
                "named_gate_approval_replay",
                "generated_recognizer_activation",
                "runtime_structural_binding",
                "answer",
            ],
            "answer_depends_on_prior_approval": True,
        }
        final_response = Response(
            ResponseStatus.ANSWERED,
            text=f"假设结果={result}{display_unit}（oracle-selected hypothesis {self.hypothesis['hypothesis_id']}）",
            domain=self.domain,
            payload={"result": result, "unit": unit, "hypothesis": self.hypothesis, "origin_class": self.origin_class, "unit_normalization": normalization_rows, "text_conversion_declarations": resolver.audit_rows(), "unit_policy": "text_stated_direct_conversion_overrides_builtin_with_conflict_disclosure; builtin_only_when_no_text_pair; no_unsourced_conversion", "answer_semantics": answer_semantics, "approval_causal_chain": approval_causal_chain, "structural_activation": {"matched": structural_analysis is not None, "structural_key": structural_analysis["key"] if structural_analysis else "", "role_map": structural_analysis["role_map"] if structural_analysis else {}, "unmapped_slots": structural_analysis.get("unmapped_slots", []) if structural_analysis else [], "role_binding_mode": self.proposal.payload.get("role_binding_mode", "legacy_exact"), "legacy_role_aliases": self.proposal.payload.get("structural_legacy_role_aliases", {})}},
            evidence=Evidence(rule_id=self.rule_id, bindings=bindings, strength=self.origin_class),
        )
        return self._apply_premise_gate(text, final_response, context)


def hypothesis_replay_runner(proposal: Proposal, case: ReplayCase) -> tuple[str, Any]:
    response = HypothesisRuleHandler(proposal)(str(case.input), {})
    return response.status.value, response.payload.get("result")


def iter_hypothesis_review_matrix(proposal: Proposal):
    """Yield every hypothesis-by-witness review row without materializing the matrix.

    The row schema, deterministic ids and hypothesis-major ordering are identical
    to :func:`build_hypothesis_review_matrix`; only the residency discipline is
    different.  Witness contexts are compact parse indexes, not matrix rows, and
    are reused across hypotheses to avoid recomputation.
    """

    import copy

    witness_contexts = []
    for witness in proposal.negative_witnesses:
        slots = extract_numeric_slots(witness.text)
        actual_target = target_key(witness.text, slots)
        witness_contexts.append({
            "numeric_slots": slots,
            "actual_target": actual_target,
            "actual_canonical": _canonical_comparison_target(witness.text, actual_target),
            "structural_analysis": proposal_structural_analysis(proposal, witness.text, slots),
            "matrix_light": True,
        })
    for hypothesis in proposal.payload.get("hypothesis_space", []):
        clone = copy.copy(proposal)
        clone.payload = dict(proposal.payload)
        clone.payload["selected_hypothesis"] = dict(hypothesis)
        handler = HypothesisRuleHandler(clone)
        for witness_index, witness in enumerate(proposal.negative_witnesses):
            response = handler(witness.text, witness_contexts[witness_index])
            normalization = response.payload.get("unit_normalization", []) if response.payload else []
            yield {
                "row_id": hypothesis["hypothesis_id"] + "@w" + str(witness_index),
                "hypothesis_id": hypothesis["hypothesis_id"],
                "witness_index": witness_index,
                "witness_text": witness.text,
                "operation": hypothesis["operation"],
                "left": hypothesis["left"],
                "right": hypothesis["right"],
                "scale": hypothesis["scale"],
                "variadic_role_label_prefix": hypothesis.get("variadic_role_label_prefix", ""),
                "minimum_operands": hypothesis.get("minimum_operands"),
                "runtime_binding_roles": sorted((response.payload.get("runtime_binding_roles") if response.payload else None) or ((response.evidence.bindings if response.evidence else {}).keys())),
                "status": response.status.value,
                "result": response.payload.get("result") if response.payload else None,
                "unit": response.payload.get("unit") if response.payload else None,
                "normalization_sources": sorted({row.get("source", "") for row in normalization}),
                "not_ground_truth": True,
            }


def build_hypothesis_review_matrix(proposal: Proposal) -> list[dict[str, Any]]:
    """Evaluate every enumerable hypothesis on every witness without activating it.

    The matrix is evidence for human oracle review.  Row ids are deterministic
    (`hypothesis_id@wN`) so approval or rejection rationale can cite exact rows
    rather than using a generic claim such as "the others look wrong".
    """

    return list(iter_hypothesis_review_matrix(proposal))


class HypothesisInducer:
    def __init__(self, gate: CrystallizationGate) -> None:
        self.gate = gate

    def generate(self, cluster: dict[str, Any]) -> Proposal:
        shape = cluster["shape"]
        legacy_roles = shape.slot_roles
        structural_key = cluster.get("structural_group_key") or shape.structural_key
        structural_compatible_keys = tuple(cluster.get("structural_compatible_keys") or (structural_key,))
        order_variants = set()
        identity_sources = {}
        multiset_stable = True
        structural_stable = bool(structural_key and shape.structural_roles)
        witness_binding_rows = []
        for event in cluster["events"]:
            slots = extract_numeric_slots(event.text)
            present = tuple(sorted((slot.role for slot in slots if slot.role in legacy_roles)))
            if present != legacy_roles:
                multiset_stable = False
            ordered = tuple(slot.role for slot in sorted((slot for slot in slots if slot.role in legacy_roles), key=lambda slot: slot.position))
            if ordered:
                order_variants.add(ordered)
            for slot in slots:
                if slot.role in legacy_roles and slot.identity:
                    row = identity_sources.setdefault(slot.role, {"identity": slot.identity, "sources": set()})
                    row["sources"].add(slot.identity_source)
            analysis = structural_relation_analysis(event.text, slots)
            analysis_matches = bool(analysis and analysis["key"] in structural_compatible_keys)
            missing_structural = []
            if analysis_matches:
                missing_structural = sorted(role for role in shape.structural_roles if role not in analysis["role_map"])
                shape_family = _variadic_role_family(shape.structural_roles)
                analysis_family = _variadic_role_family(tuple(sorted(analysis["role_map"]))) if analysis else ""
                if shape_family and shape_family == analysis_family:
                    missing_structural = []
            if not analysis_matches or missing_structural:
                structural_stable = False
            witness_binding_rows.append({
                "witness_text": event.text,
                "surface_roles": [slot.role for slot in slots],
                "structural_key": analysis["key"] if analysis else "",
                "structural_key_matches_cluster": analysis_matches,
                "structural_role_map": analysis["role_map"] if analysis else {},
                "missing_structural_roles": missing_structural,
                "structural_evidence": analysis["evidence"] if analysis else {},
            })
        semantic_structural = structural_key.startswith(("struct:cmpdiff", "struct:cmpratio", "struct:partwhole_ratio", "struct:change_delta"))
        use_structural_roles = bool(structural_stable and not multiset_stable and shape.structural_roles and not semantic_structural)
        roles = shape.structural_roles if use_structural_roles else legacy_roles
        role_binding_mode = "structural_abstract" if use_structural_roles else "legacy_exact_surface_roles"
        structural_legacy_role_aliases = {concrete_role: abstract_role for abstract_role, concrete_role in shape.structural_role_map}
        space = enumerate_hypotheses(roles, shape.target_key, tuple(event.text for event in cluster["events"]))
        binding_evidence = {
            "identity_basis": "adjacent_context_when_duplicate_units",
            "unit_basis": "generic unit table plus repeated multi-character unit inference; no family role lexicon",
            "target_key": shape.target_key,
            "target_evidence": "target word scopes the legacy exact signature but is not treated as a correctness signal; r18 activation uses the structural key when present",
            "role_multiset_stable": multiset_stable,
            "surface_order_variants": [" < ".join(variant) for variant in sorted(order_variants)],
            "order_inversion_observed": len(order_variants) > 1,
            "identity_sources": {
                role: {"identity": row["identity"], "sources": sorted(row["sources"])}
                for role, row in sorted(identity_sources.items())
            },
            "structural_grouping": {
                "structural_group_key": structural_key,
                "structural_compatible_keys": list(structural_compatible_keys),
                "entity_identity_abstracted": True,
                "role_binding_mode": role_binding_mode,
                "structural_roles": list(shape.structural_roles),
                "legacy_exact_roles": list(legacy_roles),
                "structural_legacy_role_aliases": structural_legacy_role_aliases,
                "structural_stable_across_witnesses": structural_stable,
                "member_exact_signatures": list(cluster.get("member_exact_signatures", [])),
                "structural_member_rows": cluster.get("structural_member_rows", []),
                "witness_bindings": witness_binding_rows,
            },
        }
        legacy_exact_lineage = {
            exact_signature: "hspace-" + hashlib.sha256(exact_signature.encode("utf-8")).hexdigest()[:12]
            for exact_signature in cluster.get("member_exact_signatures", [])
        }
        binding_evidence["structural_grouping"]["legacy_exact_proposal_lineage"] = legacy_exact_lineage
        binding_evidence["structural_grouping"]["lineage_consolidation"] = {
            "legacy_exact_lineage_count": len(legacy_exact_lineage),
            "consolidated_into_structural_cluster": len(legacy_exact_lineage) > 1,
            "meaning": "legacy exact proposal ids are lineage handles for the pre-r18 surface signatures; r18 groups those signatures structurally instead of silently discarding them",
        }
        digest = hashlib.sha256(cluster["signature"].encode("utf-8")).hexdigest()[:12]
        proposal_id = "hspace-" + digest
        semantic_negative_structure = structural_key.startswith("struct:heterogeneous_aggregate:")
        tree_parent = generated_rule_parent_path({"structural_group_key": structural_key})
        tree_attachment = tree_path_text((tree_parent, proposal_id))
        proposal = Proposal(
            proposal_id,
            "generated_rule",
            {
                "rule_type": "oracle_selected_hypothesis_space.v2",
                "space_schema_version": "v3_sequence_final_state_2026_r21_repair",
                "space_version_lineage": {
                    "v1": "binary pairwise multiply/divide plus dimension-compatible binary add/subtract/absdiff",
                    "v2": "adds explicit variadic add_n, sequence_net, and sequence_cumulative_direction rows when witness structural analysis is variadic; binary rows remain for audit compatibility",
                    "v3": "adds sequence_final_state as a distinct variadic row after r21-200 showed final-state questions outside the v2 space; net and cumulative rows remain distinct",
                    "gate_policy": "oracle may select only rows present in the versioned space; absence of a legal variadic row is a reproducible space defect, not permission to bypass the gate",
                },
                "target_key": shape.target_key,
                "canonical_target_key": shape.canonical_target_key or shape.target_key,
                "cluster_signature": cluster["signature"],
                "structural_group_key": structural_key,
                "tree_attachment_parent": tree_parent,
                "tree_attachment_address": tree_attachment,
                "attachment_address": tree_attachment,
                "shadow_attachment_witnesses": [
                    {
                        "text": event.text,
                        "path": list(event.path or ()),
                        "parent_node": event.parent_node,
                        "unclaimed_reason": event.unclaimed_reason or event.reason,
                        "attachment_address": event.attachment_address,
                    }
                    for event in cluster["events"]
                ],
                "structural_compatible_keys": list(structural_compatible_keys),
                "structural_roles": list(shape.structural_roles),
                "structural_legacy_role_aliases": structural_legacy_role_aliases,
                "role_binding_mode": role_binding_mode,
                "hypothesis_space": space,
                "selected_hypothesis": None,
                "space_size": len(space),
                "uncertainty_type": "space_not_answer",
                "semantic_negative_structure": semantic_negative_structure,
                "semantic_negative_evidence": {
                    "active": semantic_negative_structure,
                    "policy": "empty hypothesis space when compositional evidence proves that the lexicalized aggregation operation is dimensionally illegal",
                    "witness_binding_rows": witness_binding_rows if semantic_negative_structure else [],
                },
                "binding_evidence": binding_evidence,
                "operation_space_audit": {
                    "operations": ["multiply", "divide", "subtract", "add", "absdiff", "add_n", "sequence_net", "sequence_cumulative_direction", "sequence_final_state"],
                    "extension": "additive and undirected-difference operations are enumerated generically only for unit pairs that are identical or dimensionally convertible with an auditable source; variadic rows are present only when compositional witness structure is variadic",
                    "family_specific": False,
                    "additive_scale_policy": "enumerate_all_scales_and_require_oracle_rejection",
                    "additive_scale_rationale": "post-operation scaling may encode output-unit or presentation conversion, so the machine does not silently decide meaningfulness; every scaled additive or scaled absolute-difference case remains an explicitly unverified hypothesis for the oracle to reject or select",
                    "arity_boundary": "binary pairwise operations only in legacy v1 rows; v2 adds variadic aggregate and change-sequence rows that are explicitly unbounded within their semantic structural relation, while unrelated numeric collections do not gain fake variadic coverage",
                    "subtraction_direction_basis": "semantic identity roles when available, explicit left/right slot binding, and visible order-only fallback when no identity can be extracted",
                    "undirected_operation_policy": "absdiff is canonicalized once per unordered role pair and scale because exchanging operands cannot change |a-b|",
                    "undirected_binding_policy": "left/right direction review is explicitly non-semantic for absdiff, but binding review is not wholly exempt: role presence, semantic identity quality, target compatibility, and unit compatibility must still be audited before selection",
                    "enumeration_deduplication_policy": "deduplicate mathematically identical absdiff orientations to avoid semantic duplicate choices; directed operations and the legacy duplicated commutative add/multiply arrangements remain unchanged for audit compatibility",
                },
            },
            "relation_shadow_cluster",
            cluster["events"][0].insertion_point,
            negative_witnesses=[NegativeWitness(event.text) for event in cluster["events"]],
            origin_class=ProposalOrigin.GENERATED_NOT_SIGNED,
        )
        return self.gate.submit(proposal)


@dataclass(frozen=True)
class OracleSelectionRecord:
    proposal_id: str
    approver: str
    space_size: int
    selected_hypothesis: dict[str, Any] | None
    rejected_count: int
    action: str
    review_basis: dict[str, Any] | None = None
    timestamp: float = field(default_factory=time.time)


class OracleSelectionService:
    def __init__(self, gate: CrystallizationGate) -> None:
        self.gate = gate
        self.records: list[OracleSelectionRecord] = []

    def select(self, proposal_id: str, hypothesis_id: str, approver: str, review_basis: dict[str, Any] | None = None) -> tuple[OracleSelectionRecord, Any]:
        if not approver.strip():
            raise ValueError("oracle selection requires named approver")
        proposal = self.gate.pending[proposal_id]
        space = proposal.payload["hypothesis_space"]
        selected = next((item for item in space if item["hypothesis_id"] == hypothesis_id), None)
        if selected is None:
            raise ValueError("selected hypothesis is not in space")
        chosen = dict(selected)
        chosen["epistemic_status"] = "oracle_selected_not_truth_certified"
        proposal.payload["selected_hypothesis"] = chosen
        proposal.positive_cases = []
        premise_gate_replay_rows = []
        for witness in proposal.negative_witnesses:
            response = HypothesisRuleHandler(proposal)(witness.text, {})
            gate_action = (response.payload or {}).get("premise_gate", {}).get("action", "")
            premise_row = {
                "witness_text": witness.text,
                "status": response.status.value,
                "premise_gate_action": gate_action,
                "trigger_report_types": (response.payload or {}).get("premise_gate", {}).get("trigger_report_types", []),
            }
            premise_gate_replay_rows.append(premise_row)
            if gate_action == "suppress_answer" and response.status is ResponseStatus.NO_EVIDENCE:
                proposal.positive_cases.append(ReplayCase(witness.text, "no_evidence", None, "negative premise witness must suppress numeric output at approval replay"))
            elif gate_action == "corrected_answer" and response.status is ResponseStatus.ANSWERED:
                proposal.positive_cases.append(ReplayCase(witness.text, "answered", response.payload.get("result"), "explicit premise-corrected neutral-magnitude replay, not an ordinary directional answer"))
            else:
                proposal.positive_cases.append(ReplayCase(witness.text, "answered", response.payload.get("result"), "oracle-selected self-consistency replay, not ground truth"))
        proposal.payload["premise_gate_replay_rows"] = premise_gate_replay_rows
        record = OracleSelectionRecord(proposal_id, approver, len(space), dict(chosen), len(space) - 1, "select", review_basis)
        proposal.payload["oracle_selection_audit"] = {
            "tree_attachment_address": proposal.payload.get("tree_attachment_address", ""),
            "tree_attachment_parent": proposal.payload.get("tree_attachment_parent", ""),
            "space_size": record.space_size,
            "selected_hypothesis": record.selected_hypothesis,
            "rejected_count": record.rejected_count,
            "approver": record.approver,
            "review_basis": review_basis,
            "review_matrix_rows_cited": sorted((review_basis or {}).get("selected_rows", []) + (review_basis or {}).get("rejected_rows", [])),
            "unselected_retained_as_negative_evidence": True,
            "premise_gate_replay_rows": premise_gate_replay_rows,
        }
        self.records.append(record)
        approval = self.gate.approve(proposal_id, approver)
        return record, approval

    def reject_all(self, proposal_id: str, approver: str) -> OracleSelectionRecord:
        if not approver.strip():
            raise ValueError("oracle rejection requires named approver")
        proposal = self.gate.pending.pop(proposal_id)
        proposal.status = ProposalStatus.REJECTED
        size = proposal.payload.get("space_size", len(proposal.payload.get("hypothesis_space", [])))
        proposal.payload["oracle_rejection_audit"] = {"action": "reject_all", "approver": approver, "space_size": size, "rejected_count": size}
        self.gate.rejected_proposals[proposal_id] = proposal
        record = OracleSelectionRecord(proposal_id, approver, size, None, size, "reject_all")
        self.records.append(record)
        return record

    def request_more_evidence(self, proposal_id: str, approver: str, note: str = "") -> OracleSelectionRecord:
        if not approver.strip():
            raise ValueError("evidence request requires named approver")
        proposal = self.gate.pending[proposal_id]
        size = proposal.payload.get("space_size", len(proposal.payload.get("hypothesis_space", [])))
        proposal.payload.setdefault("evidence_requests", []).append({"approver": approver, "note": note})
        record = OracleSelectionRecord(proposal_id, approver, size, None, 0, "request_more_evidence")
        self.records.append(record)
        return record


def make_hypothesis_activator(control_plane: ControlPlane) -> Callable[[Proposal], None]:
    def activate(proposal: Proposal) -> None:
        handler = HypothesisRuleHandler(proposal)
        intent = "solve_" + proposal.proposal_id
        domain = handler.domain

        def recognizer(text: str) -> SyntaxAnalysis | None:
            slots = extract_numeric_slots(text)
            actual_target = target_key(text, slots)
            actual_canonical = _canonical_comparison_target(text, actual_target)
            structural_analysis = proposal_structural_analysis(proposal, text, slots)
            target_matches = hypothesis_target_accepted(proposal, actual_target, actual_canonical, structural_analysis)
            if not handler.disabled and handler.hypothesis is not None and target_matches and hypothesis_roles_available(proposal, handler.hypothesis, slots, structural_analysis):
                return SyntaxAnalysis(intent, tuple(), handler.target_key, text)
            return None

        recognizer.structural_compatible_keys = frozenset(proposal.payload.get("structural_compatible_keys") or (proposal.payload.get("structural_group_key"),))
        recognizer.structural_group_key = proposal.payload.get("structural_group_key")
        control_plane.syntax.generated_recognizers.append(recognizer)
        control_plane.simple.intent_domains[intent] = domain
        control_plane.detailed.handlers[domain] = handler
        tree_address = control_plane.attach_generated_rule(
            domain,
            handler,
            proposal.payload,
            leaf_name=proposal.proposal_id,
            growth_seed_texts=[row.get("text", "") for row in proposal.payload.get("shadow_attachment_witnesses", []) if row.get("text")],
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
            "status_history": [{"action": "active", "actor": "oracle", "timestamp": time.time(), "note": "oracle-selected hypothesis activated through gate"}],
            "rebuttals": [],
            "bare_reporter_counts": {},
        }
        if hasattr(control_plane, "rule_lifecycle"):
            control_plane.rule_lifecycle.register_rule(
                proposal.proposal_id,
                approved=True,
                actor="oracle",
                boundary_definition={
                    "structural_group_key": proposal.payload.get("structural_group_key"),
                    "selected_hypothesis_id": (proposal.payload.get("selected_hypothesis") or {}).get("hypothesis_id"),
                    "operation": (proposal.payload.get("selected_hypothesis") or {}).get("operation"),
                    "role_binding_mode": proposal.payload.get("role_binding_mode", "legacy_exact"),
                },
            )

    return activate
