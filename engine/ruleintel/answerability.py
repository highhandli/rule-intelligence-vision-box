"""Input-local answerability boundary analysis.

This module is deliberately separate from arithmetic hypothesis selection.  It
asks whether the input itself supplies the quantity, role binding, and dimensional
compatibility needed for a legal answer.  The analyses are family-level and
structural: they never key on benchmark ids, entity vocabulary, or expected
numeric truths.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from .premise_truth import ComparisonSemanticsExtractor
from .units import UnitConversionResolver


@dataclass(frozen=True)
class AnswerabilityIssue:
    issue_type: str
    family: str
    severity: str  # blocking / missing_slots
    message: str
    missing_slots: tuple[str, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "issue_type": self.issue_type,
            "family": self.family,
            "severity": self.severity,
            "message": self.message,
            "missing_slots": list(self.missing_slots),
            "details": dict(self.details),
        }


def _ratio_question(text: str) -> bool:
    fraction_marker = "几分之" + "几"
    percent_marker = "百分" + "之几"
    return bool(re.search(r"几倍|多少倍|占比|比重|比值|比率", text) or fraction_marker in text or percent_marker in text)


def _rate_question(text: str) -> bool:
    return bool(re.search(r"每|速度|速率|单价|效率|密度|单位时间", text))


def _absolute_quantity_question(text: str) -> bool:
    if re.search(r"相差|差多少|差几|多多少|少多少|变化多少|净变化|累计", text):
        return False
    return bool(re.search(r"(?:是|有)(?:多少|几)[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z%]{0,4}|多少[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z%]{1,4}", text))


def _relative_difference_only(text: str) -> bool:
    number = r"\d+(?:\.\d+)?"
    return bool(
        re.search(r"比[^，。；;？?]{1,16}(?:多|少|高|低|长|短|重|轻|贵|便宜)\s*" + number, text)
        or re.search(r"相差\s*" + number, text)
    )


def _bare_measure_question(text: str) -> bool:
    compact = re.sub(r"[\s，。；;：:？?！!、]", "", text)
    if not re.search(r"多少|几|有多", compact):
        return False
    measure = r"(?:长|高|重|宽|深|厚|大|快|慢|远|近|轻|矮|短|长度|重量|质量|体积|容积|温度|价格|数量|多少钱)"
    demonstrative = r"(?:这|那|该)?(?:根|条|段|个|只|辆|台|筐|块|种|箱|瓶|杯|袋)?[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]{1,10}"
    return bool(
        re.search(demonstrative + r"的?" + measure + r"(?:是|为)?(?:多少|几)", compact)
        or re.search(demonstrative + r"有多" + measure, compact)
        or re.search(measure + r"(?:是|为)?(?:多少|几)", compact)
    )


def inspect_answerability(text: str) -> list[AnswerabilityIssue]:
    """Return structural reasons why no ordinary numeric answer is entailed."""

    issues: list[AnswerabilityIssue] = []
    from .hypothesis_induction import extract_numeric_slots

    slots = extract_numeric_slots(text)
    resolver = UnitConversionResolver(text)
    semantics = ComparisonSemanticsExtractor().extract(text)

    if len(slots) == 1 and _relative_difference_only(text) and _absolute_quantity_question(text):
        issues.append(AnswerabilityIssue(
            issue_type="relational_underdetermination",
            family="trap_nodata",
            severity="missing_slots",
            message="输入只给出一个相对差量，没有给出可作为基准的先行数量；仅凭差量无法唯一推出被问对象的绝对数值",
            missing_slots=("基准对象的先行数量",),
            details={"numeric_slot_count": len(slots), "evidence": "relative_difference_without_absolute_anchor"},
        ))

    if not slots and _bare_measure_question(text):
        demonstrative = bool(re.search(r"[这那该](?:根|条|段|个|只|辆|台|筐|块|种|箱|瓶|杯|袋)?", text))
        issues.append(AnswerabilityIssue(
            issue_type="quantity_without_source",
            family="hallucination_control" if demonstrative else "trap_nodata",
            severity="missing_slots",
            message="问题请求一个具体量值，但当前输入没有给出该对象的先行数量或可审计来源；请补充对象及其量值",
            missing_slots=("被问对象的先行数量",),
            details={"evidence": "measure_question_without_numeric_source", "demonstrative_reference": demonstrative, "nodata_subtype": "no_data"},
        ))

    compact_change_text = re.sub(r"[\s，。；;：:？?！!、]", "", text)
    directional_change_compound = re.search(
        r"变化|改变|增减|升降|涨跌|上升|上行|上涨|升高|增加|增长|提升|提高|下降|下行|下跌|降低|减少|缩减|增了|减了|涨了|跌了",
        compact_change_text,
    )
    directional_quantity_nominal = re.search(r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]{0,3}[升增涨降跌上下](?:了)?(?:多少|几|量|幅度|幅)", compact_change_text)
    temporal_comparison_frame = re.search(r"前后|先后|比起初|比起始|比最初|较起初|较起始|较最初|原来.{0,4}现在|先前.{0,4}现在", compact_change_text)
    change_request = bool(directional_change_compound or directional_quantity_nominal or temporal_comparison_frame)
    if change_request:
        structural = None
        try:
            from .hypothesis_induction import structural_relation_analysis
            structural = structural_relation_analysis(text, slots)
        except Exception:
            structural = None
        structural_kind = str((structural or {}).get("kind", ""))
        has_temporal_structure = bool(semantics.change_assertions) or structural_kind.startswith("change_")
        if not slots:
            issues.append(AnswerabilityIssue(
                issue_type="change_source_missing",
                family="trap_nodata",
                severity="missing_slots",
                message="问题请求变化量，但当前输入没有任何可绑定的源数量或时间端点；请补充变化前后状态或有方向的变化步骤",
                missing_slots=("变化前/后数量或有方向的变化步骤",),
                details={"evidence": "change_question_without_numeric_source", "nodata_subtype": "no_data"},
            ))
        elif not has_temporal_structure:
            duplicate_static = len({(slot.identity or slot.role, slot.value, slot.unit) for slot in slots}) < len(slots)
            issues.append(AnswerabilityIssue(
                issue_type="static_measure_not_temporal_change",
                family="trap_nodata",
                severity="missing_slots",
                message="输入只有静态测量或重复陈述，没有所需的变化方向、变化步骤或前后时间端点；不能把当前值/重复值误当作变化量",
                missing_slots=("有方向的变化步骤或前后时间端点",),
                details={
                    "evidence": "static_or_repeated_measurement_without_change_step",
                    "nodata_subtype": "static_non_temporal",
                    "numeric_slot_count": len(slots),
                    "duplicate_static_measurement": duplicate_static,
                },
            ))

    if _ratio_question(text) and len(slots) == 2 and not semantics.part_whole_assertions and not _rate_question(text):
        first, second = sorted(slots, key=lambda slot: slot.position)
        if not resolver.compatible(first.unit, second.unit):
            issues.append(AnswerabilityIssue(
                issue_type="ratio_operand_incompatibility",
                family="incompat",
                severity="blocking",
                message=f"倍比/占比问题要求两个数量具有可比的共同量纲；当前单位{first.unit}与{second.unit}不可比，不能仅因出现两个数就相除",
                details={"left_unit": first.unit, "right_unit": second.unit, "evidence": "ratio_requires_common_dimension_or_explicit_rate_role", "nodata_subtype": "incomparable"},
            ))

    explicit_share_or_containment = bool(
        re.search(r"占|比重", text)
        or re.search(r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ebefA-Za-z]{1,12}(?:在|于)[^，。；;？?]{1,16}(?:中|里|内)", text)
        or re.search(r"其中|之中|里面|里边", text)
    )
    if _ratio_question(text) and explicit_share_or_containment and not semantics.part_whole_assertions:
        issues.append(AnswerabilityIssue(
            issue_type="partwhole_binding_unresolved",
            family="trap_nodata",
            severity="missing_slots",
            message="输入出现部分-整体/占比形式，但无法唯一绑定哪个数量是部分、哪个数量是整体；缺少明确的包含关系或整体槽位，不能改按普通倍比猜测",
            missing_slots=("明确的部分量与整体量绑定",),
            details={"evidence": "share_or_containment_marker_without_unique_argument_binding"},
        ))
    elif _ratio_question(text) and len(semantics.part_whole_assertions) > 1:
        issues.append(AnswerabilityIssue(
            issue_type="partwhole_binding_ambiguous",
            family="trap_nodata",
            severity="missing_slots",
            message="输入含有多个候选部分-整体绑定，当前问题没有唯一指明应使用哪一组部分量与整体量",
            missing_slots=("唯一的部分-整体绑定",),
            details={"candidate_count": len(semantics.part_whole_assertions)},
        ))

    return issues


def issue_payload(issues: list[AnswerabilityIssue]) -> dict[str, Any]:
    return {
        "format": "answerability_issues.v1",
        "issues": [issue.as_dict() for issue in issues],
        "blocking_count": sum(1 for issue in issues if issue.severity == "blocking"),
        "missing_slot_count": sum(1 for issue in issues if issue.severity == "missing_slots"),
    }
