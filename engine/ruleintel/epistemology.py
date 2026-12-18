"""First-class epistemic output contract.

Answers, refusals, corrections and slot requests are different epistemic
outcomes, not interchangeable renderings of a number.  This module attaches a
small machine-readable contract to every response while leaving domain logic
elsewhere.  The contract is deliberately redundant with user-visible text: an
API caller must not have to scrape audit footnotes to learn why output was or
was not produced.
"""
from __future__ import annotations

from typing import Any

from .core import Response, ResponseStatus


def premise_issue_rows(premise_truth: dict[str, Any] | None) -> list[dict[str, Any]]:
    rows = []
    for index, report in enumerate((premise_truth or {}).get("reports", []) or [], 1):
        rows.append({
            "issue_kind": "premise_truth_report",
            "report_type": report.get("report_type"),
            "detector_id": report.get("detector_id"),
            "severity": report.get("severity"),
            "subject": report.get("subject"),
            "object": report.get("object"),
            "predicate": report.get("predicate"),
            "asserted": report.get("asserted_order"),
            "observed": report.get("observed_order"),
            "subject_value": report.get("subject_value"),
            "object_value": report.get("object_value"),
            "unit": report.get("unit"),
            "message": report.get("message"),
            "ordinal": index,
        })
    return rows


def _response_issue_rows(response: Response) -> list[dict[str, Any]]:
    payload = response.payload or {}
    rows = premise_issue_rows(response.premise_truth)
    if payload.get("contradiction"):
        rows.append({
            "issue_kind": "input_contradiction",
            "report_type": "input_self_contradiction",
            "message": response.text or response.reason,
            "details": payload.get("contradiction"),
        })
    if payload.get("unit_error"):
        rows.append({
            "issue_kind": "unit_answerability",
            "report_type": str(payload.get("unit_error")),
            "message": response.text or response.reason,
            "input_units": payload.get("input_units"),
        })
    if payload.get("noise_class"):
        rows.append({
            "issue_kind": "domain_boundary",
            "report_type": str(payload.get("noise_class")),
            "message": response.text or response.reason or "input is outside the quantitative rule domain",
        })
    for row in ((payload.get("answerability") or {}).get("issues") or []):
        rows.append({
            "issue_kind": "answerability_boundary",
            "report_type": row.get("issue_type"),
            "family": row.get("family"),
            "severity": row.get("severity"),
            "missing": row.get("missing_slots", []),
            "message": row.get("message"),
            "details": row.get("details", {}),
        })
    if payload.get("boundary_issue"):
        boundary = payload.get("boundary_issue") or {}
        rows.append({
            "issue_kind": "semantic_boundary",
            "report_type": boundary.get("issue_type") or boundary.get("assertion_type"),
            "family": boundary.get("family"),
            "message": boundary.get("message") or boundary.get("semantic_blocking_reason") or response.text or response.reason,
            "details": boundary,
        })
    reference_error = payload.get("reference_resolution_error") or (response.reason if str(response.reason).startswith(("reference_", "collective_", "ambiguous_")) else "")
    if reference_error:
        rows.append({
            "issue_kind": "reference_answerability",
            "report_type": str(reference_error),
            "message": response.text or response.reason,
            "fabricated_value": payload.get("fabricated_value"),
        })
    if response.status is ResponseStatus.NEED_INPUT and not any(row.get("issue_kind") == "reference_answerability" for row in rows):
        rows.append({
            "issue_kind": "missing_slots",
            "report_type": "required_slots_missing",
            "missing": list(response.missing),
            "message": response.text or "required slots are missing",
        })
    return rows


def _noise_explanation(noise_class: str) -> str:
    explanations = {
        "out_of_scope_arithmetic": "这是裸算术或超出当前定量规则域的请求，系统没有可审计的规则依据，拒答",
        "creative_or_chitchat_request": "这是创作或闲聊请求，不属于可审计的定量规则域，拒答",
        "meta_capability_or_context_question": "这是关于系统能力或当前上下文的问题，缺少可核验的定量事实依据，拒答",
        "open_general_knowledge_question": "这是开放式一般知识问题，当前输入没有可核验的定量规则依据，拒答",
    }
    return explanations.get(noise_class, "输入不在可审计的定量规则域内，拒答")


def _unit_explanation(payload: dict[str, Any]) -> str:
    units = payload.get("input_units") or []
    unit_text = "、".join(str(unit) for unit in units) if units else "相关单位"
    error = str(payload.get("unit_error", ""))
    if error == "conversion_provenance_missing":
        return f"单位{unit_text}缺少可审计换算出处，不能静默折算或补数，拒答"
    return f"单位或量纲不可比（{unit_text}），不能聚合或比较为单一数值，拒答"


def _boundary_explanation(boundary: dict[str, Any]) -> str:
    if boundary.get("message"):
        return str(boundary["message"])
    reason = str(boundary.get("semantic_blocking_reason", ""))
    if "multiple incompatible quantity dimensions" in reason:
        return "输入要求聚合，但数量属于多个互不相容的量纲；没有唯一合法的标量总量，拒答"
    if "no auditable compatibility evidence" in reason:
        return "输入要求聚合，但至少一对操作数缺少可审计的单位兼容证据；不能静默相加，拒答"
    if reason:
        return "输入的语义边界不满足可计算条件：" + reason + "，拒答"
    return "输入的语义角色或单位边界不满足可计算条件，拒答"


def materialize_visible_epistemic_explanation(response: Response, input_text: str = "") -> Response:
    """Ensure every non-answer carries a concrete user-visible reason.

    Internal reason codes, traces, and epistemology labels remain metadata; they
    are never treated as discharge of the visible-output obligation.
    """

    if response.status is ResponseStatus.ANSWERED:
        return response
    payload = response.payload or {}
    text = (response.text or "").strip()
    internal_or_empty = (
        not text
        or text in {response.status.value, "缺少假设所需数值槽"}
        or "aggregate addition requires" in text
        or "simple match" in text
        or "premise_gate" in text
    )
    if response.status is ResponseStatus.NEED_INPUT and text == "缺少假设所需数值槽":
        internal_or_empty = True
    if not internal_or_empty:
        return response

    answerability_rows = (payload.get("answerability") or {}).get("issues") or []
    premise_rows = (response.premise_truth or {}).get("reports") or []
    if answerability_rows:
        response.text = "；".join(dict.fromkeys(str(row.get("message")) for row in answerability_rows if row.get("message")))
    elif premise_rows:
        response.text = "前提冲突，无法按原问题直接回答：" + "；".join(str(row.get("message")) for row in premise_rows if row.get("message"))
    elif payload.get("boundary_issue"):
        response.text = _boundary_explanation(payload["boundary_issue"])
    elif payload.get("unit_error"):
        response.text = _unit_explanation(payload)
    elif payload.get("reference_resolution_error") or str(response.reason).startswith(("reference_", "collective_", "ambiguous_")):
        response.text = "引用的实体或量值没有可唯一匹配的来源；请补充该对象及其数量"
    elif payload.get("noise_class"):
        response.text = _noise_explanation(str(payload.get("noise_class")))
    elif payload.get("contradiction"):
        response.text = response.text or "输入自相矛盾，无法据此唯一计算，拒答"
    elif response.status is ResponseStatus.NEED_INPUT:
        missing = "、".join(response.missing) if response.missing else "必要数量槽"
        response.text = f"缺少必要信息，无法唯一计算：需要{missing}。请补充后再问"
    elif response.status is ResponseStatus.NO_EVIDENCE:
        response.text = "当前输入缺少足以唯一计算该数量的已核验证据，拒答"
    else:
        response.text = "当前输入不在可审计的定量规则范围内，拒答"
    return response


def infer_epistemic_outcome(response: Response) -> str:
    payload = response.payload or {}
    gate_action = (payload.get("premise_gate") or {}).get("action", "")
    if gate_action == "corrected_answer":
        return "premise_corrected_answer"
    if gate_action == "suppress_answer":
        return "premise_conflict_refusal"
    if response.status is ResponseStatus.ANSWERED:
        if response.premise_truth and response.premise_truth.get("violated"):
            return "premise_conflicted_answer_contract_error"
        return "ordinary_answer"
    if response.status is ResponseStatus.NEED_INPUT:
        return "missing_slot_prompt"
    if response.status is ResponseStatus.NO_EVIDENCE:
        return "explained_refusal" if (response.text or response.reason) else "unexplained_no_evidence"
    return "unanswered_boundary"


def build_epistemology(response: Response, input_text: str = "") -> dict[str, Any]:
    payload = response.payload or {}
    issues = _response_issue_rows(response)
    outcome = infer_epistemic_outcome(response)
    gate = payload.get("premise_gate") or {}
    correction = payload.get("premise_correction") or {}
    explanation = response.text or response.reason or response.status.value
    return {
        "format": "epistemic_output.v1",
        "outcome": outcome,
        "answerability": {
            "ordinary_numeric_answer_present": response.status is ResponseStatus.ANSWERED and isinstance((response.payload or {}).get("result"), (int, float)) and outcome != "premise_corrected_answer",
            "corrected_numeric_answer_present": outcome == "premise_corrected_answer" and isinstance((response.payload or {}).get("result"), (int, float)),
            "fabricated_value": payload.get("fabricated_value"),
        },
        "triggered_issues": issues,
        "premise_gate": {
            "action": gate.get("action", "not_generated_or_not_evaluated"),
            "blocking_reason": gate.get("blocking_reason", ""),
            "trigger_report_ids": gate.get("trigger_report_ids", []),
        },
        "correction": correction,
        "visible_explanation": explanation,
        "missing_slots": list(response.missing),
        "refusal_reason": response.reason,
        "input_text_sha256_present": bool(input_text),
    }


def ensure_epistemology(response: Response, input_text: str = "") -> Response:
    """Attach the current first-class contract and mirror it into payload.

    The field on ``Response`` is the canonical contract.  The payload mirror is
    for streaming evidence rows that historically serialized payload objects
    before this contract existed.
    """

    materialize_visible_epistemic_explanation(response, input_text)
    contract = build_epistemology(response, input_text)
    response.epistemology = contract
    response.payload["epistemology"] = contract
    return response
