"""Execution precondition gate for premise-truth violations.

Premise detection is only epistemically useful when it changes action.  This
module is the single generated-rule execution precondition: detected premise
conflicts either suppress numeric output with an auditable causal chain or, in
the narrow neutral-magnitude correction family, rewrite the answer as an
explicit premise correction.  It never silently converts a conflicted input
into an ordinary ``假设结果=<number>`` answer.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any, Iterable

from .core import Evidence, Provenance, Response, ResponseStatus, SlotBinding, canonical_json
from .epistemology import ensure_epistemology
from .premise_truth import ComparisonSemanticsExtractor, PremiseTruthReporter


def _report_dict(report: Any) -> dict[str, Any]:
    if isinstance(report, dict):
        return dict(report)
    if hasattr(report, "as_dict"):
        return report.as_dict()
    return {"report_type": "unknown", "message": repr(report)}


def normalize_premise_reports(reports: Iterable[Any] | None) -> list[dict[str, Any]]:
    rows = [_report_dict(report) for report in (reports or [])]
    for row in rows:
        row["premise_report_id"] = "pr-" + hashlib.sha256(canonical_json(row).encode("utf-8")).hexdigest()[:16]
    return rows


def inspect_premise_reports(text: str, reports: Iterable[Any] | None = None) -> list[dict[str, Any]]:
    if reports is None:
        reports = PremiseTruthReporter().inspect(text)
    return normalize_premise_reports(reports)


def _comparison_correction_license(text: str, report: dict[str, Any] | None = None) -> tuple[bool, dict[str, Any]]:
    """Classify deterministic comparative-order corrections.

    Neutral difference questions are correctable directly.  A directional
    magnitude question is also deterministically correctable when the observed
    endpoint order is a strict opposite: the false direction is explicitly
    rejected and the answer is reinterpreted as magnitude in the observed
    direction.  Equality remains non-correctable because no nonzero directional
    magnitude exists.
    """

    semantics = ComparisonSemanticsExtractor().extract(text)
    if len(semantics.comparative_assertions) != 1:
        return False, {"license": "rejected_not_unique_comparative_assertion"}
    assertion = semantics.comparative_assertions[0]
    assertion_surface = text[assertion.start:assertion.end]
    directional_question_inside_assertion = bool(re.search(r"多少|几多|几何|几", assertion.predicate or assertion_surface))
    outside = text[:assertion.start] + text[assertion.end:]
    directional_question_outside_assertion = bool(re.search(r"比[^，。；;？?]{0,16}(?:多少|几多|几何|几)", outside))
    directional_question = directional_question_inside_assertion or directional_question_outside_assertion
    undirected_difference_question = bool(re.search(r"相差|差距|差多少|差几多|差几何", outside))
    neutral = bool(undirected_difference_question and not directional_question)
    observed = str((report or {}).get("observed_order", ""))
    reverse_directional = False
    inverse_compositional_violation = bool(
        directional_question
        and not neutral
        and observed in {"subject_gt_object", "subject_lt_object"}
    )
    allowed = neutral or reverse_directional
    correction_mode = "neutral_difference" if neutral else ("reverse_directional_magnitude" if reverse_directional else "")
    detail = {
        "license": {
            "neutral_difference": "neutral_difference_question_after_order_correction",
            "reverse_directional_magnitude": "opposite_direction_magnitude_after_explicit_order_correction",
        }.get(correction_mode, "rejected_no_deterministic_difference_interpretation"),
        "correction_mode": correction_mode,
        "asserted_predicate": assertion.predicate,
        "directional_question_inside_assertion": directional_question_inside_assertion,
        "directional_question_outside_assertion": directional_question_outside_assertion,
        "undirected_difference_question_present": undirected_difference_question,
        "observed_order": observed,
        "assertion_span": [assertion.start, assertion.end],
    }
    return allowed, detail


def _change_correction_license(text: str, report: dict[str, Any] | None = None) -> tuple[bool, dict[str, Any]]:
    from .hypothesis_induction import directional_change_question, extract_numeric_slots, structural_relation_analysis

    sequence = structural_relation_analysis(text, extract_numeric_slots(text)) or {}
    sequence_kind = str(sequence.get("kind", ""))
    sequence_evidence = sequence.get("evidence") or {}
    sequence_directional = sequence_kind.startswith("change_sequence") and bool(sequence_evidence.get("cumulative_direction") or sequence_evidence.get("net_direction"))
    question_direction, question_predicate, direction_source = directional_change_question(text)
    asks_magnitude = bool(re.search(r"多少|几多|几何|几", text))
    observed = str((report or {}).get("observed_order", ""))
    neutral = question_direction == "unknown" and asks_magnitude and not sequence_directional

    reverse_directional = False
    reverse_source = ""
    if observed in {"increase", "decrease"}:
        if not sequence_kind.startswith("change_sequence") and question_direction in {"increase", "decrease"} and question_direction != observed:
            reverse_directional = True
            reverse_source = "endpoint_directional_question"
        elif sequence_kind == "change_sequence_net":
            # A directional net question presupposes the sign of the signed
            # sum. If the composed net is opposite, there is no net increase
            # or decrease magnitude to report; numeric reversal would disguise
            # the sign error.
            reverse_directional = False
            reverse_source = "net_directional_question_rejected_sign_presupposition"
        # A cumulative-direction question with no step in that direction is a
        # no-data boundary, not a correctable opposite-direction magnitude.
    correctable = neutral or reverse_directional
    correction_mode = "neutral_change_magnitude" if neutral else ("reverse_directional_magnitude" if reverse_directional else "")
    return correctable, {
        "license": {
            "neutral_change_magnitude": "neutral_change_magnitude_question_after_direction_correction",
            "reverse_directional_magnitude": "opposite_direction_magnitude_after_explicit_direction_correction",
        }.get(correction_mode, "rejected_no_deterministic_change_magnitude_interpretation"),
        "correction_mode": correction_mode,
        "question_direction": question_direction,
        "question_predicate": question_predicate,
        "direction_source": direction_source,
        "asks_magnitude": asks_magnitude,
        "sequence_directional_question": sequence_directional,
        "sequence_kind": sequence_kind,
        "observed_direction": observed,
        "reverse_source": reverse_source,
    }


def _observed_relation_text(row: dict[str, Any]) -> str:
    observed = str(row.get("observed_order", ""))
    mapping = {
        "subject_gt_object": f"{row.get('subject')}大于{row.get('object')}",
        "subject_lt_object": f"{row.get('subject')}小于{row.get('object')}",
        "subject_eq_object": f"{row.get('subject')}等于{row.get('object')}",
        "increase": "上升/增加",
        "decrease": "下降/减少",
        "unchanged": "未变化",
        "mixed": "混合变化",
        "part_gt_whole": "部分大于整体",
    }
    return mapping.get(observed, observed or "观察关系未命名")


def evaluate_premise_gate(text: str, reports: Iterable[Any] | None = None) -> dict[str, Any]:
    rows = inspect_premise_reports(text, reports)
    base = {
        "format": "premise_gate_decision.v1",
        "trigger_report_ids": [row["premise_report_id"] for row in rows],
        "trigger_report_types": [row.get("report_type") for row in rows],
        "premise_reports": rows,
    }
    if not rows:
        return dict(base, action="allow", blocking_reason="", correction=None, execution_effect="no premise violation detected")

    types = {row.get("report_type") for row in rows}
    correction = None
    if types == {"comparison_order_contradiction"}:
        first = rows[0]
        allowed, license_detail = _comparison_correction_license(text, first)
        if allowed:
            correction_mode = license_detail.get("correction_mode")
            if correction_mode == "reverse_directional_magnitude":
                correction_type = "comparative_order_reverse_directional_magnitude"
                corrected_premise = f"原比较方向不成立；显式改按观察到的相反方向（{_observed_relation_text(first)}）解释，并取该方向上的确定差值"
            else:
                correction_type = "comparative_order_neutral_difference"
                corrected_premise = f"不按原断言方向；按观察数量关系（{_observed_relation_text(first)}）取无向差值"
            correction = {
                "correction_type": correction_type,
                "license": license_detail,
                "corrected_premise": corrected_premise,
                "asserted_order": first.get("asserted_order"),
                "observed_order": first.get("observed_order"),
                "subject": first.get("subject"),
                "object": first.get("object"),
            }
    elif types == {"change_direction_contradiction"}:
        first = rows[0]
        allowed, license_detail = _change_correction_license(text, first)
        if allowed:
            correction_mode = license_detail.get("correction_mode")
            if correction_mode == "reverse_directional_magnitude":
                correction_type = "change_direction_reverse_directional_magnitude"
                corrected_premise = f"原变化方向预设不成立；显式改按端点观察到的{_observed_relation_text(first)}方向解释，并取该方向上的确定变化量"
            else:
                correction_type = "change_direction_neutral_magnitude"
                corrected_premise = f"不按原方向预设；按端点观察到的{_observed_relation_text(first)}方向取变化量"
            correction = {
                "correction_type": correction_type,
                "license": license_detail,
                "corrected_premise": corrected_premise,
                "asserted_order": first.get("asserted_order"),
                "observed_order": first.get("observed_order"),
                "subject": first.get("subject"),
                "object": first.get("object"),
            }

    if correction is not None:
        return dict(
            base,
            action="corrected_answer",
            blocking_reason="",
            correction=correction,
            execution_effect="numeric answer is legal only as an explicit premise-corrected neutral-magnitude answer",
        )

    reasons = []
    for row in rows:
        reasons.append(f"{row.get('report_type')}:{row.get('asserted_order')}≠observed:{row.get('observed_order')}")
    return dict(
        base,
        action="suppress_answer",
        blocking_reason="；".join(reasons),
        correction=None,
        execution_effect="ordinary numeric answer forbidden; legal outputs are conflict report, explained refusal, or missing-slot prompt",
    )


def _clean_number(value: int | float) -> int | float:
    number = float(value)
    return int(number) if number.is_integer() else number


def _result_is_numeric(response: Response) -> bool:
    return response.status is ResponseStatus.ANSWERED and isinstance((response.payload or {}).get("result"), (int, float))


def _augment_allow_chain(response: Response, decision: dict[str, Any]) -> None:
    chain = (response.payload or {}).get("approval_causal_chain")
    if not chain:
        return
    chain["premise_gate_execution"] = {
        "action": "allow",
        "reason": "no premise violation detected at generated-rule execution precondition",
        "trigger_report_ids": [],
    }
    links = chain.setdefault("ordered_causal_links", [])
    if "premise_gate_execution_precondition_allow" not in links:
        try:
            links.insert(links.index("answer"), "premise_gate_execution_precondition_allow")
        except ValueError:
            links.append("premise_gate_execution_precondition_allow")


def enforce_premise_gate(text: str, response: Response, reports: Iterable[Any] | None = None) -> Response:
    """Apply the execution precondition to a candidate response.

    The function is idempotent.  Terminal corrected/suppressed responses are
    returned unchanged when the control plane performs its independent
    fail-closed check after a generated handler has already applied the gate.
    """

    existing = (response.payload or {}).get("premise_gate") or {}
    if existing.get("action") in {"allow", "corrected_answer", "suppress_answer"} and existing.get("terminal"):
        return response

    decision = evaluate_premise_gate(text, reports)
    decision["terminal"] = True
    if decision["action"] == "allow":
        response.payload["premise_gate"] = decision
        _augment_allow_chain(response, decision)
        return response

    envelope_reports = decision["premise_reports"]
    if response.premise_truth is None:
        response.premise_truth = {"violated": True, "count": len(envelope_reports), "mode": "execution_gate", "detector_ids": sorted({str(row.get("detector_id")) for row in envelope_reports}), "reports": envelope_reports}

    if not _result_is_numeric(response):
        response.payload["premise_gate"] = decision
        response.payload["epistemic_conflict_visible"] = True
        if decision["action"] == "suppress_answer":
            response.payload["approval_to_suppression_causal_chain"] = {
                "format": "approval_to_premise_suppression_causal_chain.v1",
                "proposal_id": response.evidence.rule_id,
                "activation_rule_id": response.evidence.rule_id,
                "premise_report_ids": decision["trigger_report_ids"],
                "ordered_causal_links": [
                    "runtime_structural_binding",
                    "premise_gate_execution_precondition",
                    "negative_premise_report_matched",
                    "ordinary_numeric_answer_suppressed",
                    "explicit_conflict_refusal",
                ],
                "negative_evidence_references": [
                    {
                        "premise_report_id": row["premise_report_id"],
                        "report_type": row.get("report_type"),
                        "detector_id": row.get("detector_id"),
                        "asserted_order": row.get("asserted_order"),
                        "observed_order": row.get("observed_order"),
                    }
                    for row in envelope_reports
                ],
                "suppression_reason": "numeric output was never legal on the conflicted boundary instance",
            }
        return ensure_epistemology(response, text)

    original_payload = response.payload
    original_result = original_payload.get("result")
    unit = original_payload.get("unit", "")
    report_messages = "；".join(str(row.get("message")) for row in envelope_reports)
    approval_chain = original_payload.get("approval_causal_chain") or {}
    causal_common = {
        "proposal_id": approval_chain.get("proposal_id") or response.evidence.rule_id,
        "selected_hypothesis_id": approval_chain.get("selected_hypothesis_id") or (original_payload.get("hypothesis") or {}).get("hypothesis_id"),
        "activation_rule_id": response.evidence.rule_id,
        "approval_causal_chain_present": bool(approval_chain),
        "approver": approval_chain.get("approver"),
        "premise_report_ids": decision["trigger_report_ids"],
    }

    if decision["action"] == "corrected_answer":
        corrected = _clean_number(abs(float(original_result)))
        correction = dict(decision["correction"] or {})
        correction.update({
            "original_assertion_rejected_as_actionable_premise": True,
            "corrected_result_semantics": "undirected magnitude after replacing the false ordering/direction premise with the observed relation",
            "ordinary_numeric_answer_suppressed": True,
        })
        decision["execution_effect"] = "ordinary directional answer suppressed; explicit premise-corrected magnitude emitted"
        response.payload["result"] = corrected
        response.payload["premise_correction"] = correction
        response.payload["premise_gate"] = decision
        response.payload["answer_kind"] = "premise_corrected_neutral_magnitude"
        response.payload["approval_to_correction_causal_chain"] = dict(
            causal_common,
            format="approval_to_premise_correction_causal_chain.v1",
            ordered_causal_links=[
                "oracle_approval",
                "generated_recognizer_activation",
                "runtime_structural_binding",
                "premise_gate_execution_precondition",
                "neutral_magnitude_correction_license_verified",
                "false_direction_premise_replaced_by_observed_relation",
                "explicit_corrected_answer",
            ],
        )
        if "answer_semantics" in response.payload:
            response.payload.pop("answer_semantics", None)
            response.payload["superseded_answer_semantics"] = {"present": True, "numeric_values_removed": True, "reason": "directional sign convention is not valid under a false direction premise"}
        if "result" in response.evidence.bindings:
            old = response.evidence.bindings["result"]
            response.evidence.bindings["result"] = SlotBinding(
                "result",
                corrected,
                unit,
                Provenance("derived", rule_id=response.evidence.rule_id, parents=old.provenance.parents, note="premise-corrected undirected magnitude"),
            )
        conflict = report_messages or decision["blocking_reason"]
        response.text = f"前提冲突说明：{conflict}；纠正前提：{correction.get('corrected_premise')}；修正后结果={corrected}{unit}"
        response.with_footnote("该数值仅在显式前提修正语义下成立，不是原方向预设的普通答案")
        return ensure_epistemology(response, text)

    suppression_chain = dict(
        causal_common,
        format="approval_to_premise_suppression_causal_chain.v1",
        ordered_causal_links=[
            "oracle_approval",
            "generated_recognizer_activation",
            "runtime_structural_binding",
            "premise_gate_execution_precondition",
            "negative_premise_report_matched",
            "ordinary_numeric_answer_suppressed",
            "explicit_conflict_refusal",
        ],
        negative_evidence_references=[
            {
                "premise_report_id": row["premise_report_id"],
                "report_type": row.get("report_type"),
                "detector_id": row.get("detector_id"),
                "asserted_order": row.get("asserted_order"),
                "observed_order": row.get("observed_order"),
            }
            for row in envelope_reports
        ],
        suppression_reason="premise gate marked the input conflicted; oracle approval licenses a candidate structure, not numeric output on an out-of-scope instance",
    )
    suppressed_payload = {
        "origin_class": original_payload.get("origin_class"),
        "hypothesis": original_payload.get("hypothesis"),
        "structural_activation": original_payload.get("structural_activation"),
        "premise_gate": decision,
        "approval_to_suppression_causal_chain": suppression_chain,
        "suppressed_generated_answer": {
            "rule_id": response.evidence.rule_id,
            "ordinary_numeric_output_suppressed": True,
            "numeric_value_not_emitted": True,
            "suppression_reason_refs": decision["trigger_report_ids"],
        },
        "epistemic_conflict_visible": True,
    }
    refusal = Response(
        ResponseStatus.NO_EVIDENCE,
        text=f"前提冲突，拒答：{report_messages or decision['blocking_reason']}",
        reason="premise_gate_suppressed_generated_answer",
        domain=response.domain,
        payload=suppressed_payload,
        evidence=Evidence(rule_id=response.evidence.rule_id, rule_version=response.evidence.rule_version, strength=response.evidence.strength),
        premise_truth=response.premise_truth,
    )
    refusal.trace = list(response.trace)
    return ensure_epistemology(refusal, text)
