"""Honest output transport contract.

The transport layer distinguishes three payload species: answer, evidence and
refusal/missing-slot output.  Input quantities may remain as bindings or
evidence in any species, but a final answer value may be present only in an
explicitly answered response.  The enforcement function is intentionally
auditable rather than cosmetic: when a latent final value is found in a
non-answer payload, the value is removed from the result channel *and* the
surfacing failure is recorded as a first-class defect instead of being silently
laundered.
"""
from __future__ import annotations

from typing import Any

from .core import Response, ResponseStatus

FINAL_RESULT_KEYS = ("result", "final_answer", "answer_value")


def final_result_keys_present(payload: dict[str, Any] | None) -> list[str]:
    payload = payload or {}
    return [key for key in FINAL_RESULT_KEYS if payload.get(key) is not None]


def output_payload_species(response: Response) -> str:
    if response.status is ResponseStatus.ANSWERED:
        return "answer_payload"
    if response.status is ResponseStatus.NEED_INPUT:
        return "missing_slot_payload"
    return "refusal_or_evidence_payload"


def inspect_output_protocol(response: Response) -> dict[str, Any]:
    payload = response.payload or {}
    result_keys = final_result_keys_present(payload)
    binding_has_result = bool(response.evidence and "result" in response.evidence.bindings)
    latent_in_nonanswer = response.status is not ResponseStatus.ANSWERED and bool(result_keys or binding_has_result)
    species = output_payload_species(response)
    violations: list[str] = []
    if latent_in_nonanswer:
        violations.append("final_answer_value_in_nonanswer_payload")
    if response.status is ResponseStatus.ANSWERED and not response.render().strip():
        violations.append("answered_response_without_visible_text")
    if response.status is not ResponseStatus.ANSWERED and not response.render().strip():
        violations.append("nonanswer_without_visible_explanation")
    return {
        "format": "output_transport_contract.v1",
        "payload_species": species,
        "status": response.status.value,
        "final_result_keys_present": result_keys,
        "result_binding_present": binding_has_result,
        "input_evidence_may_remain_separate": True,
        "latent_final_answer_in_nonanswer": latent_in_nonanswer,
        "violations": violations,
        "valid": not violations,
    }


def enforce_output_transport_contract(response: Response) -> Response:
    """Enforce the transport invariant without hiding the surfacing defect.

    Memory-reference rows may remain evidence in a non-answer, but they are
    explicitly labelled evidence-only so a downstream serializer cannot mistake
    a single recalled fact for an authorized final answer channel.

    Removing the final value is necessary for transport honesty, but it is not
    sufficient evidence of repair.  Therefore the returned payload records a
    machine-checkable ``latent_capability_surfacing_failure`` marker whenever
    this last-line enforcement had to act.  r28 probes require that target
    mechanism paths do not trigger the marker at all.
    """

    if response.status is not ResponseStatus.ANSWERED and (response.payload or {}).get("reference_resolution_chain") is not None:
        response.payload["reference_resolution_chain_transport"] = "evidence_only_not_final_answer"
    inspection = inspect_output_protocol(response)
    if not inspection["latent_final_answer_in_nonanswer"]:
        response.payload["output_protocol"] = inspection
        return response

    removed_keys = []
    for key in FINAL_RESULT_KEYS:
        if (response.payload or {}).get(key) is not None:
            response.payload.pop(key, None)
            removed_keys.append(key)
    removed_binding = False
    if response.evidence and "result" in response.evidence.bindings:
        response.evidence.bindings.pop("result", None)
        removed_binding = True
    inspection = inspect_output_protocol(response)
    inspection["latent_capability_surfacing_failure"] = {
        "detected": True,
        "removed_result_keys": removed_keys,
        "removed_result_binding": removed_binding,
        "meaning": "an internal final answer reached a non-answer transport payload; removal is a safety stop, not a semantic repair claim",
    }
    inspection["valid"] = True
    inspection["violations"] = []
    response.payload["output_protocol"] = inspection
    note = "输出协议拦截：内部候选最终值未获非答案状态授权，未作为答案传输；该拦截本身已记为浮出水面失败"
    if note not in response.footnotes:
        response.footnotes.append(note)
    return response
