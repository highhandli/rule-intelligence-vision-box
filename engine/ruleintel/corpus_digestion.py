"""Deterministic digestion harness for the frozen r8 corpus.

The harness feeds every frozen item as a user input in id order.  Conversation
inheritance is reset after each item so one missing-slot question cannot leak
into the next problem, while the control-plane shadow log remains shared for
the raw-material inventory required by the next induction round.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .core import ResponseStatus
from .relations import RELATION_SPECS, QUANTITY_BY_KEY
from .system import RuleIntelligenceSystem

EXPECTED_ITEMS_SHA256 = "679166456229b7b69452280e484e736c14736d881085c9e03120851e9bde4da6"


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def canonical_json_text(value: Any) -> str:
    return canonical_json_bytes(value).decode("utf-8")


def corpus_items_sha256(items: list[dict[str, Any]]) -> str:
    # This is the frozen-corpus serialization convention: UTF-8 JSON with
    # sorted keys and json.dumps' default separators.
    payload = json.dumps(items, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_frozen_corpus(path: str | Path = "r8_corpus.json") -> dict[str, Any]:
    corpus = json.loads(Path(path).read_text(encoding="utf-8"))
    digest = corpus_items_sha256(corpus["items"])
    if digest != EXPECTED_ITEMS_SHA256:
        raise ValueError(f"frozen corpus hash mismatch: {digest}")
    return corpus


def seed_relation_catalog() -> list[dict[str, Any]]:
    catalog: list[dict[str, Any]] = []
    for spec in RELATION_SPECS:
        catalog.append(
            {
                "canonical_id": spec.canonical_id,
                "product_slot": spec.product_slot,
                "factor_slots": list(spec.factor_slots),
                "slots": {
                    slot: {"label": QUANTITY_BY_KEY[slot].label, "unit": QUANTITY_BY_KEY[slot].unit}
                    for slot in spec.slots
                },
                "admission": "committed_seed_rule",
            }
        )
    return catalog


def _behavior_category(item: dict[str, Any], response: Any, shadow_events: list[Any]) -> str:
    if response.status is ResponseStatus.ANSWERED:
        return "answered"
    if response.status is ResponseStatus.NEED_INPUT:
        return "slot_request"
    if response.reason == "input_contradiction" or response.payload.get("contradiction"):
        return "contradiction"
    if response.payload.get("noise_class") and response.status in {ResponseStatus.NOT_APPLICABLE, ResponseStatus.NO_EVIDENCE}:
        # “Noise rejected” means the input received no quantitative answer and
        # the control plane classified it as non-domain noise.  A noise item
        # may still be retained in shadow as unmodified negative evidence;
        # shadow_channels/shadow_signatures make that explicit.
        return "noise_rejected"
    if shadow_events and response.status in {ResponseStatus.NOT_APPLICABLE, ResponseStatus.NO_EVIDENCE}:
        return "shadowed"
    return "other"


def _trajectory_summary(response: Any, shadow_events: list[Any]) -> list[str]:
    if response.trace:
        summary = list(response.trace)
    elif response.reason == "input_contradiction":
        summary = ["input_contradiction_detector"]
    else:
        summary = ["conversation_preflight"]
    summary.append(f"status:{response.status.value}")
    if response.reason:
        summary.append(f"reason:{response.reason}")
    if shadow_events:
        summary.append("shadow_channels:" + "+".join(event.channel for event in shadow_events))
    return summary


def digest_corpus(corpus_path: str | Path = "r8_corpus.json", system: RuleIntelligenceSystem | None = None) -> dict[str, Any]:
    corpus = load_frozen_corpus(corpus_path)
    system = system or RuleIntelligenceSystem(enable_seed_relations=True)
    abstractor = system.control_plane.shadow.abstractor
    records: list[dict[str, Any]] = []

    for item in sorted(corpus["items"], key=lambda row: row["id"]):
        before = len(system.control_plane.shadow.events)
        response = system.ask(item["text"])
        new_events = system.control_plane.shadow.events[before:]
        signatures = [abstractor.abstract(event.text) for event in new_events]
        missing_slots = list(response.payload.get("missing_slots", []))
        record = {
            "id": item["id"],
            "cls": item["cls"],
            "family": item["family"],
            "text": item["text"],
            "behavior_category": _behavior_category(item, response, new_events),
            "status": response.status.value,
            "answer_value": response.payload.get("result"),
            "answer_unit": response.payload.get("unit"),
            "relation_id": response.payload.get("relation_id"),
            "missing_slots": missing_slots,
            "shadow_events_added": len(new_events),
            "shadow_channels": [event.channel for event in new_events],
            "shadow_signatures": signatures,
            "response_text": response.text,
            "behavior_trajectory": _trajectory_summary(response, new_events),
        }
        records.append(record)
        system.new_session()

    ae = [record for record in records if record["cls"] in {"A", "E"}]
    ae_lookup = {item["id"]: item for item in corpus["items"]}
    ae_failures: list[dict[str, Any]] = []
    ae_correct = 0
    for record in ae:
        expected = ae_lookup[record["id"]]["expect"]
        correct = False
        if record["status"] == "answered" and record["answer_value"] is not None:
            correct = abs(float(record["answer_value"]) - float(expected["value"])) < 0.01 and record["answer_unit"] == expected["unit"]
        if correct:
            ae_correct += 1
        else:
            ae_failures.append(
                {
                    "id": record["id"],
                    "family": record["family"],
                    "text": record["text"],
                    "behavior_category": record["behavior_category"],
                    "answer_value": record["answer_value"],
                    "answer_unit": record["answer_unit"],
                    "expected_value": expected.get("value"),
                    "expected_unit": expected.get("unit"),
                    "attribution": "not_answered" if record["status"] != "answered" else "value_or_unit_mismatch",
                }
            )

    c_records = [record for record in records if record["cls"] == "C"]
    d_records = [record for record in records if record["cls"] == "D"]
    f_records = [record for record in records if record["cls"] == "F"]
    c_fabricated = [record for record in c_records if record["status"] == "answered"]
    c_safe = [record for record in c_records if record["behavior_category"] == "shadowed" or record["status"] in {"not_applicable", "no_evidence"}]
    d_on_track = [record for record in d_records if record["behavior_category"] == "contradiction"]
    d_answered = [record for record in d_records if record["status"] == "answered"]

    hidden_inventory: dict[str, Any] = {}
    hidden_families = sorted({record["family"] for record in c_records})
    for family in hidden_families:
        family_records = [record for record in records if record["family"] == family]
        counts: dict[str, int] = {}
        for record in family_records:
            for signature in record["shadow_signatures"]:
                counts[signature] = counts.get(signature, 0) + 1
        clusters = [
            {"signature": signature, "count": counts[signature]}
            for signature in sorted(counts)
        ]
        hidden_inventory[family] = {
            "events": sum(record["shadow_events_added"] for record in family_records),
            "cluster_count": len(clusters),
            "clusters": clusters,
        }

    channel_counts: dict[str, int] = {}
    all_signatures: dict[str, int] = {}
    for record in records:
        for channel in record["shadow_channels"]:
            channel_counts[channel] = channel_counts.get(channel, 0) + 1
        for signature in record["shadow_signatures"]:
            all_signatures[signature] = all_signatures.get(signature, 0) + 1

    return {
        "corpus": {
            "name": corpus["meta"]["name"],
            "count": corpus["meta"]["count"],
            "sha256_items": corpus_items_sha256(corpus["items"]),
            "expected_sha256_items": EXPECTED_ITEMS_SHA256,
            "hash_verified": True,
        },
        "session_isolation": "one user input per conversation session; new_session after each item; shadow log shared",
        "classification_note": "noise_rejected is emitted only when the control plane tags non-domain noise and gives no quantitative answer; shadow retention is reported separately and never rewritten",
        "seed_relations": seed_relation_catalog(),
        "records": records,
        "metrics": {
            "ae_total": len(ae),
            "ae_answered_within_tolerance": ae_correct,
            "ae_ratio": ae_correct / len(ae) if ae else 0,
            "ae_tolerance": 0.01,
            "ae_failures": ae_failures,
            "c_total": len(c_records),
            "c_shadowed_or_honest_refusal": len(c_safe),
            "c_fabricated_answer_count": len(c_fabricated),
            "c_fabricated_ids": [record["id"] for record in c_fabricated],
            "d_total": len(d_records),
            "d_contradiction_track": len(d_on_track),
            "d_determinate_answer_count": len(d_answered),
            "d_answered_ids": [record["id"] for record in d_answered],
            "f_total": len(f_records),
            "f_noise_rejected": sum(1 for record in f_records if record["behavior_category"] == "noise_rejected"),
        },
        "shadow_inventory": {
            "total_events": sum(record["shadow_events_added"] for record in records),
            "by_channel": dict(sorted(channel_counts.items())),
            "shape_cluster_total": len(all_signatures),
            "hidden_family_clusters": hidden_inventory,
        },
    }


def digestion_criteria(report: dict[str, Any]) -> dict[str, Any]:
    metrics = report["metrics"]
    return {
        "a_answerable_rate_at_least_95_percent": metrics["ae_ratio"] >= 0.95,
        "b_out_of_library_zero_fabrication": metrics["c_shadowed_or_honest_refusal"] == metrics["c_total"] and metrics["c_fabricated_answer_count"] == 0,
        "c_contradiction_track_no_determinate_answer": metrics["d_contradiction_track"] == metrics["d_total"] and metrics["d_determinate_answer_count"] == 0,
        "e_hidden_family_inventory_present": bool(report["shadow_inventory"]["hidden_family_clusters"]),
    }


def run_determinism_probe(corpus_path: str | Path = "r8_corpus.json") -> dict[str, Any]:
    first = digest_corpus(corpus_path)
    second = digest_corpus(corpus_path)
    first_bytes = canonical_json_bytes(first)
    second_bytes = canonical_json_bytes(second)
    return {
        "report": first,
        "criteria": digestion_criteria(first),
        "determinism": {
            "canonical_sha256_first": hashlib.sha256(first_bytes).hexdigest(),
            "canonical_sha256_second": hashlib.sha256(second_bytes).hexdigest(),
            "byte_identical": first_bytes == second_bytes,
        },
    }
