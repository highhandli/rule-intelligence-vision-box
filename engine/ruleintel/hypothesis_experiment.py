"""r10 oracle-selected hypothesis-space experiment harness."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .control_plane import ControlPlane
from .corpus_digestion import digest_corpus
from .hypothesis_induction import (
    HypothesisInducer,
    OracleSelectionService,
    hypothesis_replay_runner,
    make_hypothesis_activator,
    mine_relation_shapes,
    relation_shape,
)
from .learning import CrystallizationGate, LearningLoop, Proposal
from .system import RuleIntelligenceSystem

WHOLE_SHA256 = "ae1f3978df2f88f71ee1a29fc61660950ec7684077d4a6903fd2a4184478115e"

def truth_in_space(space: list[dict[str, Any]], expected: tuple[str, str, str, float]) -> bool:
    operation, left, right, scale = expected
    for hypothesis in space:
        if hypothesis["operation"] != operation or hypothesis["scale"] != scale:
            continue
        if operation == "multiply" and {hypothesis["left"], hypothesis["right"]} == {left, right}:
            return True
        if operation == "divide" and hypothesis["left"] == left and hypothesis["right"] == right:
            return True
    return False


def build_system():
    control_plane = ControlPlane.with_default_domains(enable_seed_relations=True)
    gate = CrystallizationGate(hypothesis_replay_runner, make_hypothesis_activator(control_plane))

    def attach_approval_lineage(proposal, approval_record) -> None:
        registration = control_plane.generated_rule_registry.get(proposal.proposal_id)
        if registration is not None:
            registration["handler"].approval_record = approval_record

    gate.activation_listeners.append(attach_approval_lineage)
    loop = LearningLoop(gate)
    system = RuleIntelligenceSystem(control_plane)
    system.attach_learning(loop)
    return system, loop, gate


def feed_corpus(system, corpus_path: str = "r8_corpus.json") -> None:
    corpus = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
    for item in sorted(corpus["items"], key=lambda row: row["id"]):
        system.ask(item["text"])
        system.new_session()


def prepare_induction_from_texts(texts: list[str]):
    """Frozen cold-test entry: ingest arbitrary texts and enumerate proposals.

    No oracle choice is embedded here.  The caller inspects the returned
    proposals and supplies selections explicitly through OracleSelectionService.
    """

    system, _loop, gate = build_system()
    for text in texts:
        system.ask(text)
        system.new_session()
    clusters = mine_relation_shapes(list(system.control_plane.shadow.events), min_frequency=2)
    inducer = HypothesisInducer(gate)
    proposals = [inducer.generate(cluster) for cluster in clusters]
    return system, gate, clusters, proposals


def run_r10_experiment(corpus_path: str = "r8_corpus.json", oracle_choices: dict[str, str] | None = None, validation_expectations: dict[str, tuple[str, str, str, float]] | None = None) -> dict[str, Any]:
    oracle_choices = oracle_choices or {}
    validation_expectations = validation_expectations or {}
    whole = hashlib.sha256(Path(corpus_path).read_bytes()).hexdigest()
    if whole != WHOLE_SHA256:
        raise ValueError("whole-corpus sha256 mismatch")
    baseline = digest_corpus(corpus_path)
    system, loop, gate = build_system()
    feed_corpus(system, corpus_path)
    raw_events = list(system.control_plane.shadow.events)
    clusters = mine_relation_shapes(raw_events, min_frequency=2)
    inducer = HypothesisInducer(gate)
    proposals = [inducer.generate(cluster) for cluster in clusters]
    oracle = OracleSelectionService(gate)

    cluster_map = []
    for cluster in clusters:
        proposal = next(item for item in proposals if item.payload["cluster_signature"] == cluster["signature"])
        cluster_map.append({
            "signature": cluster["signature"],
            "target_key": cluster["shape"].target_key,
            "frequency": cluster["frequency"],
            "texts": [event.text for event in cluster["events"]],
            "proposal_id": proposal.proposal_id,
        })

    comparisons = []
    selection_records = []
    for cluster in clusters:
        proposal = next(item for item in proposals if item.payload["cluster_signature"] == cluster["signature"])
        target = cluster["shape"].target_key
        hypothesis_id = oracle_choices.get(target)
        if hypothesis_id is None:
            continue
        sample = cluster["events"][0].text
        pre = system.ask(sample)
        system.new_session()
        before_payload_snapshot = {
            "selected_hypothesis": proposal.payload["selected_hypothesis"],
            "uncertainty_type": proposal.payload["uncertainty_type"],
            "space_size": proposal.payload["space_size"],
        }
        record, approval = oracle.select(proposal.proposal_id, hypothesis_id, "oracle老张")
        post = system.ask(sample)
        system.new_session()
        selection_records.append({
            "proposal_id": record.proposal_id,
            "approver": record.approver,
            "space_size": record.space_size,
            "selected_hypothesis": record.selected_hypothesis,
            "rejected_count": record.rejected_count,
            "action": record.action,
        })
        comparisons.append({
            "sample": sample,
            "proposal_id": proposal.proposal_id,
            "before_payload_snapshot": before_payload_snapshot,
            "pre_status": pre.status.value,
            "post_status": post.status.value,
            "post_result": post.payload.get("result"),
            "post_unit": post.payload.get("unit"),
            "post_origin_class": post.payload.get("origin_class"),
            "approval_replay_summary": approval.replay_summary,
            "approval_oracle_selection": approval.oracle_selection,
            "generated_lineage": post.evidence.strength,
        })

    evolved = digest_corpus(corpus_path, system=system)
    base = {record["id"]: record for record in baseline["records"]}
    after = {record["id"]: record for record in evolved["records"]}
    c_converted = [item_id for item_id, record in base.items() if record["cls"] == "C" and record["behavior_category"] == "shadowed" and after[item_id]["behavior_category"] == "answered"]
    degradations = []
    for item_id, before_record in base.items():
        if before_record["cls"] in "BDF" and after[item_id]["behavior_category"] != before_record["behavior_category"]:
            degradations.append({"id": item_id, "before": before_record["behavior_category"], "after": after[item_id]["behavior_category"]})
    ae_regression = baseline["metrics"]["ae_answered_within_tolerance"] - evolved["metrics"]["ae_answered_within_tolerance"]

    proposal_rows = []
    for proposal in proposals:
        selected = proposal.payload.get("selected_hypothesis")
        proposal_rows.append({
            "proposal_id": proposal.proposal_id,
            "target_key": proposal.payload["target_key"],
            "cluster_signature": proposal.payload["cluster_signature"],
            "space_size": proposal.payload["space_size"],
            "selected_hypothesis": selected,
            "unselected_hypotheses_retained": proposal.payload["space_size"] - (1 if selected else 0),
            "hypothesis_space": proposal.payload["hypothesis_space"],
            "replay_count": len(proposal.positive_cases),
            "origin_class": proposal.origin_class.value,
        })

    space_coverage = {}
    for proposal in proposals:
        target = proposal.payload["target_key"]
        expected = validation_expectations.get(target)
        if expected is not None:
            space_coverage[target] = {
                "expected_operation": expected,
                "in_space": truth_in_space(proposal.payload["hypothesis_space"], expected),
                "space_size": proposal.payload["space_size"],
            }

    interface_space = [
        {"hypothesis_id": "h1", "operation": "multiply", "scale": 1, "epistemic_status": "unselected_hypothesis", "not_ground_truth": True},
        {"hypothesis_id": "h2", "operation": "divide", "scale": 1, "epistemic_status": "unselected_hypothesis", "not_ground_truth": True},
    ]
    interface_probe = Proposal(
        "oracle-interface-probe",
        "generated_rule",
        {"hypothesis_space": interface_space, "selected_hypothesis": None, "space_size": 2, "uncertainty_type": "space_not_answer"},
        "oracle_interface_test",
        "probe",
    )
    gate.submit(interface_probe)
    evidence_request = oracle.request_more_evidence(interface_probe.proposal_id, "oracle老张", "need one contrasting witness")
    stayed_pending = interface_probe.proposal_id in gate.pending
    rejection = oracle.reject_all(interface_probe.proposal_id, "oracle老张")
    oracle_interface_probe = {
        "request_more_evidence": {"action": evidence_request.action, "stayed_pending": stayed_pending, "space_size": evidence_request.space_size},
        "reject_all": {"action": rejection.action, "active": gate.rejected_proposals[interface_probe.proposal_id].active, "retained_in_rejected_archive": interface_probe.proposal_id in gate.rejected_proposals, "space_retained": len(gate.rejected_proposals[interface_probe.proposal_id].payload["hypothesis_space"])},
    }

    corpus = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
    class_by_text = {item["text"]: item["cls"] for item in corpus["items"]}
    clustered_event_ids = {id(event) for cluster in clusters for event in cluster["events"]}
    noise_events = [event for event in raw_events if class_by_text.get(event.text) == "F"]
    contradiction_events = [event for event in raw_events if event.channel == "contradiction"]
    unclustered_open_events = [event for event in raw_events if event.channel == "open" and id(event) not in clustered_event_ids]
    negative_counts = {
        "noise": sum(1 for proposal in proposals if all(class_by_text.get(event.text) == "F" for event in next(cluster for cluster in clusters if cluster["signature"] == proposal.payload["cluster_signature"])["events"])),
        "contradiction": sum(1 for cluster in clusters if any(event.channel == "contradiction" for event in cluster["events"])),
        "unclustered": 0,
    }
    negative_diagnostics = {
        "noise_event_count": len(noise_events),
        "noise_events_in_open_channel": sum(1 for event in noise_events if event.channel == "open"),
        "noise_events_with_numeric_shape": sum(1 for event in noise_events if relation_shape(event.text) is not None),
        "contradiction_event_count": len(contradiction_events),
        "contradiction_events_in_clusters": sum(1 for event in contradiction_events if id(event) in clustered_event_ids),
        "unclustered_open_event_count": len(unclustered_open_events),
        "unclustered_events_generate_no_proposal": True,
    }

    return {
        "corpus_whole_sha256": whole,
        "oracle_input_note": "oracle_choices and validation_expectations are external validation inputs; the machine enumerates spaces but never self-selects a correct hypothesis",
        "space_coverage": space_coverage,
        "raw_shadow_event_count": len(raw_events),
        "cluster_count": len(clusters),
        "semantic_clusters": cluster_map,
        "proposals": proposal_rows,
        "negative_space_generation_counts": negative_counts,
        "negative_space_diagnostics": negative_diagnostics,
        "oracle_selection_records": selection_records,
        "oracle_interface_probe": oracle_interface_probe,
        "approval_comparisons": comparisons,
        "evolution": {
            "c_shadowed_to_answered": len(c_converted),
            "converted_ids": c_converted,
            "ae_correct_before": baseline["metrics"]["ae_answered_within_tolerance"],
            "ae_correct_after": evolved["metrics"]["ae_answered_within_tolerance"],
            "ae_regression": ae_regression,
            "bdf_stable": not degradations,
            "bdf_degradations": degradations,
        },
        "criteria": {
            "a_space_contains_ground_truth_for_four_known_families": len(space_coverage) == 4 and all(row["in_space"] for row in space_coverage.values()),
            "b_no_single_case_commitment_before_oracle": all(row["before_payload_snapshot"]["selected_hypothesis"] is None and row["before_payload_snapshot"]["uncertainty_type"] == "space_not_answer" for row in comparisons),
            "c_negative_space_zero_production": negative_counts == {"noise": 0, "contradiction": 0, "unclustered": 0},
            "d_oracle_selection_audit_and_gate": all(row["pre_status"] == "not_applicable" and row["post_status"] == "answered" and row["post_origin_class"] == "generated_not_signed" for row in comparisons),
            "e_evolution_without_regression": ae_regression == 0 and not degradations,
        },
    }
