"""Learning loop: shadow mining, proposals, crystallization gate and lineage.

Generation is intentionally easy and powerless.  Activation is difficult,
named, replayed and reversible.  No code path in this module activates a
proposal without named approval.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import time
from typing import Any, Callable, Iterable

from .core import FailureRecord, OriginalDataset, Receipt, fingerprint
from .shadow_issues import ShadowIssueTracker
from .shape import ShapeAbstractor


@dataclass(frozen=True)
class ShadowEvent:
    text: str
    insertion_point: str
    path: tuple[str, ...]
    reason: str
    parent_node: str = ""
    unclaimed_reason: str = ""
    attachment_address: str = ""
    created_at: float = field(default_factory=time.time)
    channel: str = "open"


@dataclass(frozen=True)
class ShadowCluster:
    signature: str
    events: tuple[ShadowEvent, ...]
    insertion_point: str
    channel: str = "open"

    @property
    def frequency(self) -> int:
        return len(self.events)


class ShadowLog:
    def __init__(self, abstractor: ShapeAbstractor | None = None) -> None:
        self.events: list[ShadowEvent] = []
        self.abstractor = abstractor or ShapeAbstractor()
        self.listeners: list[Callable[[ShadowEvent], None]] = []

    def record_failure(self, failure: FailureRecord, text: str | None = None, channel: str = "open") -> ShadowEvent:
        path = tuple(failure.path or ())
        parent_node = getattr(failure, "parent_node", "") or ("/".join(path[:-1]) if len(path) >= 2 else failure.insertion_point)
        attachment_address = getattr(failure, "attachment_address", "") or ("/".join(path) if path else failure.insertion_point)
        event = ShadowEvent(
            text=text or failure.subject,
            insertion_point=failure.insertion_point,
            path=failure.path,
            reason=failure.reason,
            parent_node=parent_node,
            unclaimed_reason=getattr(failure, "unclaimed_reason", "") or failure.reason,
            attachment_address=attachment_address,
            channel=channel,
        )
        self.events.append(event)
        for listener in self.listeners:
            listener(event)
        return event

    @staticmethod
    def legacy_signature(text: str) -> str:
        compact = "".join(ch for ch in text if not ch.isspace() and ch not in "，。,.？?！!")
        hints: list[str] = []
        if "湿" in compact:
            hints.append("湿度")
        for word in ("温度", "棚", "合力", "质量", "加速度", "零件", "安装"):
            if word in compact:
                hints.append(word)
        if hints:
            return "hint:" + "+".join(hints)
        return "shape:" + "".join(sorted(set(compact)))[:24] + f":{len(compact)}"

    @staticmethod
    def signature(text: str, abstractor: ShapeAbstractor | None = None) -> str:
        """Return the mining signature while leaving the evidence text untouched.

        Measurement-bearing text uses the full abstracted shape, so changing a
        number does not change the cluster but changing the sentence shape does.
        Numeric-free legacy domain hints keep the earlier shallow paraphrase
        behavior; alien/no-shape text falls back to an exact abstract-shape
        digest and is not generalized into domain clusters.
        """
        abstractor = abstractor or ShapeAbstractor()
        shaped = abstractor.abstract(text)
        hints: list[str] = []
        if "湿" in shaped:
            hints.append("湿度")
        for word in ("温度", "棚", "合力", "质量", "加速度", "零件", "安装"):
            if word in shaped:
                hints.append(word)
        digest = hashlib.sha256(shaped.encode("utf-8")).hexdigest()[:16]
        if abstractor.has_measurement_quantity(shaped):
            if hints:
                return "shapehint:" + "+".join(hints) + ":" + digest
            return "shape:" + digest
        if hints:
            return "hint:" + "+".join(hints)
        return "negshape:" + digest

    def mine_shadow(self, min_frequency: int = 2, channel: str = "open") -> list[ShadowCluster]:
        buckets: dict[tuple[str, str], list[ShadowEvent]] = {}
        for event in self.events:
            if event.channel != channel:
                continue
            key = (self.signature(event.text, self.abstractor), event.insertion_point)
            buckets.setdefault(key, []).append(event)
        clusters = [
            ShadowCluster(signature=key[0], events=tuple(events), insertion_point=key[1], channel=channel)
            for key, events in buckets.items()
            if len(events) >= min_frequency
        ]
        clusters.sort(key=lambda c: (-c.frequency, c.signature))
        return clusters


class ProposalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    REVOKED = "revoked"


class ProposalOrigin(str, Enum):
    GENERATED_NOT_SIGNED = "generated_not_signed"
    AUTHORED_UNSIGNED = "authored_unsigned"


@dataclass(frozen=True)
class ReplayCase:
    input: Any
    expected_status: str
    expected: Any = None
    note: str = ""


@dataclass(frozen=True)
class NegativeWitness:
    """Historical shadow observation proving the input was unhandled before generation."""

    text: str
    observed_status: str = "not_applicable"
    note: str = "shadow original preserved as pre-activation negative witness"


@dataclass
class Proposal:
    proposal_id: str
    kind: str
    payload: Any
    source: str
    insertion_point: str
    positive_cases: list[ReplayCase] = field(default_factory=list)
    negative_cases: list[ReplayCase] = field(default_factory=list)
    negative_witnesses: list[NegativeWitness] = field(default_factory=list)
    origin_class: ProposalOrigin = ProposalOrigin.AUTHORED_UNSIGNED
    active: bool = False
    status: ProposalStatus = ProposalStatus.PENDING
    created_at: float = field(default_factory=time.time)

    def fingerprint(self) -> str:
        return fingerprint(
            {
                "proposal_id": self.proposal_id,
                "kind": self.kind,
                "payload": self.payload,
                "source": self.source,
                "insertion_point": self.insertion_point,
                "positive_cases": self.positive_cases,
                "negative_cases": self.negative_cases,
                "negative_witnesses": self.negative_witnesses,
                "origin_class": self.origin_class,
            }
        )


@dataclass(frozen=True)
class ApprovalRecord:
    proposal_id: str
    proposal_fingerprint: str
    approver: str
    approved_at: float
    replay_summary: str
    oracle_selection: dict[str, Any] | None = None


@dataclass(frozen=True)
class ReplayFailure:
    case: ReplayCase
    actual_status: str
    actual: Any


@dataclass(frozen=True)
class RuleUsage:
    proposal_id: str
    activated_at: float
    last_used_at: float
    use_count: int = 0
    last_reviewed_at: float | None = None


@dataclass(frozen=True)
class ExtinctionReview:
    review_id: str
    proposal_id: str
    requested_at: float
    reason: str
    status: str = "pending"
    reviewer: str | None = None
    resolved_at: float | None = None


ReplayRunner = Callable[[Proposal, ReplayCase], tuple[str, Any]]
Activator = Callable[[Proposal], None]
Revoker = Callable[[Proposal], None]


class GateError(RuntimeError):
    pass


class CrystallizationGate:
    """Mandatory, replaying, named approval gate.

    Approval re-runs the replay at the moment of approval.  A case file whose
    expected value was tampered with is therefore caught at the gate rather
    than trusted from an earlier run.
    """

    def __init__(self, replay_runner: ReplayRunner, activator: Activator, revoker: Revoker | None = None) -> None:
        self.replay_runner = replay_runner
        self.activator = activator
        self.revoker = revoker
        self.pending: dict[str, Proposal] = {}
        self.approved_proposals: dict[str, Proposal] = {}
        self.rejected_proposals: dict[str, Proposal] = {}
        self.rule_usage: dict[str, RuleUsage] = {}
        self.extinction_reviews: dict[str, ExtinctionReview] = {}
        self._next_extinction_review = 1
        self.approvals: list[ApprovalRecord] = []
        self.rejections: dict[str, list[ReplayFailure]] = {}
        self.revocations: list[Receipt] = []
        self.issue_tracker = None
        self.activation_listeners: list[Callable[[Proposal, ApprovalRecord], None]] = []

    def submit(self, proposal: Proposal) -> Proposal:
        if proposal.active:
            raise GateError("a proposal may not be born active")
        if proposal.proposal_id in self.pending:
            raise GateError(f"duplicate proposal id {proposal.proposal_id}")
        proposal.status = ProposalStatus.PENDING
        self.pending[proposal.proposal_id] = proposal
        return proposal

    def replay(self, proposal: Proposal) -> list[ReplayFailure]:
        failures: list[ReplayFailure] = []
        for case in proposal.positive_cases + proposal.negative_cases:
            actual_status, actual = self.replay_runner(proposal, case)
            expected_ok = actual_status == case.expected_status
            payload_ok = case.expected is None or actual == case.expected
            if not (expected_ok and payload_ok):
                failures.append(ReplayFailure(case=case, actual_status=actual_status, actual=actual))
        return failures

    def approve(self, proposal_id: str, approver: str) -> ApprovalRecord:
        if not approver or not approver.strip():
            raise GateError("named approval is mandatory")
        proposal = self.pending.get(proposal_id)
        if proposal is None:
            raise GateError(f"unknown or non-pending proposal {proposal_id}")
        failures = self.replay(proposal)
        if failures:
            proposal.status = ProposalStatus.REJECTED
            self.rejections[proposal_id] = failures
            raise GateError("replay failed at approval time; proposal rejected")
        proposal.status = ProposalStatus.APPROVED
        proposal.active = True
        self.activator(proposal)
        activated_at = time.time()
        self.approved_proposals[proposal_id] = proposal
        if proposal.kind == "generated_rule":
            self.rule_usage[proposal_id] = RuleUsage(
                proposal_id=proposal_id,
                activated_at=activated_at,
                last_used_at=activated_at,
            )
        record = ApprovalRecord(
            proposal_id=proposal_id,
            proposal_fingerprint=proposal.fingerprint(),
            approver=approver.strip(),
            approved_at=activated_at,
            replay_summary=f"{len(proposal.positive_cases)} positive/{len(proposal.negative_cases)} negative replayed green",
            oracle_selection=proposal.payload.get("oracle_selection_audit") if isinstance(proposal.payload, dict) else None,
        )
        self.approvals.append(record)
        del self.pending[proposal_id]
        for listener in list(self.activation_listeners):
            listener(proposal, record)
        return record

    def record_rule_use(self, proposal_id: str, now: float | None = None) -> RuleUsage:
        proposal = self.approved_proposals.get(proposal_id)
        usage = self.rule_usage.get(proposal_id)
        if proposal is None or usage is None or not proposal.active:
            raise GateError(f"generated rule {proposal_id} is not active")
        used_at = time.time() if now is None else now
        updated = RuleUsage(
            proposal_id=proposal_id,
            activated_at=usage.activated_at,
            last_used_at=used_at,
            use_count=usage.use_count + 1,
            last_reviewed_at=usage.last_reviewed_at,
        )
        self.rule_usage[proposal_id] = updated
        for review_id, review in tuple(self.extinction_reviews.items()):
            if review.proposal_id == proposal_id and review.status == "pending":
                self.extinction_reviews[review_id] = ExtinctionReview(
                    review_id=review.review_id,
                    proposal_id=review.proposal_id,
                    requested_at=review.requested_at,
                    reason=review.reason + "; withdrawn because the rule was used",
                    status="withdrawn_by_activity",
                    resolved_at=used_at,
                )
        return updated

    def scan_extinction_candidates(
        self,
        inactivity_seconds: float,
        now: float | None = None,
    ) -> tuple[ExtinctionReview, ...]:
        if inactivity_seconds <= 0:
            raise ValueError("inactivity_seconds must be positive")
        current_time = time.time() if now is None else now
        pending_proposals = {
            review.proposal_id
            for review in self.extinction_reviews.values()
            if review.status == "pending"
        }
        created: list[ExtinctionReview] = []
        for proposal_id, proposal in self.approved_proposals.items():
            usage = self.rule_usage.get(proposal_id)
            if (
                proposal.kind != "generated_rule"
                or not proposal.active
                or usage is None
                or proposal_id in pending_proposals
            ):
                continue
            withdrawn_windows = [
                review.requested_at + inactivity_seconds
                for review in self.extinction_reviews.values()
                if review.proposal_id == proposal_id and review.status == "withdrawn_by_activity"
            ]
            if any(current_time <= window_end for window_end in withdrawn_windows):
                continue
            inactivity_anchor = max(
                usage.last_used_at,
                usage.last_reviewed_at or usage.activated_at,
            )
            inactive_for = current_time - inactivity_anchor
            if inactive_for < inactivity_seconds:
                continue
            review_id = f"extinction-review-{self._next_extinction_review}"
            self._next_extinction_review += 1
            review = ExtinctionReview(
                review_id=review_id,
                proposal_id=proposal_id,
                requested_at=current_time,
                reason=(
                    f"no recorded use for {inactive_for:.3f}s "
                    f"(threshold {inactivity_seconds:.3f}s)"
                ),
            )
            self.extinction_reviews[review_id] = review
            created.append(review)
        return tuple(created)

    def resolve_extinction_review(
        self,
        review_id: str,
        reviewer: str,
        extinguish: bool,
        now: float | None = None,
    ) -> ExtinctionReview:
        if not reviewer.strip():
            raise GateError("extinction review requires a named reviewer")
        review = self.extinction_reviews[review_id]
        if review.status != "pending":
            raise GateError(f"extinction review {review_id} is already resolved")
        proposal = self.approved_proposals[review.proposal_id]
        if not proposal.active:
            raise GateError("extinction review target is no longer active")
        resolved_at = time.time() if now is None else now
        status = "extinguished" if extinguish else "retained"
        if extinguish:
            self.revoke(proposal, reviewer)
        usage = self.rule_usage[review.proposal_id]
        self.rule_usage[review.proposal_id] = RuleUsage(
            proposal_id=usage.proposal_id,
            activated_at=usage.activated_at,
            last_used_at=usage.last_used_at,
            use_count=usage.use_count,
            last_reviewed_at=resolved_at,
        )
        resolved = ExtinctionReview(
            review_id=review.review_id,
            proposal_id=review.proposal_id,
            requested_at=review.requested_at,
            reason=review.reason,
            status=status,
            reviewer=reviewer.strip(),
            resolved_at=resolved_at,
        )
        self.extinction_reviews[review_id] = resolved
        return resolved

    def reject(self, proposal_id: str, reason: str = "") -> None:
        proposal = self.pending.pop(proposal_id, None)
        if proposal is None:
            raise GateError(f"unknown or non-pending proposal {proposal_id}")
        proposal.status = ProposalStatus.REJECTED
        self.rejections[proposal_id] = [
            ReplayFailure(case=ReplayCase(input=None, expected_status="manual-review", note=reason), actual_status="rejected", actual=reason)
        ]

    def revoke(self, proposal: Proposal, operator: str) -> Receipt:
        if not operator.strip():
            raise GateError("revocation requires an operator name")
        old_status = proposal.status
        proposal.active = False
        proposal.status = ProposalStatus.REVOKED
        if self.revoker is not None:
            self.revoker(proposal)
        receipt = Receipt(
            operation="撤销规则/提案",
            object_identity=proposal.proposal_id,
            layer="commitment",
            old_value=old_status,
            changed=True,
            note=f"operator={operator}",
        )
        self.revocations.append(receipt)
        return receipt


@dataclass(frozen=True)
class NegativeKnowledge:
    subject: str
    failed_path: str
    failing_precondition: str
    first_seen_turn: int


class LearningLoop:
    def __init__(self, gate: CrystallizationGate, seed: OriginalDataset | None = None) -> None:
        self.shadow = ShadowLog()
        self.gate = gate
        self.seed = seed or OriginalDataset.create(
            {
                "seed.immutable": "true",
                "generation.activation": "named-approval-required",
                "output.instinct": "fail-closed",
            }
        )
        self.negative_knowledge: list[NegativeKnowledge] = []
        self.issue_tracker = ShadowIssueTracker()
        self.issue_tracker.attach(self.shadow)
        self.gate.issue_tracker = self.issue_tracker

    def propose_from_cluster(self, cluster: ShadowCluster, payload: Any, kind: str = "rule") -> Proposal:
        proposal_id = f"shadow-{cluster.insertion_point}-{cluster.signature}-{cluster.frequency}"
        return Proposal(
            proposal_id=proposal_id,
            kind=kind,
            payload=payload,
            source="mine_shadow",
            insertion_point=cluster.insertion_point,
        )

    def record_negative(self, subject: str, failed_path: str, precondition: str, turn: int) -> NegativeKnowledge:
        item = NegativeKnowledge(subject, failed_path, precondition, turn)
        self.negative_knowledge.append(item)
        return item
