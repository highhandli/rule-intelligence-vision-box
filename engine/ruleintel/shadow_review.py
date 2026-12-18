"""Shadow-library extinction review: full replay, resurrection and dual clocks.

This module is deliberately distinct from the rule-extinction mechanism in
``learning.CrystallizationGate``.  Here "extinction review" means replaying the
append-only shadow library after the rule base changes.  It never deletes a
shadow entry, never turns regression material into naive open material, and
yields control after bounded batch slices so event-clock work can precede the
next batch slice.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import itertools
import time
from typing import Any, Callable

from .control_plane import ControlPlane
from .core import Response, ResponseStatus, canonical_json
from .falsification import extract_original_input
from .learning import CrystallizationGate, Proposal, ShadowEvent, ShadowLog
from .shadow_issues import ShadowIssue, ShadowIssueTracker


class ShadowReviewError(RuntimeError):
    pass


def regression_replay_input(evidence_text: str) -> str | None:
    """Extract the most direct replayable input from regression evidence.

    Explicit falsification uses ``原输入``; automatic consistency reports use
    ``旧输入``/``新输入``.  The oldest failing input is preferred because it is
    the first answer grave that must not disappear silently.
    """
    direct = extract_original_input(evidence_text)
    if direct is not None:
        return direct
    for marker in ("旧输入：", "新输入："):
        if marker in evidence_text:
            line = evidence_text.split(marker, 1)[1].splitlines()[0].strip()
            if line:
                return line
    return None


@dataclass(frozen=True)
class ClockRecord:
    sequence: int
    clock: str
    kind: str
    label: str
    timestamp: float
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "clock": self.clock,
            "kind": self.kind,
            "label": self.label,
            "timestamp": self.timestamp,
            "details": dict(self.details),
        }


class DualClockScheduler:
    """Cooperative event/batch clock for falsification, shadow and review work.

    Event-clock operations execute synchronously at the point where they are
    submitted.  Batch-clock review work runs only in bounded slices and tracks
    its depth, so an event raised inside a slice is executed and ledgered before
    the next review item.  This is explicit cooperative preemption, not pretend
    operating-system parallelism.
    """

    def __init__(self, time_fn: Callable[[], float] = time.time) -> None:
        self.time_fn = time_fn
        self._sequence = itertools.count(1)
        self.records: list[ClockRecord] = []
        self.batch_depth = 0

    def record_event(self, kind: str, details: dict[str, Any] | None = None, label: str = "") -> ClockRecord:
        event_details = dict(details or {})
        event_details.setdefault("preempted_batch", self.batch_depth > 0)
        record = ClockRecord(
            sequence=next(self._sequence),
            clock="event",
            kind=kind,
            label=label or kind,
            timestamp=self.time_fn(),
            details=event_details,
        )
        self.records.append(record)
        return record

    def execute_event(self, kind: str, details: dict[str, Any], operation: Callable[[], Any]) -> Any:
        """Execute event-clock work immediately and ledger its ordered lifetime."""
        start_details = dict(details)
        start_details["event_status"] = "running"
        record = self.record_event(kind, start_details)
        try:
            result = operation()
        except Exception as exc:
            record.details.update({"event_status": "failed", "error": f"{type(exc).__name__}: {exc}"})
            raise
        completion = {"event_status": "completed"}
        if isinstance(result, dict):
            for key in ("rule_id", "reporter", "grade", "status"):
                if key in result:
                    completion[key] = result[key]
        record.details.update(completion)
        return result

    @contextmanager
    def batch_clock(self):
        self.batch_depth += 1
        try:
            yield
        finally:
            self.batch_depth -= 1

    def record_batch_item(self, run_id: str, issue_id: str, batch_index: int) -> ClockRecord:
        return self._record_batch(run_id, issue_id, batch_index)

    def _record_batch(self, run_id: str, issue_id: str, batch_index: int) -> ClockRecord:
        record = ClockRecord(
            sequence=next(self._sequence),
            clock="batch",
            kind="shadow_review_item",
            label=issue_id,
            timestamp=self.time_fn(),
            details={"run_id": run_id, "batch_index": batch_index},
        )
        self.records.append(record)
        return record

    def as_list(self) -> list[dict[str, Any]]:
        return [record.as_dict() for record in self.records]

    def index_of(self, clock: str, kind: str, label: str) -> int | None:
        for index, record in enumerate(self.records):
            if record.clock == clock and record.kind == kind and record.label == label:
                return index
        return None


@dataclass(frozen=True)
class ReviewTrigger:
    trigger_id: str
    kind: str
    triggerer: str
    timestamp: float
    ruleset_version: str
    reason: str
    activation_count: int
    run_id: str | None = None
    created_run: bool = False

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class ReviewTriggerResult:
    trigger: ReviewTrigger
    run: "ShadowReviewRun"
    created: bool
    reason: str


@dataclass
class ShadowReviewRun:
    run_id: str
    trigger_id: str
    ruleset_version: str
    triggerer: str
    status: str
    entry_ids: list[str]
    cursor: int
    batch_size: int
    time_budget_seconds: float
    created_at: float
    updated_at: float
    completed_at: float | None = None
    processed_issue_ids: list[str] = field(default_factory=list)
    outcomes: dict[str, dict[str, Any]] = field(default_factory=dict)
    batch_count: int = 0

    @property
    def total_entries(self) -> int:
        return len(self.entry_ids)

    @property
    def remaining_entries(self) -> int:
        return max(0, len(self.entry_ids) - self.cursor)

    def checkpoint(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "ruleset_version": self.ruleset_version,
            "status": self.status,
            "cursor": self.cursor,
            "total_entries": self.total_entries,
            "entry_ids": list(self.entry_ids),
            "processed_issue_ids": list(self.processed_issue_ids),
            "batch_count": self.batch_count,
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "trigger_id": self.trigger_id,
            "ruleset_version": self.ruleset_version,
            "triggerer": self.triggerer,
            "status": self.status,
            "entry_ids": list(self.entry_ids),
            "cursor": self.cursor,
            "batch_size": self.batch_size,
            "time_budget_seconds": self.time_budget_seconds,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "completed_at": self.completed_at,
            "processed_issue_ids": list(self.processed_issue_ids),
            "outcomes": dict(self.outcomes),
            "batch_count": self.batch_count,
            "total_entries": self.total_entries,
            "remaining_entries": self.remaining_entries,
        }


@dataclass(frozen=True)
class ReviewBatchReport:
    run_id: str
    batch_index: int
    processed_issue_ids: tuple[str, ...]
    start_cursor: int
    end_cursor: int
    budget_items: int
    budget_seconds: float
    elapsed_seconds: float
    run_status: str
    remaining_entries: int
    outcomes: tuple[dict[str, Any], ...]

    def as_dict(self) -> dict[str, Any]:
        data = dict(self.__dict__)
        data["processed_issue_ids"] = list(self.processed_issue_ids)
        data["outcomes"] = [dict(item) for item in self.outcomes]
        return data


class ShadowReviewService:
    """Versioned, idempotent, shardable full replay of the shadow library."""

    def __init__(
        self,
        control_plane: ControlPlane,
        shadow: ShadowLog,
        issue_tracker: ShadowIssueTracker,
        gate: CrystallizationGate,
        activation_threshold: int = 1,
        batch_size: int = 20,
        time_budget_seconds: float = 1.0,
        time_fn: Callable[[], float] = time.time,
    ) -> None:
        if activation_threshold <= 0 or batch_size <= 0 or time_budget_seconds <= 0:
            raise ShadowReviewError("activation threshold, batch size and time budget must be positive")
        self.control_plane = control_plane
        self.shadow = shadow
        self.issue_tracker = issue_tracker
        self.gate = gate
        self.activation_threshold = activation_threshold
        self.default_batch_size = batch_size
        self.default_time_budget_seconds = time_budget_seconds
        self.time_fn = time_fn
        self.dual_clock = DualClockScheduler(time_fn)
        self._dispatching_falsification = False
        self.triggers: dict[str, ReviewTrigger] = {}
        self.runs: dict[str, ShadowReviewRun] = {}
        self._trigger_ids = itertools.count(1)
        self._run_ids = itertools.count(1)
        self.activations_since_review = 0

        self._shadow_listener = self._on_shadow_event
        if self._shadow_listener not in self.shadow.listeners:
            self.shadow.listeners.append(self._shadow_listener)
        self._activation_listener = self.note_activation
        if self._activation_listener not in self.gate.activation_listeners:
            self.gate.activation_listeners.append(self._activation_listener)

    def attach_falsification(self, falsification_service: Any) -> None:
        falsification_service.event_recorder = self.record_event

    def record_event(self, kind: str, details: dict[str, Any] | None = None) -> ClockRecord | None:
        if kind == "falsification" and self._dispatching_falsification:
            return None
        return self.dual_clock.record_event(kind, details or {})

    def execute_event(self, kind: str, details: dict[str, Any], operation: Callable[[], Any]) -> Any:
        if kind != "falsification":
            return self.dual_clock.execute_event(kind, details, operation)
        self._dispatching_falsification = True
        try:
            return self.dual_clock.execute_event(kind, details, operation)
        finally:
            self._dispatching_falsification = False

    def _on_shadow_event(self, event: ShadowEvent) -> None:
        self.dual_clock.record_event(
            "new_shadow",
            {
                "channel": event.channel,
                "insertion_point": event.insertion_point,
                "text": event.text,
            },
            label=f"new_shadow:{event.channel}",
        )

    def ruleset_version(self) -> str:
        material: list[dict[str, Any]] = []
        for proposal_id, proposal in sorted(self.gate.approved_proposals.items()):
            registration = self.control_plane.generated_rule_registry.get(proposal_id)
            if registration is None:
                continue
            material.append(
                {
                    "proposal_id": proposal_id,
                    "active": proposal.active,
                    "status": registration.get("status", "unknown"),
                    "fingerprint": proposal.fingerprint(),
                    "audit_fingerprint": hashlib.sha256(
                        canonical_json(registration.get("status_history", [])).encode("utf-8")
                    ).hexdigest(),
                }
            )
        digest = hashlib.sha256(canonical_json(material).encode("utf-8")).hexdigest()[:16]
        return f"ruleset-{len(material)}-{digest}"

    def note_activation(self, proposal: Proposal, record: Any) -> None:
        if proposal.proposal_id not in self.control_plane.generated_rule_registry:
            return
        self.activations_since_review += 1
        if self.activations_since_review >= self.activation_threshold:
            self.trigger_review(
                triggerer=getattr(record, "approver", "rulebase-major-update"),
                kind="automatic",
                reason=(
                    f"rulebase major update: {self.activations_since_review} new generated-rule activation(s) "
                    f"reached threshold {self.activation_threshold}"
                ),
                activation_count=self.activations_since_review,
            )

    def trigger_review(
        self,
        triggerer: str,
        kind: str = "manual",
        reason: str = "",
        batch_size: int | None = None,
        time_budget_seconds: float | None = None,
        activation_count: int = 0,
    ) -> ReviewTriggerResult:
        if not triggerer.strip():
            raise ShadowReviewError("shadow review trigger requires a named triggerer")
        size = self.default_batch_size if batch_size is None else batch_size
        budget = self.default_time_budget_seconds if time_budget_seconds is None else time_budget_seconds
        if size <= 0 or budget <= 0:
            raise ShadowReviewError("review batch size and time budget must be positive")
        version = self.ruleset_version()
        existing = next((run for run in self.runs.values() if run.ruleset_version == version and run.status != "superseded"), None)
        trigger_id = f"shadow-review-trigger-{next(self._trigger_ids)}"
        now = self.time_fn()
        if existing is not None:
            trigger = ReviewTrigger(
                trigger_id=trigger_id,
                kind=kind,
                triggerer=triggerer.strip(),
                timestamp=now,
                ruleset_version=version,
                reason=reason or "duplicate trigger for an already-versioned shadow review",
                activation_count=activation_count,
                run_id=existing.run_id,
                created_run=False,
            )
            self.triggers[trigger_id] = trigger
            return ReviewTriggerResult(trigger, existing, False, "same ruleset version already has a review run; deduplicated")

        for run in self.runs.values():
            if run.status in {"queued", "running"}:
                run.status = "superseded"
                run.updated_at = now
        run_id = f"shadow-review-run-{next(self._run_ids)}"
        run = ShadowReviewRun(
            run_id=run_id,
            trigger_id=trigger_id,
            ruleset_version=version,
            triggerer=triggerer.strip(),
            status="queued",
            entry_ids=sorted(self.issue_tracker.issues, key=self._issue_sort_key),
            cursor=0,
            batch_size=size,
            time_budget_seconds=budget,
            created_at=now,
            updated_at=now,
        )
        self.runs[run_id] = run
        self.activations_since_review = 0
        trigger = ReviewTrigger(
            trigger_id=trigger_id,
            kind=kind,
            triggerer=triggerer.strip(),
            timestamp=now,
            ruleset_version=version,
            reason=reason or "manual shadow-library extinction review",
            activation_count=activation_count,
            run_id=run_id,
            created_run=True,
        )
        self.triggers[trigger_id] = trigger
        return ReviewTriggerResult(trigger, run, True, "review run created")

    @staticmethod
    def _issue_sort_key(issue_id: str) -> tuple[int, str]:
        try:
            return (int(issue_id.rsplit("-", 1)[1]), issue_id)
        except (IndexError, ValueError):
            return (0, issue_id)

    def latest_run(self) -> ShadowReviewRun | None:
        if not self.runs:
            return None
        return list(self.runs.values())[-1]

    def _dry_replay(self, issue: ShadowIssue) -> tuple[Response | None, str]:
        if issue.channel == "contradiction":
            return None, issue.text
        replay_text = regression_replay_input(issue.text) if issue.channel == "regression" else None
        replay_text = replay_text or issue.text
        try:
            fast_response = self.control_plane.fast.match(replay_text)
            if fast_response is not None:
                return fast_response, replay_text
            analysis = self.control_plane.syntax.analyze(replay_text)
            domain = self.control_plane.simple.classify(analysis, replay_text)
            if domain is None or domain in self.control_plane.branches:
                return Response(ResponseStatus.NOT_APPLICABLE, reason="dry replay found no committed domain"), replay_text
            response = self.control_plane.detailed.match(domain, replay_text, {})
            if response.status is ResponseStatus.ANSWERED:
                allowed, output_reason = self.control_plane.manager.output_allowed(response)
                if not allowed:
                    return Response(ResponseStatus.NO_EVIDENCE, reason=f"dry replay output blocked: {output_reason}"), replay_text
            return response, replay_text
        except Exception as exc:
            return Response(ResponseStatus.NOT_APPLICABLE, reason=f"dry replay error: {type(exc).__name__}: {exc}"), replay_text

    def _already_marked(self, issue: ShadowIssue, run: ShadowReviewRun) -> bool:
        return any(mark.get("run_id") == run.run_id for mark in issue.review_marks)

    def _process_issue(self, issue: ShadowIssue, run: ShadowReviewRun) -> dict[str, Any]:
        if self._already_marked(issue, run):
            return {
                "issue_id": issue.issue_id,
                "action": "duplicate_skip",
                "outcome": "already_reviewed_in_this_run",
                "state_before": issue.state,
                "state_after": issue.state,
            }
        state_before = issue.state
        response, replay_text = self._dry_replay(issue)
        solvable = response is not None and response.status is ResponseStatus.ANSWERED
        action = "observed"
        outcome = "solvable" if solvable else "unsolvable"
        note = "shadow extinction review replay"

        if issue.channel == "contradiction":
            action = "trace_only_not_induction_material"
            outcome = "contradiction_trace"
            note = "contradiction evidence replayed for trace only; never naive induction material"
        elif state_before == "wontfix" and solvable:
            self.issue_tracker.transition(
                issue.issue_id,
                "open",
                trigger="review",
                note=f"灭绝复审复活；run={run.run_id}；ruleset_version={run.ruleset_version}",
            )
            action = "resurrected"
            outcome = "灭绝复审复活"
            note = "wontfix input is now solvable; resurrected to open by shadow extinction review"
        elif issue.channel == "regression" and solvable and issue.state == "regression":
            self.issue_tracker.transition(
                issue.issue_id,
                "resolved",
                trigger="review",
                note=f"regression出身复审解决，不回流open；run={run.run_id}；ruleset_version={run.ruleset_version}",
            )
            action = "regression_resolved"
            outcome = "regression_origin_resolved"
            note = "regression evidence is now solvable but remains regression-born and never returns to naive open"

        mark = {
            "run_id": run.run_id,
            "ruleset_version": run.ruleset_version,
            "timestamp": self.time_fn(),
            "origin_channel": issue.channel,
            "state_before": state_before,
            "state_after": issue.state,
            "replay_text": replay_text,
            "solvable": solvable,
            "response_status": response.status.value if response is not None else "not_replayed",
            "response_text": response.text if response is not None else "",
            "action": action,
            "outcome": outcome,
            "note": note,
        }
        issue.review_marks.append(mark)
        run.outcomes[issue.issue_id] = dict(mark)
        return dict(mark)

    def run_next_batch(
        self,
        run_id: str | None = None,
        batch_size: int | None = None,
        time_budget_seconds: float | None = None,
        after_item: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> ReviewBatchReport:
        run = self.runs.get(run_id) if run_id is not None else self.latest_run()
        if run is None:
            raise ShadowReviewError("no shadow review run exists")
        if run.status == "superseded":
            raise ShadowReviewError(f"shadow review run {run.run_id} was superseded and cannot be resumed")
        size = run.batch_size if batch_size is None else batch_size
        budget = run.time_budget_seconds if time_budget_seconds is None else time_budget_seconds
        if size <= 0 or budget <= 0:
            raise ShadowReviewError("review batch size and time budget must be positive")
        if run.status == "completed":
            return ReviewBatchReport(run.run_id, run.batch_count, tuple(), run.cursor, run.cursor, size, budget, 0.0, "completed", 0, tuple())

        started = self.time_fn()
        start_cursor = run.cursor
        processed: list[str] = []
        outcomes: list[dict[str, Any]] = []
        run.status = "running"
        run.batch_count += 1
        batch_index = run.batch_count

        with self.dual_clock.batch_clock():
            while run.cursor < len(run.entry_ids) and len(processed) < size:
                if processed and self.time_fn() - started >= budget:
                    break
                issue_id = run.entry_ids[run.cursor]
                self.dual_clock.record_batch_item(run.run_id, issue_id, batch_index)
                issue = self.issue_tracker.issues[issue_id]
                outcome = self._process_issue(issue, run)
                outcomes.append(outcome)
                processed.append(issue_id)
                if issue_id not in run.processed_issue_ids:
                    run.processed_issue_ids.append(issue_id)
                run.cursor += 1
                run.updated_at = self.time_fn()
                if after_item is not None:
                    after_item(issue_id, outcome)
                if self.time_fn() - started >= budget:
                    break

        if run.cursor >= len(run.entry_ids):
            run.status = "completed"
            run.completed_at = self.time_fn()
            run.updated_at = run.completed_at
        elapsed = self.time_fn() - started
        return ReviewBatchReport(
            run_id=run.run_id,
            batch_index=batch_index,
            processed_issue_ids=tuple(processed),
            start_cursor=start_cursor,
            end_cursor=run.cursor,
            budget_items=size,
            budget_seconds=budget,
            elapsed_seconds=elapsed,
            run_status=run.status,
            remaining_entries=run.remaining_entries,
            outcomes=tuple(outcomes),
        )

    def run_until_complete(self, run_id: str | None = None, max_batches: int = 100) -> list[ReviewBatchReport]:
        reports: list[ReviewBatchReport] = []
        for _ in range(max_batches):
            run = self.runs.get(run_id) if run_id is not None else self.latest_run()
            if run is None:
                raise ShadowReviewError("no shadow review run exists")
            if run.status == "completed":
                break
            reports.append(self.run_next_batch(run.run_id))
            if reports and not reports[-1].processed_issue_ids and run.status != "completed":
                raise ShadowReviewError("review batch made no progress; check time budget/clock")
        return reports
