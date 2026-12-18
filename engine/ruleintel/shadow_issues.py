"""Issue-tracked shadow library.

Entries are append-only evidence objects.  States may move forward, regression
material stays on its own track, and no API in this module deletes an entry.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import time
from typing import Any

VALID_TRIGGERS = {"user", "generator", "approver", "falsification", "review"}


@dataclass(frozen=True)
class IssueTransition:
    from_state: str | None
    to_state: str
    trigger: str
    timestamp: float
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "from_state": self.from_state,
            "to_state": self.to_state,
            "trigger": self.trigger,
            "timestamp": self.timestamp,
            "iso_time": datetime.fromtimestamp(self.timestamp, timezone.utc).isoformat(),
            "note": self.note,
        }


@dataclass
class ShadowIssue:
    issue_id: str
    text: str
    channel: str
    state: str
    insertion_point: str
    reason: str
    transitions: list[IssueTransition] = field(default_factory=list)
    review_marks: list[dict[str, Any]] = field(default_factory=list)

    def history(self) -> list[dict[str, Any]]:
        return [transition.as_dict() for transition in self.transitions]


class IssueStateError(RuntimeError):
    pass


class ShadowIssueTracker:
    def __init__(self) -> None:
        self.issues: dict[str, ShadowIssue] = {}
        self._by_event_identity: set[int] = set()
        self._next = 1
        self.pending_wontfix: dict[str, dict[str, Any]] = {}

    @staticmethod
    def allowed_transition(state: str, target: str) -> bool:
        allowed = {
            "open": {"clustered"},
            "clustered": {"claimed"},
            "claimed": {"resolved", "wontfix"},
            "wontfix": {"open"},
            "regression": {"claimed", "resolved"},
        }
        return target in allowed.get(state, set())

    def _initial_state(self, channel: str) -> str:
        return "regression" if channel in {"regression", "contradiction"} else "open"

    def ingest(self, event: Any) -> ShadowIssue:
        if id(event) in self._by_event_identity:
            return next(issue for issue in self.issues.values() if issue.text == event.text)
        issue_id = f"shadow-issue-{self._next}"
        self._next += 1
        state = self._initial_state(event.channel)
        trigger = "falsification" if event.channel in {"regression", "contradiction"} else "user"
        now = time.time()
        issue = ShadowIssue(
            issue_id=issue_id,
            text=event.text,
            channel=event.channel,
            state=state,
            insertion_point=event.insertion_point,
            reason=event.reason,
        )
        issue.transitions.append(IssueTransition(None, state, trigger, now, "shadow event ingested"))
        self.issues[issue_id] = issue
        self._by_event_identity.add(id(event))
        return issue

    def attach(self, shadow_log: Any) -> None:
        for event in shadow_log.events:
            self.ingest(event)
        if self.ingest not in shadow_log.listeners:
            shadow_log.listeners.append(self.ingest)

    def transition(self, issue_id: str, target: str, trigger: str, note: str = "") -> IssueTransition:
        if trigger not in VALID_TRIGGERS:
            raise IssueStateError(f"unknown transition trigger {trigger}")
        issue = self.issues[issue_id]
        if target == "wontfix":
            if trigger != "approver" or issue_id not in self.pending_wontfix:
                raise IssueStateError("wontfix requires prior review and named approver; machines may not self-declare it")
        if issue.state == "wontfix" and target == "open" and trigger != "review":
            raise IssueStateError("wontfix resurrection requires shadow extinction review evidence")
        if issue.state == "regression" and target == "resolved" and trigger not in {"review", "approver"}:
            raise IssueStateError("regression resolution requires review or named approver")
        if not self.allowed_transition(issue.state, target):
            raise IssueStateError(f"illegal transition {issue.state}->{target}")
        transition = IssueTransition(issue.state, target, trigger, time.time(), note)
        issue.state = target
        issue.transitions.append(transition)
        if target == "wontfix":
            self.pending_wontfix.pop(issue_id, None)
        return transition

    def _first_open_issue(self, text: str, channel: str = "open") -> ShadowIssue:
        for issue in self.issues.values():
            if issue.text == text and issue.channel == channel:
                return issue
        raise KeyError(text)

    def mark_clustered_by_text(self, texts: list[str], trigger: str = "generator") -> list[IssueTransition]:
        transitions = []
        wanted = set(texts)
        for issue in self.issues.values():
            if issue.text in wanted and issue.channel == "open" and issue.state == "open":
                transitions.append(self.transition(issue.issue_id, "clustered", trigger, "frequency-qualified cluster"))
        return transitions

    def claim_by_text(self, texts: list[str], trigger: str = "generator") -> list[IssueTransition]:
        transitions = []
        wanted = set(texts)
        for issue in self.issues.values():
            if issue.text in wanted and issue.channel == "open" and issue.state == "clustered":
                transitions.append(self.transition(issue.issue_id, "claimed", trigger, "candidate proposal claimed cluster"))
        return transitions

    def resolve(self, issue_id: str, trigger: str = "approver", note: str = "") -> IssueTransition:
        return self.transition(issue_id, "resolved", trigger, note)

    def request_wontfix(self, issue_id: str, requester: str, note: str = "") -> None:
        issue = self.issues[issue_id]
        if issue.state != "claimed":
            raise IssueStateError("wontfix can only be requested for a claimed issue")
        self.pending_wontfix[issue_id] = {"requester": requester, "timestamp": time.time(), "note": note}

    def approve_wontfix(self, issue_id: str, approver: str) -> IssueTransition:
        if not approver.strip():
            raise IssueStateError("wontfix approval must be named")
        return self.transition(issue_id, "wontfix", "approver", f"approved_by={approver}")

    def history(self, issue_id: str) -> list[dict[str, Any]]:
        return self.issues[issue_id].history()
