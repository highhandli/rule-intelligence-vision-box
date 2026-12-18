"""Offline edge intelligence: observation, signed rule packs and local execution."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
from typing import Any

from .core import fingerprint
from .learning import Proposal


def canonical_payload(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


@dataclass(frozen=True)
class RulePack:
    target: str
    version: str
    rules: tuple[dict[str, Any], ...]
    fingerprint: str
    signature: str

    @staticmethod
    def issue(target: str, version: str, rules: list[dict[str, Any]], secret: bytes) -> "RulePack":
        payload = {"target": target, "version": version, "rules": rules}
        fp = hashlib.sha256(canonical_payload(payload)).hexdigest()
        sig = hmac.new(secret, fp.encode("ascii"), hashlib.sha256).hexdigest()
        return RulePack(target, version, tuple(rules), fp, sig)

    def verify(self, target: str, secret: bytes) -> bool:
        if self.target != target:
            return False
        payload = {"target": self.target, "version": self.version, "rules": list(self.rules)}
        if hashlib.sha256(canonical_payload(payload)).hexdigest() != self.fingerprint:
            return False
        expected = hmac.new(secret, self.fingerprint.encode("ascii"), hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected, self.signature)


@dataclass
class IncrementalStatistic:
    """O(1) memory running statistic."""

    count: int = 0
    mean: float = 0.0
    minimum: float | None = None
    maximum: float | None = None

    def add(self, value: float) -> None:
        self.count += 1
        self.mean += (value - self.mean) / self.count
        self.minimum = value if self.minimum is None else min(self.minimum, value)
        self.maximum = value if self.maximum is None else max(self.maximum, value)

    def snapshot(self) -> dict[str, float | int | None]:
        return {"count": self.count, "mean": self.mean, "min": self.minimum, "max": self.maximum}


@dataclass
class EdgeNode:
    node_id: str
    secret: bytes
    approved_pack: RulePack | None = None
    statistics: dict[str, IncrementalStatistic] = field(default_factory=dict)
    rejected_packs: list[str] = field(default_factory=list)

    def observe(self, metric: str, value: float) -> dict[str, float | int | None]:
        stat = self.statistics.setdefault(metric, IncrementalStatistic())
        stat.add(value)
        return stat.snapshot()

    def load_pack(self, pack: RulePack) -> bool:
        if not pack.verify(self.node_id, self.secret):
            self.rejected_packs.append(pack.fingerprint)
            return False
        self.approved_pack = pack
        return True

    def activate_proposal(self, proposal: Proposal) -> bool:
        # Structural absence of authority: an edge node cannot turn proposal
        # material into committed behavior even if the proposal object is active
        # elsewhere.  It executes only signed, target-matching rule packs.
        return False

    def execute_rulepack(self) -> list[dict[str, Any]]:
        if self.approved_pack is None:
            return []
        return list(self.approved_pack.rules)


class ObservationCenter:
    def __init__(self, secret: bytes) -> None:
        self.secret = secret
        self.reports: list[dict[str, Any]] = []

    def receive(self, node_id: str, metric: str, snapshot: dict[str, Any]) -> None:
        self.reports.append({"node": node_id, "metric": metric, "snapshot": snapshot, "fingerprint": fingerprint(snapshot)})

    def issue_pack(self, target: str, version: str, approved_rules: list[dict[str, Any]]) -> RulePack:
        return RulePack.issue(target, version, approved_rules, self.secret)
