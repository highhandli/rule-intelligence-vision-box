"""Combinatorial innovation: specification nets, vertex adjudication and mutation."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .action import Condition, StepRule
from .core import FailureRecord
from .learning import Proposal


@dataclass(frozen=True)
class Requirement:
    key: str
    op: str  # eq / le / ge / ne
    value: Any

    def check(self, actual: Any) -> bool:
        if self.op == "eq":
            return actual == self.value
        if self.op == "ne":
            return actual != self.value
        if self.op == "le":
            return actual <= self.value
        if self.op == "ge":
            return actual >= self.value
        raise ValueError(self.op)

    def mismatch(self, actual: Any) -> str:
        if self.op in {"le", "ge"} and isinstance(actual, (int, float)) and isinstance(self.value, (int, float)):
            diff = actual - self.value
            return f"{self.key}: 要求{self.op}{self.value}，实际{actual}，差值{diff}"
        return f"{self.key}: 要求{self.op}{self.value}，实际{actual}"


@dataclass(frozen=True)
class Part:
    part_id: str
    specs: dict[str, Any]
    origin: str = ""
    negative_space: tuple[Condition, ...] = ()


@dataclass(frozen=True)
class SpecMatch:
    part: Part
    mismatches: tuple[str, ...]
    banned_by: tuple[str, ...]

    @property
    def compatible(self) -> bool:
        return not self.mismatches and not self.banned_by


class SpecNet:
    """Fact-organized matching.  Output is a mismatch list, never a score."""

    def __init__(self, parts: list[Part] | None = None) -> None:
        self.parts = parts or []

    def match(self, requirements: list[Requirement], context: dict[str, Any] | None = None) -> list[SpecMatch]:
        context = context or {}
        out: list[SpecMatch] = []
        for part in self.parts:
            mismatches: list[str] = []
            for req in requirements:
                actual = part.specs.get(req.key)
                if actual is None or not req.check(actual):
                    mismatches.append(req.mismatch(actual))
            banned: list[str] = []
            negative_context = dict(context)
            negative_context.update(part.specs)
            for condition in part.negative_space:
                if condition.check(negative_context):
                    banned.append(condition.describe())
            out.append(SpecMatch(part, tuple(mismatches), tuple(banned)))
        return out


@dataclass(frozen=True)
class PlanCandidate:
    plan_id: str
    attributes: dict[str, Any]
    steps: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Objective:
    name: str
    attribute: str
    minimize: bool = True


@dataclass(frozen=True)
class VertexPlan:
    objective: str
    plan: PlanCandidate
    tradeoffs: tuple[str, ...]


class VertexAdjudicator:
    """Pareto-vertex presentation; no secret weighted judgment."""

    @staticmethod
    def _passes(plan: PlanCandidate, hard_constraints: list[Condition]) -> list[str]:
        attrs = plan.attributes
        return [c.describe() for c in hard_constraints if not c.check(attrs)]

    def adjudicate(
        self,
        candidates: list[PlanCandidate],
        hard_constraints: list[Condition],
        objectives: list[Objective],
        explicit_priority: list[str] | None = None,
    ) -> dict[str, Any]:
        feasible: list[PlanCandidate] = []
        rejected: dict[str, list[str]] = {}
        for candidate in candidates:
            failures = self._passes(candidate, hard_constraints)
            if failures:
                rejected[candidate.plan_id] = failures
            else:
                feasible.append(candidate)

        vertices: list[VertexPlan] = []
        for objective in objectives:
            if not feasible:
                break
            key = lambda p: p.attributes[objective.attribute]
            best = min(feasible, key=key) if objective.minimize else max(feasible, key=key)
            tradeoffs: list[str] = []
            for other in objectives:
                if other.name == objective.name:
                    continue
                best_other = min(feasible, key=lambda p: p.attributes[other.attribute]) if other.minimize else max(feasible, key=lambda p: p.attributes[other.attribute])
                if best_other is not best:
                    tradeoffs.append(
                        f"为{objective.name}舍弃{other.name}顶点：{best.plan_id}的{other.attribute}={best.attributes.get(other.attribute)}，{best_other.plan_id}为{best_other.attributes.get(other.attribute)}"
                    )
            vertices.append(VertexPlan(objective.name, best, tuple(tradeoffs)))

        ordered = vertices
        if explicit_priority:
            rank = {name: i for i, name in enumerate(explicit_priority)}
            ordered = sorted(vertices, key=lambda v: rank.get(v.objective, len(rank)))
        return {
            "feasible": feasible,
            "rejected": rejected,
            "vertices": ordered,
            "priority_used": explicit_priority,
            "judgment": "user" if not explicit_priority else "user-declared-priority",
        }


class MutationEngine:
    """Directed mutation creates proposals only; approval is a separate organ."""

    def __init__(self, verification_strength: int) -> None:
        if verification_strength < 0:
            raise ValueError("verification_strength must be non-negative")
        self.verification_strength = verification_strength
        self.mutation_budget = verification_strength * 10
        self.spent = 0

    def directed_mutate(
        self,
        failure_map: list[FailureRecord],
        mutator: Callable[[FailureRecord, int], Proposal],
    ) -> list[Proposal]:
        proposals: list[Proposal] = []
        for failure in failure_map:
            density = 2 if failure.dead_edge else 1
            for _ in range(density):
                if self.spent >= self.mutation_budget:
                    return proposals
                proposal = mutator(failure, self.spent)
                proposal.active = False
                proposals.append(proposal)
                self.spent += 1
        return proposals


class SelfResearcher:
    """The system as its own first narrow research object."""

    @staticmethod
    def audit_rules(rules: list[Any]) -> list[dict[str, Any]]:
        findings: list[dict[str, Any]] = []
        by_pattern: dict[str, list[Any]] = {}
        for rule in rules:
            by_pattern.setdefault(getattr(rule, "pattern", ""), []).append(rule)
        for pattern, group in by_pattern.items():
            if not pattern:
                continue
            if len(group) > 1:
                ids = [getattr(rule, "rule_id", "?") for rule in group]
                findings.append({"kind": "duplicate-or-conflict-candidate", "pattern": pattern, "rules": ids})
        inactive = [getattr(rule, "rule_id", "?") for rule in rules if not getattr(rule, "active", True)]
        if inactive:
            findings.append({"kind": "inactive-rule-inventory", "rules": inactive})
        return findings
