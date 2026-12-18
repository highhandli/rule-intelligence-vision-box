"""Skill rules, precondition-effect graphs, three-level verification and simulation."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations
from typing import Any, Callable

from .core import FailureRecord, Receipt


@dataclass(frozen=True)
class Condition:
    key: str
    op: str = "exists"  # exists / eq / ne / ge / lt / missing
    value: Any = None

    def check(self, state: dict[str, Any]) -> bool:
        present = self.key in state and state[self.key] is not None
        if self.op == "exists":
            return present
        if self.op == "missing":
            return not present
        if not present:
            return False
        if self.op == "eq":
            return state[self.key] == self.value
        if self.op == "ne":
            return state[self.key] != self.value
        if self.op == "ge":
            return state[self.key] >= self.value
        if self.op == "lt":
            return state[self.key] < self.value
        raise ValueError(self.op)

    def describe(self) -> str:
        return f"{self.key}{self.op}{'' if self.value is None else '=' + str(self.value)}"


@dataclass(frozen=True)
class Effect:
    key: str
    value: Any


@dataclass(frozen=True)
class Verification:
    key: str
    expected: Any = True

    def check(self, state: dict[str, Any]) -> bool:
        return state.get(self.key) == self.expected if self.expected is not True else bool(state.get(self.key))


@dataclass
class StepRule:
    rule_id: str
    preconditions: list[Condition] = field(default_factory=list)
    effects: list[Effect] = field(default_factory=list)
    verifications: list[Verification] = field(default_factory=list)
    contraindications: list[Condition] = field(default_factory=list)
    specialist: bool = False
    action: Callable[[dict[str, Any], list[Effect]], None] | None = None

    def produces(self, key: str, value: Any = None) -> bool:
        for effect in self.effects:
            if effect.key == key and (value is None or effect.value == value):
                return True
        return False


@dataclass
class ExecutionFailure:
    step_id: str
    stage: str  # admission / execution / acceptance
    failed_conditions: list[str]
    record: FailureRecord


@dataclass
class ExecutionResult:
    ok: bool
    receipts: list[Receipt] = field(default_factory=list)
    failures: list[ExecutionFailure] = field(default_factory=list)
    executed: list[str] = field(default_factory=list)


class Planner:
    """Backward chaining over declarative rules.

    Order is derived from dependency, not stored as a script.  An unmet
    precondition is recursively planned as a subproblem.
    """

    def __init__(self, rules: list[StepRule]) -> None:
        self.rules = rules

    def candidates_for(self, key: str, value: Any = None) -> list[StepRule]:
        candidates = [rule for rule in self.rules if rule.produces(key, value)]
        return sorted(candidates, key=lambda r: (not r.specialist, r.rule_id))

    def plan_goal(
        self,
        state: dict[str, Any],
        goal: Condition,
        max_depth: int = 8,
        visiting: tuple[str, ...] = (),
    ) -> list[StepRule] | None:
        if goal.check(state):
            return []
        if max_depth <= 0:
            return None
        wanted_value = goal.value if goal.op == "eq" else None
        for rule in self.candidates_for(goal.key, wanted_value):
            if rule.rule_id in visiting:
                continue
            prefix: list[StepRule] = []
            simulated = dict(state)
            possible = True
            for precondition in rule.preconditions:
                subplan = self.plan_goal(simulated, precondition, max_depth - 1, visiting + (rule.rule_id,))
                if subplan is None:
                    possible = False
                    break
                for step in subplan:
                    if step not in prefix:
                        prefix.append(step)
                        for effect in step.effects:
                            simulated[effect.key] = effect.value
            if not possible:
                continue
            if rule not in prefix:
                prefix.append(rule)
            return prefix
        return None

    def plan(self, state: dict[str, Any], goals: list[Condition]) -> list[StepRule] | None:
        ordered: list[StepRule] = []
        simulated = dict(state)
        for goal in goals:
            subplan = self.plan_goal(simulated, goal)
            if subplan is None:
                return None
            for step in subplan:
                if step not in ordered:
                    ordered.append(step)
                    for effect in step.effects:
                        simulated[effect.key] = effect.value
        return ordered

    @staticmethod
    def dependency_edges(steps: list[StepRule]) -> set[tuple[str, str]]:
        edges: set[tuple[str, str]] = set()
        for before in steps:
            for after in steps:
                if before is after:
                    continue
                for effect in before.effects:
                    if any(c.key == effect.key for c in after.preconditions):
                        edges.add((before.rule_id, after.rule_id))
        return edges

    def legal_orderings(self, steps: list[StepRule], limit: int = 20) -> list[list[StepRule]]:
        """Enumerate topological paths through the precondition-effect graph."""
        if len(steps) > 6:
            return []
        edges = self.dependency_edges(steps)
        out: list[list[StepRule]] = []
        for perm in permutations(steps):
            pos = {step.rule_id: i for i, step in enumerate(perm)}
            if all(pos[a] < pos[b] for a, b in edges):
                out.append(list(perm))
                if len(out) >= limit:
                    break
        return out


class Executor:
    def __init__(self, planner: Planner) -> None:
        self.planner = planner

    @staticmethod
    def failed_preconditions(rule: StepRule, state: dict[str, Any]) -> list[str]:
        return [c.describe() for c in rule.preconditions if not c.check(state)]

    @staticmethod
    def triggered_contraindications(rule: StepRule, state: dict[str, Any]) -> list[str]:
        return [c.describe() for c in rule.contraindications if c.check(state)]

    def execute_plan(self, state: dict[str, Any], plan: list[StepRule], mutate: bool = True) -> ExecutionResult:
        result = ExecutionResult(ok=True)
        working = state if mutate else dict(state)

        # 1. Admission check: can this path enter the candidate set at all?
        for step in plan:
            failed = self.failed_preconditions(step, working)
            contra = self.triggered_contraindications(step, working)
            if failed or contra:
                # Later steps may satisfy earlier-looking preconditions, so
                # admission is a graph-level warning only when a producer exists
                # earlier in the plan.  Contraindications are absolute.
                if contra:
                    result.ok = False
                    record = FailureRecord(step.rule_id, tuple(s.rule_id for s in plan), step.rule_id, "contraindication at admission")
                    result.failures.append(ExecutionFailure(step.rule_id, "admission", contra, record))
                    return result

        for step in plan:
            # 2. Execution check: the living world is re-verified at the moment
            # of action.  Failure triggers replanning outside this method.
            failed = self.failed_preconditions(step, working)
            contra = self.triggered_contraindications(step, working)
            if failed or contra:
                result.ok = False
                record = FailureRecord(
                    step.rule_id,
                    tuple(s.rule_id for s in plan),
                    step.rule_id,
                    "precondition failed at execution time",
                    missing=tuple(failed + contra),
                )
                result.failures.append(ExecutionFailure(step.rule_id, "execution", failed + contra, record))
                return result

            before = dict(working)
            if step.action is not None:
                step.action(working, step.effects)
            else:
                for effect in step.effects:
                    working[effect.key] = effect.value

            # 3. Acceptance check: an effect is入账 only when verification passes.
            bad_verifications = [f"{v.key}!={v.expected}" for v in step.verifications if not v.check(working)]
            if bad_verifications:
                working.clear()
                working.update(before)
                result.ok = False
                record = FailureRecord(step.rule_id, tuple(s.rule_id for s in plan), step.rule_id, "acceptance verification failed")
                result.failures.append(ExecutionFailure(step.rule_id, "acceptance", bad_verifications, record))
                return result

            result.executed.append(step.rule_id)
            result.receipts.append(
                Receipt(
                    operation="执行技能规则",
                    object_identity=step.rule_id,
                    layer="world_state",
                    old_value={k: before.get(k) for k in [e.key for e in step.effects]},
                    new_value={e.key: working.get(e.key) for e in step.effects},
                    changed=True,
                )
            )
        return result

    def simulate(self, initial_state: dict[str, Any], plan: list[StepRule]) -> ExecutionResult:
        return self.execute_plan(initial_state, plan, mutate=False)

    def execute_with_fallback(self, state: dict[str, Any], plans: list[list[StepRule]]) -> ExecutionResult:
        """Prefer specialist variants, then fall back to generalist variants."""
        failures: list[ExecutionFailure] = []
        for plan in plans:
            result = self.execute_plan(state, plan)
            if result.ok:
                result.failures = failures + result.failures
                return result
            failures.extend(result.failures)
        return ExecutionResult(ok=False, failures=failures)
