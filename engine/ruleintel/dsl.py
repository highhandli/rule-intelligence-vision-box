"""Executable pattern DSL: placeholders, slots, scripts and controlled calls.

This is a host implementation of formulas 1-4.  Formula 5 does not live here:
generation is deliberately powerless until the crystallization gate activates a
proposal.  The DSL host registers primitives explicitly; rule text can invoke
only those primitives.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Callable, Iterable

from .core import Evidence, Provenance, Response, ResponseStatus, SlotBinding, Span


Primitive = Callable[["ExecutionContext", list[Any]], Any]


class PrimitiveRegistry:
    def __init__(self) -> None:
        self._items: dict[str, Primitive] = {}

    def register(self, name: str, fn: Primitive) -> None:
        if not name or not name.replace("_", "").isalnum():
            raise ValueError(f"bad primitive name: {name!r}")
        self._items[name] = fn

    def get(self, name: str) -> Primitive:
        try:
            return self._items[name]
        except KeyError as exc:
            raise PermissionError(f"unregistered primitive: {name}") from exc

    def names(self) -> set[str]:
        return set(self._items)


def default_primitives() -> PrimitiveRegistry:
    registry = PrimitiveRegistry()

    def value(ctx: "ExecutionContext", args: list[Any]) -> Any:
        out = args[0] if len(args) == 1 else args
        return out

    def add(ctx: "ExecutionContext", args: list[Any]) -> Any:
        return sum(float(ctx.resolve(x)) for x in args)

    def sub(ctx: "ExecutionContext", args: list[Any]) -> Any:
        vals = [float(ctx.resolve(x)) for x in args]
        return vals[0] - sum(vals[1:])

    def mul(ctx: "ExecutionContext", args: list[Any]) -> Any:
        result = 1.0
        for x in args:
            result *= float(ctx.resolve(x))
        return result

    def div(ctx: "ExecutionContext", args: list[Any]) -> Any:
        vals = [float(ctx.resolve(x)) for x in args]
        result = vals[0]
        for x in vals[1:]:
            if x == 0:
                raise ZeroDivisionError("division by zero")
            result /= x
        return result

    def concat(ctx: "ExecutionContext", args: list[Any]) -> str:
        return "".join(str(ctx.resolve(x)) for x in args)

    def count_marks(ctx: "ExecutionContext", args: list[Any]) -> int:
        text = str(ctx.resolve(args[0]))
        needle = str(ctx.resolve(args[1])) if len(args) > 1 else "|"
        return text.count(needle)

    registry.register("value", value)
    registry.register("add", add)
    registry.register("sub", sub)
    registry.register("mul", mul)
    registry.register("div", div)
    registry.register("concat", concat)
    registry.register("count_marks", count_marks)
    return registry


def expand_alternation(pattern: str) -> list[str]:
    """Expand simple parentheses alternation: ``(甲|乙)``."""
    start = pattern.find("(")
    if start < 0:
        return [pattern]
    depth = 0
    end = -1
    for i in range(start, len(pattern)):
        if pattern[i] == "(":
            depth += 1
        elif pattern[i] == ")":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end < 0:
        return [pattern]
    inner = pattern[start + 1 : end]
    if "|" not in inner:
        return [pattern]
    out: list[str] = []
    for part in inner.split("|"):
        out.extend(expand_alternation(pattern[:start] + part + pattern[end + 1 :]))
    return out


def compile_pattern(pattern: str, slot_regex: dict[str, str] | None = None) -> re.Pattern[str]:
    slot_regex = slot_regex or {}
    pieces: list[str] = []
    pos = 0
    used: set[str] = set()
    for match in re.finditer(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", pattern):
        pieces.append(re.escape(pattern[pos : match.start()]))
        name = match.group(1)
        if name in used:
            raise ValueError(f"repeated slot {name} is not supported")
        used.add(name)
        pieces.append(f"(?P<{name}>{slot_regex.get(name, '.+?')})")
        pos = match.end()
    pieces.append(re.escape(pattern[pos:]))
    return re.compile("^" + "".join(pieces) + "$", re.DOTALL)


@dataclass
class Rule:
    rule_id: str
    pattern: str
    script: list[list[Any]] = field(default_factory=list)
    owner: str = "root"
    version: str = "1"
    active: bool = True
    kind: str = "cognitive"
    slot_regex: dict[str, str] = field(default_factory=dict)
    contraindications: list[str] = field(default_factory=list)
    answer_template: str = ""

    def expanded_patterns(self) -> list[str]:
        return expand_alternation(self.pattern)


@dataclass
class RuleInvocation:
    rule: Rule
    bindings: dict[str, SlotBinding]
    result: Any = None
    steps: list[str] = field(default_factory=list)


class ExecutionContext:
    def __init__(
        self,
        engine: "RuleEngine",
        variables: dict[str, Any],
        depth: int = 0,
        visited: tuple[str, ...] = (),
        budget: int | None = None,
    ) -> None:
        self.engine = engine
        self.variables = variables
        self.depth = depth
        self.visited = visited
        self.budget = engine.max_steps if budget is None else budget
        self.steps: list[str] = []

    def resolve(self, item: Any) -> Any:
        if isinstance(item, str) and item.startswith("$"):
            return self.variables.get(item[1:])
        return item

    def spend(self, label: str) -> None:
        self.budget -= 1
        self.steps.append(label)
        if self.budget < 0:
            raise RuntimeError("execution budget exhausted")


class RuleEngine:
    """Small, deterministic rule interpreter.

    The ownership tree may contain cycles in the call graph.  Cycles are legal
    as static structure but every execution pays a finite step budget and a
    rule may not re-enter itself in one active path.
    """

    def __init__(self, primitives: PrimitiveRegistry | None = None, max_steps: int = 100) -> None:
        self.primitives = primitives or default_primitives()
        self.max_steps = max_steps
        self.rules: dict[str, Rule] = {}

    def add_rule(self, rule: Rule, validate: bool = True) -> None:
        if validate:
            self._validate_rule(rule)
        self.rules[rule.rule_id] = rule
        self.detect_static_cycles()

    def remove_rule(self, rule_id: str) -> Rule | None:
        return self.rules.pop(rule_id, None)

    def _validate_rule(self, rule: Rule) -> None:
        for expanded in rule.expanded_patterns():
            compile_pattern(expanded, rule.slot_regex)
        for op in rule.script:
            if not op:
                continue
            head = op[0]
            if head not in {"set", "return", "call", "prim"}:
                raise ValueError(f"unknown script operation {head!r}")
            if head == "prim":
                self.primitives.get(str(op[1]))

    def static_call_graph(self) -> dict[str, set[str]]:
        graph: dict[str, set[str]] = {rid: set() for rid in self.rules}
        for rid, rule in self.rules.items():
            for op in rule.script:
                if op and op[0] == "call" and len(op) >= 2 and isinstance(op[1], str):
                    graph[rid].add(op[1])
        return graph

    def detect_static_cycles(self) -> list[list[str]]:
        graph = self.static_call_graph()
        cycles: list[list[str]] = []
        visiting: list[str] = []
        done: set[str] = set()

        def dfs(node: str) -> None:
            if node in visiting:
                cycles.append(visiting[visiting.index(node) :] + [node])
                return
            if node in done:
                return
            visiting.append(node)
            for nxt in graph.get(node, ()):
                if nxt in self.rules:
                    dfs(nxt)
            visiting.pop()
            done.add(node)

        for node in graph:
            dfs(node)
        # Cycles are legal graph structure; callers use this as audit data.
        return cycles

    def match(self, rule_id: str, text: str, turn: int = 0) -> RuleInvocation | None:
        rule = self.rules[rule_id]
        if not rule.active:
            return None
        for expanded in rule.expanded_patterns():
            regex = compile_pattern(expanded, rule.slot_regex)
            m = regex.match(text)
            if not m:
                continue
            bindings: dict[str, SlotBinding] = {}
            for name, value in m.groupdict().items():
                start, end = m.span(name)
                bindings[name] = SlotBinding(
                    name=name,
                    value=value,
                    provenance=Provenance("input", span=Span(turn, start, end, text[start:end])),
                )
            return RuleInvocation(rule=rule, bindings=bindings)
        return None

    def execute(
        self,
        invocation: RuleInvocation,
        budget: int | None = None,
        visited: tuple[str, ...] = (),
    ) -> RuleInvocation:
        variables: dict[str, Any] = {k: v.value for k, v in invocation.bindings.items()}
        ctx = ExecutionContext(self, variables, budget=budget, visited=visited)
        result: Any = None
        for op in invocation.rule.script:
            if not op:
                continue
            head = op[0]
            if head == "set":
                _, name, expr = op
                ctx.spend(f"set {name}")
                variables[name] = self._eval_expr(expr, ctx)
            elif head == "return":
                ctx.spend("return")
                result = self._eval_expr(op[1], ctx) if len(op) > 1 else variables.get("result")
            elif head == "prim":
                _, primitive_name, *args = op
                ctx.spend(f"prim {primitive_name}")
                result = self.primitives.get(str(primitive_name))(ctx, args)
            elif head == "call":
                if len(op) < 2:
                    raise ValueError("call needs a target rule")
                target = str(self._eval_expr(op[1], ctx))
                if target in ctx.visited or target == invocation.rule.rule_id:
                    raise RuntimeError(f"runtime call cycle at {target}")
                text_arg = self._eval_expr(op[2], ctx) if len(op) > 2 else variables.get("request", "")
                child = self.match_and_execute(target, str(text_arg), budget=ctx.budget, visited=ctx.visited + (invocation.rule.rule_id,))
                if child is None:
                    raise RuntimeError(f"called rule did not match: {target}")
                variables["child_result"] = child.result
                ctx.budget -= 1
                ctx.steps.extend(f"call {target}: {step}" for step in child.steps)
            else:  # pragma: no cover - validation prevents this
                raise ValueError(head)
        invocation.result = result if result is not None else variables.get("result")
        invocation.steps = list(ctx.steps)
        return invocation

    def _eval_expr(self, expr: Any, ctx: ExecutionContext) -> Any:
        if isinstance(expr, list) and expr:
            primitive_name = str(expr[0])
            primitive = self.primitives.get(primitive_name)
            return primitive(ctx, expr[1:])
        return ctx.resolve(expr)

    def match_and_execute(
        self,
        rule_id: str,
        text: str,
        turn: int = 0,
        budget: int | None = None,
        visited: tuple[str, ...] = (),
    ) -> RuleInvocation | None:
        invocation = self.match(rule_id, text, turn=turn)
        if invocation is None:
            return None
        executed = self.execute(invocation, budget=budget, visited=visited)
        return executed

    def respond(self, rule_id: str, text: str, turn: int = 0) -> Response:
        invocation = self.match_and_execute(rule_id, text, turn=turn)
        if invocation is None:
            return Response(ResponseStatus.NOT_APPLICABLE, reason=f"rule {rule_id} did not match")
        template = invocation.rule.answer_template or "{result}"
        try:
            rendered = template.format(result=invocation.result, **{k: v.value for k, v in invocation.bindings.items()})
        except Exception:
            rendered = str(invocation.result)
        evidence = Evidence(
            rule_id=invocation.rule.rule_id,
            rule_version=invocation.rule.version,
            bindings=invocation.bindings,
            steps=invocation.steps,
        )
        return Response(ResponseStatus.ANSWERED, text=rendered, evidence=evidence, payload={"result": invocation.result})
