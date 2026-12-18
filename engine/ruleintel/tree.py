"""Delegation tree: index, learning address and bounded backtracking search.

The tree owns *routing authority*, not answer correctness.  A branch may be a
routing node or a leaf expert; activation attaches generated rules underneath a
family branch.  Routing evidence is deliberately machine-readable: every route
records the terminal delegation path and separates misdispatch, missing slots
and missing evidence instead of flattening them into one failure count.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Callable

from .core import FailureRecord, Response, ResponseStatus


Handler = Callable[[str, dict], Response]


def normalize_tree_path(path: str | tuple[str, ...] | list[str]) -> tuple[str, ...]:
    if isinstance(path, str):
        return tuple(piece for piece in path.strip("/").split("/") if piece)
    return tuple(str(piece) for piece in path)


def tree_path_text(path: str | tuple[str, ...] | list[str]) -> str:
    return "/".join(normalize_tree_path(path))


def safe_tree_piece(text: Any, *, fallback: str = "node", max_length: int = 72) -> str:
    """Return a visible but path-safe node label fragment."""

    compact = re.sub(r"[\s/\\]+", "_", str(text or "")).strip("_")
    compact = re.sub(r"[<>:\"|?*\x00-\x1f]+", "_", compact)
    compact = compact[:max_length].strip("_")
    return compact or fallback


def generated_rule_branch_family(payload: dict[str, Any]) -> str:
    """Return the stable ownership family for a generated-rule payload.

    Families are semantic/structural ownership branches.  They are deliberately
    coarse enough that later sibling rules can share a parent, but narrow enough
    that cross-family routing is visible as misdispatch rather than accidental
    authority leakage.
    """

    structural = str(payload.get("structural_group_key") or "")
    if structural.startswith("struct:"):
        body = structural.split(":", 2)[1]
        operation = body.split(":units=", 1)[0].split(":operands=", 1)[0]
        mapping = {
            "cmpdiff": "comparative_difference",
            "cmpratio": "pure_ratio",
            "partwhole_ratio": "partwhole_ratio",
            "change_delta": "change_delta",
            "change_sequence_net": "change_net",
            "change_sequence_final_state": "change_final",
            "change_sequence_cumulative_increase": "change_cumulative_increase",
            "change_sequence_cumulative_decrease": "change_cumulative_decrease",
            "aggregate_sum": "aggregate_sum",
            "heterogeneous_aggregate": "heterogeneous_aggregate_boundary",
            "difference_magnitude": "difference_magnitude",
            "remainder_difference": "remainder_difference",
            "ratio": "ratio_unresolved",
            "numeric_collection": "numeric_collection",
        }
        if operation == "numeric_collection":
            operands = ""
            if ":operands=" in body:
                operands = body.split(":operands=", 1)[1]
            fragment = re.sub(r"[^\w]+", "_", operands, flags=re.UNICODE).strip("_")[:80]
            return "numeric_collection_" + (fragment or "untyped")
        return mapping.get(operation, "structural_" + re.sub(r"[^\w]+", "_", operation, flags=re.UNICODE).strip("_"))
    rule_type = str(payload.get("rule_type") or "untyped_generated")
    target = str(((payload.get("rule_body") or {}).get("target")) or payload.get("target") or "general")
    if rule_type.startswith("kinematics"):
        return "kinematics_" + target
    if rule_type.startswith("physics"):
        return "physics_" + target
    return re.sub(r"[^A-Za-z0-9_]+", "_", rule_type + "_" + target).strip("_")


def generated_rule_parent_path(payload: dict[str, Any]) -> str:
    return tree_path_text(("root", "generated_quantitative", generated_rule_branch_family(payload)))


@dataclass
class ExpertNode:
    name: str
    handler: Handler | None = None
    children: list["ExpertNode"] = field(default_factory=list)
    parent: "ExpertNode | None" = field(default=None, repr=False)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add(self, child: "ExpertNode") -> "ExpertNode":
        if child.parent is not None:
            raise ValueError(f"node {child.name} already has a parent; ownership must be unique")
        if any(existing.name == child.name for existing in self.children):
            raise ValueError(f"node {child.name} already exists under {self.name}; sibling names must be unique")
        child.parent = self
        self.children.append(child)
        return child

    def path(self) -> tuple[str, ...]:
        node: ExpertNode | None = self
        out: list[str] = []
        while node is not None:
            out.append(node.name)
            node = node.parent
        return tuple(reversed(out))

    @property
    def address(self) -> str:
        return tree_path_text(self.path())


@dataclass(frozen=True)
class RouteAccounting:
    start_path: str
    terminal_path: str
    terminal_status: str
    redirections: int
    redirect_budget: int
    misdispatch_not_applicable: int = 0
    missing_slot_need_input: int = 0
    missing_evidence_no_evidence: int = 0
    routing_node_visits: int = 0
    terminal_reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "format": "delegation_route_accounting.v1",
            "start_path": self.start_path,
            "terminal_path": self.terminal_path,
            "terminal_status": self.terminal_status,
            "redirections": self.redirections,
            "redirect_budget": self.redirect_budget,
            "misdispatch_not_applicable": self.misdispatch_not_applicable,
            "missing_slot_need_input": self.missing_slot_need_input,
            "missing_evidence_no_evidence": self.missing_evidence_no_evidence,
            "routing_node_visits": self.routing_node_visits,
            "terminal_reason": self.terminal_reason,
            "three_way_split": {
                "misdispatch": self.misdispatch_not_applicable,
                "need_input": self.missing_slot_need_input,
                "no_evidence": self.missing_evidence_no_evidence,
            },
        }


@dataclass
class RouteResult:
    response: Response
    visited: list[str]
    redirections: int
    failure: FailureRecord | None = None
    terminal_path: str = ""
    accounting: RouteAccounting | None = None


class DelegationTree:
    def __init__(self, root: ExpertNode, redirect_budget: int = 2) -> None:
        self.root = root
        self.redirect_budget = redirect_budget
        self.shortcuts: dict[str, str] = {}
        self.failures: list[FailureRecord] = []

    def node(self, name_or_path: str) -> ExpertNode | None:
        if "/" in name_or_path:
            return self.node_at_path(name_or_path)
        stack = [self.root]
        while stack:
            node = stack.pop()
            if node.name == name_or_path:
                return node
            stack.extend(node.children)
        return None

    def node_at_path(self, path: str | tuple[str, ...] | list[str]) -> ExpertNode | None:
        pieces = normalize_tree_path(path)
        if not pieces or pieces[0] != self.root.name:
            return None
        node = self.root
        for piece in pieces[1:]:
            child = next((item for item in node.children if item.name == piece), None)
            if child is None:
                return None
            node = child
        return node

    def ensure_path(self, path: str | tuple[str, ...] | list[str], *, metadata: dict[str, Any] | None = None) -> ExpertNode:
        pieces = normalize_tree_path(path)
        if not pieces or pieces[0] != self.root.name:
            raise ValueError("tree paths must start at the root name")
        node = self.root
        if metadata:
            node.metadata.setdefault("path_metadata", {}).update({node.address: metadata})
        for piece in pieces[1:]:
            child = next((item for item in node.children if item.name == piece), None)
            if child is None:
                child = node.add(ExpertNode(piece))
            node = child
        if metadata:
            node.metadata.update(metadata)
        return node

    def attach(self, path: str | tuple[str, ...] | list[str], handler: Handler, *, metadata: dict[str, Any] | None = None) -> ExpertNode:
        node = self.ensure_path(path)
        node.handler = handler
        if metadata:
            node.metadata.update(metadata)
        return node

    def add_shortcut(self, key: str, node_name: str) -> None:
        if self.node(node_name) is None:
            raise KeyError(node_name)
        self.shortcuts[key] = node_name

    def iter_nodes(self) -> list[ExpertNode]:
        out = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            out.append(node)
            stack.extend(reversed(node.children))
        return out

    def degenerate_chain_audit(self) -> dict[str, Any]:
        """Self-identify maximal single-successor chains (book 6.4 honesty duty)."""

        chains: list[dict[str, Any]] = []
        for node in self.iter_nodes():
            if len(node.children) != 1:
                continue
            if node.parent is not None and len(node.parent.children) == 1:
                continue  # already inside a maximal chain
            chain = [node]
            current = node
            while len(current.children) == 1:
                current = current.children[0]
                chain.append(current)
            if len(chain) >= 2:
                chains.append({
                    "path": [item.address for item in chain],
                    "start_path": chain[0].address,
                    "terminal_path": chain[-1].address,
                    "length": len(chain),
                    "terminal_is_leaf": not chain[-1].children,
                    "meaning": "single-successor degenerate chain; reported rather than hidden as evidence of branching",
                })
        return {
            "format": "delegation_tree_degenerate_chain_audit.v1",
            "self_identification_required": True,
            "self_reported": True,
            "degenerate_chain_count": len(chains),
            "max_chain_length": max((row["length"] for row in chains), default=0),
            "chains": chains,
        }

    def audit(self) -> dict[str, Any]:
        nodes = self.iter_nodes()
        degenerate = self.degenerate_chain_audit()
        branching_nodes = [node for node in nodes if len(node.children) > 1]
        return {
            "format": "delegation_tree_audit.v1",
            "node_count": len(nodes),
            "leaf_count": sum(1 for node in nodes if not node.children),
            "branching_node_count": len(branching_nodes),
            "branching_nodes": [node.address for node in branching_nodes],
            "degenerate_chains": degenerate,
            "honest_degenerate_chain_self_report": degenerate["self_reported"],
        }

    @staticmethod
    def _attach_route_evidence(response: Response, terminal_path: str, accounting: RouteAccounting, visited: list[str] | None = None, terminal_node: ExpertNode | None = None) -> None:
        pieces = normalize_tree_path(terminal_path)
        response.payload["delegation_path"] = terminal_path
        response.payload["delegation"] = {
            "format": "delegation_path.v1",
            "path": list(pieces),
            "terminal_node": pieces[-1] if pieces else "",
            "parent_node": pieces[-2] if len(pieces) >= 2 else "",
            "ownership_tree": True,
        }
        if terminal_node is not None:
            growth = terminal_node.metadata.get("growth_anchor") or terminal_node.metadata.get("control_growth")
            if growth:
                response.payload["delegation_growth"] = {
                    "format": "delegation_growth.v1",
                    "terminal_path": terminal_path,
                    "terminal_node": pieces[-1] if pieces else "",
                    "growth": growth,
                }
        response.payload["route_accounting"] = accounting.as_dict()
        response.payload["delegation_trace"] = {
            "format": "delegation_trace.v1",
            "events": [{"ordinal": index, "path": path} for index, path in enumerate(visited or [], 1)],
            "terminal_path": terminal_path,
            "accounting": accounting.as_dict(),
        }

    def route(
        self,
        text: str,
        context: dict | None = None,
        redirect_budget: int | None = None,
        start_path: str | tuple[str, ...] | list[str] | None = None,
    ) -> RouteResult:
        context = context or {}
        remaining = self.redirect_budget if redirect_budget is None else redirect_budget
        visited: list[str] = []
        redirections = 0
        misdispatch = 0
        need_input_count = 0
        no_evidence_count = 0
        routing_visits = 0
        tried: set[str] = set()

        start = self.root
        shortcut_hit = self.shortcuts.get(text)
        if start_path is not None:
            start = self.node_at_path(start_path) or self.node(tree_path_text(start_path)) or self.root
        elif shortcut_hit:
            start = self.node(shortcut_hit) or self.root
        start_address = start.address

        def invoke(node: ExpertNode) -> tuple[Response, bool]:
            if node.handler is None:
                return Response(ResponseStatus.NOT_APPLICABLE, reason="routing node has no local handler"), True
            return node.handler(text, context), False

        def dfs(node: ExpertNode) -> tuple[Response | None, ExpertNode]:
            nonlocal redirections, misdispatch, need_input_count, no_evidence_count, routing_visits
            path_label = node.address
            visited.append(path_label)
            tried.add(node.name)
            response, routing_only = invoke(node)
            if routing_only:
                routing_visits += 1
            response.trace.append(f"delegate:{path_label}")
            if response.status is ResponseStatus.NEED_INPUT:
                need_input_count += 1
                return response, node
            if response.status is ResponseStatus.NO_EVIDENCE:
                no_evidence_count += 1
                return response, node
            if response.status is not ResponseStatus.NOT_APPLICABLE:
                return response, node
            if not routing_only:
                misdispatch += 1
            children = list(node.children)
            selector = node.metadata.get("growth_child_selector")
            if callable(selector):
                try:
                    children = list(selector(text, context, children))
                except Exception:
                    children = list(node.children)
            for index, child in enumerate(children):
                if child.name in tried:
                    continue
                if index > 0:
                    if redirections >= remaining:
                        return None, node
                    redirections += 1
                child_response, last = dfs(child)
                if child_response is not None:
                    return child_response, last
            return None, node

        response, terminal_node = dfs(start)
        terminal_path = terminal_node.address
        if response is not None:
            status = response.status
            accounting = RouteAccounting(
                start_path=start_address,
                terminal_path=terminal_path,
                terminal_status=status.value,
                redirections=redirections,
                redirect_budget=remaining,
                misdispatch_not_applicable=misdispatch,
                missing_slot_need_input=need_input_count,
                missing_evidence_no_evidence=no_evidence_count,
                routing_node_visits=routing_visits,
                terminal_reason=response.reason,
            )
            self._attach_route_evidence(response, terminal_path, accounting, visited, terminal_node)
            return RouteResult(response=response, visited=visited, redirections=redirections, terminal_path=terminal_path, accounting=accounting)

        insertion_point = terminal_node.name or self.root.name
        failure = FailureRecord(
            subject=text,
            path=tuple(visited),
            insertion_point=insertion_point,
            reason="no applicable expert within redirect budget",
            parent_node=terminal_node.parent.address if terminal_node.parent else "",
            unclaimed_reason="no applicable expert within redirect budget",
            attachment_address=terminal_path,
        )
        self.failures.append(failure)
        response = Response(ResponseStatus.NOT_APPLICABLE, reason=failure.reason, trace=list(visited))
        accounting = RouteAccounting(
            start_path=start_address,
            terminal_path=terminal_path,
            terminal_status=response.status.value,
            redirections=redirections,
            redirect_budget=remaining,
            misdispatch_not_applicable=misdispatch,
            missing_slot_need_input=need_input_count,
            missing_evidence_no_evidence=no_evidence_count,
            routing_node_visits=routing_visits,
            terminal_reason=response.reason,
        )
        self._attach_route_evidence(response, terminal_path, accounting, visited, terminal_node)
        return RouteResult(response=response, visited=visited, redirections=redirections, failure=failure, terminal_path=terminal_path, accounting=accounting)
