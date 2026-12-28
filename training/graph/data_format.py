"""GraphView -> PlanDelta examples: the planner's prompt bytes and target bytes.

Prompt: one JSON object (request, offered tools with their parameter schemas, observations
so far, budgets), then the marker `\\nCALLS=`. Target: the planner output described in
model/looped/grammar.py, compact JSON, with the call order and argument order fixed by the
tool schema. Nodes of the current delta are written as `c<index>`; the executor sees them
as `s<planner_step>_c<index>`. Earlier observations are referenced by their node_id.

A plan that cannot be written in this format (write nodes, idempotency keys, non-default
`required`) raises DataError. Synthetic traces never contain such plans.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from model.looped.grammar import BOS, EOS, Grammar, compile_calls
from organ.graph.contracts import ObservationRef, PlanDelta, TaskNode
from organ.graph.errors import GraphError
from organ.graph.heads import GraphView

PROMPT_MARK = b"\nCALLS="
_GRAMMAR_CACHE: dict[str, Grammar] = {}


class DataError(GraphError):
    """A plan or a target cannot be represented, or a target fails the grammar."""


@dataclass(frozen=True)
class Example:
    """One planner step. `split` and `schema_id` come from the synthetic generator."""

    prompt: bytes
    target: bytes
    split: str
    family: str
    schema_id: str
    trace_id: str
    step: int


def local_id(planner_step: int, index: int) -> str:
    return f"s{planner_step}_c{index}"


def _tools_json(tools: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"name": t["name"], "parameters": t["parameters"]} for t in tools]


def prompt_bytes(view: GraphView, tools: Sequence[dict[str, Any]]) -> bytes:
    body = {
        "request": view.request,
        "tools": _tools_json(tools),
        "observations": list(view.observations),
        "steps_left": view.steps_left,
        "reads_left": view.reads_left,
    }
    text = json.dumps(body, ensure_ascii=True, separators=(",", ":"))
    return text.encode("ascii") + PROMPT_MARK


def _grammar(tools: Sequence[dict[str, Any]]) -> Grammar:
    # No sort_keys: property order is part of the grammar.
    key = json.dumps(_tools_json(tools), ensure_ascii=True)
    grammar = _GRAMMAR_CACHE.get(key)
    if grammar is None:
        grammar = compile_calls(tools)
        _GRAMMAR_CACHE[key] = grammar
    return grammar


def _tool(tools: Sequence[dict[str, Any]], name: str) -> dict[str, Any]:
    for tool in tools:
        if tool["name"] == name:
            return tool
    raise DataError("unoffered_tool", f"tool {name!r} is not offered")


def encode_target(delta: PlanDelta, tools: Sequence[dict[str, Any]]) -> bytes:
    """Serialize a PlanDelta to the planner output format. Verified against the grammar."""
    local = {n.id: f"c{i}" for i, n in enumerate(delta.add_nodes)}
    calls: list[dict[str, Any]] = []
    for node in delta.add_nodes:
        if node.access != "read" or not node.required or node.idempotency_key is not None:
            raise DataError("unrepresentable_node",
                            f"node {node.id}: only required read nodes are representable")
        props = _tool(tools, node.operation)["parameters"].get("properties", {})
        for key in list(node.arguments) + list(node.inputs):
            if key not in props:
                raise DataError("unknown_parameter", f"node {node.id}: {key!r} not in schema")
        if set(node.arguments) & set(node.inputs):
            raise DataError("argument_conflict", f"node {node.id}: argument and ref overlap")
        args = {k: node.arguments[k] for k in props if k in node.arguments}
        call: dict[str, Any] = {"operation": node.operation, "arguments": args}
        ref_nodes = {ref.node_id for ref in node.inputs.values()}
        after = [local.get(d, d) for d in node.depends_on if d not in ref_nodes]
        if after:
            call["after"] = after
        if node.inputs:
            refs: dict[str, Any] = {}
            for key in props:
                if key in node.inputs:
                    ref = node.inputs[key]
                    item: dict[str, Any] = {"node": local.get(ref.node_id, ref.node_id)}
                    if ref.path:
                        item["path"] = list(ref.path)
                    refs[key] = item
            call["refs"] = refs
        calls.append(call)
    body: dict[str, Any] = {"calls": calls, "outcome": delta.outcome}
    if delta.clarification is not None:
        body["clarification"] = delta.clarification
    data = json.dumps(body, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    grammar = _grammar(tools)
    if not grammar.accepts(data):
        raise DataError("grammar_rejects", "encoded target is not in the planner grammar")
    return data


def decode_target(data: bytes, tools: Sequence[dict[str, Any]], turn_id: str,
                  planner_step: int) -> PlanDelta:
    """Parse planner output into a PlanDelta. Raises DataError or ContractError if invalid."""
    if not _grammar(tools).accepts(data):
        raise DataError("grammar_rejects", "output is not in the planner grammar")
    body = json.loads(data.decode("utf-8"))
    local = {f"c{i}": local_id(planner_step, i) for i in range(len(body["calls"]))}

    def resolve(name: str) -> str:
        return local.get(name, name)

    nodes: list[TaskNode] = []
    for i, call in enumerate(body["calls"]):
        tool = _tool(tools, call["operation"])
        inputs = {key: ObservationRef(node_id=resolve(ref["node"]),
                                      path=tuple(ref.get("path", [])))
                  for key, ref in call.get("refs", {}).items()}
        depends = [resolve(d) for d in call.get("after", [])]
        for ref in inputs.values():
            if ref.node_id not in depends:
                depends.append(ref.node_id)
        nodes.append(TaskNode(id=local_id(planner_step, i), operation=call["operation"],
                              arguments=dict(call["arguments"]), inputs=inputs,
                              depends_on=tuple(depends),
                              access=str(tool.get("access", "read"))))
    outcome = body["outcome"]
    return PlanDelta(turn_id=turn_id, planner_step=planner_step, add_nodes=tuple(nodes),
                     terminal=outcome != "continue", outcome=outcome,
                     clarification=body.get("clarification"))


def example(view: GraphView, tools: Sequence[dict[str, Any]], delta: PlanDelta, *,
            split: str, family: str, schema_id: str, trace_id: str) -> Example:
    """One supervised example. The target is verified by encoding it back."""
    return Example(prompt=prompt_bytes(view, tools),
                   target=encode_target(delta, tools),
                   split=split, family=family, schema_id=schema_id,
                   trace_id=trace_id, step=view.step)


def token_ids(ex: Example) -> tuple[list[int], int]:
    """Byte ids as the trunk sees them: BOS, prompt, target, EOS.

    Returns (ids, loss_start). ids[loss_start:] is the target plus EOS. The logits at
    position t - 1 predict ids[t], so the loss uses positions loss_start - 1 onward.
    """
    ids = [BOS, *ex.prompt, *ex.target, EOS]
    return ids, 1 + len(ex.prompt)
