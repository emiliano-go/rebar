"""Programmatic tool schemas and planner traces, verified by the real executor.

Each trace is a request, the tools offered for it, and gold PlanDelta steps. Every step is
run through organ/graph/executor.py against fake organs whose answers come from a seeded
database. A trace is kept only if the observed statuses and values match what its gold
steps expect. Rejected traces are counted with a reason, never silently dropped.

Splits are by schema and family, never by row:
- train: families sum, lookup, count, list; standard tool and parameter names.
- heldout_schema: the lookup, count and list families with alternative tool and parameter
  names (unseen schemas).
- heldout_family: the arith family, which the training splits never contain.
A trace's offered tools all come from its own split.

Failure injection: missing_tool, empty_result, wrong_first_result, missing_parameter,
parallel, reference (a ref from one call's result into the next call's argument).
Requests are English templates; this module produces no teacher or paraphrase text.
"""
from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from organ.graph.contracts import ObservationRef, PlanDelta, TaskNode
from organ.graph.errors import GraphError
from organ.graph.executor import Budgets, Catalogue, Executor, Operation, OrganResult
from organ.graph.heads import GraphView
from organ.graph.store import EvidenceStore
from training.graph.data_format import Example, example

SPLITS = ("train", "heldout_schema", "heldout_family")
FAILURES = ("none", "missing_tool", "empty_result", "wrong_first_result",
            "missing_parameter", "parallel", "reference")
MAX_STEPS = 8
MAX_READS = 16
ARITH_TOOL = "multiply_values"

ENTITIES: dict[str, dict[str, Any]] = {
    "invoice": {"prefix": "INV", "word": "invoice", "plural": "invoices",
                "field": "status", "values": ["open", "paid", "void"]},
    "person": {"prefix": "PER", "word": "person", "plural": "people",
               "field": "team", "values": ["red", "blue", "green"]},
    "ticket": {"prefix": "TKT", "word": "ticket", "plural": "tickets",
               "field": "status", "values": ["open", "closed"]},
}
NAMES = {
    "std": {"get": "get_{e}", "count": "count_{e}s", "list": "list_{e}s",
            "key": {"invoice": "invoice_id", "person": "person_id", "ticket": "ticket_id"},
            "field": {"status": "status", "team": "team"}},
    "alt": {"get": "fetch_{e}", "count": "tally_{e}s", "list": "enumerate_{e}s",
            "key": {"invoice": "bill_code", "person": "handle", "ticket": "case_no"},
            "field": {"status": "state", "team": "group"}},
}


@dataclass(frozen=True)
class Schema:
    """One family/entity/naming/order combination. Its split is fixed by the naming pool."""

    family: str
    entity: str
    names: str
    order: str
    split: str

    @property
    def schema_id(self) -> str:
        return f"{self.split}/{self.family}/{self.entity}/{self.names}/{self.order}"


def _schemas(split: str) -> list[Schema]:
    if split == "heldout_family":
        return [Schema("arith", "none", "std", "required_first", split)]
    if split == "train":
        out = [Schema("sum", "none", "std", "required_first", split)]
        names = "std"
    elif split == "heldout_schema":
        out = []
        names = "alt"
    else:
        raise GraphError("unknown_split", f"unknown split {split!r}")
    for entity in ENTITIES:
        out.append(Schema("lookup", entity, names, "required_first", split))
        out.append(Schema("count", entity, names, "required_first", split))
        for order in ("required_first", "optional_first"):
            out.append(Schema("list", entity, names, order, split))
    return out


def tool_for(schema: Schema) -> dict[str, Any]:
    """The tool dict (name, access, JSON-schema parameters) for one schema."""
    if schema.family == "sum":
        props = {"a": {"type": "number"}, "b": {"type": "number"}}
        return {"name": "add_numbers", "access": "read",
                "parameters": {"type": "object", "properties": props,
                               "required": ["a", "b"]}}
    if schema.family == "arith":
        props = {"factor": {"type": "number"}, "base": {"type": "number"}}
        return {"name": ARITH_TOOL, "access": "read",
                "parameters": {"type": "object", "properties": props,
                               "required": ["factor", "base"]}}
    names = NAMES[schema.names]
    entity = ENTITIES[schema.entity]
    field_name = names["field"][entity["field"]]
    enum_field = {field_name: {"enum": list(entity["values"])}}
    if schema.family == "lookup":
        key = names["key"][schema.entity]
        return {"name": names["get"].format(e=schema.entity), "access": "read",
                "parameters": {"type": "object", "properties": {key: {"type": "string"}},
                               "required": [key]}}
    if schema.family == "count":
        return {"name": names["count"].format(e=schema.entity), "access": "read",
                "parameters": {"type": "object", "properties": enum_field,
                               "required": [field_name]}}
    limit = {"limit": {"type": "integer"}}
    props = {**enum_field, **limit} if schema.order == "required_first" \
        else {**limit, **enum_field}
    return {"name": names["list"].format(e=schema.entity), "access": "read",
            "parameters": {"type": "object", "properties": props, "required": [field_name]}}


def _field_name(schema: Schema) -> str:
    return NAMES[schema.names]["field"][ENTITIES[schema.entity]["field"]]


@dataclass
class _World:
    """Seeded database: entity -> id -> record."""

    records: dict[str, dict[str, dict[str, Any]]]


def _world(rng: random.Random) -> _World:
    records: dict[str, dict[str, dict[str, Any]]] = {e: {} for e in ENTITIES}
    for entity, spec in ENTITIES.items():
        for _ in range(6):
            rid = f"{spec['prefix']}-{rng.randint(100, 9999)}"
            while rid in records[entity]:
                rid = f"{spec['prefix']}-{rng.randint(100, 9999)}"
            records[entity][rid] = {"id": rid, spec["field"]: rng.choice(spec["values"])}
    person_ids = sorted(records["person"])
    for rec in records["invoice"].values():
        rec["owner"] = rng.choice(person_ids)
    return _World(records)


def _organ(schema: Schema, world: _World, decoy: dict[str, str]):
    """Fake organ for one schema. `decoy` maps a requested id to the wrong record it returns."""
    if schema.family == "sum":
        return lambda a: OrganResult("done", value={"result": a["a"] + a["b"]})
    if schema.family == "arith":
        return lambda a: OrganResult("done", value={"result": a["factor"] * a["base"]})
    spec = ENTITIES[schema.entity]
    store = world.records[schema.entity]
    field_name = _field_name(schema)
    if schema.family == "lookup":
        key = NAMES[schema.names]["key"][schema.entity]

        def get(a: dict) -> OrganResult:
            rid = a[key]
            if rid in decoy:
                return OrganResult("done", value={"record": store[decoy.pop(rid)]})
            if rid not in store:
                return OrganResult("missing", reason="not_found")
            return OrganResult("done", value={"record": store[rid]})
        return get
    if schema.family == "count":
        def count(a: dict) -> OrganResult:
            n = sum(1 for r in store.values() if r[spec["field"]] == a[field_name])
            return OrganResult("done", value={"count": n})
        return count

    def listing(a: dict) -> OrganResult:
        ids = sorted(r["id"] for r in store.values() if r[spec["field"]] == a[field_name])
        if "limit" in a:
            ids = ids[:a["limit"]]
        return OrganResult("done", value={"items": ids})
    return listing


def _operation(tool: dict[str, Any], schema: Schema, world: _World,
               decoy: dict[str, str]) -> Operation:
    return Operation(name=tool["name"], parameters=tool["parameters"], access="read",
                     invoke=_organ(schema, world, decoy), producer=f"fake.{schema.family}")


@dataclass(frozen=True)
class Step:
    """Gold for one planner turn. `expect` has one (status, value) per node; value None is
    not checked."""

    delta: PlanDelta
    expect: tuple[tuple[str, Any], ...]


@dataclass(frozen=True)
class Trace:
    trace_id: str
    split: str
    family: str
    schema_id: str
    failure: str
    request: str
    tools: tuple[dict[str, Any], ...]
    examples: tuple[Example, ...] = field(default=())


@dataclass
class GenStats:
    kept: int = 0
    rejected: dict[str, int] = field(default_factory=dict)

    def reject(self, reason: str) -> None:
        self.rejected[reason] = self.rejected.get(reason, 0) + 1


def _node(step: int, index: int, tool: str, args: dict[str, Any] | None = None,
          inputs: dict[str, ObservationRef] | None = None,
          depends: tuple[str, ...] = ()) -> TaskNode:
    return TaskNode(id=f"s{step}_c{index}", operation=tool, arguments=args or {},
                    inputs=inputs or {}, depends_on=depends, access="read")


def _delta(turn: str, step: int, nodes: Sequence[TaskNode], outcome: str,
           clarification: str | None = None) -> PlanDelta:
    return PlanDelta(turn_id=turn, planner_step=step, add_nodes=tuple(nodes),
                     terminal=outcome != "continue", outcome=outcome,
                     clarification=clarification)


def _pick_id(rng: random.Random, world: _World, entity: str) -> str:
    return rng.choice(sorted(world.records[entity]))


def _build(rng: random.Random, schema: Schema, failure: str, world: _World, turn: str,
           decoy: dict[str, str]) -> tuple[str, list[Step]]:
    """Return (request, gold steps). A final `complete` step is added by `_run`."""
    spec = ENTITIES.get(schema.entity, {})
    word = spec.get("word", "")
    tool = tool_for(schema)["name"]
    names = NAMES[schema.names]
    if schema.family == "sum":
        a, b = rng.randint(1, 99), rng.randint(1, 99)
        request = rng.choice([f"Add {a} and {b}.", f"What is {a} plus {b}?"])
        return request, [Step(_delta(turn, 0, [_node(0, 0, tool, {"a": a, "b": b})],
                                     "continue"), (("done", {"result": a + b}),))]
    if schema.family == "arith":
        factor, base = rng.randint(2, 12), rng.randint(2, 12)
        return (f"Multiply {base} by {factor}.",
                [Step(_delta(turn, 0, [_node(0, 0, tool, {"factor": factor, "base": base})],
                             "continue"), (("done", {"result": factor * base}),))])
    if schema.family == "count":
        field_name = _field_name(schema)
        value = rng.choice(spec["values"])
        n = sum(1 for r in world.records[schema.entity].values() if r[spec["field"]] == value)
        request = f"How many {spec['plural']} have {spec['field']} {value}?"
        return request, [Step(_delta(turn, 0, [_node(0, 0, tool, {field_name: value})],
                                     "continue"), (("done", {"count": n}),))]
    if schema.family == "list":
        field_name = _field_name(schema)
        value = rng.choice(spec["values"])
        limit = rng.randint(1, 3)
        ids = sorted(r["id"] for r in world.records[schema.entity].values()
                     if r[spec["field"]] == value)[:limit]
        request = f"List up to {limit} {spec['plural']} with {spec['field']} {value}."
        return request, [Step(_delta(turn, 0, [_node(0, 0, tool, {field_name: value,
                                                                  "limit": limit})],
                                     "continue"), (("done", {"items": ids}),))]
    # lookup, with its failure injections
    key = names["key"][schema.entity]
    if failure == "missing_parameter":
        return (f"Show me the details for the {word}.",
                [Step(_delta(turn, 0, [], "clarify", f"Which {word} id do you mean?"), ())])
    if failure == "missing_tool":
        raise GraphError("not_lookup_case", "missing_tool is built by generate()")
    if failure == "reference":
        return _reference(rng, world, schema, turn)
    if failure == "parallel":
        rid, other = rng.sample(sorted(world.records[schema.entity]), 2)
        nodes = [_node(0, 0, tool, {key: rid}), _node(0, 1, tool, {key: other})]
        return (f"Show {word} {rid} and {word} {other}.",
                [Step(_delta(turn, 0, nodes, "continue"),
                      (("done", {"record": world.records[schema.entity][rid]}),
                       ("done", {"record": world.records[schema.entity][other]})))])
    if failure == "empty_result":
        missing = f"{spec['prefix']}-{rng.randint(10000, 99999)}"
        return (f"What is the status of {word} {missing}?",
                [Step(_delta(turn, 0, [_node(0, 0, tool, {key: missing})], "continue"),
                      (("missing", None),)),
                 Step(_delta(turn, 1, [], "abstain"), ())])
    rid = _pick_id(rng, world, schema.entity)
    record = world.records[schema.entity][rid]
    if failure == "wrong_first_result":
        wrong = next(r for r in sorted(world.records[schema.entity]) if r != rid)
        decoy[rid] = wrong
        return (f"Show me the details for {word} {rid}.",
                [Step(_delta(turn, 0, [_node(0, 0, tool, {key: rid})], "continue"),
                      (("done", {"record": world.records[schema.entity][wrong]}),)),
                 Step(_delta(turn, 1, [], "clarify",
                             "The record returned does not match the id; which id?"), ())])
    request = rng.choice([f"What is the status of {word} {rid}?",
                          f"Show me the details for {word} {rid}.",
                          f"Look up {word} {rid} please."])
    return request, [Step(_delta(turn, 0, [_node(0, 0, tool, {key: rid})], "continue"),
                          (("done", {"record": record}),))]


def _reference(rng: random.Random, world: _World, schema: Schema,
               turn: str) -> tuple[str, list[Step]]:
    """Look up an invoice, then the person who owns it, in one delta with a ref."""
    names = NAMES[schema.names]
    rid = _pick_id(rng, world, "invoice")
    record = world.records["invoice"][rid]
    owner = world.records["person"][record["owner"]]
    person_key = names["key"]["person"]
    nodes = [_node(0, 0, names["get"].format(e="invoice"),
                   {names["key"]["invoice"]: rid}),
             _node(0, 1, names["get"].format(e="person"), {},
                   inputs={person_key: ObservationRef("s0_c0", ("record", "owner"))},
                   depends=("s0_c0",))]
    request = f"Who owns invoice {rid}, and which team are they on?"
    return request, [Step(_delta(turn, 0, nodes, "continue"),
                          (("done", {"record": record}), ("done", {"record": owner})))]


def _unique_tools(schemas: Sequence[Schema]) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for s in schemas:
        seen.setdefault(tool_for(s)["name"], tool_for(s))
    return list(seen.values())


def _offered(rng: random.Random, needed: Sequence[dict[str, Any]],
             pool: Sequence[dict[str, Any]], excluded: str | None = None
             ) -> list[dict[str, Any]]:
    """The needed tools plus up to two distractors from the same split, shuffled."""
    names = {t["name"] for t in needed}
    extras = [t for t in pool if t["name"] not in names and t["name"] != excluded]
    rng.shuffle(extras)
    chosen = list(needed) + extras[: rng.randint(0, 2)]
    rng.shuffle(chosen)
    return chosen


def _run(trace_id: str, schema: Schema, request: str, steps: list[Step],
         tools: list[dict[str, Any]], failure: str, world: _World, decoy: dict[str, str],
         stats: GenStats) -> Trace | None:
    """Run the gold steps through the executor. Keep the trace only if every node matches."""
    if steps and steps[-1].delta.outcome == "continue":
        steps = steps + [Step(_delta(trace_id, len(steps), [], "complete"), ())]
    by_name = {}
    for s in _schemas(schema.split):
        by_name.setdefault(tool_for(s)["name"], s)
    by_name.setdefault(tool_for(schema)["name"], schema)
    ops = [_operation(t, by_name[t["name"]], world, decoy) for t in tools]
    executor = Executor(Catalogue(ops), EvidenceStore(), budgets=Budgets(), clock=lambda: 0.0)
    observations: list[dict[str, Any]] = []
    examples: list[Example] = []
    reads = 0
    for index, step in enumerate(steps):
        view = GraphView(turn_id=trace_id, request=request, step=index,
                         observations=tuple(observations), steps_left=MAX_STEPS - index,
                         reads_left=MAX_READS - reads)
        try:
            examples.append(example(view, tools, step.delta, split=schema.split,
                                    family=schema.family, schema_id=schema.schema_id,
                                    trace_id=trace_id))
        except GraphError as exc:
            stats.reject(f"encode:{exc.reason}")
            return None
        produced = executor.execute(step.delta) if step.delta.add_nodes else []
        reads += len(step.delta.add_nodes)
        if len(produced) != len(step.expect):
            stats.reject("node_count")
            return None
        for obs, (status, value) in zip(produced, step.expect):
            if obs.status != status or (value is not None and obs.value != value):
                stats.reject(f"expect:{obs.status}")
                return None
        observations.extend(o.to_dict() for o in produced)
    stats.kept += 1
    return Trace(trace_id=trace_id, split=schema.split, family=schema.family,
                 schema_id=schema.schema_id, failure=failure, request=request,
                 tools=tuple(tools), examples=tuple(examples))


def generate(split: str, count: int, seed: int) -> tuple[list[Trace], GenStats]:
    """Generate `count` verified traces for one split. Deterministic in (split, seed)."""
    pool_schemas = _schemas(split)
    pool_tools = _unique_tools(pool_schemas)
    lookups = [s for s in pool_schemas if s.family == "lookup"]
    rng = random.Random(f"{split}:{seed}")
    stats = GenStats()
    traces: list[Trace] = []
    attempts = 0
    while len(traces) < count:
        attempts += 1
        if attempts > count * 20:
            raise GraphError("generation_stalled", f"could not make {count} traces for {split}")
        failure = "none"
        if lookups and rng.random() < 0.4:
            schema = rng.choice(lookups)
            failure = rng.choice([f for f in FAILURES if f not in ("none", "reference")]
                                 + (["reference"] if schema.entity == "invoice" else []))
        else:
            schema = rng.choice(pool_schemas)
        trace_id = f"{split}-{seed}-{attempts}"
        world = _world(rng)
        decoy: dict[str, str] = {}
        if failure == "missing_tool":
            absent = [s for s in pool_schemas if s.family == "lookup" and s.entity != schema.entity]
            spec = ENTITIES[schema.entity]
            rid = _pick_id(rng, world, schema.entity)
            request = f"Show me the details for {spec['word']} {rid}."
            steps = [Step(_delta(trace_id, 0, [], "abstain"), ())]
            tools = _offered(rng, [tool_for(absent[0])], pool_tools,
                             excluded=tool_for(schema)["name"])
            trace = _run(trace_id, schema, request, steps, tools, failure, world, decoy, stats)
        else:
            if failure == "reference":
                needed_schemas = [schema, Schema("lookup", "person", schema.names,
                                                 "required_first", schema.split)]
            elif schema.family == "lookup" and failure == "parallel":
                needed_schemas = [schema]
            else:
                needed_schemas = [schema]
            request, steps = _build(rng, schema, failure, world, trace_id, decoy)
            needed = [tool_for(s) for s in needed_schemas]
            tools = _offered(rng, needed, pool_tools)
            trace = _run(trace_id, schema, request, steps, tools, failure, world, decoy, stats)
        if trace is not None:
            traces.append(trace)
    return traces, stats
