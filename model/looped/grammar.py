"""Grammar-constrained decoding for PlanDelta call lists, over the byte vocabulary.

A planner output is a compact JSON object:

    {"calls":[{"operation":"<offered tool>","arguments":{...},
               "after":["c0"],"refs":{"<param>":{"node":"c0","path":["value","id"]}}}],
     "outcome":"continue|complete|partial|clarify|abstain",
     "clarification":"..."}

The language is built from the offered tool schemas (property order is schema order,
no whitespace). It is compiled to a Thompson NFA over bytes. A decoder keeps the set of
live NFA states and masks every logit whose byte cannot extend a valid prefix, so the
trunk can only emit a string that parses as a call list for the offered tools.

What this guarantees: the bytes are JSON of the declared shape, operations are offered
names, argument keys and value types follow the schema, and strings are valid UTF-8.
What it does not: cross-field rules (a `clarify` outcome needs a clarification, a ref
must name an existing node, values must come from the request). Those are checked by
`decode_target` in training/graph/data_format.py, and then by the executor.

Internal schema keywords `choice` (a union of schemas) and the planner's top-level
shape are only produced here. They never come from a tool schema.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from organ.graph.errors import GraphError
from organ.graph.schema import check_schema

PAD, BOS, EOS = 256, 257, 258
VOCAB = 259
OUTCOMES = ("continue", "complete", "partial", "clarify", "abstain")

_DIGIT = frozenset(range(0x30, 0x3A))
_NONZERO = frozenset(range(0x31, 0x3A))
_HEX = frozenset(b"0123456789abcdefABCDEF")
_CONT = frozenset(range(0x80, 0xC0))
_SAFE = frozenset(b for b in range(0x20, 0x7F) if b not in (0x22, 0x5C))
_ESC1 = frozenset(b'"\\/bfnrt')
# UTF-8 byte sequences as lists of byte sets (RFC 3629 well-formedness).
_UTF8 = (
    [frozenset(range(0xC2, 0xE0)), _CONT],
    [frozenset({0xE0}), frozenset(range(0xA0, 0xC0)), _CONT],
    [frozenset(range(0xE1, 0xED)), _CONT, _CONT],
    [frozenset({0xED}), frozenset(range(0x80, 0xA0)), _CONT],
    [frozenset({0xEE, 0xEF}), _CONT, _CONT],
    [frozenset({0xF0}), frozenset(range(0x90, 0xC0)), _CONT, _CONT],
    [frozenset(range(0xF1, 0xF4)), _CONT, _CONT, _CONT],
    [frozenset({0xF4}), frozenset(range(0x80, 0x90)), _CONT, _CONT],
)


class GrammarError(GraphError):
    """A schema cannot be compiled, or a byte violates the grammar."""


class _Builder:
    """Thompson-style NFA. Fragments are functions: start state -> end state."""

    def __init__(self) -> None:
        self.eps: list[list[int]] = []
        self.arcs: list[list[tuple[frozenset, int]]] = []

    def state(self) -> int:
        self.eps.append([])
        self.arcs.append([])
        return len(self.eps) - 1

    def link(self, a: int, b: int) -> None:
        self.eps[a].append(b)

    def single(self, s: int, byte_set: frozenset) -> int:
        t = self.state()
        self.arcs[s].append((byte_set, t))
        return t

    def seq(self, s: int, sets: Sequence[frozenset]) -> int:
        for byte_set in sets:
            s = self.single(s, byte_set)
        return s

    def lit(self, s: int, data: bytes) -> int:
        return self.seq(s, [frozenset((b,)) for b in data])

    def choice(self, s: int, branches: Sequence[Callable[[int], int]]) -> int:
        end = self.state()
        for branch in branches:
            start = self.state()
            self.link(s, start)
            self.link(branch(start), end)
        return end

    def star(self, s: int, body: Callable[[int], int]) -> int:
        """Zero or more repetitions. The head `s` is re-entered after each repetition."""
        end = self.state()
        self.link(s, end)
        inner = self.state()
        self.link(s, inner)
        self.link(body(inner), s)
        return end

    def plus(self, s: int, byte_set: frozenset) -> int:
        first = self.single(s, byte_set)
        return self.star(first, lambda x: self.single(x, byte_set))

    def json_string(self, s: int) -> int:
        def char(x: int) -> int:
            return self.choice(x, [
                lambda y: self.single(y, _SAFE),
                lambda y: self.choice(self.lit(y, b"\\"), [
                    lambda z: self.single(z, _ESC1),
                    lambda z: self.seq(z, [frozenset({0x75})] + [_HEX] * 4),
                ]),
                *[lambda y, q=seq: self.seq(y, q) for seq in _UTF8],
            ])
        body = self.star(self.lit(s, b'"'), char)
        return self.lit(body, b'"')

    def json_integer(self, s: int) -> int:
        def int_part(x: int) -> int:
            return self.choice(x, [
                lambda y: self.single(y, frozenset({0x30})),
                lambda y: self.star(self.single(y, _NONZERO), lambda z: self.single(z, _DIGIT)),
            ])
        x = self.choice(s, [lambda y: self.single(y, frozenset({0x2D})), lambda y: y])
        return int_part(x)

    def json_number(self, s: int) -> int:
        e = self.json_integer(s)
        e = self.choice(e, [lambda y: self.plus(self.single(y, frozenset({0x2E})), _DIGIT),
                            lambda y: y])
        return self.choice(e, [lambda y: self._exponent(self.single(y, frozenset({0x65, 0x45}))),
                               lambda y: y])

    def _exponent(self, s: int) -> int:
        """Optional sign, then one or more digits. `s` is after the e/E byte."""
        x = self.choice(s, [lambda y: self.single(y, frozenset({0x2B, 0x2D})), lambda y: y])
        return self.plus(x, _DIGIT)

    def array(self, s: int, items: Callable[[int], int]) -> int:
        def nonempty(x: int) -> int:
            first = items(x)
            rest = self.star(first, lambda y: items(self.lit(y, b",")))
            return rest
        opened = self.lit(s, b"[")
        body_end = self.choice(opened, [lambda x: x, nonempty])
        return self.lit(body_end, b"]")

    def obj(self, s: int, schema: dict[str, Any],
            value: Callable[[int, dict[str, Any]], int]) -> int:
        """Object with fixed key order (schema order). Optional keys may be skipped."""
        props = list(schema.get("properties", {}).items())
        required = set(schema.get("required", []))
        for name in required:
            if name not in schema.get("properties", {}):
                raise GrammarError("required_not_in_properties", f"required {name!r}")
        opened = self.lit(s, b"{")
        end = self.state()
        # memo: (index, first) -> state that starts emitting props[index:]
        memo: dict[tuple[int, bool], int] = {}

        def entry(i: int, first: bool) -> int:
            key = (i, first)
            if key in memo:
                return memo[key]
            st = self.state()
            memo[key] = st
            if i == len(props):
                self.link(st, end)
                return st
            name, sub = props[i]
            prefix = (b"" if first else b",") + json.dumps(name, ensure_ascii=True).encode() + b":"

            # Writing a key is followed by the next key, which then needs a comma.
            written = value(self.lit(st, prefix), sub)
            self.link(written, entry(i + 1, False))
            if name not in required:
                self.link(st, entry(i + 1, first))
            return st

        self.link(opened, entry(0, True))
        return self.lit(end, b"}")


def _json_literal(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode("ascii")


def _value(b: _Builder, s: int, schema: Any) -> int:
    if not isinstance(schema, dict):
        raise GrammarError("invalid_schema", "schema must be an object")
    if "choice" in schema:
        return b.choice(s, [lambda x, sub=sub: _value(b, x, sub) for sub in schema["choice"]])
    if "enum" in schema:
        values = schema["enum"]
        if not isinstance(values, list) or not values:
            raise GrammarError("empty_enum", "enum must be a non-empty list")
        return b.choice(s, [lambda x, d=_json_literal(v): b.lit(x, d) for v in values])
    kind = schema.get("type")
    if kind == "string":
        return b.json_string(s)
    if kind == "integer":
        return b.json_integer(s)
    if kind == "number":
        return b.json_number(s)
    if kind == "boolean":
        return b.choice(s, [lambda x: b.lit(x, b"true"), lambda x: b.lit(x, b"false")])
    if kind == "null":
        return b.lit(s, b"null")
    if kind == "array":
        if "items" not in schema:
            raise GrammarError("untyped_items", "array schema needs items")
        return b.array(s, lambda x: _value(b, x, schema["items"]))
    if kind == "object":
        if schema.get("additionalProperties", False):
            raise GrammarError("open_object", "additionalProperties true is not supported")
        return b.obj(s, schema, lambda x, sub: _value(b, x, sub))
    raise GrammarError("untyped_schema", f"schema has no supported type: {kind!r}")


class Grammar:
    """A compiled NFA. Stateless; use `matcher()` for a decoding cursor."""

    def __init__(self, builder: _Builder, start: int, accept: int) -> None:
        self._eps = builder.eps
        self._arcs = builder.arcs
        self.start = start
        self.accept = accept
        self._closures: dict[int, frozenset] = {}
        self._steps: dict[tuple[frozenset, int], frozenset] = {}
        self._allowed: dict[frozenset, frozenset] = {}

    @property
    def num_states(self) -> int:
        return len(self._eps)

    def closure(self, states: frozenset) -> frozenset:
        seen = set(states)
        stack = list(states)
        while stack:
            for nxt in self._eps[stack.pop()]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return frozenset(seen)

    def start_states(self) -> frozenset:
        return self.closure(frozenset({self.start}))

    def allowed(self, live: frozenset) -> frozenset:
        """Bytes that extend the prefix. EOS is not included; see `mask`."""
        cached = self._allowed.get(live)
        if cached is None:
            out: set[int] = set()
            for s in live:
                for byte_set, _ in self._arcs[s]:
                    out |= byte_set
            cached = frozenset(out)
            self._allowed[live] = cached
        return cached

    def step(self, live: frozenset, byte: int) -> frozenset:
        key = (live, byte)
        cached = self._steps.get(key)
        if cached is None:
            nxt = {dst for s in live for byte_set, dst in self._arcs[s] if byte in byte_set}
            cached = self.closure(frozenset(nxt))
            self._steps[key] = cached
        return cached

    def accepting(self, live: frozenset) -> bool:
        return self.accept in live

    def matcher(self) -> Matcher:
        return Matcher(self)

    def accepts(self, data: bytes) -> bool:
        m = self.matcher()
        try:
            for byte in data:
                m.advance(byte)
        except GrammarError:
            return False
        return m.accepting()


class Matcher:
    """Incremental prefix cursor over a Grammar."""

    def __init__(self, grammar: Grammar) -> None:
        self.grammar = grammar
        self.live = grammar.start_states()
        self.count = 0

    def allowed(self) -> frozenset:
        return self.grammar.allowed(self.live)

    def accepting(self) -> bool:
        return self.grammar.accepting(self.live)

    def advance(self, byte: int) -> None:
        if byte not in self.allowed():
            raise GrammarError("byte_not_allowed", f"byte {byte} does not extend the prefix")
        self.live = self.grammar.step(self.live, byte)
        self.count += 1

    def mask(self, device: torch.device | str | None = None) -> torch.Tensor:
        """Boolean (VOCAB,) tensor: True where a token may be emitted next."""
        m = torch.zeros(VOCAB, dtype=torch.bool, device=device)
        idx = sorted(self.allowed())
        if idx:
            m[torch.tensor(idx, dtype=torch.long, device=device)] = True
        if self.accepting():
            m[EOS] = True
        return m


def compile_value(schema: dict[str, Any]) -> Grammar:
    """Grammar for one value that matches `schema` (a tool parameter or any sub-schema)."""
    check_schema(schema)
    b = _Builder()
    start = b.state()
    end = _value(b, start, schema)
    return Grammar(b, start, end)


MAX_REF_REQUIRED = 4
_REF = {"type": "object", "properties": {
    "node": {"type": "string"},
    "path": {"type": "array", "items": {"type": "string"}},
}, "required": ["node"]}


def _call_variants(tool: dict[str, Any], allow_refs: bool = True) -> list[dict[str, Any]]:
    """Call schemas for one tool: one variant per subset S of required parameters that are
    supplied by refs instead of arguments. Each variant keeps every required key, either in
    `arguments` or in `refs`, so the grammar enforces the schema's required keys."""
    params = tool["parameters"]
    if not isinstance(params, dict) or params.get("type") != "object":
        raise GrammarError("tool_not_object", f"tool {tool['name']!r} parameters must be object")
    props = params.get("properties", {})
    required = list(params.get("required", []))
    if len(required) > MAX_REF_REQUIRED:
        raise GrammarError("too_many_required",
                           f"tool {tool['name']!r} has more than {MAX_REF_REQUIRED} required")
    variants = []
    for mask in range(1 << len(required) if allow_refs else 1):
        by_ref = [r for i, r in enumerate(required) if mask >> i & 1]
        args = {"type": "object",
                "properties": {k: v for k, v in props.items() if k not in by_ref},
                "required": [r for r in required if r not in by_ref]}
        refs = {"type": "object", "properties": {p: _REF for p in props},
                "required": by_ref}
        call_required = ["operation", "arguments"] + (["refs"] if by_ref else [])
        properties = {"operation": {"enum": [tool["name"]]}, "arguments": args}
        if allow_refs:
            properties["after"] = {"type": "array", "items": {"type": "string"}}
            properties["refs"] = refs
        variants.append({"type": "object", "properties": properties, "required": call_required})
    return variants


def planner_schema(tools: Sequence[dict[str, Any]], allow_refs: bool = True) -> dict[str, Any]:
    """The top-level planner output schema for the offered tools (see module docstring)."""
    names = [t.get("name") for t in tools]
    if not names or any(not isinstance(n, str) or not n for n in names):
        raise GrammarError("bad_tool_names", "every offered tool needs a non-empty name")
    if len(set(names)) != len(names):
        raise GrammarError("duplicate_tool", "offered tool names must be unique")
    for tool in tools:
        check_schema(tool["parameters"])
    calls = {"type": "array", "items": {"choice": [v for t in tools
                                                  for v in _call_variants(t, allow_refs)]}}
    return {"type": "object", "properties": {
        "calls": calls,
        "outcome": {"enum": list(OUTCOMES)},
        "clarification": {"type": "string"},
    }, "required": ["calls", "outcome"]}


def compile_calls(tools: Sequence[dict[str, Any]], allow_refs: bool = True) -> Grammar:
    """allow_refs=False when nothing has run yet: there is no earlier result to point at."""
    schema = planner_schema(tools, allow_refs)
    b = _Builder()
    start = b.state()
    end = _value(b, start, schema)
    return Grammar(b, start, end)


@dataclass(frozen=True)
class Decoded:
    """Result of a constrained decode: the bytes, their total log-probability, and length."""

    data: bytes
    logprob: float
    steps: int


def constrained_greedy(next_logits: Callable[[list[int]], torch.Tensor], grammar: Grammar,
                       max_bytes: int = 4096, prefix: Sequence[int] = (BOS,)) -> Decoded:
    """Greedy decode under the grammar.

    `next_logits(ids)` takes the full prefix (`prefix` plus the bytes emitted so far) and
    returns (VOCAB,) logits. Stops when the model picks EOS in an accepting state. Raises
    GrammarError if the model picks an illegal byte or EOS too early, or if `max_bytes` is
    reached first. The log-probability is taken from the unmasked distribution.
    """
    matcher = grammar.matcher()
    ids = list(prefix)
    out = bytearray()
    total = 0.0
    while True:
        raw = next_logits(ids).detach().float()
        logprobs = torch.log_softmax(raw, dim=-1)
        masked = raw.masked_fill(~matcher.mask(raw.device), float("-inf"))
        token = int(torch.argmax(masked).item())
        if token == EOS:
            if not matcher.accepting():
                raise GrammarError("eos_not_accepting", "model chose EOS before a complete value")
            return Decoded(bytes(out), total, len(out))
        if token not in matcher.allowed():
            raise GrammarError("dead_end", "no legal byte under the grammar")
        if len(out) >= max_bytes:
            raise GrammarError("too_long", f"no complete value within {max_bytes} bytes")
        total += float(logprobs[token].item())
        matcher.advance(token)
        out.append(token)
        ids.append(token)
