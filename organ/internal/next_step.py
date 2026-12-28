"""Neural next-step ranker: which tool now (or finish), and which value for each argument.

Code builds the candidates (offered tools, values found in the conversation or returned by
earlier calls), one shared encoder ranks them with two linear heads, code checks types.
Every earlier call and result is part of the state the model reads.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from organ.internal.mentions import scan

ENCODER = "intfloat/e5-small-v2"  # the encoder the ranker was fine-tuned from
FINISH = "finish"
HEADS = ("tool", "value", "asks")  # next tool, argument value, "does this part ask anything"
MAX_LEN = 384
MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "next_step"  # torch checkpoint
FOLDER = Path(__file__).resolve().parents[2] / "models_rust_new" / "next_step"
_PROPER = re.compile(r"\b[A-Z][\w&-]*(?:\s+[A-Z][\w&-]*)*")
_WORD = re.compile(r"[A-Za-z_][\w.-]*[\w]|[A-Za-z_]")
_STOP = frozenset("a an the and or to of in on for from my me i it is that this same please can you "
                  "with then also need after before at be so".split())
_GROUPED = re.compile(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$")
_FILE = re.compile(r"\b[\w-]+\.[A-Za-z0-9]{1,5}\b")


@dataclass
class Done:
    """One executed call and what came back."""

    name: str
    args: dict[str, Any]
    result: Any
    failed: bool = False


@dataclass
class State:
    """Everything the loop knows: every request so far and every call made."""

    requests: list[str] = field(default_factory=list)
    done: list[Done] = field(default_factory=list)
    turn_start: int = 0  # index into `done` of the current turn's first call
    focus: str = ""  # the part of the current request being worked on
    seen: list[str] | None = None  # names in the current place, when something can list it

    def text(self) -> str:
        # newest first, so truncation drops the oldest context
        parts = ["now: " + self.requests[-1]]
        if self.focus:
            parts = ["do this part: " + self.focus, "whole request: " + self.requests[-1]]
        if self.seen is not None:
            parts.append("here: " + (", ".join(self.seen[:30]) or "nothing"))
        for index in range(len(self.done) - 1, -1, -1):
            d = self.done[index]
            args = ", ".join(f"{k}={v}" for k, v in d.args.items())
            mark = "this turn" if index >= self.turn_start else "earlier"
            out = "FAILED " if d.failed else ""
            parts.append(f"{mark}: {d.name}({args}) -> {out}{_short(d.result)}")
        parts += ["asked before: " + r for r in reversed(self.requests[:-1])]
        return " | ".join(parts)


def _short(value: Any, limit: int = 140) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text[:limit]


_IDENT = re.compile(r"(^|_)(id|ids|ref|no|code|key|handle|sku)$|_id$|Id$")


def progress(tool: dict[str, Any], state: State | None) -> str:
    """What code knows about this tool right now, in words. No schema is special-cased."""
    if state is None:
        return ""
    turn = state.done[state.turn_start:]
    if tool["name"] == FINISH:
        failed = bool(turn) and turn[-1].failed
        return f"[{len(turn)} calls so far this turn{', last one FAILED' if failed else ''}]"
    mine = [d for d in turn if d.name == tool["name"]]
    notes = []
    if mine:
        notes.append("already FAILED" if mine[-1].failed else f"already done {len(mine)} times")
    schema = tool.get("parameters") or {}
    keys = {k for d in state.done if not d.failed for k, _ in _leaves(d.result)}
    for name in schema.get("required") or []:
        spec = (schema.get("properties") or {}).get(name) or {}
        if _IDENT.search(name) or "identifier" in str(spec.get("description", "")).lower():
            notes.append(f"{name} ready" if name in keys else f"needs {name}, not found yet")
    return "[" + "; ".join(notes) + "]" if notes else "[not used yet]"


def tool_text(tool: dict[str, Any], state: State | None = None) -> str:
    if tool["name"] == FINISH:
        return f"finish {progress(tool, state)}: everything asked now is done, call nothing more"
    params = ", ".join((tool.get("parameters") or {}).get("properties") or {})
    return f"call {tool['name']}({params}) {progress(tool, state)}: {tool.get('description', '')[:200]}"


@dataclass(frozen=True)
class Value:
    value: Any
    origin: str  # "request" or "result of <tool> field <key>"


def _leaves(value: Any, key: str = ""):
    if isinstance(value, dict):
        for k, v in value.items():
            yield from _leaves(v, str(k))
    elif isinstance(value, list):
        for v in value[:20]:
            yield from _leaves(v, key)
    elif value is not None and not isinstance(value, bool):
        yield key, value


def value_candidates(state: State, limit: int = 60) -> list[Value]:
    """Values the loop may use: from earlier results (newest first), then from the requests."""
    out: list[Value] = []
    seen: set[str] = set()

    def add(value: Any, origin: str) -> None:
        mark = str(value)
        if mark and mark not in seen and len(out) < limit:
            seen.add(mark)
            out.append(Value(value, origin))

    if state.focus:  # values named in the part being worked on come first
        for match in _FILE.finditer(state.focus):
            add(match.group(0), "this part")
        for match in _PROPER.finditer(state.focus):
            add(match.group(0), "this part")
        for m in scan(state.focus):
            add(m.text.strip("'\"") if m.value is None or m.kind in ("quoted", "id", "path", "email")
                else m.value, "this part")
    for request in reversed(state.requests):
        for m in scan(request):
            add(m.text.strip("'\"") if m.value is None or m.kind in ("quoted", "id", "path", "email")
                else m.value, "request")
        for match in _FILE.finditer(request):
            add(match.group(0), "request")
        for match in _PROPER.finditer(request):
            add(match.group(0), "request")
            words = match.group(0).split()
            if len(words) > 1:  # "Please Ana Ruiz": also offer it without the leading word
                add(" ".join(words[1:]), "request")
    results_first: list[Value] = out[:]
    out.clear()
    seen.clear()
    for done in reversed(state.done):
        if done.failed:
            continue
        for key, value in _leaves(done.result):
            add(value, f"result of {done.name} field {key}")
    for c in results_first:  # includes anything found in the focused part
        add(c.value, c.origin)
    for name in state.seen or ():
        add(name, "the current place")
    # plain words last: names are often written in lower case (folders, files)
    words = [w for w in _WORD.findall(state.requests[-1]) if w.lower() not in _STOP]
    for word in words:
        add(word, "request")
    for a, b in zip(words, words[1:]):
        if f"{a} {b}" in state.requests[-1]:
            add(f"{a} {b}", "request")
    return out


def value_text(tool: dict[str, Any], param: str, candidate: Value) -> str:
    spec = ((tool.get("parameters") or {}).get("properties") or {}).get(param) or {}
    return (f"{tool['name']} argument {param} ({spec.get('description', '')[:100]}) = "
            f"{candidate.value} from {candidate.origin}")


_FILEISH = re.compile(r"(file|path|source|destination|folder|dir)", re.IGNORECASE)


def sensible(param: str, options: list["Value"], taken: list[Any]) -> list["Value"]:
    """Code checks a ranker cannot be trusted with: two arguments of one call name different
    things, and a file parameter takes a file name when one is on offer."""
    out = [c for c in options if c.value not in taken] or []
    if re.search(r"file|path", param, re.IGNORECASE):
        named = [c for c in out if _FILE.fullmatch(str(c.value))]
        out = named or out
    return out


def fits(value: Any, spec: dict[str, Any]) -> tuple[bool, Any]:
    """Code check of a ranked value against the parameter's declared type and enum."""
    kind = spec.get("type", "string")
    if spec.get("enum"):
        if value in spec["enum"]:
            return True, value
        for option in spec["enum"]:
            if str(option).lower() == str(value).lower():
                return True, option
        return False, None
    if kind in ("integer", "number", "float"):
        text = str(value)
        if "," in text and not _GROUPED.match(text):
            return False, None  # "1,5" is not fifteen
        try:
            number = float(text.replace(",", ""))
        except ValueError:
            return False, None
        if kind == "integer":
            return number.is_integer(), int(number)
        return True, int(number) if number.is_integer() else number
    if kind == "boolean":
        return str(value).lower() in ("true", "false"), str(value).lower() == "true"
    if kind in ("array", "object", "dict"):
        return isinstance(value, (list, dict)), value
    return True, str(value)


class Ranker:
    """One shared encoder, three heads, on the Rust encoder (models_rust_new/next_step).

    score_pairs returns float32 numpy scores, one per candidate; the planner reads them with
    tolist() and argmax(), so no torch is needed to use them.
    """

    def __init__(self, folder: Path = FOLDER) -> None:
        from model.rust_encoder import Encoder  # a missing export raises

        self.encoder = Encoder(folder, MAX_LEN)
        self.encoder.tokenizer.enable_truncation(MAX_LEN, strategy="only_first")

    def __call__(self, state: str, candidates: list[str], head: str) -> np.ndarray:
        return self.score_pairs([state] * len(candidates), candidates, head)

    def score_pairs(self, states: list[str], candidates: list[str], head: str) -> np.ndarray:
        if not candidates:
            return np.empty(0, np.float32)
        encoded = [self.encoder.tokenizer.encode(s, c) for s, c in zip(states, candidates)]
        scores = [self.encoder.layer(head, state.mean(axis=0))[0]
                  for state in self.encoder.states(encoded)]
        return np.array(scores, np.float32)


def load(device: str = "cpu", path: Path | None = None) -> Ranker:
    """Load the exported ranker. A missing export is an error: there is no untrained fallback."""
    if device != "cpu":
        raise ValueError("the Rust ranker runs on the CPU only")
    return Ranker(path or FOLDER)
