"""Canonical call-grammar FSM for the pointer-copy head.

Extracted from ``model/pointer_copy_gen_head.py``: token-level grammar states
that constrain a decode to well-formed tool calls over the offered schemas.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import torch

from model.pcg_numeric import AllowedNumTrie, VocabNumericIndex

# ---------------------------------------------------------------------------
# Canonical call grammar
# ---------------------------------------------------------------------------

_WS_CHARS = " \t\r\n"
#: Structural whitespace is capped at one character between grammar tokens.
_MAX_WS_RUN = 1


@dataclass(frozen=True)
class ToolParam:
    """One JSON-schema parameter offered to the call grammar."""

    name: str
    types: tuple[str, ...] = ("any",)
    enum: tuple = ()
    required: bool = False


@dataclass(frozen=True)
class ToolSpec:
    """One tool offered to the call grammar (its position is the ``@i`` index)."""

    name: str
    params: tuple[ToolParam, ...] = ()


@dataclass
class CallGrammarSpec:
    """Everything the call grammar needs: tools, vocabulary pieces, query text."""

    tools: list[ToolSpec]
    pieces: list[str]
    query_text: str = ""
    allow_exact_names: bool = True
    allow_none: bool = True
    eos_token_id: Optional[int] = None


def param_value_kind(param: Optional[ToolParam]) -> str:
    """Value kind of one parameter: any / literal / number / string."""
    if param is None:
        return "any"
    types = set(param.types)
    if param.enum:
        return "literal"
    if types and types <= {"boolean", "null"}:
        return "literal"
    if types and types <= {"integer", "number"}:
        return "number"
    if "string" in types and types <= {"string", "null"}:
        return "string"
    return "any"


def param_literal_set(param: Optional[ToolParam]) -> set[str]:
    """Accepted literal spellings for one parameter (repr and quoted str)."""
    if param is None:
        return set()
    values: tuple = param.enum
    types = set(param.types)
    if not values and types <= {"boolean", "null"}:
        values = ((True, False, None) if "null" in types else (True, False))
    elif not values and types <= {"null"}:
        values = (None,)
    lits: set[str] = set()
    for value in values:
        lits.add(repr(value))
        if isinstance(value, str):
            lits.add('"%s"' % value.replace("\\", "\\\\").replace('"', '\\"'))
    return lits


@dataclass(frozen=True)
class _GState:
    """Immutable grammar state; a transition returns a new state or None."""

    phase: str
    buf: str = ""
    fn: str = ""
    tool: int = -1
    key: str = ""
    used: tuple[str, ...] = ()
    param: str = ""
    val: str = ""
    num: tuple[str, ...] = ("",)
    quote: str = ""
    esc: bool = False
    depth: int = 0
    started: bool = False
    calls: int = 0
    ws_run: int = 0


class CallGrammar:
    """Token-level FSM for the canonical call grammar.

    The five public phases are::

        EXPECT_CALL_OR_NONE -> EXPECT_FN -> EXPECT_KEY_OR_CLOSE
        -> EXPECT_VAL(param_type) -> EXPECT_NEXT_OR_END -> ...

    Internal sub-phases (literal matching, ``=`` after a key, ``</call>`` tail)
    all belong to one of those five. The grammar masks, at every step:

    - function names to the offered tools (compact ``@0..@k-1`` and/or exact),
    - parameter keys to unused params of the selected tool,
    - values by type (enum / bool / null literals, query-only numbers),
    - ``)`` until every required parameter is present.

    The vocabulary is a list of decoded token pieces (``tokenizer.decode([i])``),
    so multi-character tokens are consumed character by character.
    """

    PHASES = (
        "EXPECT_CALL_OR_NONE",
        "EXPECT_FN",
        "EXPECT_KEY_OR_CLOSE",
        "EXPECT_VAL",
        "EXPECT_NEXT_OR_END",
    )

    _PHASE_MAP = {
        "start": 0, "start_lit": 0, "none_done": 0, "after_block": 0,
        "next_call_lit": 0,
        "after_call": 1, "fn": 1,
        "key_or_close": 2, "key": 2,
        "after_eq": 3, "val_literal": 3, "val_number": 3, "val_string": 3,
        "val_after": 3, "val_any": 3,
        "next_or_end": 4, "close_lit": 4,
    }

    def __init__(self, spec: CallGrammarSpec) -> None:
        self.spec = spec
        self.pieces = list(spec.pieces)
        self.vocab_index = VocabNumericIndex(self.pieces)
        self.num_trie = AllowedNumTrie(self.vocab_index, source_text=spec.query_text)
        self.tools = list(spec.tools)
        self.fn_literals: dict[str, int] = {}
        for i, tool in enumerate(self.tools):
            self.fn_literals["@%d" % i] = i
        if spec.allow_exact_names:
            for i, tool in enumerate(self.tools):
                if tool.name and tool.name not in self.fn_literals:
                    self.fn_literals[tool.name] = i
        self._params_by_tool = [
            {p.name: p for p in tool.params} for tool in self.tools
        ]
        self.state = _GState("start")

    # -- public API ---------------------------------------------------------
    def reset(self) -> None:
        self.state = _GState("start")

    @property
    def phase_name(self) -> str:
        """One of the five public grammar phases."""
        return self.PHASES[self._PHASE_MAP.get(self.state.phase, 0)]

    def is_complete(self) -> bool:
        return self.state.phase in ("none_done", "after_block")

    def advance(self, token_id: int) -> None:
        if 0 <= token_id < len(self.pieces):
            piece = self.pieces[token_id]
            if piece:
                nxt = self._consume(self.state, piece)
                if nxt is not None:
                    self.state = nxt

    def get_blocked_mask(
        self,
        device: Optional[torch.device] = None,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Bool tensor [V]; True marks a token the grammar blocks."""
        V = len(self.pieces)
        blocked = torch.ones(V, dtype=torch.bool)
        for tid, piece in enumerate(self.pieces):
            if not piece:
                continue
            if self._consume(self.state, piece) is not None:
                blocked[tid] = False
        eos = self.spec.eos_token_id if eos_token_id is None else eos_token_id
        if eos is not None and 0 <= eos < V:
            blocked[eos] = not self.is_complete()
        if device is not None:
            blocked = blocked.to(device=device)
        return blocked

    def allowed_token_ids(
        self, eos_token_id: Optional[int] = None
    ) -> list[int]:
        mask = self.get_blocked_mask(eos_token_id=eos_token_id)
        return [int(i) for i in (~mask).nonzero(as_tuple=False).flatten().tolist()]

    # -- state helpers ------------------------------------------------------
    def _params(self, st: _GState) -> tuple[ToolParam, ...]:
        if 0 <= st.tool < len(self.tools):
            return self.tools[st.tool].params
        return ()

    def _unused_params(self, st: _GState) -> list[ToolParam]:
        return [p for p in self._params(st) if p.name not in st.used]

    def _required_ok(self, st: _GState) -> bool:
        return all(p.name in st.used for p in self._params(st) if p.required)

    def _param(self, st: _GState) -> Optional[ToolParam]:
        if 0 <= st.tool < len(self.tools):
            return self._params_by_tool[st.tool].get(st.param)
        return None

    @staticmethod
    def _value_kind(param: Optional[ToolParam]) -> str:
        return param_value_kind(param)

    def _literal_set(self, param: Optional[ToolParam]) -> set[str]:
        return param_literal_set(param)

    def _consume(self, st: _GState, text: str) -> Optional[_GState]:
        cur: Optional[_GState] = st
        for ch in text:
            if cur is None:
                return None
            cur = self._step(cur, ch)
        return cur

    # -- character-level transitions ---------------------------------------
    def _step(self, st: _GState, ch: str) -> Optional[_GState]:
        ph = st.phase

        # Structural whitespace runs are capped at one character. Without this
        # cap a model that likes spaces can loop forever in a state that allows
        # whitespace (e.g. right after "<call>"). Inside string/any values
        # whitespace is content and is left alone.
        if ph not in ("val_string", "val_any"):
            if ch in _WS_CHARS:
                if st.ws_run >= _MAX_WS_RUN:
                    return None
                st = replace(st, ws_run=st.ws_run + 1)
            elif st.ws_run:
                st = replace(st, ws_run=0)

        if ph == "start":
            if ch in _WS_CHARS:
                return st
            if ch == "<":
                return replace(st, phase="start_lit", buf="<")
            return None

        if ph == "start_lit":
            cand = st.buf + ch
            options = ("<call>", "<none>") if self.spec.allow_none else ("<call>",)
            if not any(o.startswith(cand) for o in options):
                return None
            if cand == "<call>":
                return _GState("after_call")
            if cand == "<none>":
                return _GState("none_done")
            return replace(st, buf=cand)

        if ph == "none_done":
            return st if ch in _WS_CHARS else None

        if ph == "after_call":
            if ch in _WS_CHARS:
                return st
            return self._step(_GState("fn"), ch)

        if ph == "fn":
            if ch == "(":
                if st.fn in self.fn_literals:
                    return _GState("key_or_close", tool=self.fn_literals[st.fn])
                return None
            cand = st.fn + ch
            if any(lit.startswith(cand) for lit in self.fn_literals):
                return replace(st, fn=cand)
            return None

        if ph == "key_or_close":
            if ch in _WS_CHARS:
                return st
            if ch == ")":
                if self._required_ok(st):
                    return _GState("close_lit", calls=st.calls)
                return None
            if any(p.name.startswith(ch) for p in self._unused_params(st)):
                return replace(st, phase="key", key=ch)
            return None

        if ph == "key":
            if ch == "=":
                if st.key and st.key not in st.used and st.key in self._params_by_tool[st.tool]:
                    return _GState(
                        "after_eq",
                        tool=st.tool,
                        used=st.used + (st.key,),
                        param=st.key,
                        calls=st.calls,
                    )
                return None
            cand = st.key + ch
            if any(p.name.startswith(cand) for p in self._unused_params(st)):
                return replace(st, key=cand)
            return None

        if ph == "after_eq":
            param = self._param(st)
            kind = self._value_kind(param)
            return self._step(
                replace(
                    st,
                    phase="val_" + kind,
                    val="",
                    num=("",),
                    quote="",
                    esc=False,
                    depth=0,
                    started=False,
                ),
                ch,
            )

        if ph == "val_literal":
            lits = self._literal_set(self._param(st))
            cand = st.val + ch
            if any(lit.startswith(cand) for lit in lits):
                return replace(st, val=cand)
            if st.val in lits and ch in _WS_CHARS:
                return replace(st, phase="next_or_end", val="")
            if st.val in lits and ch in ",)":
                return self._step(replace(st, phase="next_or_end", val=""), ch)
            return None

        if ph == "val_number":
            if ch.isdigit():
                nxt = self.num_trie.transition(set(st.num), ch)
                if not nxt:
                    return None
                return replace(st, num=tuple(sorted(nxt)), val=st.val + ch)
            if ch in ".,":
                nxt = {s for s in self.num_trie.transition(set(st.num), ch) if s}
                if nxt:
                    return replace(st, num=tuple(sorted(nxt)), val=st.val + ch)
            if ch == "-" and st.val == "":
                return replace(st, val="-")
            has_digits = bool(st.val.strip("-"))
            if ch in _WS_CHARS and has_digits and self.num_trie.accepts_end(set(st.num)):
                return replace(st, phase="next_or_end", num=("",), val="")
            if ch in ",)" and has_digits and self.num_trie.accepts_end(set(st.num)):
                return self._step(replace(st, phase="next_or_end", num=("",), val=""), ch)
            return None

        if ph == "val_string":
            if not st.quote:
                if ch in "'\"":
                    return replace(st, quote=ch, val=ch)
                return None
            if st.esc:
                return replace(st, esc=False, val=st.val + ch)
            if ch == "\\":
                return replace(st, esc=True, val=st.val + ch)
            if ch == st.quote:
                return replace(st, phase="val_after", val=st.val + ch, quote="")
            return replace(st, val=st.val + ch)

        if ph == "val_after":
            if ch in _WS_CHARS:
                return replace(st, phase="next_or_end", val="")
            if ch in ",)":
                return self._step(replace(st, phase="next_or_end", val=""), ch)
            return None

        if ph == "val_any":
            if st.quote:
                if st.esc:
                    return replace(st, esc=False)
                if ch == "\\":
                    return replace(st, esc=True)
                if ch == st.quote:
                    return replace(st, quote="")
                return st
            if ch in "'\"":
                return replace(st, quote=ch, started=True)
            if ch in "([{":
                return replace(st, depth=st.depth + 1, started=True)
            if ch in ")]}":
                if st.depth > 0:
                    return replace(st, depth=st.depth - 1, started=True)
                if ch == ")" and st.started:
                    return self._step(replace(st, phase="next_or_end"), ch)
                return None
            if st.depth > 0:
                return replace(st, started=True)
            if ch in _WS_CHARS or ch == ",":
                if not st.started:
                    return None
                return self._step(replace(st, phase="next_or_end"), ch)
            return replace(st, started=True)

        if ph == "next_or_end":
            if ch in _WS_CHARS:
                return st
            if ch == ",":
                if self._unused_params(st):
                    return replace(st, phase="key_or_close", key="")
                return None
            if ch == ")":
                if self._required_ok(st):
                    return _GState("close_lit", calls=st.calls)
                return None
            return None

        if ph == "close_lit":
            if not st.buf:
                if ch in _WS_CHARS:
                    return st
                if ch == "<":
                    return replace(st, buf="<")
                return None
            cand = st.buf + ch
            if not "</call>".startswith(cand):
                return None
            if cand == "</call>":
                return _GState("after_block", calls=st.calls + 1)
            return replace(st, buf=cand)

        if ph == "after_block":
            if ch in _WS_CHARS:
                return st
            if ch == "<":
                return replace(st, phase="next_call_lit", buf="<")
            return None

        if ph == "next_call_lit":
            cand = st.buf + ch
            if not "<call>".startswith(cand):
                return None
            if cand == "<call>":
                return _GState("after_call", calls=st.calls)
            return replace(st, buf=cand)

        return None
