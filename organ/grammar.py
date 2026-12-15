"""Byte-level grammar for canonical decoder proposals (Needle-style
constrained decode).

The FSM is simulated NFA-style over '{slot}' templates. A state is a set of
(template, segment, position, core) tuples; each decoded byte advances every
position that accepts it. Termination (EOT / newline) is legal only when
some position sits at a template end, so a constrained decode can never
stop on a malformed or truncated proposal, and an empty value slot can
never parse.

Value slots carry generous character classes - the constraint's job is the
grammar tokens (verbs, suffixes, tool names, fields), never the values;
value grounding stays with the replay pipeline's copy gate.

Templates are parsed from the training-data source (intent_data.py
CANONICALS) rather than hand-written, so the grammar and what the decoder
was taught cannot drift apart: adding a canonical there extends the grammar
automatically.
"""
import os
import re
from collections import OrderedDict
from functools import lru_cache

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)

_WORD = "abcdefghijklmnopqrstuvwxyz0123456789.,:/-' "
_PROPER = _WORD + "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


# UTF-8 in value slots: values carry real names (Beyonce', Sen~or,
# em-dashes). A lead byte opens a strict continuation chain so a
# truncated or invalid sequence is unrepresentable, exactly like the
# ASCII well-formedness rules. 0xC0/0xC1 (overlong) and 0xF5+ never
# start a value.
def _utf8_len(b):
    if 0xC2 <= b <= 0xDF:
        return 1
    if 0xE0 <= b <= 0xEF:
        return 2
    if 0xF0 <= b <= 0xF4:
        return 3
    return 0


_CONT = frozenset(range(0x80, 0xC0))       # 0x80..0xBF
_LEAD = frozenset(b for b in range(0xC2, 0xF5) if _utf8_len(b))

# All value slots share the generous class: the constraint's job is the
# grammar tokens (verbs, suffixes, tool names, fields), never the values.
# A narrow class masked a capital 'F' in 'Friday' and broke repairs the
# free decode made; values are grounded by the copy gate, not here.
_SLOT_CLASS = _PROPER


def _class_for(name):
    return _SLOT_CLASS


@lru_cache(maxsize=512)
def _segments(template):
    """'add {a} to my shopping list' -> [('lit', 'add '), ('slot', 'a'),
    ('lit', ' to my shopping list')].

    Cached by the template string: the parse is pure, a decode rebuilds the
    same grammar on every call, and a bounded lru keeps a long-lived process
    from re-parsing the battery per byte. The result is a tuple so a caller
    cannot mutate the shared entry."""
    segs, buf = [], ""
    for part in re.split(r"(\{[a-z0-9]+\})", template):
        if not part:
            continue
        if part[0] == "{":
            if buf:
                segs.append(("lit", buf))
                buf = ""
            segs.append(("slot", part[1:-1]))
        else:
            buf += part
    if buf:
        segs.append(("lit", buf))
    return tuple(segs)


def battery_templates():
    """Compat: the shipped model's templates live with the decoder now
    (organ.decoder.battery_templates); grammar itself is template-fed."""
    from .decoder import battery_templates as _bt
    return _bt()


class Grammar:
    """One instance per decode (it carries the live NFA state).

    state: set of (template_id, segment_index, lit_position, slot_has_core).
    segment_index == len(segments) means the position accepted the full
    template. A slot position needs at least one non-space byte (core)
    before it may hand over to the following literal or end the template.
    """

    def __init__(self, templates=None):
        if templates is None:
            raise ValueError(
                "Grammar needs its templates: pass them explicitly "
                "(organ.decoder.battery_templates() is the shipped "
                "model's source), so the organ never reads training "
                "data on its own")
        self.tmpl = [_segments(t) for t in templates]
        self.state = {(i, 0, 0, False) for i in range(len(self.tmpl))}

    #, queries -------------------------------------------------------

    def allowed(self):
        """(byte set, termination allowed) at the current state."""
        out, term = set(), False
        for tid, seg, pos, core in self.state:
            segs = self.tmpl[tid]
            if seg >= len(segs):
                term = True
                continue
            kind, val = segs[seg]
            if kind == "lit":
                out.add(ord(val[pos]))
            else:
                if pos < 0:              # mid UTF-8: continuations only
                    out.update(_CONT)
                    continue
                out.update(ord(c) for c in _class_for(val))
                out.update(_LEAD)
                if core:
                    if seg + 1 < len(segs):
                        nkind, nval = segs[seg + 1]
                        if nkind == "lit":
                            out.add(ord(nval[0]))
                        else:
                            out.update(ord(c) for c in _class_for(nval))
                    else:
                        term = True  # value slot ends the template
        return out, term

    def accepts(self):
        """True when at least one position finished its template - either a
        completed literal, or a value slot with content at the template
        end (slots never advance to seg+1)."""
        for tid, seg, pos, core in self.state:
            segs = self.tmpl[tid]
            if seg >= len(segs):
                return True
            if seg == len(segs) - 1 and segs[seg][0] == "slot" \
                    and core and pos >= 0:
                return True
        return False

    #, transitions ---------------------------------------------------

    def step(self, b):
        """Consume byte b. Returns False when every position died."""
        nxt = set()
        for tid, seg, pos, core in self.state:
            segs = self.tmpl[tid]
            if seg >= len(segs):
                continue  # finished positions do not consume
            kind, val = segs[seg]
            if kind == "lit":
                if ord(val[pos]) == b:
                    if pos + 1 >= len(val):
                        nxt.add((tid, seg + 1, 0, False))
                    else:
                        nxt.add((tid, seg, pos + 1, False))
            else:
                if pos < 0:
                    # inside a UTF-8 sequence: only continuation bytes,
                    # then the slot resumes (pos 0, core already set)
                    if b in _CONT:
                        nxt.add((tid, seg, 0 if pos == -1 else pos + 1,
                                 True))
                    continue
                if chr(b) in _class_for(val):
                    nxt.add((tid, seg, 0, core or b != 32))
                n = _utf8_len(b)
                if n:
                    nxt.add((tid, seg, -n, True))
                if core and seg + 1 < len(segs):
                    nkind, nval = segs[seg + 1]
                    if nkind == "lit" and ord(nval[0]) == b:
                        if 1 >= len(nval):
                            nxt.add((tid, seg + 2, 0, False))
                        else:
                            nxt.add((tid, seg + 1, 1, False))
                    elif nkind == "slot":
                        # Adjacent slots: allowed() offers the next slot's
                        # bytes, so consuming one has to open it here too -
                        # otherwise the NFA never leaves the first slot and
                        # such a template can never accept.
                        if chr(b) in _class_for(nval):
                            nxt.add((tid, seg + 1, 0, b != 32))
                        n = _utf8_len(b)
                        if n:
                            nxt.add((tid, seg + 1, -n, True))
        self.state = nxt
        return bool(nxt)

    def _initial(self):
        return set((i, 0, 0, False) for i in range(len(self.tmpl)))

    def _reset(self):
        self.state = self._initial()

    def feed(self, text):
        """Walk a full string; returns the end state's acceptance.
        Resets first: an instance is stateful, sequential feeds are
        independent."""
        self._reset()
        for ch in text.encode():
            if not self.step(ch):
                return False
        return self.accepts()

    def walk(self, text):
        """Byte-by-byte account: per position (allowed, term) then state
        size after the byte - used by the tests to inspect masks."""
        self._reset()
        trace = []
        for ch in text.encode():
            trace.append(self.allowed())
            if not self.step(ch):
                break
        trace.append(self.allowed())
        return trace


class SourceGrammar(Grammar):
    """Grammar constrained further by the source text's candidate spans.

    At a value slot the allowed bytes are the union of the bytes in
    `spanselect.candidates(source, slot)`; grammar literals and transitions are
    unchanged. If no candidate exists for a slot, that slot falls back to the
    normal generous class and increments `fallbacks`, so an empty or unusual
    source cannot dead-end a constrained decode. This is deliberately a byte
    index rather than a prefix automaton: the NFA state does not retain the
    bytes consumed inside a slot, and the copy gate/repair still judges whole
    values.
    """

    def __init__(self, source, templates=None):
        super().__init__(templates)
        self.source = source or ""
        self.fallbacks = 0
        self._slot_bytes_cache = {}

    def _slot_bytes(self, prefix, suffix, name):
        key = (prefix, suffix, name)
        if key in self._slot_bytes_cache:
            return self._slot_bytes_cache[key]
        try:
            from . import pointer, spanselect
            slot = pointer.declare_for(prefix, suffix, len(self.source))
            spans = spanselect.candidates(self.source, slot)
            allowed = set()
            for span in spans:
                allowed.update(span.encode("utf-8"))
        except Exception:
            allowed = set()
        if not allowed:
            self.fallbacks += 1
            allowed = None
        self._slot_bytes_cache[key] = allowed
        return allowed

    def step(self, b):
        allowed, _term = self.allowed()
        if b not in allowed:
            self.state = set()
            return False
        return super().step(b)

    def allowed(self):
        out, term = set(), False
        for tid, seg, pos, core in self.state:
            segs = self.tmpl[tid]
            if seg >= len(segs):
                term = True
                continue
            kind, val = segs[seg]
            if kind == "lit":
                out.add(ord(val[pos]))
                continue
            if pos < 0:
                out.update(_CONT)
                continue
            prefix = segs[seg - 1][1] if seg > 0 else ""
            suffix = segs[seg + 1][1] if seg + 1 < len(segs) else ""
            indexed = self._slot_bytes(prefix, suffix, val)
            if indexed is None:
                out.update(ord(c) for c in _class_for(val))
                out.update(_LEAD)
            else:
                out.update(indexed)
            if core:
                if seg + 1 < len(segs):
                    nkind, nval = segs[seg + 1]
                    if nkind == "lit":
                        out.add(ord(nval[0]))
                    else:
                        out.update(ord(c) for c in _class_for(nval))
                else:
                    term = True
        return out, term


# Values in bench canonicals never contain commas: the doorman's
# anchored-value regex stops at commas, and the training builder's
# BAD_VAL rejects comma/dot values outright. Same rule here, so a
# value slot cannot swallow the ', ' pair separator.
BENCH_VALUE = ("ABCDEFGHIJKLMNOPQRSTUVWXYZ"
               "abcdefghijklmnopqrstuvwxyz0123456789 -/'")


_BENCH_CACHE = OrderedDict()
_BENCH_MAX = 8


def _bench_key(descriptors):
    """A stable content key for a descriptor list, or None when unhashable.

    The descriptors come from JSON (verb/name/handle/anchors), so their
    normalized repr is the content. None opts out of the cache rather than
    risking one grammar answering for another.
    """
    try:
        return repr([(str(d.get("verb")), str(d.get("name")),
                      str(d.get("handle")),
                      tuple(sorted((str(k), repr(v))
                                   for k, v in (d.get("anchors") or {}).items())))
                     for d in descriptors])
    except Exception:
        return None


def _bench_tables(descriptors):
    """The read-only trie/spec tables a BenchGrammar instance steps over.

    Building the byte trie is the expensive part of a constrained decode and
    none of these tables change after the build, so instances for the same
    descriptors share them. `state` stays per instance: that is the only
    mutable part of the FSM.
    """
    nodes = [{}]
    spec_of_node = {}
    specs = []
    for d in descriptors:
        pref = ("%s %s %s " % (d["verb"], d["name"],
                               d["handle"])).encode()
        node = 0
        for ch in pref:
            nxt = nodes[node].get(ch)
            if nxt is None:
                nxt = len(nodes)
                nodes[node][ch] = nxt
                nodes.append({})
            node = nxt
        sid = len(specs)
        spec_of_node[node] = sid
        specs.append(tuple(sorted(
            (f, (ft if isinstance(ft, bytes) else ft.encode()) + b" ")
            for f, ft in d["anchors"].items())))
    # 'none' literal -> its own terminal node
    node = 0
    for ch in b"none":
        nxt = nodes[node].get(ch)
        if nxt is None:
            nxt = len(nodes)
            nodes[node][ch] = nxt
            nodes.append({})
        node = nxt
    return (nodes, spec_of_node, tuple(specs), node)


class BenchGrammar:
    """Cross-tool canonical FSM. Prefix 'verb name handle ' as a byte
    trie over the specs, then any subset of the spec's anchored fields
    in any order as 'anchor value' pairs, comma-separated. Pair order is
    deliberately free: the doorman's anchored-value parse is
    order-independent, so the training builder's bad-first ordering is
    simply one of the accepted orders instead of 3^n enumerated
    templates. EOT is legal only at a pair boundary or after a
    non-empty value, so truncated or malformed proposals are
    unrepresentable. 'none' is always accepted (abstention is part of
    the grammar).

    Same interface as Grammar: allowed(), step(), accepts()."""

    def __init__(self, descriptors):
        descriptors = list(descriptors)
        key = _bench_key(descriptors)
        tables = _BENCH_CACHE.get(key) if key is not None else None
        if tables is None:
            tables = _bench_tables(descriptors)
            if key is not None:
                _BENCH_CACHE[key] = tables
                while len(_BENCH_CACHE) > _BENCH_MAX:
                    _BENCH_CACHE.popitem(last=False)
        else:
            _BENCH_CACHE.move_to_end(key)
        # trie nodes: id -> {byte: child_id}; spec_of_node: id -> spec idx
        self.nodes, self.spec_of_node, self.specs, self.none_node = tables
        self._reset()

    def _initial(self):
        return {("t", 0)}

    def _reset(self):
        self.state = self._initial()

    def allowed(self):
        out, eot = set(), False
        for p in self.state:
            if p[0] == "t":
                out.update(self.nodes[p[1]].keys())
            elif p[0] == "s":            # pair boundary: anchor or EOT
                eot = True
                for f, ab in self.specs[p[1]]:
                    if f not in p[2] and ab:
                        out.add(ab[0])
            elif p[0] == "c":            # after ',': the mandatory ' '
                out.add(32)
            elif p[0] == "a":            # inside an anchor literal
                out.add(self.specs[p[1]][p[3]][1][p[4]])
            elif p[0] == "v":            # inside a value slot
                out.update(ord(c) for c in BENCH_VALUE)
                out.update(_LEAD)
                if p[4]:                 # core: separator or EOT legal
                    out.add(44)
                    eot = True
            elif p[0] == "u":            # mid UTF-8 in a value
                out.update(_CONT)
            elif p[0] == "n":            # 'none' complete
                eot = True
        return out, eot

    def step(self, b):
        nxt = set()
        for p in self.state:
            if p[0] == "t":
                c = self.nodes[p[1]].get(b)
                if c is None:
                    continue
                if c == self.none_node:
                    nxt.add(("n",))
                elif c in self.spec_of_node:
                    nxt.add(("s", self.spec_of_node[c], frozenset()))
                else:
                    nxt.add(("t", c))
            elif p[0] == "s":
                for fi, (f, ab) in enumerate(self.specs[p[1]]):
                    if f not in p[2] and ab and ab[0] == b:
                        nxt.add(("a", p[1], p[2], fi, 1))
            elif p[0] == "c":
                if b == 32:
                    nxt.add(("s", p[1], p[2]))
            elif p[0] == "a":
                ab = self.specs[p[1]][p[3]][1]
                if ab[p[4]] == b:
                    if p[4] + 1 >= len(ab):
                        nxt.add(("v", p[1], p[2], p[3], False))
                    else:
                        nxt.add(("a", p[1], p[2], p[3], p[4] + 1))
            elif p[0] == "v":
                if chr(b) in BENCH_VALUE:
                    nxt.add(("v", p[1], p[2], p[3], p[4] or b != 32))
                elif b == 44 and p[4]:
                    nxt.add(("c", p[1], p[2] | {self.specs[p[1]][p[3]][0]}))
                else:
                    n = _utf8_len(b)
                    if n:
                        nxt.add(("u", p[1], p[2], p[3], n))
            elif p[0] == "u":
                if b in _CONT:
                    if p[4] > 1:
                        nxt.add(("u", p[1], p[2], p[3], p[4] - 1))
                    else:
                        nxt.add(("v", p[1], p[2], p[3], True))
        self.state = nxt
        return bool(nxt)

    def accepts(self):
        return any(p[0] in ("s", "n")
                   or (p[0] == "v" and p[4]) for p in self.state)

    def feed(self, text):
        self._reset()
        for ch in text.encode():
            if not self.step(ch):
                return False
        return self.accepts()


class UnionGrammar:
    """Canonical templates OR bench-style descriptors in one decode.

    Either branch may complete the proposal; a branch that dies stays
    dead. Used when a deployment declares tools the canonical corpus
    never trained on (their descriptors come from their specs) beside
    the trained canonicals, so constrained decode covers both without
    removing any legal canonical path."""

    def __init__(self, templates, descriptors):
        self.a = Grammar(templates)
        self.b = BenchGrammar(descriptors)
        self._a_live = self._b_live = True

    def allowed(self):
        out, term = set(), False
        if self._a_live:
            o, t = self.a.allowed()
            out |= o
            term = term or t
        if self._b_live:
            o, t = self.b.allowed()
            out |= o
            term = term or t
        return out, term

    def step(self, b):
        self._a_live = self._a_live and self.a.step(b)
        self._b_live = self._b_live and self.b.step(b)
        return self._a_live or self._b_live

    def accepts(self):
        return ((self._a_live and self.a.accepts())
                or (self._b_live and self.b.accepts()))


class SegmentedFsm:
    """Free derivation, then a constrained canonical (needle's split).

    Until the " >> " marker completes, every byte is allowed (the
    derivation is unconstrained, like a think block); after it, the
    inner grammar constrains the canonical tail. Plain-target models
    never emit the marker, so deployments opt in explicitly
    (REBAR_GRAMMAR_SEGMENTED=1) - the default FSM path is unchanged.
    """

    MARKER = b" >> "

    def __init__(self, inner):
        self.inner = inner
        self._matched = 0

    def allowed(self):
        if self._matched < len(self.MARKER):
            return set(range(256)) | {256, 257}, False
        return self.inner.allowed()

    def step(self, b):
        if self._matched < len(self.MARKER):
            if b == self.MARKER[self._matched]:
                self._matched += 1
            else:
                self._matched = 1 if b == self.MARKER[0] else 0
            return True
        return self.inner.step(b)

    def accepts(self):
        return self._matched >= len(self.MARKER) and self.inner.accepts()
