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

# '_' is part of the class because code-mode slots carry identifiers and
# file names ("audit_cmd", "mod_name.py"); it was missing while every slot
# value was a record field. Widening a value class never narrows the
# grammar tokens, so record commands are unaffected.
_WORD = "abcdefghijklmnopqrstuvwxyz0123456789.,:/-'_ "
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
        templates = list(templates)
        # The template list is the grammar's identity: ByteDFA determinizes
        # exactly this language, so a caller holding a Grammar can hand the
        # same templates to dfa_for() without re-deriving them.
        self.templates = tuple(templates)
        self.tmpl = [_segments(t) for t in templates]
        # A complete no-slot template that is a literal prefix of a longer
        # template ("how much did i spend" vs "... on {b}") may continue;
        # every other completed template is terminal, so another template's
        # greedy slot branch cannot keep absorbing bytes after the command.
        self._extendable = {
            i for i, t in enumerate(templates)
            if "{" not in t
            and any(j != i and u.startswith(t)
                    for j, u in enumerate(templates))}
        self.state = {(i, 0, 0, False) for i in range(len(self.tmpl))}

    #, queries -------------------------------------------------------

    def allowed(self):
        """(byte set, termination allowed) at the current state."""
        done = {tid for tid, seg, pos, core in self.state
                if seg >= len(self.tmpl[tid])}
        if done - self._extendable:
            return set(), True
        out, term = set(), False
        for tid, seg, pos, core in self.state:
            if tid in done:
                continue
            segs = self.tmpl[tid]
            if seg >= len(segs):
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
        return out, term or bool(done)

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
        done = {tid for tid, seg, pos, core in self.state
                if seg >= len(self.tmpl[tid])}
        if done - self._extendable:
            return False
        nxt = set()
        for tid, seg, pos, core in self.state:
            if tid in done:
                continue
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


_DFA_CACHE = {}


class ByteDFA:
    """Immutable determinized byte DFA over canonical templates.

    Determinization uses Grammar itself as the language oracle so there is
    exactly one definition of the canonical language. Templates are fixed for
    the lifetime of the DFA; a decode holds only an integer state id.
    """

    def __init__(self, templates):
        self.templates = tuple(templates)
        g = Grammar(self.templates)
        self._states = []
        self._masks = []
        self._trans = []
        index = {}

        def intern(nfa_state):
            key = frozenset(nfa_state)
            sid = index.get(key)
            if sid is None:
                sid = len(self._states)
                index[key] = sid
                self._states.append(key)
                self._masks.append(None)
                self._trans.append(None)
            return sid

        start = intern(g.state)
        self.start = start
        sid = 0
        while sid < len(self._states):
            if self._trans[sid] is not None:
                sid += 1
                continue
            nfa = self._states[sid]
            g.state = set(nfa)
            allow, term = g.allowed()
            ids = tuple(sorted(byte for byte in allow
                               if 0 <= byte < 256))
            self._masks[sid] = (ids, bool(term))
            transitions = {}
            for b in ids:
                g.state = set(nfa)
                if g.step(b):
                    nxt = frozenset(g.state)
                    nsid = index.get(nxt)
                    if nsid is None:
                        nsid = len(self._states)
                        index[nxt] = nsid
                        self._states.append(nxt)
                        self._masks.append(None)
                        self._trans.append(None)
                    transitions[b] = nsid
            self._trans[sid] = transitions
            sid += 1
        self._num_states = len(self._states)

    def mask(self, sid):
        if sid is None or sid >= self._num_states:
            return (), False
        return self._masks[sid]

    def step(self, sid, b):
        if sid is None or sid >= self._num_states:
            return None
        return self._trans[sid].get(b)

    def accepts(self, sid):
        if sid is None or sid >= self._num_states:
            return False
        return self._masks[sid][1]

    def __len__(self):
        return self._num_states


def dfa_for(templates):
    """Cached ByteDFA for a template sequence (fresh list identity ignored)."""
    key = tuple(templates)
    dfa = _DFA_CACHE.get(key)
    if dfa is None:
        dfa = ByteDFA(key)
        if len(_DFA_CACHE) >= 4:
            _DFA_CACHE.clear()
        _DFA_CACHE[key] = dfa
    return dfa


def longest_tail(templates):
    """Conservative max bytes for a canonical tail (longest template + slot)."""
    return max([len(t) for t in templates] + [0]) + 80


class TrieGrammar:
    """Per-decode cursor over a shared ByteDFA; same interface as Grammar."""

    __slots__ = ("dfa", "sid")

    def __init__(self, dfa):
        self.dfa = dfa
        self.sid = dfa.start

    def allowed(self):
        return self.dfa.mask(self.sid)

    def step(self, b):
        self.sid = self.dfa.step(self.sid, b)
        return self.sid is not None

    def accepts(self):
        return self.dfa.accepts(self.sid)

    def feed(self, text):
        self.sid = self.dfa.start
        for b in text.encode():
            if not self.step(b):
                return False
        return self.accepts()


class TailGrammar:
    """Free derivation trace, then a constrained canonical tail.

    The marker is b" >> ". During the trace EOT (256) and newline (10) are
    masked out, so the model cannot terminate without emitting a tail. After
    the marker the inner grammar constrains the canonical command and
    termination is legal only when it accepts. A trace cap can force marker
    completion after N trace bytes.
    """

    MARKER = b" >> "
    strict = True

    def __init__(self, inner, trace_max=0):
        self.inner = inner
        self.trace_max = max(0, int(trace_max or 0))
        self._matched = 0
        self._trace_len = 0
        self._trace_bytes = tuple(b for b in range(256) if b != 10)
        self._in_tail = False

    def allowed(self):
        if not self._in_tail:
            if self.trace_max and self._trace_len >= self.trace_max:
                return (self.MARKER[self._matched],), False
            return self._trace_bytes, False
        return self.inner.allowed()

    def step(self, b):
        if not self._in_tail:
            if b == 10 or b >= 256:
                return False
            self._trace_len += 1
            if b == self.MARKER[self._matched]:
                self._matched += 1
            else:
                self._matched = 1 if b == self.MARKER[0] else 0
            if self._matched >= len(self.MARKER):
                self._in_tail = True
            return True
        if b in (10, 256):
            return self.inner.accepts()
        return self.inner.step(b)

    def accepts(self):
        return self._in_tail and self.inner.accepts()


class CompoundGrammar:
    """Live byte cursor for canonical tails up to max_clauses templates joined
    by b" and " (plus the single-word "none" option).

    This is a small NFA over the determinized base ByteDFA: a template-ending
    state can either terminate or start the separator branch, while a final
    slot may keep consuming value bytes. No upfront determinization of the
    cross product is done (that exploded for all template pairs); only the
    branches active along the actual decode are carried.
    """

    MARKER = b" and "

    def __init__(self, templates, max_clauses=2):
        self.base = dfa_for([t for t in templates if t != "none"])
        self.max_clauses = max(1, int(max_clauses or 2))
        self._start_state = frozenset({("tpl", self.base.start, 0),
                                       ("none", 0, 0)})
        self.state = set(self._start_state)

    def _allowed_state(self):
        allow, term = set(), False
        for typ, a, b in self.state:
            if typ == "tpl":
                sid, clauses = a, b
                ids, t = self.base.mask(sid)
                allow.update(ids)
                if t:
                    term = True
                    if clauses + 1 < self.max_clauses:
                        allow.add(self.MARKER[0])
            elif typ == "sep":
                pos = a
                if pos < len(self.MARKER):
                    allow.add(self.MARKER[pos])
            else:  # none literal, only valid as the first single clause
                pos = a
                if pos < 4:
                    allow.add(b"none"[pos])
                else:
                    term = True
        return tuple(sorted(allow)), term

    def allowed(self):
        return self._allowed_state()

    def step(self, b):
        nxt = set()
        for typ, a, c in self.state:
            if typ == "tpl":
                sid, clauses = a, c
                ids, t = self.base.mask(sid)
                ns = self.base.step(sid, b)
                if ns is not None:
                    nxt.add(("tpl", ns, clauses))
                if t and clauses + 1 < self.max_clauses \
                        and b == self.MARKER[0]:
                    nxt.add(("sep", 1, clauses + 1))
            elif typ == "sep":
                pos, completed = a, c
                if pos < len(self.MARKER) and b == self.MARKER[pos]:
                    if pos + 1 == len(self.MARKER):
                        nxt.add(("tpl", self.base.start, completed))
                    else:
                        nxt.add(("sep", pos + 1, completed))
            else:  # none
                pos = a
                if pos < 4 and b == b"none"[pos]:
                    nxt.add(("none", pos + 1, 0))
        self.state = nxt
        return bool(nxt)

    def accepts(self):
        for typ, a, b in self.state:
            if typ == "tpl":
                if self.base.mask(a)[1]:
                    return True
            elif typ == "none" and a >= 4:
                return True
        return False

    def feed(self, text):
        self.state = set(self._start_state)
        for b in text.encode():
            if not self.step(b):
                return False
        return self.accepts()
