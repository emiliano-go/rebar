"""Compile an argument ledger into a provenance-typed byte FSM.

This is the test implementation of super-decode finding 11
(``research/findings/2026-12/super-decode/11-authority-typed-structured-decode.md``):
the constrained-decoding grammar encodes provenance, not only syntax.  Each
slot carries a source descriptor ``{kind, span ids, authority, freshness}``;
the FSM state is a node of a trie over the admissible source spans, so a byte
is expandable only when some admissible span contains that continuation.
When the source set is empty the only transitions left are ``ask`` and
``decline``.  Committing a value records the span id in the ledger.

The trie is byte-level on purpose: it is the same object a decoder mask would
walk (``step``/``mask`` are the mask and the transition), and it makes the
"inadmissible bytes are unrepresentable" claim checkable rather than
rhetorical.  A normalizing canonical form sits *in front* of the trie for the
tolerant policy, because the finding itself names the risk that a strict byte
trie blocks legitimate morphological variants that the post-hoc copy gate
accepts through its edit-distance tolerance.

Nothing here reads the gold answer: the ledger is built from the user text and
the tool schema only.
"""

from __future__ import annotations

import re

# -- source kinds -----------------------------------------------------------
USER_TEXT = "user_text"
TOOL_RESULT = "tool_result"
SCHEMA_ENUM = "schema_enum"
SCHEMA_DEFAULT = "schema_default"
MUST_ASK = "must_ask"

#: Authority is a hard gate, not a ranking feature (super-memory / memory-organs
#: finding 01): a source is either admissible for the slot or it is not.  The
#: rank below only orders *which span id* a committed value is attributed to.
AUTHORITY = {USER_TEXT: 3, TOOL_RESULT: 3, SCHEMA_ENUM: 2, SCHEMA_DEFAULT: 1}

# -- FSM outcomes -----------------------------------------------------------
ACCEPT = "accept"
REJECT = "reject"
ASK = "ask"
DECLINE = "decline"


class Span(object):
    """One admissible source span, with the provenance the ledger records."""

    __slots__ = ("id", "slot", "text", "kind", "authority", "freshness")

    def __init__(self, id, slot, text, kind, freshness=0):
        self.id = id
        self.slot = slot
        self.text = text
        self.kind = kind
        self.authority = AUTHORITY.get(kind, 0)
        self.freshness = freshness

    def descriptor(self):
        return {"kind": self.kind, "span_ids": [self.id],
                "authority": self.authority, "freshness": self.freshness}

    def __repr__(self):
        return "Span(%s, %r, %s)" % (self.id, self.text, self.kind)


class ArgumentLedger(object):
    """Append-only record of the spans each slot may be filled from.

    ``sources(slot)`` is the admissible span set the FSM is compiled from.
    ``commit`` records the chosen span id; a committed span is not offered to
    a second slot (the finding's "never parallel-fill dependent slots").
    """

    def __init__(self):
        self._spans = {}
        self.commits = []          # [(slot, span_id, value)]
        self._used = set()
        self._n = 0

    def add(self, slot, text, kind, freshness=0):
        text = str(text)
        if not text.strip():
            return None
        self._n += 1
        sp = Span("s%d" % self._n, slot, text, kind, freshness)
        self._spans.setdefault(slot, []).append(sp)
        return sp

    def sources(self, slot):
        return [s for s in self._spans.get(slot, ()) if s.id not in self._used]

    def commit(self, slot, span_id, value):
        self._used.add(span_id)
        self.commits.append((slot, span_id, value))

    def slots(self):
        return sorted(self._spans)


# -- canonical forms --------------------------------------------------------
_NUM = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?")
_WORD = re.compile(r"[a-z0-9]+(?:[._:/+-][a-z0-9]+)*")


def _num_canon(text):
    """The number a span names, in one spelling: 10, 10.0 and 010 are ``10``.

    A numeric prefix is read off a unit-suffixed token (``10cm`` -> 10,
    ``5C`` -> 5, ``298K`` -> 298): the number is the value and the suffix is
    the unit, which the schema carries separately.  A token with no number
    keeps its text.
    """
    m = _NUM.search(str(text))
    if not m:
        return " ".join(str(text).lower().split())
    try:
        f = float(m.group(0).replace(",", ""))
    except ValueError:
        return m.group(0)
    return ("%d" % f) if f == int(f) else ("%g" % f)


def _word_canon(text):
    """Lowercase, whitespace-collapsed, edge punctuation stripped."""
    t = str(text).lower()
    t = re.sub(r"\s+", " ", t).strip()
    t = t.strip(".,;:!?\"'()[]{}")
    return t


def canon(value, kind, normalizing):
    """Canonical byte form of a value for a slot of ``kind``.

    ``normalizing`` is the tolerant policy: the strict FSM walks the span as
    written (whitespace-collapsed only), the tolerant one walks the same
    normal form on both sides so the trie still decides membership.
    """
    text = str(value)
    if not normalizing:
        return " ".join(text.split())
    if kind == "digits":
        return _num_canon(text)
    return _word_canon(text)


# -- byte trie --------------------------------------------------------------
class SpanTrie(object):
    """A byte trie over one slot's admissible spans: the FSM's transition table."""

    def __init__(self, spans):
        self.children = [{}]       # state -> {byte: state}
        self.ends = [set()]        # state -> {span id}
        for sp in spans:
            self._insert(sp)

    def _insert(self, span):
        state = 0
        for b in span.text.encode("utf-8"):
            nxt = self.children[state].get(b)
            if nxt is None:
                nxt = len(self.children)
                self.children[state][b] = nxt
                self.children.append({})
                self.ends.append(set())
            state = nxt
        self.ends[state].add(span.id)

    def start(self):
        return 0

    def step(self, state, byte):
        """The next state for ``byte``, or None when the byte is inadmissible."""
        return self.children[state].get(byte)

    def mask(self, state):
        """The bytes expandable from ``state`` - what a decoder mask allows."""
        return sorted(self.children[state])

    def accepts(self, value):
        """(ok, span ids) for a complete value."""
        state = 0
        for b in str(value).encode("utf-8"):
            state = self.step(state, b)
            if state is None:
                return False, ()
        return bool(self.ends[state]), tuple(sorted(self.ends[state]))

    def prefixes(self, value):
        """The longest admissible prefix of ``value`` (for a forced-run report)."""
        state = 0
        n = 0
        for b in str(value).encode("utf-8"):
            state = self.step(state, b)
            if state is None:
                break
            n += 1
        return n

    def __len__(self):
        return len(self.children)


class SlotFSM(object):
    """One slot's provenance-typed FSM: a trie over its ledger sources.

    ``empty`` is the finding's forced-question state: no source can supply any
    byte, so the only transitions are ``ask`` (required slot) or ``decline``
    (optional slot).
    """

    def __init__(self, ledger, slot, kind="word", normalizing=False):
        self.slot = slot
        self.kind = kind
        self.normalizing = normalizing
        self.spans = list(ledger.sources(slot))
        self.by_text = {}
        for sp in self.spans:
            self.by_text.setdefault(canon(sp.text, kind, normalizing), []).append(sp)
        self.trie = SpanTrie(
            Span(sp.id, sp.slot, canon(sp.text, kind, normalizing), sp.kind,
                 sp.freshness)
            for sp in self.spans)

    def empty(self):
        return len(self.trie) == 1

    def check(self, value):
        """Generate ``value`` through the FSM.

        Returns ``(outcome, span ids, reason)``.  ``accept`` means every byte
        was expandable from an admissible source and the value ends on a span;
        ``reject`` means a byte had no admissible source continuation;
        ``ask``/``decline`` is the empty-source state.
        """
        if self.empty():
            return ASK, (), "no_admissible_source"
        ok, ids = self.trie.accepts(canon(value, self.kind, self.normalizing))
        if ok:
            return ACCEPT, ids, "grounded"
        return REJECT, (), "inadmissible_bytes"

    def gold_admissible(self, gold_values):
        """Analysis only: is any accepted gold spelling admissible? Never used
        to make a decision - it measures the ceiling of the source set."""
        for v in gold_values:
            if v == "":
                continue
            ok, _ = self.trie.accepts(canon(v, self.kind, self.normalizing))
            if ok:
                return True
        return False
