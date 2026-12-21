"""External pointer-copy memory for the LME / BFCL evaluation paths.

The mechanism is the one measured on the real intent arm
(``research/realarm-transfer/external_memory.py``): an exact n-gram recall
index over a byte store, a longest-suffix pointer that copies the most common
continuation, a guard that must hold before a copy is allowed, and an OOV
warning computed from the store's own vocabulary.

What this module adds is the part the research script did not have: it is a
library, not an arm.  It stores arbitrary text (the LME case's session
documents, a BFCL function catalogue plus the user turn, a multi-turn
conversation), it never reads the gold, and it is inert unless a caller or an
environment flag turns it on::

    REBAR_PTRMEM=1              enable (default off)
    REBAR_PTRMEM_K=2            recall budget
    REBAR_PTRMEM_BETA=3.0       copy weight for a logit prior
    REBAR_PTRMEM_MIN_LEN=8      guard: shortest accepted suffix match
    REBAR_PTRMEM_MIN_SHARE=.5   guard: top continuation's vote share
    REBAR_PTRMEM_MIN_VOTES=2    guard: votes behind the top continuation
    REBAR_PTRMEM_MAX_BYTES=24   cap on bytes copied by complete()
    REBAR_PTRMEM_FALLBACK=off   off keeps the copied answer and only reports
                                the OOV warning; ``warn`` keeps the plain
                                answer when the warning fires

Policy rule carried from the measured organ: the OOV warning is a report, not
an override.  It fires on most in-distribution rows as well (90-97% measured),
so a fallback on it destroys the gain; ``warn`` exists for a caller that has
measured a split where it pays, and never substitutes for a real detector.
"""
import os
import re
from collections import Counter, defaultdict

PTR_ORDERS = (6, 7, 8, 10, 12)
CONT_LEN = 8
DEFAULT_GUARD = {"min_len": 8, "min_share": 0.5, "min_votes": 2}

_WORD_RE = re.compile(r"[a-z0-9]+")


def _env_int(name, default):
    try:
        return int(os.environ.get(name, ""))
    except ValueError:
        return default


def _env_float(name, default):
    try:
        return float(os.environ.get(name, ""))
    except ValueError:
        return default


def enabled(var="REBAR_PTRMEM"):
    """Whether an opt-in flag is on; every integration reads its own flag."""
    return os.environ.get(var, "0").strip().lower() in ("1", "true", "yes", "on")


def config_from_env():
    return {
        "k": _env_int("REBAR_PTRMEM_K", 2),
        "beta": _env_float("REBAR_PTRMEM_BETA", 3.0),
        "guard": {
            "min_len": _env_int("REBAR_PTRMEM_MIN_LEN", DEFAULT_GUARD["min_len"]),
            "min_share": _env_float("REBAR_PTRMEM_MIN_SHARE",
                                    DEFAULT_GUARD["min_share"]),
            "min_votes": _env_int("REBAR_PTRMEM_MIN_VOTES",
                                  DEFAULT_GUARD["min_votes"]),
        },
        "max_bytes": _env_int("REBAR_PTRMEM_MAX_BYTES", 24),
        "fallback": (os.environ.get("REBAR_PTRMEM_FALLBACK") or "off").lower(),
    }


class PointerMemory:
    """Exact n-gram pointer copy over a store of text items.

    The store is the whole memory: item ids are positions in ``texts``, the
    recall index maps 5-byte grams to the items whose text contains them, and
    the pointer table counts, per suffix, the 8-byte continuations seen in the
    store.  Nothing here reads a question's gold; a caller decides what text
    is memory.
    """

    def __init__(self, texts, k=2, orders=PTR_ORDERS, cont_len=CONT_LEN):
        self.items = [t.encode("utf-8") if isinstance(t, str) else bytes(t)
                      for t in texts if t]
        self.k = max(1, int(k))
        self.orders = tuple(orders)
        self.cont_len = int(cont_len)
        self.index = defaultdict(list)
        for i, txt in enumerate(self.items):
            seen = set()
            for j in range(len(txt) - 5 + 1):
                g = txt[j:j + 5]
                if g in seen:
                    continue
                seen.add(g)
                self.index[g].append(i)
        # A gram in every item recalls everything and is not evidence.
        cap = max(1, len(self.items))
        self.index = {g: ids for g, ids in self.index.items() if len(ids) <= cap}
        self._table = None
        self._vocab = None

    # -- store ---------------------------------------------------------
    @property
    def n_items(self):
        return len(self.items)

    @property
    def store(self):
        return b"\n".join(self.items)

    def vocab(self):
        """The store's lowercased word vocabulary (for the OOV warning)."""
        if self._vocab is None:
            self._vocab = set(_WORD_RE.findall(self.store.decode(
                "utf-8", "replace").lower()))
        return self._vocab

    def oov_warning(self, text, min_len=3):
        """A prompt word the store never uses: "the value may be outside it".

        High recall, low precision (measured 90-97% on in-distribution rows
        too), so this is a warning for the caller, never a detector.
        """
        words = [w for w in _WORD_RE.findall(str(text).lower())
                 if len(w) >= min_len]
        if not words:
            return False
        vocab = self.vocab()
        return any(w not in vocab for w in words)

    # -- recall + pointer ----------------------------------------------
    def recall(self, prefix):
        prefix = bytes(prefix)
        score = Counter()
        for j in range(max(0, len(prefix) - 5 + 1)):
            for i in self.index.get(prefix[j:j + 5], ()):
                score[i] += 1
        return [i for i, _ in score.most_common(self.k)]

    def table(self, ids=None):
        """Pointer counts over the recalled items (or the whole store)."""
        if ids is None and self._table is not None:
            return self._table
        ptr = defaultdict(Counter)
        for i in (range(len(self.items)) if ids is None else ids):
            t = self.items[i]
            for n in self.orders:
                for j in range(n, len(t)):
                    ptr[t[j - n:j]][tuple(t[j:j + self.cont_len])] += 1
        if ids is None:
            self._table = ptr
        return ptr

    def ptr_next(self, prefix, table=None):
        """Longest suffix match: continuation, match length, share, votes."""
        prefix = bytes(prefix)
        table = self.table() if table is None else table
        for n in reversed(self.orders):
            if len(prefix) < n:
                continue
            c = table.get(prefix[-n:])
            if c:
                cont, v = c.most_common(1)[0]
                return cont, n, v / sum(c.values()), v
        return None

    def guard_ok(self, prop, guard=None):
        if prop is None:
            return False
        guard = guard or DEFAULT_GUARD
        _cont, mlen, share, votes = prop
        return (mlen >= guard["min_len"] and share >= guard["min_share"]
                and votes >= guard["min_votes"])

    def complete(self, prefix, guard=None, max_bytes=None, table=None):
        """Greedily copy the pointer's continuation after ``prefix``.

        Returns ``(bytes, meta)``; ``meta["fired"]`` is the number of copied
        bytes and ``meta["match"]``/``share``/``votes`` describe the first
        accepted match.  A guard failure stops the copy where it is: the
        result is always a prefix of the input plus attested store bytes.
        """
        prefix = bytes(prefix)
        guard = guard or DEFAULT_GUARD
        max_bytes = 24 if max_bytes is None else int(max_bytes)
        if table is None:
            # Same shape as the measured organ: recall the store items the
            # prompt shares grams with, and point over those (k is small, so
            # this is both cheaper and less noisy than the whole store).  An
            # empty recall falls back to the whole store rather than
            # silently doing nothing.
            ids = self.recall(prefix)
            table = self.table(ids) if ids else self.table()
        out = bytearray(prefix)
        fired = 0
        first = None
        for _ in range(max_bytes):
            prop = self.ptr_next(out, table)
            if not self.guard_ok(prop, guard):
                break
            cont, mlen, share, votes = prop
            b = cont[0]
            if b == 10 or b >= 256:  # never copy a line break or an EOT
                break
            out.append(b)
            fired += 1
            if first is None:
                first = {"match": mlen, "share": share, "votes": votes}
        meta = {"fired": fired, "prefix_changed": fired > 0}
        meta.update(first or {})
        return bytes(out), meta

    def apply_prior(self, row, prefix, beta=None, guard=None):
        """Add ``beta`` to the pointer's next byte in a logits row.

        ``row`` is any indexable sequence of scores (list, numpy, torch).
        Returns ``(row, fired)``; the row is copied, never mutated in place.
        This is the decode-contract-preserving form: the caller's picking
        rule, mask and loop are unchanged, only one entry of one row moves.
        """
        prop = self.ptr_next(prefix)
        if not self.guard_ok(prop, guard):
            return row, False
        cont = prop[0]
        nxt = cont[0]
        if nxt >= len(row):
            return row, False
        out = row.copy() if hasattr(row, "copy") else list(row)
        out[nxt] = out[nxt] + (3.0 if beta is None else float(beta))
        return out, True


def summarise(meta):
    """A JSON-safe one-line record for a harness row."""
    if not meta:
        return {}
    return {k: (round(v, 4) if isinstance(v, float) else v)
            for k, v in meta.items()}
