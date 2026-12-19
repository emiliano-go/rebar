"""Reasoning context injection: choose, rank, compress and cite what a turn needs.

A turn can draw on four different memories at once - typed records, the turns
already spoken in this session, documents in the archive, and the organ's own
state - and the store behind them also holds other users' rows. Handing all of
it to the reasoning step is both too large and unsafe, so this module builds a
bounded envelope instead:

    collect(ctl, ...)   one ContextItem per candidate, owner-tagged
    select(query, ...)  privacy filter, freshness resolution, lexical rank,
                        per-kind cap, character budget
    render(envelope)    [S1] record:facts:3 "wifi is net7" ...
    answer(query, env)  the value the question asks for, or an honest refusal

Every included item keeps the source id it came from, so an answer can cite
[S1] and a caller can resolve it back to a record, a session turn, a document
passage or an organ fact. Selection is deterministic: the same items, query,
budget and clock produce the same envelope.

Design notes (why this shape, not a bigger prompt):

* Retrieval is lexical on purpose. It runs inside a sub-millisecond local turn,
  must work without a checkpoint, and has to explain itself; a BM25-style
  overlap with an idf weight is inspectable and deterministic.
* A newer assertion for the same key supersedes an older one, but the older one
  is not forgotten: it is recorded in ``envelope.superseded`` so an answer can
  say what it corrected. This is the "commit on arrival while retaining what is
  displaced" rule argued for by MoM (arXiv:2609.25054) and the conflict-scope
  problem RegimeCouncil describes (arXiv:2611.22113).
* Relevance is a gate, not a tie-breaker: an item that shares nothing with the
  question is dropped rather than packed, because irrelevant context measurably
  hurts long-context use (Lost in the Middle, arXiv:2307.03172) and costs
  latency that a memory system exists to save (Mem0, arXiv:2504.19413).
* Provenance is part of the item, never reconstructed after the fact: a
  citation added at render time is exactly the "cited but unused" gap ProvenAI
  measures (arXiv:2606.26449).

Env knobs (all optional, read at call time so tests can flip them):

    REBAR_REASON_CONTEXT=1          enable the reasoning lane (default off)
    REBAR_REASON_CONTEXT_BUDGET    envelope characters (default 1200)
    REBAR_REASON_CONTEXT_PROMPT    chars handed to the decoder prompt (400)
    REBAR_REASON_CONTEXT_TRACE=1   attach the envelope summary to results
    REBAR_REASON_CONTEXT_ANSWER=0  keep the envelope but never answer from it
                                   (isolates the prompt/fused-context effect
                                   from the answer shortcut)
"""
from __future__ import annotations

import math
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime

ENV = "REBAR_REASON_CONTEXT"
BUDGET_ENV = "REBAR_REASON_CONTEXT_BUDGET"
PROMPT_ENV = "REBAR_REASON_CONTEXT_PROMPT"
TRACE_ENV = "REBAR_REASON_CONTEXT_TRACE"
ANSWER_ENV = "REBAR_REASON_CONTEXT_ANSWER"

DEFAULT_BUDGET = 1200
DEFAULT_PROMPT_CHARS = 400
DEFAULT_PER_KIND = 4
MAX_DOC_FILES = 8
MAX_DOC_CHUNKS = 30

KINDS = ("record", "imprint", "memory", "document", "organ")
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

_TOKEN_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9_'-]*[A-Za-z0-9])?")
_STOP = frozenset("""
a an and are as at be been but by can could did do does for from had has have
how i if in into is it its just me my of on or our so that the their them then
there these they this to was we were what when where which who why will with
would you your
""".split())
# words a question uses to ask, not to name: they never make an item relevant
_ASK = frozenset("""
what when where who which why how is are was were do does did my our i we you
your the a an please tell give show me about
""".split())


def enabled():
    """Whether the reasoning lane is on for this process."""
    raw = (os.environ.get(ENV) or "0").strip().lower()
    return raw in ("1", "on", "true", "yes")


def budget():
    """The envelope budget: an explicit env value, else the harness setting.

    The harness cap module owns the default and keeps it at most half the
    document context window, so a turn can never spend its whole document
    allowance on the reasoning envelope alone.
    """
    raw = os.environ.get(BUDGET_ENV)
    try:
        from core_py import harness_caps
        ceiling = max(120, harness_caps.document_window() // 2)
    except Exception:
        harness_caps = None
        ceiling = None
    if raw not in (None, ""):
        try:
            value = max(120, int(raw))
        except (TypeError, ValueError):
            return DEFAULT_BUDGET
        # an explicit budget is still a budget: it cannot spend more than
        # half the document window the harness is configured to carry
        return min(value, ceiling) if ceiling else value
    if harness_caps is not None:
        return harness_caps.reason_budget()
    return DEFAULT_BUDGET


def _stem(word):
    w = word.lower()
    if len(w) > 2 and w.endswith("'s"):
        w = w[:-2]
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 5 and w.endswith(("ches", "shes", "sses", "xes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


#: General word groups that name one idea in different words. Matching is
#: still exact on the group's own words (and their stems), so it widens recall
#: for a paraphrase without turning every long token into a fuzzy hit.
#: Groups are data, not code: a deployment can add a domain word by adding it
#: here, and nothing about a particular test's vocabulary is special-cased.
_CONCEPTS = (
    "wifi internet network connection connect connected online router lan "
    "wireless ethernet",
    "car vehicle automobile auto truck motorcycle",
    "home house address residence apartment flat",
    "job work employer employee company office profession career",
    "doctor physician dentist clinic hospital medical health",
    "phone mobile telephone cell contact",
    "money salary pay wage income earn price cost charge fee",
    "meeting appointment schedule calendar",
    "buy purchase order shop shopping store",
    "school university college education student",
    "password passcode pin credential locker",
    "prefer preference favorite favourite like",
    "pet dog cat animal",
    "travel trip flight airline hotel",
    "partner spouse wife husband",
    "warranty guarantee receipt",
    "delivery courier shipping shipped package",
    "invoice bill charged",
    "long duration length lasting lasts",
    "allergy allergic allergies reaction",
)

#: stemmed word -> the concept groups it belongs to
_CONCEPT_INDEX = {}
for _group in _CONCEPTS:
    _words = frozenset(_stem(word) for word in _group.split())
    for _word in _words:
        _CONCEPT_INDEX.setdefault(_word, []).append(_words)

#: The lexicon as the Rust kernel reads it: concept groups separated by NUL,
#: then the stop words and the ask words, sections separated by 0x01. The
#: words are data this module owns; the kernel parses this rather than keeping
#: a second copy that could drift.
_LEXICON = None


def _lexicon():
    global _LEXICON
    if _LEXICON is None:
        _LEXICON = ("\0".join(_CONCEPTS)
                    + "\x01" + " ".join(_STOP)
                    + "\x01" + " ".join(_ASK)).encode("utf-8")
    return _LEXICON


_RS_SCORE = None
_RS_TRIED = False


def _rs_score():
    """The Rust scoring kernel (rb_reason_score), or None when not built.

    Same loading contract as core_py.route_rs: the built librebar_core.so.
    There is no Python scoring loop: a missing kernel is reported by
    `_rust_base_scores`. The library is opened here rather than through
    route_rs so this module stays importable on its own (route_rs pulls the
    routing vocabulary, a different dependency).
    """
    global _RS_SCORE, _RS_TRIED
    if _RS_TRIED:
        return _RS_SCORE
    _RS_TRIED = True
    try:
        import ctypes
        here = os.path.dirname(os.path.abspath(__file__))
        cands = [os.path.join(os.path.dirname(here), "core-rs", "target",
                              "release", "librebar_core.so"),
                 os.environ.get("REBAR_FASTPATH_LIB", "").strip()]
        lib = None
        for cand in cands:
            if cand and os.path.exists(cand):
                lib = ctypes.CDLL(cand)
                break
        fn = getattr(lib, "rb_reason_score", None) if lib is not None else None
        if fn is None:
            return None
        _U8 = ctypes.POINTER(ctypes.c_uint8)
        _U32 = ctypes.POINTER(ctypes.c_uint32)
        _F64 = ctypes.POINTER(ctypes.c_double)
        fn.restype = ctypes.c_int
        fn.argtypes = [_U8, ctypes.c_size_t, _U8, ctypes.c_size_t,
                       _U8, _U32, ctypes.c_size_t,
                       _U8, _U32, ctypes.c_size_t,
                       ctypes.c_size_t, _F64, _U8]
        _RS_SCORE = fn
    except Exception:
        _RS_SCORE = None
    return _RS_SCORE


def _rust_base_scores(query, items):
    """(coverage + phrase + key_hit, relevant) per item from the Rust kernel.

    The kernel is the only scorer. When it is not built the selection cannot
    run: raise with the build command instead of silently ranking worse.
    """
    fn = _rs_score()
    if fn is None:
        raise RuntimeError(
            "reason context scoring requires the core-rs kernel: build "
            "core-rs (cargo build --release --manifest-path core-rs/Cargo.toml) "
            "or point REBAR_FASTPATH_LIB at librebar_core.so")
    if not items:
        return []
    try:
        import ctypes
        n = len(items)
        texts = [str(item.text or "").encode("utf-8") for item in items]
        keys = [str(item.key or "").encode("utf-8") for item in items]
        text_buf = b"".join(texts)
        key_buf = b"".join(keys)
        text_off, key_off = [0], [0]
        for part in texts:
            text_off.append(text_off[-1] + len(part))
        for part in keys:
            key_off.append(key_off[-1] + len(part))
        _U8 = ctypes.c_uint8
        _U32 = ctypes.c_uint32
        text_arr = (_U8 * max(1, len(text_buf))).from_buffer_copy(
            text_buf or b"\0")
        key_arr = (_U8 * max(1, len(key_buf))).from_buffer_copy(
            key_buf or b"\0")
        text_off_arr = (_U32 * (n + 1))(*text_off)
        key_off_arr = (_U32 * (n + 1))(*key_off)
        lex = _lexicon()
        lex_arr = (_U8 * len(lex)).from_buffer_copy(lex)
        out_score = (ctypes.c_double * n)()
        out_relevant = (ctypes.c_uint8 * n)()
        q = str(query or "").encode("utf-8")
        q_arr = (_U8 * max(1, len(q))).from_buffer_copy(q or b"\0")
        rc = fn(q_arr, len(q), lex_arr, len(lex),
                text_arr, text_off_arr, len(text_buf),
                key_arr, key_off_arr, len(key_buf),
                n, out_score, out_relevant)
        if rc != 0:
            raise RuntimeError("rb_reason_score failed (rc=%d)" % rc)
        return [(out_score[i], bool(out_relevant[i])) for i in range(n)]
    except Exception:
        raise


def _tail_score(base, item, now):
    """Add recency, kind prior, staleness and always-on terms, in the same
    order the kernel's base terms are added (float sums are order-sensitive)."""
    score = base
    if item.ts:
        age_days = max(0.0, now - item.ts) / 86400.0
        score += 0.15 * math.exp(-age_days / 30.0)
    score += {"record": 0.12, "imprint": 0.11, "memory": 0.10,
              "document": 0.06, "organ": 0.0}.get(item.kind, 0.0)
    if item.stale:
        score += -0.8
    if item.meta.get("always"):
        score += 0.5
    return score


def tokens(text):
    """Stemmed tokens, in order, punctuation dropped."""
    return [_stem(m.group(0)) for m in _TOKEN_RE.finditer(str(text or ""))]


def content_tokens(text):
    """Tokens that carry meaning: stopwords removed."""
    return [t for t in tokens(text) if t not in _STOP]


def _norm(text):
    return " ".join(str(text or "").lower().split())


def _hit(token, vocabulary):
    """Exact stem, or a shared prefix long enough to be a word form.

    "prefer" and "preference" should meet; "pre" and "preference" should not.
    A token also meets a word from the same concept group ("internet" and
    "wifi"), which is what lets a paraphrase reach a stored fact.
    """
    if token in vocabulary:
        return True
    for group in _CONCEPT_INDEX.get(token, ()):
        if group & vocabulary:
            return True
    if len(token) < 4:
        return False
    return any(len(v) >= 4 and (v.startswith(token) or token.startswith(v))
               for v in vocabulary)


def _literal_hit(token, vocabulary):
    """Exact stem or shared prefix, without the concept widening."""
    if token in vocabulary:
        return True
    if len(token) < 4:
        return False
    return any(len(v) >= 4 and (v.startswith(token) or token.startswith(v))
               for v in vocabulary)


def _ts(value):
    if isinstance(value, (int, float)):
        return float(value)
    if not value:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


@dataclass(frozen=True)
class ContextItem:
    """One candidate fact, with the id that proves where it came from."""

    source_id: str
    kind: str
    text: str
    key: str | None = None
    value: str | None = None
    owner: str | None = None
    ts: float | None = None
    stale: bool = False
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError("unknown context kind: %r" % (self.kind,))
        if not self.source_id:
            raise ValueError("a context item needs a source id")

    def summary(self):
        out = {"source": self.source_id, "kind": self.kind}
        if self.key:
            out["key"] = self.key
        if self.stale:
            out["stale"] = True
        if self.meta.get("score") is not None:
            out["score"] = self.meta["score"]
        return out


@dataclass
class ContextEnvelope:
    """The selected context for one turn, plus why everything else was dropped."""

    query: str
    items: list = field(default_factory=list)
    dropped: dict = field(default_factory=dict)
    superseded: dict = field(default_factory=dict)
    budget: int = DEFAULT_BUDGET
    chars: int = 0
    ms: float = 0.0
    candidates: int = 0

    def __bool__(self):
        return bool(self.items)

    def sources(self):
        return [item.source_id for item in self.items]

    def is_empty(self):
        return not self.items

    def render(self):
        lines = []
        for index, item in enumerate(self.items, 1):
            lines.append('[S%d] %s (%s) "%s"'
                         % (index, item.source_id, item.kind, item.text))
        return "\n".join(lines)

    def summary(self):
        return {"items": len(self.items), "candidates": self.candidates,
                "chars": self.chars, "budget": self.budget,
                "ms": round(self.ms, 3), "dropped": dict(self.dropped),
                "sources": self.sources(),
                "superseded": dict(self.superseded)}


def _value_of(item):
    if item.value is not None:
        return str(item.value).strip()
    inferred = _infer_key_value(item.text)
    if inferred is not None:
        return inferred[1]
    return item.text.strip()


def _item_words(item):
    """Every word an item carries, key included."""
    return set(tokens(item.text)) | set(tokens(item.key or ""))


def _overlap(query_tokens, item):
    """How many query tokens this item can account for."""
    words = _item_words(item)
    return sum(1 for token in query_tokens if _hit(token, words))


def _multihop(start, pool, query_tokens, max_hops=2):
    """Follow a value that names another item's key, while the question asks.

    A two-step question ("what is my dentist's phone?") names the first
    subject, and the stored value for it ("Dr. Ana Ruiz") is the key of the
    row that holds the phone. The step is taken only when

    * the whole key of the next item is named by the current value, and
    * the next item accounts for a query token the chain has not covered,

    so "who is my dentist?" stops at the name instead of walking to the phone.
    """
    chain = [start]
    seen = {start.source_id}
    residual = {token for token in query_tokens
                if not _literal_hit(token, _item_words(start))}
    current = start
    for _hop in range(max_hops):
        if not residual:
            break
        value_words = set(tokens(_value_of(current))) - _STOP
        if not value_words:
            break
        best = None
        for other in pool:
            if other.source_id in seen:
                continue
            key_words = set(tokens(other.key or ""))
            if not key_words or not key_words <= value_words:
                continue
            words = _item_words(other)
            gain = {token for token in residual if _literal_hit(token, words)}
            if not gain:
                continue
            rank = (len(gain), len(key_words), other.meta.get("score", 0.0))
            if best is None or rank > best[0]:
                best = (rank, other, gain)
        if best is None:
            break
        _rank, other, gain = best
        chain.append(other)
        seen.add(other.source_id)
        residual -= gain
        current = other
    return chain


def _infer_key_value(text):
    """(key, value) from ordinary prose, or None.

    Session turns and document passages are not typed records, so their key is
    read from the sentence that states them: "my wifi is net7", "I prefer
    metric units", "warranty: started 03/09/26".
    """
    body = " ".join(str(text or "").split())
    m = re.search(r"\bmy\s+([A-Za-z][\w -]{0,40}?)\s+"
                  r"(?:is|are|was|were|=|:)\s+(.+)", body, re.I)
    if m:
        return m.group(1).strip().lower(), m.group(2).strip(" .")
    m = re.search(r"\bi\s+(?:prefer|like|use|always use|never use)\s+(.+)",
                  body, re.I)
    if m:
        return "preference", m.group(1).strip(" .")
    m = re.match(r"\s*([A-Za-z][\w -]{1,40}?)\s*:\s+(.+)", body)
    if m:
        return m.group(1).strip().lower(), m.group(2).strip(" .")
    return None


def _resolve_freshness(items):
    """Mark older assertions for the same key as stale, and map them forward.

    Only a group with a usable timestamp is ordered: two undated rows that
    disagree are a genuine conflict, and silently choosing one would be the
    guess this module exists to avoid.
    """
    groups = {}
    for index, item in enumerate(items):
        if not item.key:
            continue
        if item.kind not in ("record", "imprint", "memory") \
                and not item.meta.get("assertion"):
            continue
        groups.setdefault(_norm(item.key), []).append(index)
    out = list(items)
    superseded = {}
    for indexes in groups.values():
        if len(indexes) < 2:
            continue
        if all(out[i].ts is None for i in indexes):
            continue
        ordered = sorted(indexes, key=lambda i: (out[i].ts or 0.0,
                                                out[i].source_id))
        newest = ordered[-1]
        new_value = _norm(_value_of(out[newest]))
        for index in ordered[:-1]:
            old_value = _norm(_value_of(out[index]))
            if new_value and old_value == new_value:
                # The same value from a second source is corroboration, not a
                # displaced belief: both stay, and which one is the raw turn
                # and which the distilled memory does not matter.
                continue
            superseded[out[index].source_id] = out[newest].source_id
            meta = dict(out[index].meta)
            meta["superseded_by"] = out[newest].source_id
            out[index] = replace(out[index], stale=True, meta=meta)
    return out, superseded


def _compress(text, query_tokens, limit):
    """Keep the sentences that answer the question, in their original order."""
    body = " ".join(str(text or "").split())
    if len(body) <= limit:
        return body
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", body) if s]
    if not sentences:
        return body[:max(0, limit - 1)] + "\u2026"
    scored = []
    for index, sentence in enumerate(sentences):
        words = set(tokens(sentence))
        overlap = sum(1 for token in query_tokens if _hit(token, words))
        scored.append((overlap, -index, sentence))
    keep = set()
    used = 0
    for overlap, _neg, sentence in sorted(scored, reverse=True):
        if overlap == 0 and keep:
            break
        if used + len(sentence) + 1 > limit:
            continue
        keep.add(sentences.index(sentence))
        used += len(sentence) + 1
    if not keep:
        keep = {0}
    out = " ".join(sentences[i] for i in sorted(keep))
    if len(out) < len(body):
        out += " \u2026"
    return out[:limit]


def select(query, items, user=None, limit=None, now=None,
           per_kind=DEFAULT_PER_KIND, min_score=0.22):
    """Rank and pack items into a bounded, provenance-preserving envelope."""
    started = time.perf_counter()
    cap = budget() if limit is None else max(1, int(limit))
    now = time.time() if now is None else float(now)
    dropped = Counter()
    candidates = 0
    kept = []
    for item in items or []:
        if not isinstance(item, ContextItem):
            continue
        if not str(item.text or "").strip():
            dropped["empty"] += 1
            continue
        candidates += 1
        # An item with no owner is public state (organ facts, a shared
        # passage); an owned item from another user is never a candidate.
        if user is not None and item.owner is not None \
                and str(item.owner) != str(user):
            dropped["private"] += 1
            continue
        kept.append(item)
    kept, superseded = _resolve_freshness(kept)

    query_tokens = [t for t in content_tokens(query) if t not in _ASK]
    qset = set(query_tokens)
    scored = []
    # The Rust kernel does the part that scales with the item count (tokenize,
    # stem, idf, coverage, phrase, key hit); the tail terms and the packing
    # stay here because they are per-item constants.
    for item, (base, relevant) in zip(kept, _rust_base_scores(query, kept)):
        if not relevant and not item.meta.get("always"):
            dropped["irrelevant"] += 1
            continue
        scored.append((_tail_score(base, item, now), item))
    scored.sort(key=lambda pair: (-pair[0], _KIND_ORDER[pair[1].kind],
                                  pair[1].source_id))

    item_limit = max(80, min(240, cap // 3))
    counts = Counter()
    packed = []
    used = 0
    for score, item in scored:
        if item.stale:
            dropped["superseded"] += 1
            continue
        if score < min_score and not item.meta.get("always"):
            dropped["irrelevant"] += 1
            continue
        if counts[item.kind] >= per_kind and not item.meta.get("always"):
            dropped["kind_cap"] += 1
            continue
        text = _compress(item.text, qset, item_limit)
        cost = len(text) + len(item.source_id) + len(item.kind) + 8
        if used + cost > cap:
            dropped["budget"] += 1
            continue
        meta = dict(item.meta)
        meta["score"] = round(score, 3)
        packed.append(replace(item, text=text, meta=meta))
        counts[item.kind] += 1
        used += cost
    envelope = ContextEnvelope(query=query, items=packed,
                               dropped=dict(dropped), superseded=superseded,
                               budget=cap, candidates=candidates)
    envelope.chars = len(envelope.render())
    envelope.ms = (time.perf_counter() - started) * 1000.0
    return envelope


def answer(query, envelope):
    """The value the question asks for, cited, or an honest refusal.

    Returns a dict with either ``answer`` or ``reason``:

        {"answer": "net7", "source_id": "record:facts:3",
         "sources": [...], "correction": {"was": "net5", ...}}
        {"answer": None, "reason": "no_relevant_memory", "sources": []}
        {"answer": None, "reason": "conflicting_sources", "sources": [...]}
    """
    if not isinstance(envelope, ContextEnvelope) or not envelope.items:
        return {"answer": None, "reason": "no_relevant_memory", "sources": []}
    query_tokens = set(content_tokens(query)) - _ASK
    ranked = []
    for item in envelope.items:
        key_tokens = set(tokens(item.key or ""))
        # A literal (or shared-prefix) key hit is evidence; a concept hit
        # ("prefer" ~ "favourite") is a paraphrase guess. Weigh the first
        # higher so a paraphrase cannot outrank the item that names the ask.
        key_overlap = sum(
            (2 if _literal_hit(token, key_tokens) else 1)
            for token in query_tokens if _hit(token, key_tokens))
        text_tokens = set(tokens(item.text))
        text_overlap = sum(1 for token in query_tokens
                           if _hit(token, text_tokens))
        ranked.append((key_overlap, text_overlap, item))
    # A heading is an anchor for the text under it, not an assertion of its
    # own: it may ride in the envelope, but it never decides the answer.
    assertive = [row for row in ranked if not row[2].meta.get("heading")]
    best_key = max((row[0] for row in assertive), default=0)
    if best_key:
        group = [row for row in assertive if row[0] == best_key]
    else:
        # a document passage has no typed key: it may still be the evidence
        # the question needs, but only when it shares real words with it.
        floor = max(2, len(query_tokens) // 2)
        group = [row for row in assertive
                 if row[2].kind == "document" and row[1] >= floor]
        if not group:
            return {"answer": None, "reason": "no_relevant_memory",
                    "sources": []}
    fresh = [item for _k, _t, item in group if not item.stale]
    if not fresh:
        return {"answer": None, "reason": "no_relevant_memory",
                "sources": []}
    # An imprint is the consolidated view of what was said and written, so a
    # raw document passage is evidence for it, never a rival assertion: the
    # document was one of the sources the imprint already weighed.
    supporting = []
    if any(item.kind == "imprint" for item in fresh):
        supporting = [item.source_id for item in fresh
                      if item.kind == "document"]
        fresh = [item for item in fresh if item.kind != "document"]
    by_value = {}
    for item in fresh:
        by_value.setdefault(_norm(_value_of(item)), []).append(item)
    if len(by_value) > 1:
        # Document passages are evidence, not competing assertions. Chunks of
        # one file, or passages whose keys differ, corroborate each other; only
        # two documents asserting the same key with different values conflict.
        if all(item.kind == "document" for item in fresh):
            keys = {_norm(item.key or "") for item in fresh}
            files = {str(item.meta.get("doc")
                         or item.source_id.rsplit(":", 1)[0])
                     for item in fresh}
            if len(keys) > 1 or len(files) == 1:
                ranked_docs = sorted(
                    fresh, key=lambda item: (-_overlap(query_tokens, item),
                                             -item.meta.get("score", 0.0),
                                             item.source_id))
                winner = ranked_docs[0]
                return {"answer": _value_of(winner),
                        "source_id": winner.source_id,
                        "sources": [item.source_id for item in fresh],
                        "supporting": [item.source_id
                                       for item in ranked_docs[1:]]}
        dated = [item for item in fresh if item.ts is not None]
        if len(dated) == len(fresh):
            dated.sort(key=lambda item: (item.ts, item.source_id))
            winner = dated[-1]
            loser = dated[0]
            return {"answer": _value_of(winner),
                    "source_id": winner.source_id,
                    "sources": [item.source_id for item in fresh],
                    "correction": {"was": _value_of(loser),
                                   "now": _value_of(winner),
                                   "from": loser.source_id,
                                   "to": winner.source_id}}
        return {"answer": None, "reason": "conflicting_sources",
                "sources": [item.source_id for item in fresh]}
    winner = sorted(fresh, key=lambda item: (
        -item.meta.get("score", 0.0), item.source_id))[0]
    out = {"answer": _value_of(winner), "source_id": winner.source_id,
           "sources": [item.source_id for item in fresh]}
    if supporting:
        out["supporting"] = supporting
    corrected_from = [old for old, new in envelope.superseded.items()
                      if new == winner.source_id]
    if corrected_from:
        out["correction"] = {"from": corrected_from[0],
                             "to": winner.source_id}
    chain = _multihop(winner, [item for item in envelope.items
                              if not item.stale
                              and item.source_id != winner.source_id],
                      query_tokens)
    if len(chain) > 1:
        last = chain[-1]
        out.pop("correction", None)
        out.update({
            "answer": _value_of(last),
            "source_id": last.source_id,
            "sources": [item.source_id for item in chain],
            "evidence": [{"source_id": item.source_id, "text": item.text}
                         for item in chain],
            "hops": len(chain) - 1,
        })
    return out


def facts_line(envelope, max_chars=None):
    """The context as one prompt line for the decoder's facts block.

    Empty when there is nothing selected, so the no-context prompt is
    byte-identical to the one before this module existed.
    """
    if not isinstance(envelope, ContextEnvelope) or not envelope.items:
        return ""
    cap = int(os.environ.get(PROMPT_ENV) or DEFAULT_PROMPT_CHARS) \
        if max_chars is None else int(max_chars)
    # the facts line is part of the same envelope, so it cannot be wider than
    # the envelope's own budget even when a caller passes a larger max_chars
    cap = min(cap, budget())
    parts = []
    for index, item in enumerate(envelope.items, 1):
        parts.append("[S%d] %s" % (index, item.text))
    line = "context: " + " | ".join(parts)
    return line if len(line) <= cap else line[:max(0, cap - 1)] + "\u2026"


# ---------------------------------------------------------------------------
# collectors: a controller in, owner-tagged items out
# ---------------------------------------------------------------------------

def _record_text(tool, record):
    bits = []
    for key, value in record.items():
        if key in ("id",) or isinstance(value, (dict, list)) \
                or value in (None, ""):
            continue
        bits.append("%s=%s" % (key, str(value)[:60]))
    return "%s %s" % (tool, ", ".join(bits[:8]))


def _record_items(ctl, query, user, cap=4):
    tools = getattr(ctl, "tools", {}) or {}
    query_tokens = set(content_tokens(query))
    ranked = []
    for name, spec in tools.items():
        words = set(tokens(name + " " + " ".join(
            str(k) for k in (spec.get("keywords") or []))))
        overlap = sum(1 for token in query_tokens if _hit(token, words))
        if (spec or {}).get("unique_topic"):
            overlap += 1   # the owner's own statements are always a candidate
        if overlap:
            ranked.append((overlap, name))
    ranked.sort(key=lambda pair: (-pair[0], pair[1]))
    out = []
    for _overlap, name in ranked[:cap]:
        try:
            records = ctl._load(name)
        except Exception:
            continue
        for index, record in enumerate((records or [])[-25:]):
            if not isinstance(record, dict):
                continue
            key = (record.get("title") or record.get("item")
                   or record.get("who") or name)
            value = (record.get("value")
                     if (spec or {}).get("unique_topic") else None)
            out.append(ContextItem(
                source_id="record:%s:%s" % (name,
                                           record.get("id") or index),
                kind="record", text=_record_text(name, record),
                key=str(key), value=(str(value) if value is not None else None),
                owner=user,
                ts=_ts(record.get("updated") or record.get("created")
                       or record.get("valid_from")),
                meta={"tool": name}))
    return out


def _session_items(session_id, user, limit=20):
    """This session's turns plus earlier conversations of the same owner.

    The store is a file shared by sessions, and a caller with no session id
    used to mean "all of them". That is another user's conversation, so a
    turn without a session id has no session memory; earlier sessions are
    read only when their rows carry this owner.

    The rolling claim summary of evicted turns rides along: it is the only
    copy of a fact once the twenty-turn window has dropped its row, and it is
    owner-filtered by the store before it becomes an item.
    """
    if not session_id:
        return []
    try:
        import session_context as sc
        rows = sc.indexed_rows(session_id, limit=limit, user=user)
    except Exception:
        return []
    out = []
    # Earlier conversations of the same owner are memory too. Only rows that
    # carry this owner are read from other sessions: a legacy row without an
    # owner cannot be attributed, and guessing would leak the wrong person.
    try:
        other = sc.rows_by_session(owner=user)
    except Exception:
        other = {}
    prior = []
    for sid, session_rows in other.items():
        if sid == session_id:
            continue
        start = max(0, len(session_rows) - 10)
        for index, row in enumerate(session_rows[start:], start):
            prior.append((sid, index, row))
    for sid, index, row in prior:
        _session_row(out, sid, index, row, user, prior=True)
    for index, row in rows or []:
        _session_row(out, session_id, index, row, user, prior=False)
    out.extend(_summary_items(session_id, user))
    return out


def _summary_items(session_id, user):
    """Claim summaries as ordinary items, cited back to the turn they came from.

    A summary is a memory, not a record: it keeps the kind `imprint` so its
    own per-kind slot exists beside the raw rows, and its `cites` stay in
    `meta` so a rendered answer can name the turn and quote that produced it.
    """
    out = []
    try:
        import session_context as sc
        current = sc.summary_entries(session_id, user=user)
        prior = sc.summaries_by_session(owner=user)
    except Exception:
        return out
    for entry in current:
        _summary_item(out, session_id, entry, user)
    for sid, entries in prior.items():
        if sid == session_id:
            continue
        for entry in entries[-10:]:
            _summary_item(out, sid, entry, user, prior=True)
    return out


def _summary_item(out, session_id, entry, user, prior=False):
    owner = entry.get("owner")
    if owner is not None and str(owner) != str(user):
        return
    claim = str(entry.get("claim") or "").strip()
    if not claim:
        return
    key, value = _summary_key(claim)
    cites = [c for c in (entry.get("cites") or []) if isinstance(c, dict)]
    meta = {"summary": True, "cites": cites}
    if prior:
        meta["prior_session"] = True
    out.append(ContextItem(
        source_id="summary:%s:%s" % (session_id,
                                    entry.get("id") or entry.get("turn")),
        kind="imprint", text=claim, key=key, value=value, owner=user,
        ts=_ts(entry.get("ts")), meta=meta))


# The words that make a sentence a claim are not its topic: a key built from
# them would make "what did we decide?" match every decision ever summarised.
_SUMMARY_CUE = frozenset("""
decide decided decision agree agreed choose chose prefer like love hate
remember note keep mind forget plan next step todo deadline due going will
actually move moved change changed update updated switch switched reschedule
rescheduled now my our is are was were the a an to for about use using
""".split())
# A bare attribute frame is not a topic: "passport number" must not answer a
# question about a phone number just because both end in "number".
_GENERIC_KEY = frozenset("number name date id day time type".split())


def _summary_key(claim):
    """(key, value) for a claim: the stated fact, else its topic words only.

    A claim with no typed key still needs one to be readable by `answer`:
    the key is its content words without the cue that made it a claim, so a
    question about the topic matches and a question about the cue alone does
    not. The value stays None - the answer is the claim sentence itself.
    """
    inferred = _infer_key_value(claim)
    if inferred is not None:
        key = " ".join(token for token in str(inferred[0] or "").split()
                       if token.lower() not in _GENERIC_KEY)
        return (key or inferred[0], inferred[1])
    words = [token for token in content_tokens(claim)
             if token not in _SUMMARY_CUE][:4]
    return (" ".join(words) if words else None, None)


def _session_row(out, session_id, index, row, user, prior=False):
    if not isinstance(row, dict):
        return
    owner = row.get("owner")
    if owner is not None and str(owner) != str(user):
        return
    said = row.get("user") or ""
    heard = row.get("assistant") or ""
    text = " ".join(part for part in (
        ("user: " + said) if said else "",
        ("assistant: " + heard) if heard else "") if part)
    if not text:
        return
    key, value = _infer_key_value(said) or (None, None)
    meta = {"prior_session": True} if prior else {}
    out.append(ContextItem(
        source_id="memory:%s:%d" % (session_id, index),
        kind="memory", text=text, key=key, value=value, owner=user,
        ts=_ts(row.get("ts")), meta=meta))


def _imprint_items(user, query, cap=6):
    """Durable imprints of this owner, as ordinary context items.

    The imprint store filters by owner itself, so an item that arrives here
    already belongs to `user`; nothing from another workspace is a candidate.
    Off with the rest of the imprint lane, and a broken store is no context
    rather than a failed turn.
    """
    try:
        from core_py import memory_imprint
        if not memory_imprint.enabled():
            return []
        out = []
        for entry in memory_imprint.search(user or "default", query, limit=cap):
            out.append(ContextItem(
                source_id="imprint:%s" % entry.get("id"),
                kind="imprint",
                text=entry.get("text") or "%s: %s" % (
                    entry.get("key") or "", entry.get("value") or ""),
                key=entry.get("key"),
                value=entry.get("value"),
                owner=user,
                ts=entry.get("asserted_at"),
                meta={"imprint": True,
                      "importance": entry.get("importance"),
                      "salience": entry.get("salience")}))
        return out
    except Exception:
        return []


def _imprint_document(path, body, parts, user):
    """Let a document leave durable memories (opt-in, idempotent by content)."""
    try:
        from core_py import memory_imprint
        if not memory_imprint.enabled():
            return
        memory_imprint.imprint_document(
            path, owner=user or "default", body=body,
            sections=[{"section": "", "text": part} for part in parts])
    except Exception:
        pass


def _document_items(ctl, user, cap_files=MAX_DOC_FILES,
                    cap_chunks=MAX_DOC_CHUNKS):
    docs = getattr(ctl, "docs", None)
    if docs is None and hasattr(ctl, "_docs_reload"):
        try:
            ctl._docs_reload()
        except Exception:
            docs = None
        docs = getattr(ctl, "docs", None)
    if not isinstance(docs, dict):
        return []
    files = [str(path) for path in (docs.get("files") or [])
             if str(path)]
    out = []
    for path in files[:cap_files]:
        name = os.path.basename(path)
        try:
            if os.path.getsize(path) > 200_000:
                continue
            with open(path, encoding="utf-8", errors="replace") as handle:
                body = handle.read()
        except OSError:
            continue
        parts = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        _imprint_document(path, body, parts, user)
        for index, part in enumerate(parts[:6]):
            if len(out) >= cap_chunks:
                return out
            inferred = _infer_key_value(part)
            meta = {"doc": name, "path": path}
            # a heading alone is the anchor of the text under it, not a
            # statement: it stays a context item but never decides an answer
            if re.fullmatch(r"#{1,6}\s+\S[^\n]*", part):
                meta["heading"] = True
            out.append(ContextItem(
                source_id="doc:%s:%d" % (name, index), kind="document",
                text=part[:1200],
                key=(inferred[0] if inferred else name),
                value=(inferred[1] if inferred else None), owner=user,
                meta=meta))
    return out


def _organ_items(query=""):
    out = []
    try:
        from core_py import rebar_window
        out.append(ContextItem(
            source_id="organ:window", kind="organ",
            text=rebar_window.describe(), key="window",
            meta={"always": True}))
    except Exception:
        pass
    out.append(ContextItem(
        source_id="organ:date", kind="organ",
        text="today is " + time.strftime("%Y-%m-%d"), key="date",
        meta={"always": True}))
    words = set(tokens(query))
    if words & {"semantic", "router", "route", "routing", "head"}:
        try:
            from organ import semantic_route
            head = "present" if os.path.exists(
                semantic_route.DEFAULT_HEAD) else "absent"
            ckpt = "present" if os.path.exists(
                semantic_route.DEFAULT_CKPT) else "absent"
            out.append(ContextItem(
                source_id="organ:semantic", kind="organ",
                text="semantic router head %s, checkpoint %s"
                     % (head, ckpt), key="semantic",
                meta={"always": True}))
        except Exception:
            pass
    return out


def owner_for(ctl):
    """The person a turn's context belongs to.

    An organisation's shared workspace names the organisation, not the
    person asking: memory and session rows read under it would be handed to
    every member. The turn's actor is the authenticated person, and only a
    turn with no actor (a service turn) falls back to the workspace id.
    """
    return str(getattr(ctl, "actor", None) or getattr(ctl, "user", "default"))


def collect(ctl, query, user="default", session_id=None):
    """Every candidate this turn can reason from, owner-tagged."""
    items = []
    items.extend(_record_items(ctl, query, user))
    items.extend(_session_items(session_id, user))
    items.extend(_imprint_items(user, query))
    items.extend(_document_items(ctl, user))
    items.extend(_organ_items(query))
    return items


def build_for(ctl, query, user="default", session_id=None, limit=None,
              now=None):
    """Collect and select in one call, timing what it cost."""
    started = time.perf_counter()
    items = collect(ctl, query, user=user, session_id=session_id)
    envelope = select(query, items, user=user, limit=limit, now=now)
    envelope.ms = (time.perf_counter() - started) * 1000.0
    return envelope


# ---------------------------------------------------------------------------
# engine integration
# ---------------------------------------------------------------------------

_ABSTAIN_REASONS = ("no_tool", "no_action", "no_subject", "no_value",
                    "nonexistent", "no_record")


def answer_enabled():
    """Whether an abstention may be answered from the envelope.

    On by default: the lane's answer path is part of what it shipped. The
    switch exists so a measurement can keep the envelope (the facts line and
    the typed fields the decoder fuses) while removing the answer shortcut,
    which is the only way to tell the two effects apart.
    """
    raw = os.environ.get(ANSWER_ENV)
    if raw is None or not str(raw).strip():
        return True
    return str(raw).strip().lower() not in ("0", "off", "false", "no")


def answer_turn(ctl, text, result):
    """Consult the envelope when the ordinary pipeline had no answer.

    Only an abstention is touched: a deterministic answer is never second
    guessed by a memory lookup. With the lane off, or nothing selected, the
    result is returned unchanged - the no-context fallback is byte-identical.
    """
    if not enabled() or not answer_enabled():
        return result
    envelope = getattr(ctl, "_reason_ctx", None)
    if not isinstance(envelope, ContextEnvelope) or envelope.is_empty():
        return result
    if not isinstance(result, dict) or result.get("status") != "abstain" \
            or result.get("reason") not in _ABSTAIN_REASONS:
        return result
    found = answer(text, envelope)
    if found.get("answer"):
        cited = found.get("evidence") or [
            {"source_id": found["source_id"], "text": found["answer"]}]
        evidence = [{"source": "reason_context", "id": row["source_id"],
                     "verified": "selected"} for row in cited]
        out = {"status": "done", "tool": "context", "action": "query",
               "records": [{"id": row["source_id"], "text": row["text"]}
                           for row in cited],
               "answer": found["answer"],
               "rationale": ["[S%d] %s" % (i, item.source_id)
                             for i, item in enumerate(envelope.items, 1)],
               "source": "reason_context",
               "context_sources": found.get("sources") or [],
               "evidence": evidence,
               "note": "from stored context, not from a new record"}
        # The abstain path this replaces may have run the decoder (deep
        # fusion, injected memory rows). Keeping its trace is what makes the
        # turn auditable after the context answer: dropping it hides work
        # that was already paid for, and a benchmark could no longer tell
        # injection from no injection.
        if isinstance(result, dict) and result.get("fallback_trace"):
            out["fallback_trace"] = result["fallback_trace"]
        if found.get("hops"):
            out["context_hops"] = found["hops"]
        if found.get("correction"):
            out["correction"] = found["correction"]
            out["note"] = "corrected: %s" % found["correction"].get(
                "from", "an older entry")
        out["reasoning_context"] = envelope.summary()
        return out
    if found.get("reason") == "conflicting_sources":
        return {"status": "abstain", "reason": "conflicting_sources",
                "detail": "stored sources disagree and none is newer",
                "context_sources": found.get("sources") or [],
                "reasoning_context": envelope.summary()}
    if (os.environ.get(TRACE_ENV) or "").strip() == "1":
        traced = dict(result)
        traced["reasoning_context"] = envelope.summary()
        return traced
    return result


def records_for_bench(ctl, tool):
    """Small helper for suites: the tool's rows, never the real data root."""
    try:
        return ctl._load(tool) or []
    except Exception:
        return []
