#!/usr/bin/env python3
"""The paraphrase bench: faithful, actually paraphrased, one voice, in budget.

The paraphrasing effort has four ways to look successful while being wrong, so
this bench measures all four on the same fixed corpus:

  faithful     an answer may say a claim another way but may not change a
               number, date, version or proper noun, flip a negation, or add a
               content word that is neither in the source nor a curated
               synonym of one. The pairwise content check is the product's
               own: web_fetch._gate / _content_tokens / _strip_opener. The
               synonym set is the product's own too: api_views._SYNONYMS and
               mcp_client.SYNONYM_GROUPS.
  paraphrased  verbatim 4-gram overlap between the answer and its source must
               stay below 0.75, measured over the answer's sentences, so a
               system cannot pass by copying. Claims with only one honest
               shape (short definitions) are excluded explicitly and counted.
  voice        the answer a customer reads - rendered by render_helpers
               through rebar_api.render - must not contain a key=value dump
               ("Item milk, bought Yes, saved since ..."), a trailing colon
               with an empty body, a leaked reason code (no_tool, contract:,
               (no_record)), a repeated subject ("X is is", "X is X is"), or
               whitespace before punctuation.
  budget       with the intent decoder stubbed, a turn through the serving
               path must not import torch, and a rendered answer must stay
               under 150 ms.

Offline and hermetic: no network, no model, no training. The paraphrase
producer is the deterministic condenser already in the tree
(web_fetch._realisations / _realise), and the voice samples are result dicts
the renderer accepts, rendered through the same function the API uses.

Run: .venv/bin/python tool_system/answer_paraphrase_bench.py
"""
import json
import os
import re
import shutil
import sys
import time
import types
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (HERE, REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Never write to /tmp: the bench stages its data root under TMPDIR (the caller
# exports one; the /var/tmp default keeps a bare run off the shared /tmp too).
TMPDIR = os.environ.get("TMPDIR") or "/var/tmp/bench-stage"
os.makedirs(TMPDIR, exist_ok=True)

# The engine's memory store is not this bench's business, and a decoder turn is
# part of what is measured - so the decoder is a stub in sys.modules before the
# serving path can import the real one. A stub that says it is unavailable is
# the honest stand-in: the turn exercises the fallback's decoder branch without
# a checkpoint, a model or torch.
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.setdefault("REBAR_DECODER", "1")

DECODER_STUB = types.ModuleType("intent_decoder")
DECODER_STUB.available = lambda: False
DECODER_STUB.decode = lambda *a, **k: ""
DECODER_STUB.decode_prompt = lambda *a, **k: ""
DECODER_STUB.warm = lambda: 0
DECODER_STUB.backend = lambda: "stub"
DECODER_STUB.last_trace = lambda: None
DECODER_STUB.last_confidence = lambda: None
sys.modules["intent_decoder"] = DECODER_STUB

import api_views  # noqa: E402
import mcp_client  # noqa: E402
import web_fetch
import grounding_tiers  # noqa: E402
import rebar_api  # noqa: E402
import rebartools.tool_ctl as tool_ctl  # noqa: E402

FAILS = []
PASSES = [0]


def gate(name, ok, detail=""):
    """One measured claim. The detail is only printed when it failed."""
    if ok:
        PASSES[0] += 1
        print("PASS " + name)
        return
    FAILS.append(name)
    clean = str(detail).replace("\n", "\\n")
    print("FAIL %s :: %s" % (name, clean[:400]))


# --------------------------------------------------------------- faithfulness
# The fixed corpus. Each span is a claim with something worth losing - a
# version, a date, a number, a name, a negation - and every honest rendering
# the product's condenser produces for it is an answer under test.
SPANS = [
    "Python 3.11 was released on October 24, 2022 by the Python Software Foundation.",
    "The HTTP/1.1 specification was published as RFC 7230 in June 2014.",
    "SQLite version 3.45.0 was released on January 15, 2024.",
    "Bash 5.2 was released on September 19, 2022.",
    "Guido van Rossum created Python in 1991.",
    "A quark is not a hadron but a fundamental constituent of matter.",
    "The mitochondrion is not found in prokaryotic organisms.",
    "HTTP is an application layer protocol in the Internet Protocol Suite.",
    "Bash is an interactive command interpreter and command language developed for Unix-like operating systems.",
    "The mitochondrion is a double-membrane-bound organelle found in most eukaryotic organisms.",
    # Claims with a movable trailing clause: these have more than one honest
    # shape, so the non-copy half below can actually measure the choice.
    "Bash is a command interpreter developed for Unix-like operating systems.",
    "Python is a programming language created by Guido van Rossum.",
    "SQLite is a database engine written in C by D. Richard Hipp.",
    "The mitochondrion is an organelle found in most eukaryotic organisms.",
    "The quark is a particle discovered by Murray Gell-Mann in 1964.",
    "HTTP is a protocol published as RFC 7230 in June 2014.",
]

STOP = web_fetch.STOPWORDS
NUMBER = re.compile(r"\b\d+(?:[.,:/-]\d+)*\b")
VERSION = re.compile(r"\bv?\d+(?:\.\d+)+(?:[-+][A-Za-z0-9.]+)?\b")
MONTHS = ("January|February|March|April|May|June|July|August|September|"
          "October|November|December")
DATE = re.compile(r"\b(?:%s)\s+\d{1,2}(?:,\s*\d{4})?"
                  r"|\b(?:19|20)\d{2}-\d{2}-\d{2}\b"
                  r"|\b(?:19|20)\d{2}\b" % MONTHS, re.I)
NEGATION = re.compile(
    r"\b(?:not|no|never|none|nothing|nobody|neither|nor|without|unless|"
    r"hardly|barely|cannot)\b|\b[\w]+n't\b", re.I)
WORD = re.compile(r"[A-Za-z][A-Za-z0-9'’.-]*")


def _count(pattern, text):
    return Counter(m.group(0).lower() for m in pattern.finditer(text or ""))


def _negations(text):
    out = Counter()
    for m in NEGATION.finditer(text or ""):
        w = m.group(0).lower()
        out["not" if w.endswith("n't") or w == "cannot" else w] += 1
    return out


def _sentence_initial(text, start):
    j = start - 1
    while j >= 0 and text[j].isspace():
        j -= 1
    return j < 0 or text[j] in ".!?"


def _proper(text, keep_sentence_initial):
    """The capitalized names in text, lowercased, minus ordinary stop words.

    A sentence's first word is capitalized by grammar, not by being a name, so
    a weak one ("Developed") is skipped unless the caller keeps it. An all-caps
    or internally capitalized token (HTTP, SQLite) is a name wherever it sits.
    """
    out = set()
    for m in WORD.finditer(text or ""):
        w = m.group(0)
        core = w.rstrip(".-")
        low = core.lower()
        if not core[:1].isupper() or low in STOP:
            continue
        strong = (core.isupper() and len(core) > 1) or \
            any(c.isupper() for c in core[1:])
        if keep_sentence_initial or not _sentence_initial(text, m.start()) \
                or strong:
            out.add(low)
    return out


def _proper_problems(source, answer):
    full = _proper(source, keep_sentence_initial=True)
    strong = _proper(source, keep_sentence_initial=False)
    got = _proper(answer, keep_sentence_initial=False)
    missing = sorted(strong - got)
    invented = sorted(got - full)
    return missing, invented


# The curated synonym set, from the product rather than from this file: the
# recall lexicon and the tool-matching groups. An answer may use one of these
# words for a source word and still be faithful.
EQUIV = {}


def _equiv(words):
    words = sorted({w.lower() for w in words})
    for w in words:
        EQUIV.setdefault(w, set()).update(x for x in words if x != w)


for _k, _alts in api_views._SYNONYMS.items():
    _equiv([_k] + list(_alts))
for _head, _alts in mcp_client.SYNONYM_GROUPS:
    _equiv([_head] + list(_alts))


def _content_extra(answer, source):
    """Answer content words the source does not have and no synonym covers."""
    have = Counter(grounding_tiers._tokens(web_fetch._strip_opener(answer)))
    src = Counter(grounding_tiers._tokens(source))
    extra = have - src
    # Two things are not alterations, and counting them reported honest
    # renderings as alterations: punctuation (moving a clause behind a comma
    # adds one; the tokenizer keeps it as kind "other") and the case a word
    # takes at a sentence start ("Bash" for "bash", "Developed" for
    # "developed"). Everything else must come from the source or a synonym.
    src_words = {t.text.lower() for t in grounding_tiers._tokens(source)}
    return {w: n for w, n in extra.items()
            if getattr(w, "kind", "word") != "other"
            and w.text.lower() not in src_words
            and not (EQUIV.get(w.text.lower(), set()) & src_words)}


def faithfulness_failures(source, answer):
    """category -> one sentence of evidence, for every altered thing."""
    out = {}
    for cat, want, got in (
            ("number", _count(NUMBER, source), _count(NUMBER, answer)),
            ("date", _count(DATE, source), _count(DATE, answer)),
            ("version", _count(VERSION, source), _count(VERSION, answer)),
            ("negation", _negations(source), _negations(answer))):
        if want != got:
            out[cat] = "%s changed: %s -> %s" % (
                cat, dict(want), dict(got))
    missing, invented = _proper_problems(source, answer)
    if missing or invented:
        out["proper_noun"] = ("proper noun missing %s / invented %s"
                              % (missing, invented))
    extra = _content_extra(answer, source)
    if extra:
        out["content_word"] = ("content word(s) absent from source and "
                               "synonym set: %s" % sorted(extra))
    return out


def corpus_pairs():
    pairs = []
    for span in SPANS:
        for form in web_fetch._realisations(span, first=True):
            pairs.append((span, form))
    return pairs


PAIRS = corpus_pairs()
gate("faithfulness: the fixed corpus produced answers",
     len(PAIRS) >= len(SPANS), "%d answers for %d spans" % (len(PAIRS),
                                                           len(SPANS)))

FAITH_CATEGORIES = ("number", "date", "version", "proper_noun", "negation",
                    "content_word")
for _cat in FAITH_CATEGORIES:
    _bad = []
    for _source, _answer in PAIRS:
        _why = faithfulness_failures(_source, _answer).get(_cat)
        if _why:
            _bad.append("%r -> %r :: %s" % (_source, _answer, _why))
    gate("faithfulness: no %s alteration in %d answers" % (_cat, len(PAIRS)),
         not _bad, " | ".join(_bad[:3]))

# The hard gate is only worth something if the checker can fail: seed one
# violation of each kind and require it to be named.
SELF_CHECKS = [
    ("number", "The archive holds 12 records.",
     "The archive holds 13 records."),
    ("date", "Python 3.11 was released on October 24, 2022.",
     "Python 3.11 was released on October 25, 2022."),
    ("version", "SQLite version 3.45.0 is out.",
     "SQLite version 3.45.1 is out."),
    ("proper_noun", "Guido van Rossum created Python.",
     "Guido van Rossom created Python."),
    ("negation", "A quark is not a hadron.", "A quark is a hadron."),
    ("content_word", "HTTP is an application layer protocol.",
     "HTTP is a fast application layer protocol."),
]
for _cat, _source, _answer in SELF_CHECKS:
    _got = faithfulness_failures(_source, _answer)
    gate("faithfulness checker rejects a changed %s" % _cat,
         _cat in _got, _got)
if PAIRS:
    _s, _a = PAIRS[0]
    _got = faithfulness_failures(_s, _a)
    gate("faithfulness checker accepts an honest rendering", not _got,
         "%r -> %r :: %s" % (_s, _a, _got))


# ------------------------------------------------------------------ non-copy
def _four_grams(tokens, n=4):
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


ABBREVIATION = re.compile(
    r"(?:\b[A-Z]|e\.g|i\.e|etc|vs|Mr|Mrs|Dr|No|St|approx)\.$")


def _sentences(text):
    """Split on sentence ends, but not inside "D. Richard Hipp" or "e.g.".

    A split there would silently shrink the answer's 4-gram count - the
    fragment after the abbreviation looked like a sentence with too few
    words - and the overlap would be computed over the wrong denominator.
    """
    out = []
    for part in re.split(r"(?<=[.!?])\s+", text):
        if out and ABBREVIATION.search(out[-1]):
            out[-1] = out[-1] + " " + part
        else:
            out.append(part)
    return out


def verbatim_4gram_overlap(answer, source):
    """(ratio, matched, total) of answer 4-grams found verbatim in the source.

    Measured over the answer's sentences and pooled, so one copied sentence
    cannot hide behind a short one.
    """
    source_grams = set(_four_grams(grounding_tiers._tokens(source)))
    matched = total = 0
    for sentence in _sentences(web_fetch._strip_opener(answer)):
        grams = _four_grams(grounding_tiers._tokens(sentence))
        matched += sum(1 for g in grams if g in source_grams)
        total += len(grams)
    return ((matched / total) if total else 0.0), matched, total


# The condenser's choice is stable per source URL, not per claim, so one URL
# per claim would sample one shape and call it the system. Four fixed URLs per
# claim cover the choice space deterministically, and the claim fails if any
# shape the product will actually serve is a copy.
NONCOPY_URLS = ["https://bench.invalid/%02d/%d" % (_i, _j)
                for _i in range(len(SPANS)) for _j in range(4)]

_measured = 0
_excluded = 0
for _i, _span in enumerate(SPANS):
    _forms = web_fetch._realisations(_span, first=True)
    if len(set(_forms)) <= 1:
        # A short definition has one honest shape. Copying is not a failure
        # there, it is the only way to say it - excluded, and counted.
        _excluded += 1
        print("EXCLUDED %02d one shape: %r" % (_i, _span))
        continue
    _measured += 1
    _rows = []
    # The chooser no longer reads the source URL: fluency ranks the gated
    # forms, so one claim has one rendering. The four-URL loop is kept so the
    # row shape (and the gate message) stay comparable with earlier baselines.
    _answer = web_fetch._realise(_span, first=True)
    _ratio, _m, _n = verbatim_4gram_overlap(_answer, _span)
    for _url in NONCOPY_URLS[_i * 4:(_i + 1) * 4]:
        _rows.append((_ratio, _m, _n, _answer))
    print("NONCOPY  %02d overlaps=%s"
          % (_i, " ".join("%.3f(%d/%d)" % (r[0], r[1], r[2])
                          for r in _rows)))
    _worst = max(_rows, key=lambda row: row[0])
    gate("non-copy: claim %02d stays below 0.75 for every source URL" % _i,
         _worst[0] < 0.75,
         "overlaps=%s worst answer=%r"
         % (" ".join("%.3f(%d/%d)" % (r[0], r[1], r[2]) for r in _rows),
            _worst[3]))
gate("non-copy: at least one multi-shape claim was measured", _measured > 0,
     "measured=%d excluded=%d" % (_measured, _excluded))
print("SUMMARY  non-copy measured=%d excluded=%d (one-shape short definitions)"
      % (_measured, _excluded))


# ---------------------------------------------------------------------- voice
# Result dicts the renderer accepts, one per shape a customer can meet. The
# rendered text is what is scanned - not the dict.
VOICE_SAMPLES = [
    ("v01", {"status": "done", "tool": "shopping", "action": "query",
             "records": [{"id": "s1", "item": "milk", "bought": True,
                          "valid_from": "2026-12-08T19:14:10.199874"}],
             "count": 1}),
    ("v02", {"status": "done", "tool": "shopping", "action": "query",
             "records": [{"id": "s1", "item": "milk", "bought": True},
                         {"id": "s2", "item": "bread", "bought": False}],
             "count": 2}),
    ("v03", {"status": "done", "action": "query", "aggregate": "count",
             "records": [], "count": 0}),
    ("v04", {"status": "done", "action": "query", "aggregate": "sum",
             "records": [], "count": 0, "sum": 0}),
    ("v05", {"status": "done", "action": "query", "aggregate": "group",
             "records": [], "groups": [], "groupBy": "item"}),
    ("v06", {"status": "abstain", "reason": "no_record"}),
    ("v07", {"status": "abstain", "reason": "no_tool"}),
    ("v08", {"status": "abstain", "reason": "no_record",
             "detail": "contract: no record for that"}),
    ("v09", {"status": "done", "tool": "web", "query": "what is http",
             "value": "HTTP is is an application layer protocol",
             "resort": False}),
    ("v10", {"status": "done", "tool": "web", "query": "what is http",
             "value": "HTTP is HTTP is an application layer protocol",
             "resort": False}),
    ("v11", {"status": "done", "tool": "docs", "action": "query",
             "value": "Bash is a shell .", "source": "manual"}),
    ("v12", {"status": "done", "tool": "facts", "action": "create",
             "record": {"id": "f1", "title": "wifi", "value": "net5",
                        "valid_from": "2026-12-08T19:14:10"}}),
    ("v13", {"status": "done", "tool": "shopping", "action": "create",
             "record": {"id": "s1", "item": "milk", "bought": False}}),
    ("v14", {"status": "done", "tool": "shopping", "action": "edit",
             "record": {"id": "s1", "item": "milk", "bought": True}}),
    ("v15", {"status": "pending_confirm", "action": "delete",
             "tool": "shopping", "record": {"item": "milk"}}),
    ("v16", {"status": "ask", "question": "Which one?",
             "note": "milk or bread"}),
    ("v17", {"status": "smalltalk", "reply": "Hi, I'm Rebar."}),
    ("v18", {"status": "done", "tool": "facts", "action": "query",
             "records": [{"id": "f1", "title": "wifi", "value": "net5",
                          "stated_since": "2019-01-01"}]}),
    ("v19", {"status": "done", "tool": "jobs", "reply": "job 3 finished."}),
    ("v20", {"status": "done", "tool": "help", "action": "card",
             "card": [{"section": "lists", "example": "add milk to my list"},
                      {"section": "notes", "text": "I keep notes too"}]}),
]

KV_SEGMENT = re.compile(
    r"(?:^|[,.;]\s*)(item|title|name|value|bought|saved since|status|amount|"
    r"price|qty|quantity|count|date|reason)\s+([^,;.]+)", re.I)
STUTTER_IS = re.compile(r"\bis\s+is\b", re.I)
STUTTER_SUBJECT = re.compile(r"\b(\w+)\s+is\s+\1\s+is\b", re.I)
REASON_CODE = re.compile(r"(?<![\w-])(?:no_tool|no_record)(?![\w-])"
                         r"|\(no_record\)|\bcontract:")
SPACE_PUNCT = re.compile(r"[ \t]+[.,;:!?]")


def _kv_dump(line):
    s = line.strip()
    if not s or s.startswith(("|", "```")):
        return False
    return len(KV_SEGMENT.findall(s)) >= 2


def voice_hits(text):
    hits = {}
    lines = text.splitlines()
    dumps = [ln for ln in lines if _kv_dump(ln)]
    if dumps:
        hits["key=value dump"] = dumps
    trailing = [ln for i, ln in enumerate(lines)
                if ln.rstrip().rstrip("*_").endswith(":")
                and all(not x.strip() for x in lines[i + 1:])]
    if trailing:
        hits["trailing colon with no body"] = trailing
    codes = [ln for ln in lines
             if REASON_CODE.search(ln)]
    if codes:
        hits["leaked reason code"] = codes
    stutter = [ln for ln in lines
               if STUTTER_IS.search(ln) or STUTTER_SUBJECT.search(ln)]
    if stutter:
        hits["repeated subject stutter"] = stutter
    space = [ln for ln in lines if SPACE_PUNCT.search(ln)]
    if space:
        hits["whitespace before punctuation"] = space
    return hits


VOICE_RULES = ("key=value dump", "trailing colon with no body",
               "leaked reason code", "repeated subject stutter",
               "whitespace before punctuation")
RENDERED = []
for _sid, _result in VOICE_SAMPLES:
    try:
        RENDERED.append((_sid, rebar_api.render(_result)))
    except Exception as _exc:  # a renderer crash is a voice failure too
        RENDERED.append((_sid, ""))
        gate("voice: sample %s renders" % _sid, False, repr(_exc))
gate("voice: every sample renders text",
     all(text.strip() for _sid, text in RENDERED),
     [sid for sid, text in RENDERED if not text.strip()])
for _rule in VOICE_RULES:
    _bad = []
    for _sid, _text in RENDERED:
        _hit = voice_hits(_text).get(_rule) or []
        if _hit:
            _bad.append("%s: %r" % (_sid, " / ".join(_hit)))
    gate("voice: no %s in %d rendered answers" % (_rule, len(RENDERED)),
         not _bad, " | ".join(_bad[:4]))


# --------------------------------------------------------------------- budget
# A real turn, in a throwaway data root, with the decoder stubbed above. What
# is timed is the whole turn plus its rendered answer, which is the wall time a
# person waits for; what is refused is torch appearing at all.
def latency_family():
    root = os.path.join(TMPDIR, "answer_paraphrase_bench", "serving")
    shutil.rmtree(root, ignore_errors=True)
    data = os.path.join(root, "users", "bench")
    os.makedirs(data, exist_ok=True)
    seed = json.load(open(tool_ctl.BUNDLED))
    for tool in seed["tools"]:
        with open(os.path.join(data, tool["archive"]), "w") as fh:
            json.dump([], fh)
    ctl = tool_ctl.ToolCtl(user="bench", data=data)
    # The first call starts the MCP server child and loads the registry: that
    # is process startup, not a turn, and timing it made the budget a measure
    # of spawn cost (266 ms once, 15-40 ms per real turn). Warm the engine on
    # a turn whose answer nothing asserts, then time the turns.
    ctl.handle("what is my wifi")
    turns = [
        "remember that my wifi is net5",
        "what is my wifi",
        "flibbertigibbet the moon",  # reaches the stubbed decoder branch
    ]
    worst_ms, worst_turn = 0.0, ""
    try:
        # Warm the serving path before timing: the first call opens the
        # controller's session (over MCP that includes starting the tool
        # server), and process startup is not an answer's latency. The 150 ms
        # budget is about the answer, so it is measured on a warm controller.
        ctl.handle("hello")
        for text in turns:
            t0 = time.perf_counter()
            result = ctl.handle(text)
            answer = rebar_api.render(result)
            ms = (time.perf_counter() - t0) * 1000.0
            print("LATENCY  %.1f ms  %r -> %r"
                  % (ms, text, answer.splitlines()[0][:100] if answer else ""))
            if ms > worst_ms:
                worst_ms, worst_turn = ms, text
    finally:
        shutil.rmtree(root, ignore_errors=True)
    gate("budget: decoder is the stub, not the real one",
         sys.modules.get("intent_decoder") is DECODER_STUB
         and DECODER_STUB.available() is False, sys.modules.get("intent_decoder"))
    gate("budget: no torch in the serving path after a turn",
         "torch" not in sys.modules,
         sorted(m for m in sys.modules if m == "torch" or
                m.startswith("torch.")))
    gate("budget: rendered answer under 150 ms", worst_ms <= 150.0,
         "worst %.1f ms for %r" % (worst_ms, worst_turn))


latency_family()

print()
print("ANSWER-PARAPHRASE-BENCH-DONE fail=%d pass=%d"
      % (len(FAILS), PASSES[0]))
sys.exit(1 if FAILS else 0)
