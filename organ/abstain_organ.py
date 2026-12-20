"""Frozen deterministic abstention/veto organ.

This organ is deliberately separate from the answer producer, the model and the
tool adapter.  It reads only what the turn already has - the question, the
answer the producer returned, the evidence that answer cites and (when the
archive handle is available) whether the question's own terms exist in the
archive - and decides one thing: may this answer leave the system, or must the
turn abstain?

It is a policy, not an answer source and not a learned head:

* it never looks anything up and never rewrites the answer; a veto replaces it
  with an abstention and a named reason,
* its features are fixed and its weights and threshold are constants in this
  file, so the same inputs give the same decision on every run and every host,
* it never reads a gold label, a checker state, EM/F1 or the benchmark the turn
  came from.  ``archive_has`` is a predicate over the archive's own text, the
  same question a person could ask the archive.

Opt-in: ``REBAR_ABSTAIN_ORGAN=1`` (``on``/``yes``/``veto`` also enable).  With it
unset every entry point returns an allow decision and the caller's behaviour is
unchanged.  ``REBAR_ABSTAIN_ORGAN_DEBUG`` names a directory for one JSONL file
per process, written only when the organ runs, so a measurement can see the
features without changing the decision.

Owner isolation: the organ keeps no state between calls.  Per-owner settings
are passed in explicitly (``settings_for(owner, table)``) and an owner with no
entry gets the frozen default; nothing an owner decides is cached or reused for
another owner.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

#: Opt-in flag. Any of the truthy words enables the organ.
ENV = "REBAR_ABSTAIN_ORGAN"
TRUTHY = ("1", "on", "yes", "true", "veto")
#: Separate opt-in for the tool-call gate.  The answer veto and the tool veto
#: are different decisions with different measured costs, so deploying one
#: never silently deploys the other.
TOOLS_ENV = "REBAR_ABSTAIN_ORGAN_TOOLS"
#: Debug dump directory (one <pid>.jsonl per process).
DEBUG_ENV = "REBAR_ABSTAIN_ORGAN_DEBUG"

#: The frozen threshold.  A score at or above it vetoes the answer.
THRESHOLD = 0.60
#: A composed answer longer than this is prose, not an extractive claim: the
#: organ judges short values only.  Measured on LME, every preference answer a
#: veto would touch was 25+ tokens while every justified veto was <= 10.
MAX_ANSWER_TOKENS = 16

#: Fixed feature weights.  The table is the whole "model": eleven hand-set
#: numbers, each the fraction of the threshold one fully present feature can
#: account for.  They never change at runtime.
WEIGHTS = {
    "subject_absent": 0.60,
    "agg_no_number": 0.50,
    "year_for_count": 0.20,
    "num_unsupported": 0.10,
    "conj_missing": 0.10,
    "type_mismatch": 0.12,
    "anchor_gap": 0.08,
    "support_gap": 0.05,
    "ambiguous": 0.05,
    "echo": 0.03,
    "hedge": 0.03,
}

#: Reason codes, one per feature (first match by contribution wins).
REASONS = {
    "subject_absent": "the question's own subject is not in the archive",
    "agg_no_number": "a count is asked and the evidence holds no number",
    "year_for_count": "a calendar year is not a count of something",
    "num_unsupported": "the answer states a number the evidence never states",
    "conj_missing": "the answer covers none of the things the question joined",
    "type_mismatch": "the answer is not the shape the question asked for",
    "anchor_gap": "the evidence does not mention the question's subject",
    "support_gap": "the answer's words are not in the cited evidence",
    "ambiguous": "the evidence holds several values for the same question",
    "echo": "the answer only repeats the question",
    "hedge": "the answer itself says it is unsure",
}

#: Same word list the consumer treats as question syntax rather than content.
STOP = frozenset("""
a an and are as at be been but by can could did do does for from had has have
how i if in into is it its just me my of on or our so that the their them then
there these they this to was we were what when where which who why will with
would you your
""".split())

#: Numbers the archive writes as words; the organ compares values, not spelling.
NUM_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
    "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18",
    "nineteen": "19", "twenty": "20", "thirty": "30", "forty": "40",
    "fifty": "50", "sixty": "60", "seventy": "70", "eighty": "80",
    "ninety": "90", "hundred": "100",
}

#: Words that look like names (capitalised, long, possessive) but carry no
#: subject: question syntax, generic verbs and nouns, and the calendar words
#: every question uses.  A term here is never asked of the archive.
GENERIC_TERMS = frozenset("""
about actually after again ago all also always and answer any anything
around asked before both but can city could current currently day days did
different discuss discussed does doing done down during each earlier even
ever every first following for found from get gets give given goes going
got had has have having here how however information instead into its just
know known last later least less like long made make many may maybe mean
meant mention mentioned might minute minutes month months more most much
must name need needed never new next none not now number off often old once
one only or other our over own part past people per perhaps person place
please possible previous previously probably project provide provided
question quite rather really recommend recommended recently relate related
remember remind said same say says see seem seen several should since some
something sometimes soon still stuff such sure take taken tell than thank
that the their them then there these they thing things think this those
though thought through time times today together told too took total try
tried trip turn two under unit until up upon us use used using very want
wanted was way week weeks well went were what when where whether which
while who why will with within without word work would year years yet you
your united states january february march april may june july august
september october november december monday tuesday wednesday thursday friday
saturday sunday
""".split())

_HEDGE = re.compile(
    r"\b(?:i (?:do not|don't) know|not sure|unsure|maybe|perhaps|"
    r"i (?:cannot|can't) (?:say|tell|know)|no information|unclear|"
    r"might be|could be)\b", re.I)
_DATE = re.compile(
    r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b|"
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b|"
    r"\b(?:yesterday|today|tomorrow|last|next|ago|this)\b", re.I)
_ASK_NUM = re.compile(r"\bhow (?:many|much|long|often|old)\b", re.I)
_ASK_DATE = re.compile(r"\b(?:when|what (?:year|date|time)|which (?:year|date))\b",
                       re.I)
_NUM = re.compile(
    r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![\w.])")
#: A comparison/aggregation marker: the question joins two or more things.
_JOIN = re.compile(r"\b(?:and|or|both|total|combined|altogether)\b", re.I)
#: A question that asks for a quantity combined over several facts.
_AGGREGATE = re.compile(
    r"\b(?:how (?:many|much|long|often|old)|total|in total|altogether|sum|"
    r"combined|average)\b", re.I)
#: Question syntax of a quantity question: it names the request, not the fact.
AGG_WORDS = frozenset("""
how many much long often old total altogether sum combined average first
second last next did do does have has had was were is are am will would can
could should my i me we you your in on at for from to of the a an and or but
when what which who where why before after during between this that these
those there it its as by with about over under more most less least than then
if so just also any some all each every other another own same such no not
only very too up down out off again once twice time times
""".split())
#: A teaching/confirmation turn writes a fact; its acknowledgement is not an
#: answer to a question and must never be vetoed (the write already happened
#: and the person is owed its confirmation).
_TEACH = re.compile(
    r"^\s*(?:remember|note|save|store|keep|record|log)\b|\bremember that\b",
    re.I)
#: Possessive premise: "my 30-gallon tank", "my hamster".
_PREMISE = re.compile(
    r"\bmy ([a-z0-9][a-z0-9' -]{1,48}?)"
    r"(?=\s+(?:is|are|was|were|did|do|does|have|has|had|in|on|at|for|from|to|"
    r"with|about|when|before|after|during|while)\b|\s*[?,.;]|$)", re.I)


# ---------------------------------------------------------------- settings
@dataclass(frozen=True)
class Settings:
    """One owner's frozen configuration (never mutated after construction)."""

    enabled: bool = True
    threshold: float = THRESHOLD
    weights: tuple = tuple(sorted(WEIGHTS.items()))

    def weight(self, name):
        for key, value in self.weights:
            if key == name:
                return value
        return 0.0


DEFAULT_SETTINGS = Settings()


def settings_for(owner, table=None):
    """The settings an owner gets: their explicit entry, else the default.

    ``table`` is a mapping supplied by the caller.  There is no module-level
    registry, so one owner's entry can never leak into another's decision and
    a test can prove it by passing two tables and comparing.
    """
    if table and owner is not None:
        got = table.get(owner)
        if isinstance(got, Settings):
            return got
    return DEFAULT_SETTINGS


def enabled(environ=None):
    return ((environ or os.environ).get(ENV) or "").strip().lower() in TRUTHY


def tools_enabled(environ=None):
    """The tool-call gate is a second opt-in (``REBAR_ABSTAIN_ORGAN_TOOLS``)."""
    env = environ or os.environ
    return enabled(env) and (env.get(TOOLS_ENV) or "").strip().lower() in TRUTHY


# ---------------------------------------------------------------- decisions
@dataclass(frozen=True)
class Decision:
    """A veto or an allow, with the features and contributions behind it."""

    veto: bool
    score: float
    reason: str = ""
    features: dict = field(default_factory=dict)
    contributions: dict = field(default_factory=dict)
    detail: str = ""

    def trace(self):
        return {"verdict": "abstain" if self.veto else "answer",
                "score": round(self.score, 4), "reason": self.reason,
                "detail": self.detail,
                "features": {k: round(float(v), 4)
                             for k, v in sorted(self.features.items())},
                "contributions": {k: round(float(v), 4)
                                  for k, v in sorted(self.contributions.items())}}


ALLOW = Decision(False, 0.0)


# ---------------------------------------------------------------- text
def words(text):
    """Lowercase alphanumeric tokens (a date keeps its parts separate)."""
    return re.findall(r"[a-z0-9]+", str(text or "").lower())


def stem(word):
    """Deterministic light stemmer: plural and verb endings, nothing else.

    Both sides of every comparison run through this same function, so a
    consistent over-strip is harmless while an asymmetric rule would not be.
    """
    if word.isdigit():
        return word
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[:-len(suffix)]
    return word


def tokens(text):
    return [stem(w) for w in words(text)]


def content(text):
    return [w for w in tokens(text) if w not in STOP]


def numbers(text):
    out = []
    for match in _NUM.finditer(str(text or "")):
        raw = match.group(1).replace(",", "")
        if "." in raw:
            raw = raw.rstrip("0").rstrip(".")
        out.append(raw)
    for word in words(text):
        if word in NUM_WORDS:
            out.append(NUM_WORDS[word])
    return out


def asked_shape(question):
    if _ASK_NUM.search(question):
        return "number"
    if _ASK_DATE.search(question):
        return "date"
    return "text"


def answer_shape(answer):
    text = str(answer or "").strip()
    if not text:
        return "empty"
    if numbers(text) or re.search(r"\b(?:once|twice|daily|weekly|monthly|"
                                 r"every)\b", text, re.I):
        return "number"
    if _DATE.search(text):
        return "date"
    return "text"


def _variants(word):
    """Inflection bases to try when the archive lacks ``word`` exactly.

    Derivational suffixes only ("attendance" -> "attend", "collection" ->
    "collect"); the base must stay long enough to be a word.
    """
    out = []
    for suffix in ("ance", "ence", "ment", "tion", "sion", "ness", "ity",
                   "ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            out.append(word[:-len(suffix)])
    return out


def matches(word, available):
    """True when ``word`` is in ``available`` or shares a >=4-char prefix.

    The organ's own stemmer is deliberately light, so "bake"/"baked" and
    "meeting"/"meet" must still match; a 4-char floor keeps "car" out of
    "career" while allowing every inflected form of a word.
    """
    if word in available:
        return True
    if len(word) < 4:
        return False
    return any(len(other) >= 4 and (other.startswith(word)
                                   or word.startswith(other))
               for other in available)


def _coverage(wanted, available):
    """Length-weighted fraction of ``wanted`` matched in ``available``.

    Longer words carry more of a question's identity than short ones, so a
    missing proper noun costs more than a missing helper noun.
    """
    wanted = list(dict.fromkeys(wanted))
    denom = sum(len(w) for w in wanted)
    if not denom:
        return 1.0
    return sum(len(w) for w in wanted if matches(w, available)) / denom


def _conjunct_terms(question):
    """The terms a joined question compares, e.g. 'Hawaii and Seattle'.

    Capitalised words are the strongest signal; when the question has none,
    the longest content words beside the join are used instead.
    """
    if not _JOIN.search(question):
        return []
    caps = []
    for i, match in enumerate(re.finditer(r"[A-Za-z][A-Za-z0-9'-]+", question)):
        raw = match.group(0)
        if i > 0 and raw[0].isupper() and raw.lower() not in STOP:
            caps.append(raw)
    if caps:
        return list(dict.fromkeys(caps))
    parts = re.split(r"\b(?:and|or|both)\b", question, flags=re.I)
    out = []
    for part in parts:
        cand = [w for w in content(part) if len(w) >= 4]
        if cand:
            out.append(max(cand, key=len))
    return out if len(out) >= 2 else []


def subject_terms(question):
    """The words a question asserts something about: names, ids, premises.

    Three strong shapes only - a capitalised word inside the sentence, a term
    carrying digits, a noun inside "my ..." - with generic vocabulary filtered
    out.  Longest-content-word heuristics were measured to add noise (they
    pick "currently" as often as a name), so they are deliberately absent.
    """
    raw = []
    for i, match in enumerate(re.finditer(r"[A-Za-z][A-Za-z0-9'-]+", question)):
        word = match.group(0)
        if i > 0 and word[0].isupper():
            raw.append(word)
    raw += re.findall(r"\b[A-Za-z0-9][A-Za-z0-9'-]*\d[A-Za-z0-9'-]*\b",
                      question)
    for match in _PREMISE.finditer(question):
        raw += match.group(1).split()
    out = []
    for word in raw:
        word = re.sub(r"'s$", "", word.lower().strip("'-"))
        if (len(word) >= 3 and word not in GENERIC_TERMS
                and word not in STOP and word not in out):
            out.append(word)
    return out[:8]


def asked_aggregate(question):
    """True when the question asks for a quantity over one or more facts."""
    return bool(_AGGREGATE.search(str(question or "")))


# ---------------------------------------------------------------- answer veto
def answer_features(question, answer, evidence_texts, archive_has=None):
    """The fixed feature vector for one produced answer.

    ``evidence_texts`` are the passages the answer cites (strings).  The
    ``archive_has`` predicate, when given, answers "does the archive mention
    this word" over the archive itself - never a gold label.
    """
    evidence = "\n".join(str(e) for e in (evidence_texts or []) if e)[:20000]
    ev = set(tokens(evidence))
    q_content = list(dict.fromkeys(content(question)))
    a_content = list(dict.fromkeys(content(answer)))

    subjects = subject_terms(question)
    missing = []
    subject_absent = 0.0
    if archive_has is not None and subjects:
        # None means "the archive cannot say", never "absent": an unknown
        # term is kept out of both sides of the fraction.
        presence = {w: archive_has(w) for w in subjects}
        # A word the archive lacks in one inflection may still be attested in
        # another: "attendance" is absent while "attend" is everywhere.  Only
        # a word absent in every variant counts as missing, and a variant only
        # rescues (never condemns), so this can only lower a false veto.
        for word in [w for w, got in presence.items() if got is False]:
            if any(archive_has(v) for v in _variants(word)):
                presence[word] = True
        known = [w for w, got in presence.items() if got is not None]
        missing = [w for w in known if presence[w] is False]
        subject_missing = len(missing) / len(known) if known else 0.0
        # The archive is authoritative: one term it lacks is enough.
        subject_absent = 1.0 if missing else 0.0
    elif ev:
        # Without the archive's attestation the cited evidence is all the turn
        # holds, and retrieval is partial: one unretrieved term is not proof
        # the archive lacks it.  The fraction keeps a fully missing subject at
        # the archive weight while a single miss stays below the threshold.
        missing = [w for w in subjects if not matches(stem(w), ev)]
        subject_missing = (len(missing) / len(subjects)) if subjects else 0.0
        subject_absent = subject_missing
    else:
        subject_missing = 0.0

    conj = _conjunct_terms(question)
    conj_missing = _missing_fraction(conj, ev) if ev else 0.0

    aggregate = 1.0 if asked_aggregate(question) else 0.0
    agg_no_number = 0.0
    if aggregate and not numbers(evidence):
        # A count is asked and the evidence the turn holds never states a
        # number: any numeric answer would be invented, not read.
        agg_no_number = 1.0

    answer_nums = numbers(answer)
    evidence_nums = set(numbers(evidence))
    num_unsupported = (sum(1 for n in answer_nums if n not in evidence_nums)
                       / len(answer_nums)) if answer_nums else 0.0

    ask, shape = asked_shape(question), answer_shape(answer)
    type_mismatch = 0.0
    if ask == "number" and shape not in ("number",):
        type_mismatch = 1.0
    elif ask == "date" and shape not in ("date",):
        type_mismatch = 1.0
    year_for_count = 0.0
    if (ask == "number" and shape == "number"
            and re.fullmatch(r"\d{4}", str(answer).strip())
            and 1900 <= int(str(answer).strip()) <= 2100):
        # a bare calendar year is a date, not a count of something
        year_for_count = 1.0

    anchor_gap = 1.0 - _coverage(q_content, ev) if ev else 0.0
    support_gap = 1.0 - _coverage(a_content, ev) if (ev and a_content) else 0.0

    # several different numbers on lines that mention the question: the
    # evidence does not single one out, so a numeric answer is a choice.
    ambiguous = 0.0
    if ev and numbers(answer):
        candidates = set()
        for line in evidence.split("\n")[:200]:
            line_tokens = set(tokens(line))
            if any(w in line_tokens for w in q_content):
                candidates.update(numbers(line))
        ambiguous = min(1.0, max(0, len(candidates) - 1) / 3.0)

    echo = 1.0 if (a_content and set(a_content) <= set(q_content)) else 0.0
    hedge = 1.0 if _HEDGE.search(str(answer)) else 0.0

    return {
        "subject_absent": subject_absent,
        "subject_missing": round(subject_missing, 4),
        "agg_no_number": agg_no_number,
        "year_for_count": year_for_count,
        "num_unsupported": round(num_unsupported, 4),
        "conj_missing": round(conj_missing, 4),
        "type_mismatch": type_mismatch,
        "anchor_gap": round(anchor_gap, 4),
        "support_gap": round(support_gap, 4),
        "ambiguous": round(ambiguous, 4),
        "echo": echo,
        "hedge": hedge,
    }


def _missing_fraction(terms, available):
    terms = [t for t in terms if t]
    if not terms:
        return 0.0
    return sum(1 for t in terms if t not in available) / len(terms)


def decide_answer(question, answer, evidence_texts=(), archive_has=None,
                   owner=None, settings=None, status="answer"):
    """Veto an answer the frozen rule does not trust; otherwise allow it.

    A non-answer status (an abstention the producer already made) and an empty
    answer are allowed: this organ only withholds answers, it never invents
    one and never turns an abstention into an answer.
    """
    cfg = settings or DEFAULT_SETTINGS
    if not cfg.enabled or status not in ("answer", "conflict"):
        return ALLOW
    if not str(answer or "").strip() or _TEACH.search(str(question)):
        return ALLOW
    if len(content(answer)) > MAX_ANSWER_TOKENS:
        return ALLOW
    features = answer_features(question, answer, evidence_texts, archive_has)
    # Unweighted diagnostic features stay in the trace but contribute
    # nothing; a contribution is always a weighted term.
    contributions = {name: cfg.weight(name) * value
                     for name, value in features.items() if cfg.weight(name)}
    score = sum(contributions.values())
    if score < cfg.threshold:
        return Decision(False, score, "", features, contributions)
    best = max(contributions.items(), key=lambda kv: (kv[1], kv[0]))[0]
    return Decision(True, score, REASONS.get(best, best), features,
                    contributions)


# ---------------------------------------------------------------- tool veto
#: A tool call is vetoed below this relevance; fixed like THRESHOLD.
#: Calibrated on the synthetic relevance set in the gate suite: a clearly
#: fitting function scores >= 0.22, an unrelated one 0.00, so 0.12 withholds
#: only calls with essentially no lexical or argument support.  Measured on
#: BFCL it is deliberately conservative - see the finding report.
TOOL_THRESHOLD = 0.12
TOOL_WEIGHTS = {"name": 0.40, "desc": 0.25, "param": 0.20, "args": 0.15}


def function_relevance(question, spec, calls=()):
    """How well a provided function fits the request (0..1), fixed weights."""
    q = set(content(question))
    if not q:
        return 0.0
    name = set(content(str(spec.get("name") or "").replace("_", " ")))
    desc = set(content(spec.get("description") or ""))
    params = spec.get("parameters") or {}
    props = params.get("properties") or {}
    param_words = set()
    for key, value in props.items():
        param_words.add(stem(str(key).lower()))
        if isinstance(value, dict):
            param_words |= set(content(value.get("description") or ""))
    name_hit = len(q & name) / max(1, len(name))
    desc_hit = len(q & desc) / max(1, len(desc))
    param_hit = len(q & param_words) / max(1, len(param_words))
    called = [c for c in calls or [] if spec.get("name") in c]
    arg_hit = 0.0
    if called:
        values = []
        for call in called:
            for value in (call.get(spec.get("name")) or {}).values():
                values += content(value if isinstance(value, str) else str(value))
        if values:
            qt = set(tokens(question))
            arg_hit = sum(1 for v in values if v in qt) / len(values)
    return (TOOL_WEIGHTS["name"] * name_hit + TOOL_WEIGHTS["desc"] * desc_hit
            + TOOL_WEIGHTS["param"] * param_hit + TOOL_WEIGHTS["args"] * arg_hit)


def decide_tools(question, functions, calls=(), owner=None, settings=None):
    """Veto proposed calls when no provided function fits the request.

    It only withholds calls: an empty proposal is allowed unchanged, and a
    function above the frozen relevance threshold keeps every call made to it.
    """
    cfg = settings or DEFAULT_SETTINGS
    if not cfg.enabled or not calls:
        return ALLOW
    specs = [f for f in functions or [] if isinstance(f, dict)]
    if not specs:
        return ALLOW
    scores = {str(s.get("name")): function_relevance(question, s, calls)
              for s in specs}
    best_name, best = max(scores.items(), key=lambda kv: kv[1])
    called = {name for call in calls for name in call}
    kept = {n: v for n, v in scores.items() if n in called}
    if kept and max(kept.values()) >= TOOL_THRESHOLD:
        return Decision(False, max(kept.values()), "", {"best": best}, {},
                        best_name)
    return Decision(True, best, "no provided function fits the request",
                    {"best": round(best, 4),
                     "called_best": round(max(kept.values()), 4) if kept else 0.0},
                    {}, best_name)


# ---------------------------------------------------------------- debug
def debug_dump(kind, payload, environ=None):
    """Append one JSON line to ``$REBAR_ABSTAIN_ORGAN_DEBUG/<pid>.jsonl``.

    One file per process, opened append-only per call: concurrent workers
    never share a handle and a short line is written atomically by the OS.
    """
    import json
    root = (environ or os.environ).get(DEBUG_ENV)
    if not root:
        return
    try:
        os.makedirs(root, exist_ok=True)
        line = json.dumps({"kind": kind, **payload}, ensure_ascii=False,
                          sort_keys=True)
        with open(os.path.join(root, "%d.jsonl" % os.getpid()), "a",
                  encoding="utf-8") as fh:
            fh.write(line[:20000] + "\n")
    except Exception:
        pass  # a debug dump never changes a decision
