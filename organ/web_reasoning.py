"""web_reasoning: a multi-hop reader between web search and an answer.

Why this exists
---------------
``web_research`` answers one query with one search and a research brief.
A multi-hop question -- "who is the richest billionaire from the country
that produces the most expensive tea?" -- is not one lookup: the tea must
be found first, its country second, and only then the billionaire.  A
brief also is not an answer: the official BFCL v4 web categories score
whether the asked value appears in the reply.

This organ is the reader that search alone does not provide:

``plan_question``
    Reads the question's own grammar into an ordered hop plan.  Nested
    descriptors (relative clauses, prepositional chains) are executed
    innermost first; the asked target runs last.  Dates, parentheticals
    and context sentences are carried to the hop that needs them.  It is
    a rule set: no dataset, question id or gold answer is known here.
``run_web_reasoning``
    Executes the plan against a caller-supplied search/fetch interface.
    Each hop's pages become sentences, sentences are ranked against the
    hop query, one entity per hop is resolved, and the next query is
    composed from it.  The final answer is selected over all hops'
    evidence, typed by what the question asks for.
``provenance``
    Every proposed value keeps the sentence and URL that contain it.  A
    value no passage contains is never proposed, so the reply can always
    be checked against its sources.

The organ is deterministic and network-free: the caller owns search and
fetch.  ``tool_system/bfcl_v4_official.py`` is one caller; a research
loop or a chat tool can be another.
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

#: One search returns at most this many hits for a hop.
DEFAULT_RESULTS = 6
#: Sentences kept per hop after ranking.
HOP_PASSAGES = 12
#: Query terms that the passage's own title/url repeats are weighted less:
#: inside a page about that entity every sentence matches them, so the
#: order should follow the rarer query terms ("producer", "born", ...).
_TITLE_TERM_WEIGHT = 0.35
#: Resolved values carried from one hop into the next query.
RESOLVED_KEEP = 5

# ---------------------------------------------------------------------------
# text primitives
# ---------------------------------------------------------------------------
_STOPWORDS = frozenset("""
a an the and or but if then than that this these those of in on at to for from by
with without about into over under again further once here there when where why how
all any both each few more most other some such no nor not only own same so too very
can will just should now is are was were be been being have has had do does did doing
would could might must may shall you your yours he him his she her hers it its they
them their theirs we us our ours i me my mine who whom whose which what while as also
per via s t
""".split())

#: Words that never help a search query: the question's own scaffolding.
_QUERY_SKIP = _STOPWORDS | frozenset("""
format answer following question please give provide according
""".split())

_WH_WORDS = frozenset("who whom whose what which when where why how".split())
_AUX_VERBS = frozenset("""
is are was were be been being has have had do does did can could will would should
may might must shall win won wins play played plays
""".split())
_CLAUSE_VERBS = _AUX_VERBS | frozenset("""
attend attended attends study studied studies graduate graduated graduates born live
lived lives die died dies find found founded write wrote written paint painted start
started become became serve served work worked direct directed receive received get
got earn earned complete completed marry married have had
""".split())
_MONTHS = frozenset("""
january february march april may june july august september october november december
""".split())
_DAYS = frozenset("""
monday tuesday wednesday thursday friday saturday sunday
""".split())

_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9&'’.\-]*")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
_SPACE_RE = re.compile(r"\s+")


def _has_clause_verb(text: str) -> bool:
    toks = re.findall(r"[A-Za-z]+", (text or "").lower())
    return any(t in _CLAUSE_VERBS for t in toks)


def norm_space(text: str) -> str:
    """One-line, trimmed text (matches how evidence is quoted)."""
    return _SPACE_RE.sub(" ", text or "").strip()


def sentences(text: str) -> List[str]:
    """Sentence split that keeps abbreviation fragments together."""
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(text or "") if p.strip()]
    out: List[str] = []
    for part in parts:
        if out and len(part) < 25 and not re.search(r"\d", part):
            # "U.S." / "Dr." split a sentence; glue the fragment back.
            out[-1] = out[-1] + " " + part
        else:
            out.append(part)
    return out


def words(text: str) -> List[str]:
    return _WORD_RE.findall(text or "")


def _stem(word: str) -> str:
    """A small suffix stemmer; exact morphology is not needed for ranking."""
    w = word.lower().strip("'’. -")
    if len(w) <= 3:
        return w
    if w.endswith("ies"):
        return w[:-3] + "y"
    if w.endswith(("sses", "ches", "shes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    if w.endswith("ing") and len(w) > 5:
        return w[:-3]
    if w.endswith("ed") and len(w) > 4:
        return w[:-2]
    return w


def stems(text: str) -> Set[str]:
    return {_stem(w) for w in words(text) if len(w) > 1}


_QUERY_PUNCT_RE = re.compile(r"[?¿!¡\"“”]+")


def _sanitize_query(text: str) -> str:
    """Keyword-shaped query text.

    A question mark is meaningful to a reader, not to a search engine: some
    backends answer a query containing one with the requester's locale home
    page.  Punctuation that changes a query's meaning is dropped here.
    """
    return norm_space(_QUERY_PUNCT_RE.sub(" ", text or ""))


def content_words(text: str) -> List[str]:
    """Question/query words in order, stopwords dropped, duplicates kept once."""
    out: List[str] = []
    seen: Set[str] = set()
    for raw in words(text):
        low = raw.lower().strip("'’.")
        if not low or low in _QUERY_SKIP or len(low) < 2:
            continue
        if low in seen:
            continue
        seen.add(low)
        out.append(low)
    return out


def _idf(documents: Sequence[Set[str]]) -> Dict[str, float]:
    n = max(1, len(documents))
    df: Dict[str, int] = {}
    for doc in documents:
        for term in doc:
            df[term] = df.get(term, 0) + 1
    return {term: math.log(1.0 + n / (1.0 + count))
            for term, count in df.items()}


def _coverage(query: Set[str], doc: Set[str], idf: Dict[str, float]) -> float:
    """IDF-weighted share of the query's stems that ``doc`` contains."""
    if not query:
        return 0.0
    total = sum(idf.get(t, 1.0) for t in query)
    if total <= 0:
        return 0.0
    got = sum(idf.get(t, 1.0) for t in query if t in doc)
    return got / total


# ---------------------------------------------------------------------------
# what is asked
# ---------------------------------------------------------------------------
#: Head noun -> answer kind.  This is ordinary world knowledge about what
#: nouns name, not a benchmark vocabulary.
_KIND_BY_HEAD = {
    "country": "place", "city": "place", "state": "place", "capital": "place",
    "place": "place", "location": "place", "birthplace": "place",
    "region": "place", "continent": "place", "island": "place",
    "river": "place", "mountain": "place", "town": "place", "province": "place",
    "lake": "place", "sea": "place", "ocean": "place", "park": "place",
    "airport": "org", "hospital": "org", "stadium": "org", "arena": "org",
    "museum": "org", "building": "name", "tower": "name", "bridge": "name",
    "person": "person", "people": "person", "man": "person", "woman": "person",
    "artist": "person", "singer": "person", "performer": "person",
    "player": "person", "actor": "person", "actress": "person",
    "billionaire": "person", "author": "person", "founder": "person",
    "ceo": "person", "president": "person", "winner": "person",
    "director": "person", "coach": "person", "quarterback": "person",
    "team": "org", "club": "org", "company": "org", "organization": "org",
    "brand": "org", "university": "org", "school": "org", "league": "org",
    "band": "org", "airline": "org",
    "number": "number", "count": "number", "amount": "number",
    "percent": "number", "percentage": "number", "age": "number",
    "games": "number", "goals": "number", "wins": "number", "points": "number",
    "year": "date", "date": "date", "day": "date", "month": "date",
    "time": "date", "price": "money", "cost": "money", "salary": "money",
    "worth": "money", "revenue": "money", "name": "name", "title": "name",
}

#: Cue nouns for each kind: a sentence that says one of these near a span
#: is stronger evidence that the span is that kind of thing.
_KIND_CUES = {
    "place": ("country", "city", "capital", "state", "region", "province",
              "located", "born in", "based in", "headquartered"),
    "person": ("billionaire", "founder", "ceo", "artist", "performer",
               "singer", "president", "born", "who is", "net worth"),
    "org": ("team", "club", "company", "university", "organization",
            "founded", "headquartered", "brand"),
    "number": ("games", "wins", "won", "total", "number", "count", "times"),
    "date": ("in", "on", "during", "year", "date", "season"),
    "money": ("worth", "revenue", "price", "cost", "salary", "billion",
              "million", "dollars"),
}


_ASK_TAIL_SPLIT = re.compile(
    r"\b(?:is|are|was|were|did|does|do|has|have|had|from|in|at|of|by|for|"
    r"with|on|that|which|who|whom|whose|where|when)\b", re.I)


def classify_ask(question: str) -> str:
    """The kind of value the question asks for.

    Only the question's governing wh-phrase decides: a ``whose`` inside a
    descriptor ("the author whose novel won") says nothing about what the
    whole question asks for.
    """
    q = (question or "").lower()
    if re.search(r"format your answer as (?:a )?(?:number|integer|digit)", q):
        return "number"
    ask = _TIME_ANCHOR_RE.sub("", _main_clause(question)).strip()
    match = re.search(r"\b(who|whom|whose|what|which|when|where|why|how)\b",
                      ask, re.I)
    if not match:
        if re.search(r"^\s*(?:is|are|was|were|did|does|do|has|have|had)\b", q):
            return "boolean"
        return _KIND_BY_HEAD.get(_head_noun(ask), "name")
    wh = match.group(1).lower()
    if wh in ("who", "whom", "whose"):
        return "person"
    if wh == "when":
        return "date"
    if wh == "where":
        return "place"
    if wh == "why":
        return "name"
    if wh == "how":
        tail = ask[match.start():]
        if re.search(r"\bhow many\b|\bnumber of\b", tail, re.I):
            return "number"
        if re.search(r"\bhow much\b", tail, re.I):
            if re.search(r"\b(?:money|pay|paid|cost|spend|spent|worth|earn|"
                         r"earned|price|salary|revenue)\b", tail, re.I):
                return "money"
            return "number"
        if re.search(r"\bhow (?:long|old|far|often)\b", tail, re.I):
            return "number"
        return "name"
    # what / which: the noun phrase right after the wh-word is the asked thing
    rest = ask[match.end():]
    rest = re.sub(r"^\s*(?:is|are|was|were|did|does|do|has|have|had)\s+"
                  r"(?:the\s+|a\s+|an\s+)?", "", rest, flags=re.I)
    phrase = _ASK_TAIL_SPLIT.split(rest, maxsplit=1)[0]
    if re.search(r"\b(?:year|date|century|day|month)\b", phrase, re.I):
        return "date"
    head = _head_noun(phrase)
    return _KIND_BY_HEAD.get(head, "name")


def asked_unit(ask: str) -> str:
    """The noun the question measures: "how many games" -> games, "what year"
    -> year.  Empty when the ask has no measurable noun."""
    ask = _TIME_ANCHOR_RE.sub("", ask or "").strip()
    match = re.search(r"\bhow (?:many|much) ([a-z][a-z\-]*)", ask, re.I)
    if match:
        return match.group(1).lower()
    match = re.search(r"\b(?:what|which)\b(.*)", ask, re.I)
    if match:
        tail = match.group(1)
        # "what is the largest lake" -> "largest lake"
        tail = re.sub(r"^\s*(?:(?:is|are|was|were|did|does|do|has|have|had)\b)?"
                      r"\s*(?:the|a|an)?\s*", "", tail, flags=re.I)
        tail = _ASK_TAIL_SPLIT.split(tail, maxsplit=1)[0]
        return _head_noun(tail)
    return ""


def _kind_of_head(head: str) -> str:
    if head in _KIND_BY_HEAD:
        return _KIND_BY_HEAD[head]
    if head.endswith(("tion", "ment", "ness", "ity")):
        return "name"
    if head.endswith(("er", "or", "ist")):
        return "person"          # performer, producer, winner, scientist
    return "name"


#: Tokens that are never the head noun of a descriptor.
_NON_HEAD = (_STOPWORDS | _WH_WORDS | _AUX_VERBS | _CLAUSE_VERBS
             | frozenset("""
many much did does done win won lose lost play played
""".split()))


def _head_noun(text: str) -> str:
    """Last noun-ish word of a phrase (verbs and scaffolding dropped)."""
    toks = [w.lower().strip("'’.") for w in words(text)]
    cand = [t for t in toks if t and t not in _NON_HEAD
            and not t.isdigit() and len(t) > 1]
    return cand[-1] if cand else (toks[-1] if toks else "")


# ---------------------------------------------------------------------------
# planning: the question's own hops
# ---------------------------------------------------------------------------
_FORMAT_RE = re.compile(r"\bFormat your answer as[^.?]*[.?]?", re.I)
_ANSWER_WITH_RE = re.compile(r"\bAnswer (?:with|in) [^.?]*[.?]?", re.I)
_PAREN_RE = re.compile(r"\(([^()]*)\)")
_TIME_ANCHOR_RE = re.compile(
    r"^\s*(?:in|on|during|as of|since|by)\s+"
    r"((?:19|20)\d{2}|[A-Z][a-z]+\s+(?:19|20)\d{2}|(?:19|20)\d{2}s)\b[,\s]*",
    re.I)
_REL_RE = re.compile(r"\b(that|which|who|whom|whose|where|when)\b", re.I)
_PREP_HEADS = frozenset(
    "from of in at for by with on near inside outside".split())
_PREP_RE = re.compile(
    r"\b(from|of|in|at|for|by|with|on|near|inside|outside)\s+"
    r"(?=(?:the|a|an|his|her|their|its|this|that|these|those)\b)",
    re.I)


@dataclass
class HopPart:
    """One dependent phrase of the question."""
    text: str
    relation: str            # "main", "rel" or "prep"
    head: str
    expected: str            # answer kind this hop should resolve
    antecedent: str = ""     # for a relative clause: the noun it modifies


@dataclass
class HopPlan:
    question: str
    ask: str
    context: str
    parts: List[HopPart]
    final_kind: str
    time_anchors: List[str] = field(default_factory=list)
    modifiers: List[str] = field(default_factory=list)
    format_hint: str = ""
    unit: str = ""           # the noun a numeric answer counts ("games")


def _sentence_split_ask(question: str) -> Tuple[str, str]:
    """(ask, context): the last sentence that actually asks, and the rest."""
    sents = sentences(question)
    if not sents:
        return question.strip(), ""
    # A real question ends with '?'.  Trailing format instructions can contain
    # relative wh-words ("Format ... as x-y, where x is ...") and must not be
    # mistaken for the ask; prefer a '?' sentence before falling back.
    for idx in range(len(sents) - 1, -1, -1):
        if "?" in sents[idx]:
            return sents[idx], " ".join(sents[:idx])
    for idx in range(len(sents) - 1, -1, -1):
        if _WH_WORDS & {w.lower() for w in words(sents[idx])}:
            return sents[idx], " ".join(sents[:idx])
    return sents[-1], " ".join(sents[:-1])


def _main_clause(question: str) -> str:
    ask, _ = _sentence_split_ask(question)
    return ask


def _split_relative(ask: str) -> List[str]:
    """Split at relative markers, keeping the marker with its clause."""
    parts: List[str] = []
    last = 0
    for match in _REL_RE.finditer(ask):
        if match.start() == 0:
            continue                       # the question's own wh-word
        before = ask[last:match.start()].strip()
        if len(before.split()) < 2:
            continue                       # "2024, when ..." is not a chain
        parts.append(before)
        last = match.start()
    tail = ask[last:].strip()
    if tail:
        parts.append(tail)
    return parts or [ask.strip()]


def _split_preps(part: str) -> List[str]:
    """Split a phrase at preposition + determiner boundaries."""
    out: List[str] = []
    last = 0
    for match in _PREP_RE.finditer(part):
        if match.start() - last < 3:
            continue
        before = part[last:match.start()].strip()
        if not before:
            continue
        out.append(before)
        last = match.start()
    tail = part[last:].strip()
    if tail:
        out.append(tail)
    return out or [part.strip()]


def plan_question(question: str) -> HopPlan:
    """Decompose a question into ordered hop parts (innermost first runs last).

    ``parts`` keeps the question's order; ``parts[:-1]`` are descriptors and
    ``parts[-1]`` is the main clause.  Execution walks descriptors in reverse.
    """
    question = norm_space(question)
    ask, context = _sentence_split_ask(question)

    format_hint = ""
    for rx in (_FORMAT_RE, _ANSWER_WITH_RE):
        match = rx.search(ask)
        if match:
            format_hint += " " + match.group(0)
            ask = (ask[:match.start()] + " " + ask[match.end():]).strip()
    if not format_hint:
        # Format instructions may be a separate trailing sentence, which the
        # '?' preference above leaves out of ``ask``.
        for rx in (_FORMAT_RE, _ANSWER_WITH_RE):
            match = rx.search(question)
            if match:
                format_hint += " " + match.group(0)
    if not format_hint and re.search(r"(?i)\bYYYY[-/]MM[-/]DD\b", question):
        format_hint = "Format YYYY-MM-DD"
    ask = norm_space(ask)

    modifiers: List[str] = []
    for match in _PAREN_RE.finditer(ask):
        inner = match.group(1).strip()
        if inner:
            modifiers.append(inner)
    ask = norm_space(_PAREN_RE.sub(" ", ask))

    time_anchors: List[str] = []
    while True:
        match = _TIME_ANCHOR_RE.match(ask)
        if not match:
            break
        time_anchors.append(match.group(1).strip())
        ask = ask[match.end():].strip()

    final_kind = classify_ask(question)
    raw: List[str] = []
    for rel in _split_relative(ask):
        for seg in _split_preps(rel):
            first = words(seg)[0].lower() if words(seg) else ""
            if (raw and first in _PREP_HEADS
                    and raw[-1].startswith(("that ", "which ", "who ",
                                            "whom ", "whose ", "where ",
                                            ))):
                # A prepositional phrase inside a relative clause modifies its
                # verb ("the movie that won Best Picture at the 2024 Academy
                # Awards"), so it belongs to the same hop.
                raw[-1] = raw[-1] + " " + seg
            else:
                raw.append(seg)

    parts: List[HopPart] = []
    for idx, text in enumerate(raw):
        low = text.lower()
        first = words(text)[0].lower() if words(text) else ""
        if first in ("that", "which", "who", "whom", "whose", "where", "when"):
            relation = "rel"
        elif first in ("from", "of", "in", "at", "for", "by", "with", "on",
                       "near", "inside", "outside"):
            relation = "prep"
        else:
            relation = "main"
        head = _head_noun(text)
        antecedent = parts[-1].head if parts else ""
        if relation == "rel" and antecedent:
            expected = _kind_of_head(antecedent)
        elif relation == "main" and idx == len(raw) - 1:
            expected = final_kind
        else:
            expected = _kind_of_head(head)
        parts.append(HopPart(text=text, relation=relation, head=head,
                             expected=expected, antecedent=antecedent))
    # A split like "where the director of the movie" + "that won Best
    # Picture ... studied?" is one relative clause.  Merging it preserves the
    # embedded subject ("the director ...") so the planner can resolve that
    # subject before asking for the university.
    merged: List[HopPart] = []
    for part in parts:
        if (merged and merged[-1].relation == "rel"
                and part.relation == "rel"
                and not _has_clause_verb(merged[-1].text)):
            prev = merged[-1]
            prev.text = norm_space(prev.text + " " + part.text)
            continue
        merged.append(part)
    parts = merged
    if not parts:
        parts = [HopPart(text=ask, relation="main", head=_head_noun(ask),
                         expected=final_kind)]
    unit = asked_unit(ask) or _head_noun(raw[0] if raw else ask)
    plan = HopPlan(question=question, ask=ask, context=context, parts=parts,
                   final_kind=final_kind, time_anchors=time_anchors,
                   modifiers=modifiers, format_hint=format_hint.strip(),
                   unit=unit)
    # The part that asks the question carries the question's own answer kind.
    parts[main_index(plan)].expected = final_kind
    return plan


def main_index(plan: HopPlan) -> int:
    """The part that asks the question: the one holding the governing wh-word."""
    match = re.search(r"\b(who|whom|whose|what|which|when|where|why|how)\b",
                      plan.ask, re.I)
    if match:
        pos = match.start()
        offset = 0
        for idx, part in enumerate(plan.parts):
            start = plan.ask.find(part.text, offset)
            if start < 0:
                start = offset
            end = start + len(part.text)
            if start <= pos < end:
                return idx
            offset = end
    return len(plan.parts) - 1


def descriptor_order(plan: HopPlan, max_hops: int = 3) -> List[int]:
    """Indices of the descriptor parts, innermost first, capped."""
    main = main_index(plan)
    idxs = [i for i in range(len(plan.parts)) if i != main]
    idxs.reverse()
    return idxs[:max(0, max_hops)]


def hop_query(plan: HopPlan, index: int, resolved: Sequence[str]) -> str:
    """Search query for one descriptor hop, composed from what is resolved."""
    part = plan.parts[index]
    terms = content_words(part.text)
    if part.relation == "rel" and part.antecedent:
        terms.append(part.antecedent)
    order = descriptor_order(plan)
    if order and index == order[0]:
        # The innermost descriptor is often elliptical ("produces the most
        # expensive tea"); the context sentence supplies the missing anchor.
        terms.extend(content_words(plan.context)[:6])
    # What earlier hops found leads the query: the search should follow the
    # chain, not re-read the descriptor's generic words.
    terms = list(resolved[:3]) + terms
    return _sanitize_query(" ".join(dict.fromkeys(terms))) or part.text


def final_query(plan: HopPlan, resolved: Sequence[str]) -> str:
    """The main-clause search: the ask as written plus what the hops found."""
    text = plan.ask
    if resolved:
        text = "%s %s" % (text, " ".join(resolved[:3]))
    if plan.time_anchors:
        text = "%s %s" % (" ".join(plan.time_anchors), text)
    if plan.modifiers:
        text = "%s %s" % (text, " ".join(plan.modifiers))
    return _sanitize_query(text)


# ---------------------------------------------------------------------------
# evidence
# ---------------------------------------------------------------------------
@dataclass
class Passage:
    text: str
    url: str
    title: str
    hop: int
    rank: int
    score: float = 0.0
    parent_text: str = ""  # paragraph/section context for the reader
    kind: str = ""         # prose | table | dd | title
    roi_path: str = ""     # coarse DOM region id (REBAR_WEB_ROI>=1)
    roi_text: str = ""     # coarse DOM region text
    roi_index: int = -1


@dataclass
class Candidate:
    value: str
    kind: str
    score: float = 0.0
    prior: float = 0.0
    support: List[Passage] = field(default_factory=list)
    best_sentence: str = ""

    def source_url(self) -> str:
        return self.support[0].url if self.support else ""


def _clean_html(html: str) -> str:
    """Readable text from HTML, reusing the research organ's stripper."""
    try:
        from .web_research import clean_html_to_text
    except Exception:  # standalone import
        try:
            from organ.web_research import clean_html_to_text  # type: ignore
        except Exception:
            clean_html_to_text = None  # type: ignore
    if clean_html_to_text is not None:
        return clean_html_to_text(html)
    text = re.sub(r"<(script|style|nav|footer|header|aside)[^>]*>.*?</\1>",
                  " ", html or "", flags=re.I | re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    from html import unescape
    return unescape(text)


def _html_extra_lines(html: str) -> List[str]:
    """Keep table rows and definition-list values that tag stripping drops."""
    out: List[str] = []
    from html import unescape
    def clean(value: str) -> str:
        value = unescape(re.sub(r"<[^>]+>", " ", value or ""))
        return norm_space(value)
    for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", html or "",
                          re.I | re.S):
        cells = [clean(cell) for cell in re.findall(
            r"<t[dh]\b[^>]*>(.*?)</t[dh]>", row, re.I | re.S)]
        cells = [cell for cell in cells if cell]
        if len(cells) >= 2:
            out.append(" | ".join(cells))
    for dd in re.findall(r"<dd\b[^>]*>(.*?)</dd>", html or "",
                         re.I | re.S):
        value = clean(dd)
        if value:
            out.append(value)
    return out


_CITATION_MARK_RE = re.compile(r"\[\s*(?:\d+|[a-z]{1,2}|note \d+|citation needed)\s*\]",
                              re.I)


def _readable_sentence(text: str) -> bool:
    """A sentence a reader can use: prose, not table or markup debris."""
    if not 20 <= len(text) <= 600:
        return False
    if re.search(r"\[\[|\]\]|#</|\}\}|\|\}|\\u[0-9a-f]{4}", text):
        return False
    letters = sum(1 for c in text if c.isalpha() or c.isspace())
    digits = sum(1 for c in text if c.isdigit())
    if letters / max(1, len(text)) < 0.6:
        return False
    if digits > 12:
        return False
    return True


def _readable_extra(text: str) -> bool:
    """Table rows and definition values: data-like, not prose-only."""
    if not 8 <= len(text) <= 600:
        return False
    if re.search(r"\[\[|\]\]|#</|\}\}|\|}|\\u[0-9a-f]{4}", text):
        return False
    letters = sum(1 for c in text if c.isalpha() or c.isspace())
    digits = sum(1 for c in text if c.isdigit())
    if letters / max(1, len(text)) < 0.35:
        return False
    if digits > 80:
        return False
    return True


def _page_passages(hit: Dict[str, Any], hop: int, rank: int,
                   fetch_fn: Optional[Callable[[str, float], str]],
                   timeout_s: float) -> List[Passage]:
    url = (hit.get("url") or "").strip()
    title = norm_space(hit.get("title") or url)
    # Backends disagree on the name of the result summary: SearXNG-shaped
    # JSON says "content", other callers say "snippet" or "description".
    text = norm_space(hit.get("snippet") or hit.get("content")
                      or hit.get("description") or "")
    body = ""
    if fetch_fn is not None and url:
        try:
            body = fetch_fn(url, timeout_s) or ""
            cleaned = _clean_html(body) if "<" in body else body
            if cleaned.strip():
                text = cleaned
        except Exception:
            pass  # the snippet is the documented fallback
    if not text:
        return []
    if fetch_fn is not None and body and "<" in body:
        children = _page_child_passages(hit, hop, rank, body, url, title)
        if children:
            return children
    out: List[Passage] = []
    for sent in sentences(text):
        sent = norm_space(_CITATION_MARK_RE.sub("", sent))
        if _readable_sentence(sent):
            out.append(Passage(text=sent, url=url, title=title, hop=hop,
                               rank=rank))
    return out[:40]


def _page_child_passages(hit: Dict[str, Any], hop: int, rank: int,
                         body: str, url: str,
                         title: str) -> List[Passage]:
    """Chunk-store children as passages: small retrieval units, parent
    context attached for the reader.  Falls back to [] (caller uses the
    sentence path) if the chunk store is unavailable or finds nothing."""
    raw = os.environ.get("REBAR_WEB_CHUNK_STORE", "1")
    if raw.strip().lower() in ("0", "false", "off", "no"):
        return []
    try:
        from organ.web_chunk_store import build_page_children
    except Exception:
        return []
    try:
        children = build_page_children(body, url, title)
    except Exception:
        return []
    out: List[Passage] = []
    for child in children:
        out.append(Passage(
            text=child.text, url=url, title=title, hop=hop, rank=rank,
            parent_text=child.parent_text, kind=child.kind,
            roi_path=getattr(child, "roi_path", ""),
            roi_text=getattr(child, "roi_text", ""),
            roi_index=getattr(child, "roi_index", -1)))
    return out


def _collect(hits: Sequence[Dict[str, Any]], hop: int, max_pages: int,
             fetch_fn: Optional[Callable[[str, float], str]],
             timeout_s: float) -> List[Passage]:
    out: List[Passage] = []
    seen: Set[str] = set()
    for rank, hit in enumerate(list(hits)[:max(1, max_pages)]):
        for passage in _page_passages(hit, hop, rank, fetch_fn, timeout_s):
            key = passage.text.lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(passage)
    return out


def _collect_aux(hits: Sequence[Dict[str, Any]], hop: int, max_pages: int,
                 fetch_fn: Optional[Callable[[str, float], str]],
                 timeout_s: float) -> List[Passage]:
    """Title and table/definition evidence, used only when normal QA is empty."""
    if fetch_fn is None:
        return []
    out: List[Passage] = []
    seen: Set[str] = set()
    for rank, hit in enumerate(list(hits)[:max(1, max_pages)]):
        url = (hit.get("url") or "").strip()
        title = norm_space(hit.get("title") or url)
        if title:
            key = title.lower()
            if key not in seen:
                seen.add(key)
                out.append(Passage(text=title, url=url, title=title,
                                   hop=hop, rank=rank))
        if not url:
            continue
        try:
            body = fetch_fn(url, timeout_s) or ""
        except Exception:
            continue
        if "<" not in body:
            continue
        for extra in _html_extra_lines(body):
            if not _readable_extra(extra):
                continue
            key = extra.lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(Passage(text=extra, url=url, title=title,
                               hop=hop, rank=rank))
    return out


def _roi_order(passages: Sequence[Passage], query: str) -> List[Passage]:
    """Coarse->fine ordering: prose groups by DOM ROI score.

    Children in the same (url, roi_index) group keep their existing fine
    lexical order; groups are emitted in the ROI decision model's order;
    non-prose and unattached children keep their relative order behind.
    Falls back to the lexical list unchanged when the model is unavailable.
    """
    prose = [p for p in passages
             if getattr(p, "kind", "") not in ("title", "table", "dd")
             and getattr(p, "roi_index", -1) >= 0
             and getattr(p, "roi_text", "")]
    if len(prose) < 2:
        return list(passages)
    groups = {}
    for p in prose:
        groups.setdefault((p.url, p.roi_index), []).append(p)
    keys = list(groups)
    try:
        from organ.web_roi_ranker import score as roi_score
        scores = roi_score(query, [groups[k][0].roi_text for k in keys])
    except Exception:
        return list(passages)
    order = sorted(range(len(keys)), key=lambda i: (-scores[i], i))
    out: List[Passage] = []
    for i in order:
        out.extend(groups[keys[i]])
    moved = {id(p) for p in prose}
    out.extend(p for p in passages if id(p) not in moved)
    return out


def _table_rank_bonus() -> float:
    raw = os.environ.get("REBAR_WEB_TABLE_RANK", "0").strip().lower()
    if raw in ("0", "false", "off", "no", ""):
        return 0.0
    if raw in ("1", "true", "on", "yes"):
        return 0.25
    try:
        return float(raw)
    except ValueError:
        return 0.0


def rank_passages(passages: Sequence[Passage], query: str,
                  expected: str, final_stage: bool = False) -> List[Passage]:
    """Score passages by query coverage, expected-kind evidence and rank."""
    if not passages:
        return []
    docs = [stems(p.text) for p in passages]
    idf = _idf(docs)
    q = stems(query)
    for passage, doc in zip(passages, docs):
        cover = _coverage(q, doc, idf)
        kind_hit = 1.0 if extract_spans(passage.text, expected) else 0.0
        prior = 1.0 / (1.0 + passage.rank)
        score = 0.55 * cover + 0.30 * kind_hit + 0.15 * prior
        if getattr(passage, "kind", "") == "table":
            score += _table_rank_bonus()
        passage.score = score
    ranked = sorted(passages, key=lambda p: (-p.score, p.rank, p.text))
    try:
        import os
        raw = os.environ.get(
            "REBAR_WEB_PARAGRAPH_RERANK", "0").strip().lower()
        enabled = raw not in ("0", "false", "off", "no", "")
        if enabled and (raw != "final" or final_stage):
            from organ.web_paragraph_reranker import rerank_passages as \
                paragraph_rerank
            reranked = paragraph_rerank(
                ranked, query, top_k=HOP_PASSAGES)
            if reranked:
                ranked = reranked
    except Exception:
        pass
    try:
        from organ.web_roi import roi_flag
        if roi_flag() >= 2:
            ranked = _roi_order(ranked, query)
    except Exception:
        pass
    try:
        import os
        if os.environ.get(
                "REBAR_WEB_CHUNK_RANKER", "0").strip().lower() not in (
                    "0", "false", "off", "no"):
            # Decision-1 chunk ranker: re-score the lexically top prose
            # children (small chunks) with the cross-encoder; non-prose
            # children keep their relative order behind the re-scored
            # prose (the margin reader consumes prose only).
            from organ.web_chunk_ranker import rerank as chunk_rerank
            head = [p for p in ranked if p.kind not in ("title", "table",
                                                       "dd")][:24]
            head_ids = {id(p) for p in head}
            tail = [p for p in ranked if id(p) not in head_ids]
            reranked = chunk_rerank(query, head)
            if reranked:
                return (reranked + tail)[:HOP_PASSAGES]
    except Exception:
        pass
    try:
        import os
        if os.environ.get(
                "REBAR_WEB_PASSAGE_RERANKER", "0").strip().lower() not in (
                    "0", "false", "off", "no"):
            from organ.web_passage_reranker import rerank_passages
            reranked = rerank_passages(
                ranked, query, top_k=HOP_PASSAGES)
            if reranked:
                return reranked
    except Exception:
        pass
    return ranked[:HOP_PASSAGES]


# ---------------------------------------------------------------------------
# candidate spans
# ---------------------------------------------------------------------------
_CAP_RE = re.compile(r"[A-Z][A-Za-z0-9'’.\-]*")
_CONNECTORS = frozenset("of the and de van von del la le da di bin al".split())
#: Generic web-chrome words.  They are capitalized only because a menu item
#: or a sentence starts with them, never because they name an answer.
_WEB_CHROME = frozenset("""
explore learn discover find read see view browse shop buy order get make take
look check click here welcome enjoy choose compare join sign log subscribe share
follow contact call email visit download install start try search home menu news
latest popular trending top best related recommended more next previous back skip
main content cookie cookies privacy terms policy settings login register account
cart close open show hide filter sort results result page pages about help faq
support blog article articles author posted published updated comments print save
loading error notice warning advertisement sponsored whether journey practice
where's what's who's how's don't can't won't you're we're they're it's that's
""".split())

#: Words that make a span a place, an organization or a person.
_ORG_WORDS = (
    "university", "college", "school", "institute", "academy", "team", "club",
    "company", "inc", "corp", "ltd", "foundation", "group", "airlines", "bank",
    "council", "ministry", "department", "association", "hospital", "airport",
    "stadium", "center", "centre", "office", "agency", "committee", "society",
    "press", "times", "post", "journal", "records", "studios", "entertainment",
)
_PLACE_WORDS = (
    "city", "state", "province", "county", "republic", "kingdom", "island",
    "islands", "mountain", "mountains", "river", "lake", "sea", "ocean",
    "region", "district", "valley", "park", "capital", "country", "nation",
    "territory", "beach", "bay", "harbor", "harbour", "desert", "forest",
)

_NON_NAME_START = _STOPWORDS | _WH_WORDS | _WEB_CHROME | frozenset("""
the a an this that these those it its he she they we you i his her their our
according however but also while when where why how who whom whose which what
in on at for from with by as after before during since until despite although
january february march april may june july august september october november december
monday tuesday wednesday thursday friday saturday sunday
""".split())
_NUM_RE = re.compile(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b|\b\d+(?:\.\d+)?\b")
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_MONEY_RE = re.compile(
    r"(?:\$|USD\s?|US\$)\s?\d[\d,]*(?:\.\d+)?\s?(?:million|billion|trillion|k|m|bn)?"
    r"|\b\d[\d,]*(?:\.\d+)?\s?(?:million|billion|trillion)?\s?(?:dollars|USD)\b",
    re.I)
_MONTH_DATE_RE = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December)\s+\d{1,2}(?:,\s*\d{4})?\b"
    r"|\b(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December)\s+\d{4}\b"
    r"|\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|"
    r"September|October|November|December)\s+\d{4}\b")
_WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
}


def _capitalized_spans(text: str) -> List[Tuple[int, int, str]]:
    """Capitalized name spans, merging adjacent tokens and connectors."""
    toks = [(m.start(), m.end(), m.group(0)) for m in _CAP_RE.finditer(text)]
    spans: List[Tuple[int, int, str]] = []
    cur: List[Tuple[int, int, str]] = []
    for tok in toks:
        if not cur:
            cur = [tok]
            continue
        prev = cur[-1]
        gap = text[prev[1]:tok[0]].strip()
        sentence_end = prev[2].endswith((".", "!", "?")) or "." in gap
        if (not sentence_end and (tok[0] - prev[1]) <= 3 and (
                gap == "" or (gap.lower() in _CONNECTORS and len(cur) < 4))):
            cur.append(tok)
        else:
            spans.append((cur[0][0], cur[-1][1],
                          text[cur[0][0]:cur[-1][1]]))
            cur = [tok]
    if cur:
        spans.append((cur[0][0], cur[-1][1], text[cur[0][0]:cur[-1][1]]))
    return spans


def _span_context(text: str, start: int, end: int) -> Tuple[str, str]:
    before = text[max(0, start - 30):start].lower()
    after = text[end:end + 30].lower()
    return before, after


def _plausible_span(span: str, kind: str) -> bool:
    toks = [t for t in re.split(r"\s+", span.strip()) if t]
    if not toks:
        return False
    if toks[0].lower() in _NON_NAME_START:
        return False
    if all(t.lower() in _STOPWORDS for t in toks):
        return False
    if len(span) > 60:
        return False
    if len(toks) == 1 and len(toks[0]) <= 2 and toks[0].isupper():
        return False
    if kind == "person" and len(toks) == 1 and toks[0].lower() in _MONTHS:
        return False
    return True


def _span_prior(text: str, span: str, kind: str, start: int = 0) -> float:
    """How much the surrounding words say this span is of ``kind``.

    The prior is the best over every occurrence, so a name that opens one
    sentence but also appears mid-sentence after "in China" keeps the cue.
    """
    if start < 0 or not text[start:start + len(span)] == span:
        start = text.find(span)
    if start < 0:
        return 0.0
    best = _span_prior_at(text, span, kind, start)
    scan = start + 1
    while True:
        nxt = text.find(span, scan)
        if nxt < 0:
            break
        best = max(best, _span_prior_at(text, span, kind, nxt))
        scan = nxt + 1
    return best


def _span_prior_at(text: str, span: str, kind: str, start: int) -> float:
    before, after = _span_context(text, start, start + len(span))
    prior = 0.0
    if start == 0 or re.search(r"(?:^|[.!?]\s+)$", text[:start]):
        # A capitalized word at a sentence start may be ordinary prose
        # ("Whether you are...", "Explore the..."), not a name.
        if len(span.split()) == 1:
            prior -= 0.35
    n_tokens = len(span.split())
    low = span.lower()
    has_org = any(w in low for w in _ORG_WORDS)
    has_place = any(w in low for w in _PLACE_WORDS)
    if kind == "person":
        prior += 0.3 if n_tokens >= 2 else -0.15
        if re.search(r"\b(?:by|according to|mr|ms|mrs|dr)\s+$", before):
            prior += 0.3
        if re.search(r"^\s*(?:is|was|,)\s+(?:the\s+)?(?:richest|ceo|founder|"
                     r"president|billionaire|artist|performer|singer|winner)",
                     after):
            prior += 0.35
        if re.search(r"\b(?:richest|ceo|founder|president|billionaire|winner|"
                     r"artist|performer|singer)\s+(?:is|was)\s+$", before):
            prior += 0.4
        if has_org or has_place:
            prior -= 0.35          # "Yonsei University" is not a person
    elif kind == "place":
        if re.search(r"\b(?:in|from|of|at|near|across|to)\s+$", before):
            prior += 0.3
        if re.search(r"^\s*(?:is|was)?\s*(?:a|an|the)?\s*(?:country|city|"
                     r"state|capital|region|province)\b", after):
            prior += 0.4
        if re.search(r"\b(?:country|city|capital|state)\b", before):
            prior += 0.2
        if has_place:
            prior += 0.35
        if has_org:
            prior -= 0.2
    elif kind == "org":
        prior += 0.2 if n_tokens >= 2 else 0.0
        if has_org or re.search(r"^\s*(?:team|club|company|university)", after):
            prior += 0.35
        elif n_tokens == 2:
            prior -= 0.1           # looks like a bare two-word name
    else:
        prior += 0.1 if n_tokens >= 2 else 0.0
    if re.search(r"\b(?:is|was|are|were|became|named)\s+$", before):
        prior += 0.3          # "The capital of China is Beijing"
    elif re.search(r"\s(?:is|was|are|were)\b", after):
        prior -= 0.15         # the subject of a copula is not its value
    for cue in _KIND_CUES.get(kind, ()):
        if cue in before or cue in after:
            prior += 0.1
    return prior


def extract_spans(text: str, kind: str,
                   unit: str = "") -> List[Tuple[str, float]]:
    """Span -> prior pairs of one kind, all literally present in ``text``.

    ``unit`` is the noun the question asks about ("games", "floors"); a number
    immediately followed by it is much more likely to be the answer than the
    same digits in a date.
    """
    out: List[Tuple[str, float]] = []
    text = text or ""
    unit_stem = _stem(unit) if unit else ""
    if kind in ("number", "money", "date"):
        if kind == "money":
            for match in _MONEY_RE.finditer(text):
                out.append((match.group(0).strip(), 0.5))
        if kind == "date":
            asked_year = _stem(unit) == "year"
            for match in re.finditer(
                    r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b", text):
                out.append((match.group(0).strip(), 0.8))
            for match in _MONTH_DATE_RE.finditer(text):
                # "In which year" wants a year, not a full day.
                out.append((match.group(0).strip(), 0.15 if asked_year else 0.6))
        for match in _NUM_RE.finditer(text):
            value = match.group(0)
            prior = 0.3
            if _YEAR_RE.fullmatch(value):
                prior = 0.05          # a bare year is rarely the asked count
            if re.search(r"\b(?:won|wins?|games?|scored|total|number|count)\b",
                         text, re.I):
                prior += 0.15
            if unit_stem:
                near = text[match.end():match.end() + 30]
                best_dist = None
                for unit_match in re.finditer(r"[A-Za-z]+", near):
                    if _stem(unit_match.group(0)) == unit_stem:
                        best_dist = unit_match.start()
                        break
                if best_dist is not None:
                    prior += 0.35 * max(0.0, 1.0 - best_dist / 20.0)
            out.append((value, prior))
        if kind == "number":
            low = text.lower()
            for word, _value in _WORD_NUMBERS.items():
                if re.search(r"\b%s\b" % word, low):
                    out.append((word, 0.15))
        if kind == "date":
            asked_year = _stem(unit) == "year"
            for match in _YEAR_RE.finditer(text):
                out.append((match.group(0), 0.5 if asked_year else 0.2))
        return out
    for _start, _end, span in _capitalized_spans(text):
        span = span.strip()
        if not _plausible_span(span, kind):
            continue
        out.append((span, _span_prior(text, span, kind)))
    return out


def _norm_value(value: str) -> str:
    value = norm_space(value).strip(" .,:;!?\"'")
    value = re.sub(r"'s$", "", value)
    return value


def candidates_for(passages: Sequence[Passage], kind: str,
                   question: str = "",
                   exclude: Sequence[str] = (),
                   exclude_penalty: float = 0.15,
                   attribute: Sequence[str] = (),
                   unit: str = "",
                   target_hop: Optional[int] = None) -> List[Candidate]:
    """Every kind-shaped value in the passages, scored with its support.

    ``exclude`` holds values an earlier hop already resolved: they are
    penalized so the chain moves forward instead of repeating itself, but a
    page that states nothing else can still fall back to them.  ``attribute``
    are the asked clause's words; a value stated beside them is the answer,
    not a waypoint.  ``unit`` is the asked noun for numeric questions.
    """
    q_text = norm_space(question).lower()
    excluded = {v.lower() for v in exclude}
    attr_stems = stems(" ".join(attribute))
    recs: Dict[str, Candidate] = {}
    for passage in passages:
        for span, prior in extract_spans(passage.text, kind, unit):
            value = _norm_value(span)
            if not value or len(value) < 2:
                continue
            key = value.lower()
            rec = recs.get(key)
            if rec is None:
                rec = Candidate(value=value, kind=kind)
                recs[key] = rec
            rec.prior = max(rec.prior, prior)
            if passage not in rec.support:
                rec.support.append(passage)
    out: List[Candidate] = []
    for key, rec in recs.items():
        if not rec.support:
            continue
        if q_text and re.search(r"\b%s\b" % re.escape(key), q_text):
            # A value copied from the question is not an answer.
            rec.prior -= 0.8
        if key in excluded:
            # Nudge the chain forward; a hop that describes the same entity
            # again may still legitimately resolve to it.
            rec.prior -= exclude_penalty
        if len(rec.support) < 2 and rec.prior < -0.2:
            continue                      # one bare sentence-start word
        sources = {p.url for p in rec.support}
        hops = {p.hop for p in rec.support}
        best = max(rec.support, key=lambda p: p.score)
        rec.best_sentence = best.text
        if target_hop is not None and best.hop == target_hop:
            # Evidence from the hop that asks the question is the target,
            # not background from the chain that led there.
            best_score = best.score * 1.35
        else:
            best_score = best.score
        attr_hits = len(attr_stems & stems(best.text)) if attr_stems else 0
        rec.score = (best.score
                     + 0.25 * min(4, attr_hits)
                     + 0.22 * math.log1p(len(sources))
                     + 0.15 * math.log1p(len(rec.support))
                     + 0.12 * (len(hops) - 1)
                     + rec.prior)
        out.append(rec)
    out.sort(key=lambda c: (-c.score, c.value))
    return out


# ---------------------------------------------------------------------------
# execution
# ---------------------------------------------------------------------------
SearchFn = Callable[[str, float], List[Dict[str, Any]]]
FetchFn = Optional[Callable[[str, float], str]]


def _no_evidence(question: str, reason: str) -> Dict[str, Any]:
    return {
        "status": "abstain", "tool": "web_reasoning", "query": question,
        "mode": "qa", "abstain_reason": reason,
        "reason": reason, "answer": "", "kind": "",
        "confidence": "none", "alternatives": [], "evidence": [],
        "hops": [], "sources": [], "value": "",
        "answer_raw": "", "format_hint": "", "chunks": [],
        "candidates": [], "abstain_recommended": True,
        "confidence_signals": {
            "all_hops_resolved": False, "hops_resolved": 0,
            "hops_expected": 0, "grounded": False, "reader_score": None,
            "n_candidates": 0, "n_chunks": 0,
        },
    }


def _source_index(sources: List[Dict[str, Any]], url: str, title: str) -> int:
    for item in sources:
        if item["url"] == url:
            return item["index"]
    index = len(sources) + 1
    sources.append({"index": index, "url": url, "title": title})
    return index


def run_web_reasoning(
    question: str,
    search_fn: SearchFn,
    fetch_fn: FetchFn = None,
    max_pages: int = 3,
    timeout_s: float = 8.0,
    max_hops: int = 3,
    search_results: int = DEFAULT_RESULTS,
) -> Dict[str, Any]:
    """Plan, search, read and answer one question over the web.

    ``search_fn(query, timeout)`` returns hit dicts with ``url``, ``title``
    and optionally ``snippet``; ``fetch_fn(url, timeout)`` returns a page
    body.  With no ``fetch_fn`` only snippets are read (BFCL's
    ``web_search_base`` condition).  Nothing is fetched or searched here.
    """
    question = norm_space(question)
    if not question:
        return _no_evidence(question, "empty_query")
    plan = plan_question(question)
    order = descriptor_order(plan, max_hops)

    passages: List[Passage] = []
    hop_rows: List[Dict[str, Any]] = []
    # Everything resolved so far.  Each hop adds to it; a hop that finds
    # nothing new does not erase what the chain already knows.
    pool: List[str] = []

    for hop_no, part_index in enumerate(order, start=1):
        part = plan.parts[part_index]
        query = hop_query(plan, part_index, pool)
        try:
            hits = list(search_fn(query, timeout_s) or [])[:search_results]
        except Exception as exc:
            hop_rows.append({"index": hop_no, "query": query,
                             "expected": part.expected, "resolved": [],
                             "error": type(exc).__name__})
            continue
        hop_passages = _collect(hits, hop_no, max_pages, fetch_fn, timeout_s)
        passages.extend(hop_passages)
        ranked = rank_passages(hop_passages, query, part.expected)
        found = [c for c in candidates_for(
            ranked, part.expected, question, exclude=pool,
            attribute=content_words(part.text),
            unit=part.head) if c.score > 0.2]
        found = found[:RESOLVED_KEEP]
        new = [c.value for c in found if c.value not in pool]
        pool = list(dict.fromkeys(pool + new))[:6]
        hop_rows.append({
            "index": hop_no, "query": query, "expected": part.expected,
            "resolved": new,
            "sources": sorted({p.url for p in ranked})[:5],
        })

    fquery = final_query(plan, pool)
    # A second, attribute-shaped query ("richest billionaire China 2025")
    # hedges the chain: if a hop resolved the wrong entity, the answer's own
    # page can still be reached from the asked attribute plus the entities.
    main_part = plan.parts[main_index(plan)]
    attr_query = _sanitize_query(" ".join(
        content_words(main_part.text)[:6] + pool[:2]))
    final_queries = [fquery]
    if attr_query and attr_query.lower() != fquery.lower():
        final_queries.append(attr_query)

    final_hop = len(order) + 1
    final_passages: List[Passage] = []
    ranked_final: List[Passage] = []
    for q_no, query in enumerate(final_queries):
        try:
            final_hits = list(search_fn(query, timeout_s) or [])[:search_results]
        except Exception as exc:
            if q_no == 0:
                return _no_evidence(question,
                                    "search_failed:%s" % type(exc).__name__)
            continue
        # The hedge gets fewer pages than the planned final query.
        pages = max_pages if q_no == 0 else max(2, max_pages - 1)
        collected = _collect(final_hits, final_hop, pages, fetch_fn, timeout_s)
        final_passages.extend(collected)
        ranked = rank_passages(collected, query, plan.final_kind)
        ranked_final.extend(ranked)
        hop_rows.append({
            "index": final_hop, "query": query, "expected": plan.final_kind,
            "resolved": [], "sources": sorted({p.url for p in ranked})[:5],
        })
    passages.extend(final_passages)

    if not passages:
        return _no_evidence(question, "no_passages")

    # The final hop is the target; earlier hops corroborate a candidate.
    final_ids = {id(p) for p in ranked_final}
    candidates = candidates_for(
        passages, plan.final_kind, question, exclude=pool,
        exclude_penalty=0.35, attribute=content_words(main_part.text),
        unit=plan.unit, target_hop=final_hop)
    if not candidates and plan.final_kind != "name":
        candidates = candidates_for(
            passages, "name", question, exclude=pool,
            exclude_penalty=0.35, attribute=content_words(main_part.text),
            target_hop=final_hop)
    if not candidates:
        return _no_evidence(question, "no_candidate")

    # Prefer values the final hop actually states.
    def _final_support(c: Candidate) -> int:
        return sum(1 for p in c.support if id(p) in final_ids)

    candidates.sort(key=lambda c: (-(_final_support(c) > 0),
                                   -c.score, c.value))
    best = candidates[0]
    second = candidates[1] if len(candidates) > 1 else None
    if best.score >= 2.2 * (second.score if second else 0.0):
        confidence = "high"
    elif best.score >= 1.25 * (second.score if second else 0.0):
        confidence = "medium"
    else:
        confidence = "low"
    alternatives = [
        {"value": c.value, "score": round(c.score, 4),
         "source": c.source_url()}
        for c in candidates[1:3]
        if second is not None and c.score >= 0.7 * best.score
    ]

    sources: List[Dict[str, Any]] = []
    evidence: List[Dict[str, Any]] = []
    seen_evidence: Set[str] = set()
    for passage in ([best.support[0]] if best.support else []) + \
            [p for c in candidates[:3] for p in c.support[:1]]:
        if passage.text.lower() in seen_evidence:
            continue
        seen_evidence.add(passage.text.lower())
        citation = _source_index(sources, passage.url, passage.title)
        evidence.append({"text": passage.text, "url": passage.url,
                         "title": passage.title, "hop": passage.hop,
                         "citation": citation})
        if len(evidence) >= 4:
            break
    for row in hop_rows:
        for url in row.get("sources") or []:
            _source_index(sources, url, url)

    result = {
        "status": "done", "tool": "web_reasoning", "query": question,
        "answer": best.value, "kind": plan.final_kind,
        "confidence": confidence, "alternatives": alternatives,
        "candidates": [{"value": c.value, "score": round(c.score, 4),
                        "source": c.source_url()}
                       for c in candidates[:8]],
        "evidence": evidence, "hops": hop_rows, "sources": sources,
        "plan": {
            "ask": plan.ask,
            "final_kind": plan.final_kind,
            "time_anchors": plan.time_anchors,
            "parts": [{"text": p.text, "relation": p.relation,
                       "head": p.head, "expected": p.expected}
                      for p in plan.parts],
        },
    }
    result["value"] = render_brief(result)
    return result


def render_brief(result: Dict[str, Any]) -> str:
    """Markdown answer with its evidence, hop trail and sources."""
    lines: List[str] = []
    answer = result.get("answer") or ""
    if not answer:
        return ""
    lines.append("Answer: %s" % answer)
    evidence = result.get("evidence") or []
    if evidence:
        first = evidence[0]
        lines.append('Evidence: "%s" [S%d]' % (first["text"], first["citation"]))
    if result.get("alternatives"):
        alts = ", ".join("%s [%s]" % (a["value"], a["source"] or "?")
                         for a in result["alternatives"])
        lines.append("Other candidates: %s" % alts)
    hops = result.get("hops") or []
    if hops:
        lines.append("Hop trail:")
        for row in hops:
            got = ", ".join(row.get("resolved") or []) or "-"
            lines.append("  %d. %s -> %s" % (row["index"], row["query"], got))
    sources = result.get("sources") or []
    if sources:
        lines.append("Sources:")
        for src in sources[:8]:
            lines.append("[S%d] %s - %s" % (src["index"], src["title"],
                                          src["url"]))
    return "\n".join(lines)
