"""The web loop: one question in, sourced facts, a conflict, or a reason it failed.

    run(question, budget=None, journal=None) -> WebResult
      WebResult.status  "facts" | "conflict" | "failed"
      WebResult.facts   [dict(text, url, title, agreed, support)]  text is a verbatim sentence of a
                        fetched page, or a "Label: value" row of its info box or table (both cells
                        verbatim); agreed is the value that two or more sites state, or None
      WebResult.reason  why it failed or conflicted ("" when facts)
      WebResult.steps   [dict(step, reason, outcome, ...)], one per move, also sent to journal

The next step is chosen by code from what failed (the table in the plan):
  no sentence holds the wanted kind  -> read more results (the next sites)
  nothing relevant was found         -> reword: content words only, then names only
  a named entity is missing          -> search for it (second hop)
  one site states a value            -> search once more for a second, independent site
  two values, each with support      -> conflict (never picked)
  budget spent                       -> failed with the reason; the caller declines

Code only: no model writes a claim. A value is accepted only when two different sites state the
same value in a sentence about the question's subject and relation (and it is not a word of the
question). Nothing is generated; the reply path quotes the fact.
"""
from __future__ import annotations

import html as _html
import os
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

from core_py.loud import fell_back as _fell_back
from organ import web_find, web_search
from tool_system import web_fetch

DEFAULT_BUDGET = {"searches": 8, "pages": 30, "seconds": 120.0}
NEAR_CHARS = 80
PAGES_PER_STEP = 6
SUBJECT_MIN_OVERLAP = 0.5
TABLE_ROW_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.I | re.S)
TH_RE = re.compile(r"<th\b[^>]*>(.*?)</th>", re.I | re.S)
TD_RE = re.compile(r"<td\b[^>]*>(.*?)</td>", re.I | re.S)
TAG_RE = re.compile(r"<[^>]+>")
NUMBER_VALUE_RE = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\w])|(?<![\w.])\d+(?:\.\d+)?(?![\w])")
YEAR_VALUE_RE = re.compile(r"\b(1[5-9]\d\d|20\d\d)\b")
TIME_VALUE_RE = re.compile(r"\b\d{1,2}:[0-5]\d\s?(?:am|pm)\b|\b\d{1,2}\s?(?:am|pm)\b", re.I)
NAME_RE = re.compile(r"\b([A-Z][a-zA-Z'\-]+(?:\s+(?:de|la|du|von|van|der|of|the|da|di|del)?\s*[A-Z][a-zA-Z'\-]+)*)")
MEASURE_CUE = re.compile(r"\bhow (tall|high|long|far|old|big|deep|heavy|fast|large)\b", re.I)
WH_WORDS = frozenset("what which who whom whose when where why how many much year years date "
                     "name tell give list is was are were did does do the a an of in on at to for".split())
# relation words of a "who" question: the verb the sentence states, and the forms it appears in
RELATIONS = {
    "wrote": ["wrote", "written by", "author of", "authored by"],
    "composed": ["composed", "composer of", "composed by"],
    "painted": ["painted", "painted by", "painter of"],
    "directed": ["directed", "directed by", "director of"],
    "discovered": ["discovered", "discovered by"],
    "invented": ["invented", "invented by", "inventor of"],
    "developed": ["developed", "developed by", "developer of"],
    "founded": ["founded", "founded by", "founder of"],
    "designed": ["designed", "designed by"],
    "built": ["built", "built by"],
    "created": ["created", "created by"],
}


@dataclass
class WebResult:
    status: str
    facts: List[dict] = field(default_factory=list)
    reason: str = ""
    steps: List[dict] = field(default_factory=list)


@dataclass
class _State:
    question: str
    kind: Optional[str]
    relation: Optional[str]
    subject: List[str]
    question_measure: str
    props: set
    props_explicit: bool
    budget: dict
    t0: float
    queries: List[str] = field(default_factory=list)
    rows: List[dict] = field(default_factory=list)
    next_row: int = 0
    seen_domains: set = field(default_factory=set)
    pages: List[dict] = field(default_factory=list)
    searches: int = 0
    fetched: int = 0
    steps: List[dict] = field(default_factory=list)


def wanted_kind(question: str) -> Optional[str]:
    """"time", "date", "number", "name", or None. Read from the question's words."""
    q = question or ""
    if re.search(r"\b(?:what|which) time\b|\bat what (?:time|hour)\b", q, re.I):
        return "time"
    if re.search(r"\b(?:what|which) (?:year|date|day|month)\b|\bin what year\b|\bwhen\b", q, re.I):
        return "date"
    if re.search(r"\bhow (?:many|much)\b|\bnumber of\b|\bwhat (?:percentage|amount)\b", q, re.I) or MEASURE_CUE.search(q):
        return "number"
    if re.search(r"\b(who|whom|whose|where)\b|\bwhat is the (?:capital|currency|language|name|author)\b", q, re.I):
        return "name"
    return None


def relation_of(question: str) -> Optional[str]:
    low = (question or "").lower()
    for verb in RELATIONS:
        if re.search(r"\b%s\b" % verb, low):
            return verb
    return None


REL_WORDS = frozenset(list(RELATIONS) + "written author by directed painter composer inventor founder developer "
                      "designer builder creator discoverer".split())


# the words a sentence uses for the property a question asks for (a noun or a measure adjective)
PROPERTY_WORDS = {
    "height": ("height", "elevation", "tall", "high", "metres", "feet"),
    "tall": ("height", "elevation", "tall", "metres", "feet"),
    "high": ("height", "elevation", "high", "metres", "feet"),
    "elevation": ("elevation", "height", "metres", "feet"),
    "length": ("length", "long", "km", "kilometres", "miles"),
    "long": ("length", "long", "km", "kilometres", "miles"),
    "distance": ("distance", "far", "km", "miles", "away"),
    "far": ("distance", "far", "km", "miles", "away"),
    "depth": ("depth", "deep", "metres"),
    "deep": ("depth", "deep", "metres"),
    "area": ("area", "square", "km"),
    "big": ("area", "size", "square"),
    "population": ("population", "inhabitants", "people"),
    "weight": ("weight", "weighs", "mass", "kg", "tonnes"),
    "speed": ("speed", "velocity", "per", "km"),
    "fast": ("speed", "velocity", "per"),
    "age": ("age", "old", "born", "founded"),
}


def question_props(question: str) -> set:
    """The words a stating sentence must use for the property asked, or empty when none is named."""
    out = set()
    low = (question or "").lower()
    for word, forms in PROPERTY_WORDS.items():
        if re.search(r"\b%s\b" % word, low):
            out |= set(forms)
    return out


def _subject_terms(question: str) -> List[str]:
    """The words that name the subject: the capitalised words of the question when it names one
    ("Australia" in "the capital of Australia"), else its content words that are not the question
    word or the asked relation."""
    names = [t for t in web_find.proper_terms(question) if t not in WH_WORDS and t not in REL_WORDS]
    if names:
        return names
    return [t for t in web_find.content_terms(question) if t not in WH_WORDS and t not in REL_WORDS]


def _tokens(text: str) -> set:
    return set(web_find.TOKEN_RE.findall((text or "").lower()))


def _holds(kind: Optional[str], text: str) -> bool:
    if kind is None:
        return True
    if kind == "number":
        return bool(NUMBER_VALUE_RE.search(text))
    if kind == "date":
        return bool(YEAR_VALUE_RE.search(text))
    if kind == "time":
        return bool(TIME_VALUE_RE.search(text))
    return any(m.group(1).lower() not in _WH_PHRASES for m in NAME_RE.finditer(text))


_WH_PHRASES = frozenset({"the", "this", "that", "it", "in", "the united", "i", "a", "an", "he", "she", "they", "we"})


def table_sentences(html_text: str, title: str) -> List[str]:
    """"Label: value" rows of the info boxes and tables of one page, both cells verbatim."""
    out = []
    for row in TABLE_ROW_RE.findall(html_text or ""):
        label = TH_RE.search(row)
        cell = TD_RE.search(row)
        if not label or not cell:
            continue
        lab = " ".join(_html.unescape(TAG_RE.sub(" ", label.group(1))).split())
        val = " ".join(_html.unescape(TAG_RE.sub(" ", cell.group(1))).split())
        if lab and val and len(lab) <= 60 and len(val) <= 300:
            out.append("%s: %s" % (lab, val))
    return out


def _read(row: dict) -> dict:
    """One page: prose sentences from the main text, plus its info-box rows."""
    html_text = web_fetch._fetch_page(row["url"])
    text = web_fetch._main_text(html_text) if html_text else ""
    rows = table_sentences(html_text, row.get("title", "")) if html_text else []
    return {"row": row, "text": text, "date": web_find._page_date(html_text) if html_text else None,
            "tables": rows}


def _to_facts(page: dict, subject: List[str]) -> List[web_find.Passage]:
    out = list(web_find.to_sentences(page))
    title_terms = set(_subject_terms(page["row"].get("title", "") or ""))
    subj = set(subject)
    for line in page.get("tables", []):
        # an info-box row only counts when its page is about the question's subject
        if subj and not (title_terms & subj) and not (_tokens(line) & subj):
            continue
        row = web_find.Passage(line, page["row"]["url"], page["row"].get("title", ""), page["date"])
        row.table = True
        out.append(row)
    return out


def _value_of(kind: Optional[str], text: str) -> List[str]:
    if kind == "number":
        return [m.group(0).replace(",", "") for m in NUMBER_VALUE_RE.finditer(text)]
    if kind == "date":
        return YEAR_VALUE_RE.findall(text)
    if kind == "time":
        return [re.sub(r"\s+", " ", m.group(0).lower()) for m in TIME_VALUE_RE.finditer(text)]
    return [m.group(1) for m in NAME_RE.finditer(text) if m.group(1).lower() not in _WH_PHRASES]


def _about(text: str, subject: List[str]) -> bool:
    if not subject:
        return False
    return len(set(subject) & _tokens(text)) / len(set(subject)) >= SUBJECT_MIN_OVERLAP


def _relation_ok(relation: str, text: str, value: str) -> bool:
    """The value is the one the sentence says did the relation: "X wrote", "written by X"."""
    forms = RELATIONS[relation]
    v = re.escape(value)
    active = re.escape(forms[0])
    passive = "|".join(re.escape(f) for f in forms[1:] if f.endswith("by"))
    if re.search(r"%s\s+%s\b" % (v, active), text):
        return True
    return bool(passive) and bool(re.search(r"\b(?:%s)\s+%s" % (passive, v), text))


def _near_subject(text: str, value: str, subject: List[str]) -> bool:
    """A subject word within NEAR_CHARS of the value: the value is about the subject, not a
    year or number from another sentence part."""
    subj = set(subject)
    for m in re.finditer(re.escape(value), text):
        window = text[max(0, m.start() - NEAR_CHARS): m.end() + NEAR_CHARS]
        if subj & _tokens(window):
            return True
    return False


def _support(state: _State, passages: Sequence[web_find.Passage]) -> Dict[str, dict]:
    """value -> {"domains", "sites", "texts", "value"}: sentences about the subject that state it.

    A who-question is accepted only with a known relation (see RELATIONS); a number or a date
    needs a word of the question's property (the content words that are not the subject)."""
    if state.kind is None or (state.kind == "name" and not state.relation):
        return {}  # no asked kind, or a name without the asked relation: nothing is accepted by agreement
    qwords = set(web_find.content_terms(state.question))
    prop = (qwords - set(state.subject) - WH_WORDS) | set(web_find.MEASURE_WORDS.get(state.question_measure, ()))
    sup: Dict[str, dict] = {}
    for p in passages:
        if p.from_snippet or not _about(p.text, state.subject):
            continue
        if state.kind in ("number", "date", "time") and prop and not (_tokens(p.text) & prop):
            continue
        for v in dict.fromkeys(_value_of(state.kind, p.text)):
            norm = re.sub(r"\s+", " ", v.strip().lower())
            if len(norm) < 2 or all(t in qwords for t in web_find.TOKEN_RE.findall(norm)):
                continue
            if not _near_subject(p.text, v, state.subject):
                continue
            if state.kind == "name" and not _relation_ok(state.relation, p.text, v):
                continue
            dom = web_find.registrable(p.url)
            entry = sup.setdefault(norm, {"domains": set(), "sites": [], "texts": [], "value": v})
            if dom not in entry["domains"]:
                entry["domains"].add(dom)
                entry["sites"].append(p.url)
                entry["texts"].append({"text": p.text, "url": p.url, "title": p.title})
    return sup


def _emit(state: _State, journal, step: str, reason: str, outcome: str, **extra) -> None:
    rec = {"step": step, "reason": reason, "outcome": outcome, "searches": state.searches,
           "pages": state.fetched, "seconds": round(time.time() - state.t0, 2), **extra}
    state.steps.append(rec)
    if journal:
        journal(rec)


def _spent(state: _State) -> Optional[str]:
    b = state.budget
    if state.searches >= b["searches"]:
        return "searches"
    if state.fetched >= b["pages"]:
        return "pages"
    if time.time() - state.t0 >= b["seconds"]:
        return "seconds"
    return None


def _search(state: _State, journal, query: str, reason: str) -> bool:
    """One query through the configured backend (organ/web_search.py). A failure is loud and recorded."""
    state.searches += 1
    state.queries.append(query)
    try:
        rows = web_search.search(query, float(os.environ.get("REBAR_SEARCH_TIMEOUT", "8")))
    except Exception as exc:  # recorded and returned as a failed search, never silent
        _emit(state, journal, "search", reason, "failed", query=query,
              error="%s: %s" % (type(exc).__name__, exc))
        return False
    fresh = [r for r in rows if web_find.registrable(r["url"]) not in state.seen_domains]
    state.rows.extend(fresh)
    _emit(state, journal, "search", reason, "ok", query=query, hits=len(rows), new=len(fresh))
    return True


def _read_more(state: _State, journal, reason: str) -> bool:
    chosen = []
    while state.next_row < len(state.rows) and len(chosen) < PAGES_PER_STEP:
        r = state.rows[state.next_row]
        state.next_row += 1
        dom = web_find.registrable(r["url"])
        if dom in state.seen_domains:
            continue
        state.seen_domains.add(dom)
        chosen.append(r)
    if not chosen:
        _emit(state, journal, "read", reason, "no_new_sites")
        return False
    room = max(0, state.budget["pages"] - state.fetched)
    chosen = chosen[:room]
    failures = []
    with_pages = []
    for r in chosen:
        try:
            with_pages.append(_read(r))
        except Exception as exc:  # loud: recorded, the loop goes on with the other sites
            failures.append("%s: %s" % (r["url"], str(exc) or exc.__class__.__name__))
    state.fetched += len(chosen)
    state.pages.extend(with_pages)
    _emit(state, journal, "read", reason, "ok", sites=len(chosen), read=sum(1 for p in with_pages if p["text"]),
          failures=failures)
    return True


def _rank(state: _State) -> List[web_find.Passage]:
    passages: List[web_find.Passage] = []
    for p in state.pages:
        passages.extend(_to_facts(p, state.subject))
    terms = web_find.content_terms(state.question)
    title_terms = list(terms)
    web_find.bm25_scores(passages, terms, title_terms, state.question)
    passages = web_find._dedupe(passages)
    web_find._ce_rerank(passages, state.question, {})
    return passages


def run(question: str, budget: Optional[dict] = None, journal: Optional[Callable[[dict], None]] = None) -> WebResult:
    b = dict(DEFAULT_BUDGET)
    b.update(budget or {})
    m = MEASURE_CUE.search(question or "")
    state = _State(question=question, kind=wanted_kind(question), relation=relation_of(question),
                   subject=_subject_terms(question), question_measure=(m.group(1).lower() if m else ""),
                   props=question_props(question), props_explicit=False, budget=b, t0=time.time())
    state.props_explicit = bool(state.props)
    if not state.props:
        # the property is the content words that are not the subject: "capital" in "the capital of X"
        state.props = set(web_find.content_terms(question)) - set(state.subject) - WH_WORDS
    base_terms = web_find.query_variants(question)
    if not _search(state, journal, base_terms[0], "question"):
        return _finish(state, "failed", reason="web_unreachable", journal=journal)
    if len(base_terms) > 1:
        _search(state, journal, base_terms[1], "content words")
    _read_more(state, journal, "first sites")

    reworded = False
    named_hop = False
    corroborated = False
    while True:
        spent = _spent(state)
        if spent:
            return _finish(state, "failed", reason="budget_" + spent, journal=journal)
        passages = _rank(state)
        top = passages[:8]
        subj_ok = [p for p in top if _about(p.text, state.subject)] or top
        if state.kind and not any(_holds(state.kind, p.text) for p in passages[:12]):
            if _read_more(state, journal, "no sentence holds the wanted %s" % state.kind):
                continue
            if not reworded and _search(state, journal, " ".join(state.subject), "reword: content words"):
                reworded = True
                _read_more(state, journal, "after reword")
                continue
            return _finish(state, "failed", reason="no_sentence_holds_kind", journal=journal)
        sup = _support(state, passages)
        # only values stated in the top-ranked sentences count: a value far down the list is noise
        top_texts = {p.text for p in passages[:8]}
        for entry in sup.values():
            entry["texts"] = [t for t in entry["texts"] if t["text"] in top_texts] or entry["texts"]
            entry["domains"] = {web_find.registrable(t["url"]) for t in entry["texts"]}
        multi = {k: v for k, v in sup.items() if len(v["domains"]) >= 2}
        if len(multi) >= 2 and state.kind in ("number", "date", "time", "name"):
            ranked = sorted(multi.values(), key=lambda v: -len(v["domains"]))
            _emit(state, journal, "decide", "values with support from two or more sites", "conflict",
                  values=[v["value"] for v in ranked[:3]])
            facts = [dict(t, agreed=None, support=[]) for v in ranked[:2] for t in v["texts"][:1]]
            return WebResult("conflict", facts, "two values each stated by two or more sites: %s" % ", ".join(
                v["value"] for v in ranked[:2]), state.steps)
        if len(multi) == 1:
            (norm, entry), = multi.items()
            facts = [dict(t, agreed=entry["value"], support=sorted(entry["domains"])) for t in entry["texts"][:3]]
            _emit(state, journal, "decide", "one value, two or more sites", "facts", value=entry["value"])
            return _finish(state, "facts", facts=facts, journal=journal)
        if not corroborated and subj_ok and subj_ok[0].score > 0:
            corroborated = True
            if _search(state, journal, " ".join(state.subject), "one site states it: find a second site"):
                _read_more(state, journal, "second site")
                continue
        if not named_hop:
            named_hop = True
            entity = web_find.hop_entity(top, state.subject)
            if entity and _search(state, journal, "%s %s" % (entity, " ".join(state.subject)), "second hop"):
                _read_more(state, journal, "second hop sites")
                continue
        missing = _missing_names(state)
        if missing:
            # a named subject that no fetched page mentions is not answered by the pages (decline)
            _emit(state, journal, "decide", "named subject not in any page: %s" % ", ".join(missing), "failed")
            return _finish(state, "failed", reason="entity_missing", journal=journal)
        statements = [p for p in passages if _states(state, p)]
        if not statements:
            _emit(state, journal, "decide", "no sentence states the asked thing", "failed")
            return _finish(state, "failed", reason="no_statement", journal=journal)
        # tables and info boxes win for a measure; at most two sentences are passed on
        if state.props_explicit:  # a measure: its info-box row, when one states it, comes first
            statements.sort(key=lambda p: not getattr(p, "table", False))
        facts = [{"text": p.text, "url": p.url, "title": p.title, "agreed": None, "support": []}
                 for p in statements[:2]]
        _emit(state, journal, "decide", "one site, no second site found", "facts_unconfirmed", n=len(facts))
        return _finish(state, "facts", facts=facts, journal=journal, unconfirmed=True)


def _states(state: _State, p: web_find.Passage) -> bool:
    """A sentence states the asked thing: it is about the subject, holds the asked kind of value,
    uses the asked property's words, and (for who-questions) the asked relation."""
    if p.from_snippet:
        return False
    # an info-box row carries its page title's subject (checked in _to_facts), not its own words
    if not getattr(p, "table", False) and not _about(p.text, state.subject):
        return False
    if not _holds(state.kind, p.text):
        return False
    props = state.props
    if props and (state.props_explicit or state.kind == "name"):
        # a property word, or its first four letters ("capital", "capitals"), must be in the sentence
        stems = {t[:4] for t in props}
        if not any(t[:4] in stems for t in _tokens(p.text)):
            return False
    if state.kind == "name" and state.relation and not re.search(r"\b%s" % RELATIONS[state.relation][0], p.text, re.I):
        return False
    return True


def _missing_names(state: _State) -> List[str]:
    """Capitalised words of the question (not the first word) that no fetched page or title contains."""
    seen = set()
    for p in state.pages:
        seen |= _tokens(p["text"]) | _tokens(p["row"].get("title", ""))
    return [n for n in web_find.proper_terms(state.question)
            if not all(t in seen for t in web_find.TOKEN_RE.findall(n))]


def _finish(state: _State, status: str, facts: Optional[list] = None, reason: str = "",
            journal=None, unconfirmed: bool = False) -> WebResult:
    if unconfirmed:
        reason = "unconfirmed"
    if status == "failed":
        _emit(state, journal, "stop", reason, "failed")
    res = WebResult(status=status, facts=facts or [], reason=reason, steps=state.steps)
    return res
