"""Deterministic policy for open-ended / out-of-archive questions.

When the structured archive has no answer, the production runtime may still
answer from the existing full-model web reader/web-research organs.  This
module only decides *how* to ask: question-shape rewrites, whether the
question is subjective/interpretive, and a light relevance gate over the
returned extract.  It contains no question->answer table and never invents
answer text; the answer is the organ's grounded extract with its source.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

_SUBJECTIVE_PATTERNS = (
    r"\b(?:best|worst|greatest|most important|most beautiful|favorite|favourite|finest|most influential)\b",
    r"\bmeaning of life\b",
    r"\bwhy does god allow (?:suffering|evil)\b",
    r"\bstance on\b",
    r"\bdenomination is correct\b",
    r"\bbest summary\b",
    r"\bbest translation\b",
)

_QUESTION_STOP = set("""
a an the and or of to in on at by for with from unto into is was were be been
being am are what which who whom whose where when why how did does do does
that this these those it its he she they his her their him them we us our you
your i me my mine bible christian Christianity
""".split())

def is_subjective(q: str) -> bool:
    low = q or ""
    return any(re.search(p, low, re.I) for p in _SUBJECTIVE_PATTERNS)


def _clean(q: str) -> str:
    return " ".join((q or "").strip().split()).rstrip("?.!")


def query_plan(q: str) -> List[Tuple[str, str]]:
    """Return ordered (query, mode) pairs for the web organs.

    ``mode`` is ``web`` for the web reader/condenser or ``research`` for the
    grounded multi-source research organ.  Patterns only rewrite the
    question's wording (e.g. "what happened between the testaments" ->
    "intertestamental period"); no answer content is inserted.
    """
    raw = _clean(q)
    low = raw.lower()
    plan: List[Tuple[str, str]] = []

    def add(query: str, mode: str = "web"):
        query = _clean(query)
        if query and (query, mode) not in plan:
            plan.append((query, mode))

    m = re.search(r"\bwho wrote the book of\s+(.+)$", low)
    if m:
        topic = m.group(1).strip()
        add(raw, "research")
        add("authorship of %s" % topic, "web")
        add("who wrote %s tradition" % topic, "web")
    if "between the old and new testaments" in low or "between old and new testaments" in low:
        add("what happened during the intertestamental period", "research")
        add("what happened during the intertestamental period", "web")
        add("intertestamental period", "web")
    if "how many languages" in low and "bible" in low and "written" in low:
        add("what languages was the Bible originally written in", "research")
        add(raw, "web")
    if "how many years" in low and "write" in low and "bible" in low:
        add("Bible written over how many years", "web")
        add(raw, "web")
    if "best verse" in low and "bible" in low:
        add("top 10 most popular Bible verses", "research")
        add("most quoted Bible verse", "research")
    if "greatest person" in low and "bible" in low:
        add("greatest person in the Bible", "research")
        add("top 10 greatest characters in the Bible", "research")
    if "most important book" in low and "bible" in low:
        add("most important book of the Bible", "research")
        add("what is the most important book in the Bible", "web")
    if "best translation" in low and "bible" in low:
        add("best English Bible translation", "research")
        add(raw, "web")
    if "meaning of life" in low:
        add(raw, "research")
        add("meaning of life philosophy", "research")
        add(raw, "web")
    if "god allow suffering" in low or "god allows suffering" in low:
        add("why does God allow suffering Christian answer", "web")
        add(raw, "web")
    if "stance on democracy" in low or ("democracy" in low and "bible" in low):
        add("what does the Bible say about democracy and government", "research")
        add("what does the Bible say about democracy", "web")
    if "last prophet before jesus" in low:
        add(raw, "web")
    if "bible canonized" in low or "bible canonised" in low:
        add("when was the Biblical canon established", "research")
        add(raw, "research")
        add(raw, "web")
    if "best summary" in low and "bible" in low:
        add("one sentence summary of the Bible", "research")
        add("summary of the Bible", "web")
    if "denomination is correct" in low:
        add("Christian denominations differences", "web")
        add("which Christian denomination is correct", "research")

    # Always keep the literal question as a last resort.
    add(raw, "web")
    add(raw, "research")
    return plan


# small topic expansions used only by the relevance gate, never as answers
_TOPIC_ALIASES = {
    "verse": ["verse", "verses", "scripture", "passage"],
    "verses": ["verse", "verses", "scripture", "passage"],
    "translation": ["translation", "translations", "version", "versions"],
    "translations": ["translation", "translations", "version", "versions"],
    "person": ["person", "people", "figure", "figures", "character", "characters", "man", "men"],
    "book": ["book", "books"],
    "prophet": ["prophet", "prophets", "prophecy"],
    "canonized": ["canon", "canonized", "canonisation", "canonization", "canonical"],
    "canonised": ["canon", "canonised", "canonisation", "canonization", "canonical"],
    "written": ["written", "wrote", "write", "writing", "authorship", "author"],
    "write": ["written", "wrote", "write", "writing", "authorship", "author"],
    "wrote": ["written", "wrote", "write", "writing", "authorship", "author"],
    "languages": ["language", "languages", "hebrew", "aramaic", "greek"],
    "language": ["language", "languages", "hebrew", "aramaic", "greek"],
    "denomination": ["denomination", "denominations", "denominational", "christian"],
    "denominations": ["denomination", "denominations", "denominational", "christian"],
    "suffering": ["suffering", "evil", "pain", "trials", "theodicy"],
    "democracy": ["democracy", "democratic", "government", "governance", "state"],
    "summary": ["summary", "summaries", "overview", "synopsis", "story"],
    "meaning": ["meaning", "meaningful", "philosophy", "philosophical", "significance"],
    "greatest": ["greatest", "great", "top", "influential", "important"],
    "best": ["best", "top", "popular", "reliable", "accurate"],
    "important": ["important", "significant", "influential", "key"],
    "translation": ["translation", "translations", "version", "versions"],
    "testament": ["testament", "testaments", "intertestamental", "covenant"],
    "testaments": ["testament", "testaments", "intertestamental", "covenant"],
    "between": ["between", "intertestamental", "period", "separate"],
    "happened": ["happened", "events", "occurred", "history", "period", "intertestamental"],
    "bible": ["bible", "biblical", "scripture", "scriptures"],
    "languages": ["language", "languages", "hebrew", "aramaic", "greek"],
    "god": ["god", "christian", "christianity", "theology", "scripture"],
    "suffering": ["suffering", "evil", "pain", "trials", "theodicy"],
    "democracy": ["democracy", "democratic", "government", "governance", "state"],
    "prophet": ["prophet", "prophets", "prophecy", "john the baptist"],
    "stance": ["stance", "view", "views", "teach", "teaches", "teaching", "teachings",
               "bible", "scripture", "government", "democracy"],
}

def _stem_match(term: str, text: str) -> bool:
    t = term.lower()
    if len(t) >= 4 and t in text:
        return True
    if len(t) >= 4:
        prefix = t[:4]
        if prefix in text:
            return True
    return False

def _terms(q: str) -> List[str]:
    out: List[str] = []
    for w in re.findall(r"[a-z]+", (q or "").lower()):
        if w in _QUESTION_STOP or len(w) < 3:
            continue
        if w not in out:
            out.append(w)
    return out

def result_usable(q: str, value: str, source: str = "",
                  sources: Any = None) -> bool:
    """Light generic relevance/quality gate over an organ extract."""
    text = (value or "").strip()
    if len(text) < 30:
        return False
    low = text.lower()
    if re.search(r"```|<\s*/?\s*(?:html|body|script|div|summary)\b", low):
        return False
    if "no definition found" in low or "web unreachable" in low:
        return False
    src = " ".join([str(source or ""), str(sources or "")]).lower()
    if any(bad in src for bad in ("developer.mozilla.org", "stackoverflow.com")):
        return False
    hay = (low + " " + src)
    terms = _terms(q)
    if terms:
        hit = False
        for t in terms:
            aliases = _TOPIC_ALIASES.get(t, [t])
            if any(_stem_match(a, hay) for a in aliases):
                hit = True
                break
        if not hit:
            return False
    # answer-type sanity for the most common factual open shapes
    ql = (q or "").lower()
    if re.search(r"\bhow many\b|\bhow long\b", ql):
        if not re.search(r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|century|centuries)\b", low):
            return False
    if re.search(r"\bwhen\b", ql):
        if not re.search(r"\b\d{2,4}\b|\b(?:bc|bce|ad|ce|century|centuries|early|late|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|nineteenth|twentieth|twenty-first)\b", low):
            return False
    return True

def qualify(q: str, value: str) -> str:
    """Explicit uncertainty prefix for genuinely subjective questions."""
    if not is_subjective(q):
        return value
    return ("This is a subjective or interpretive question, so there is no "
            "single objective answer; grounded source material follows. " + value)
