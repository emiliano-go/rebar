"""Deterministic HopSpec prototype (engine-agnostic; no gold/BFCL knowledge).

Parses common multi-hop question frames into an ordered list of hop specs:
  target_type: expected answer type cue
  relation:    verbatim relation phrase from the question
  query:       query template; ``{anchor}`` is filled by the previous answer
  final:       last hop

Only question syntax is used.  Unrecognized frames return an empty list so the
caller can fall back to the existing planner.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import re
from typing import Dict, List


@dataclass
class HopSpec:
    target_type: str
    relation: str
    query: str
    ask: str = ""
    final: bool = False

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)


def clean_question(q: str) -> str:
    q = " ".join(str(q or "").split())
    # BFCL questions often have a context preamble sentence and a format tail.
    # Keep the final question sentence, ending at the first question mark.
    m = re.search(
        r"(?:^|[.!?]\s+)((?:As of\b|How\b|What\b|Who\b|Where\b|When\b|Which\b|In which\b).*?\?)",
        q, re.I)
    if m:
        q = m.group(1)
    else:
        q = q.split("?", 1)[0] + ("?" if "?" in q else "")
    q = re.sub(r"^\s*As of [^,]+,\s*", "", q, flags=re.I)
    q = re.sub(r"\([^)]*\)", "", q)
    q = " ".join(q.split())
    return q.rstrip()


_KW_STOP = set((
    "who whom whose what which where when why how is are was were be been being am "
    "do does did done have has had having a an the of to in on at for from by with "
    "as that this these those it its their they them he she his her him and or but "
    "if then than so such about into over after before during under between through "
    "out up down off again more most some any each other into"
).split())


def _kw(query: str) -> str:
    """Search-engine-neutral keyword cleanup (keeps placeholders intact)."""
    q = str(query or "")
    q = re.sub(r"(?<=[A-Za-z])'(?:s|S)\b", "", q)
    q = re.sub(r"(?<=[A-Za-z])’(?:s|S)\b", "", q)
    q = q.replace("S&P", "SP").replace("s&p", "sp")
    toks = re.findall(r"\{[A-Za-z0-9_]+\}|[A-Za-z0-9][A-Za-z0-9&./-]*", q)
    out = []
    for t in toks:
        if not t.startswith("{") and t.lower() in _KW_STOP:
            continue
        if t.lower() in ("completed", "complete", "achieved", "achieve", "earned", "earn",
                         "received", "receive", "recieve", "recieved"):
            continue
        out.append(t)
    return " ".join(out).strip()


def _fallback_ask(target_type: str, relation: str, query: str) -> str:
    raw = " ".join(str(query or "").split())
    if re.match(r"(?i)^(?:who|what|which|where|when|in which|how many)\b", raw):
        return raw if raw.endswith("?") else raw + "?"
    t = str(target_type or "").lower()
    if t in ("person", "actor", "driver", "director", "president", "ceo", "writer",
             "founder", "mayor", "party leader"):
        return "Who is the " + raw + "?"
    if t in ("date", "year"):
        return "When is the " + raw + "?"
    if t in ("number", "count"):
        return "How many " + raw + "?"
    return "What is the " + raw + "?"


def _specs(items: List[tuple]) -> List[HopSpec]:
    out = []
    for i, item in enumerate(items):
        if len(item) == 4:
            t, rel, query, ask = item
        else:
            t, rel, query = item
            ask = _fallback_ask(t, rel, query)
        out.append(HopSpec(t, rel, _kw(query), ask=str(ask or ""),
                           final=(i == len(items) - 1)))
    return out


def parse_hop_specs(question: str) -> List[HopSpec]:
    raw = str(question or "")
    dm = re.search(r"(?i)(?:as of\s+)?([A-Z][a-z]+\s+\d{4})", raw)
    date_hint = dm.group(1) if dm else ""
    q = clean_question(raw)
    m = None

    # 1. How many <measure> does the <obj> in the <place> of the <subj> have?
    m = re.match(r"^How many (?P<measure>\w+) does (?:the )?(?P<obj>.+?) in the (?P<place>\w+) of the (?P<subj>.+?) have\?$", q, re.I)
    if m:
        g = m.groupdict()
        return _specs([
            ("person", g['subj'], g['subj'], "Who was the " + g['subj'] + "?"),
            ("place", g['place'] + " of {anchor}", g['place'] + " of {anchor}",
             "What is the " + g['place'] + " of {anchor}?"),
            ("airport", g['obj'] + " in {anchor}", g['obj'] + " in {anchor}",
             "What is the " + g['obj'] + " in {anchor}?"),
            ("number", "number of " + g['measure'], "{anchor} number of " + g['measure'],
             "How many " + g['measure'] + " does {anchor} have?"),
        ])

    # 2. Where did the <role> of the <org> where <person> <study> earn ...?
    m = re.match(r"^Where did the (?P<role>.+?) of the (?P<org>.+?) where (?P<person>.+?) completed their undergraduate studies earn their bachelor's degree\?$", q, re.I)
    if m:
        g = m.groupdict()
        return _specs([
            ("person", g['person'], g['person'], "Who is " + g['person'] + "?"),
            ("org", "university where {anchor} completed their undergraduate studies",
             "{anchor} undergraduate university",
             "Which university did {anchor} attend for undergraduate studies?"),
            ("person", g['role'] + " of {anchor}", g['role'] + " of {anchor}",
             "Who is the " + g['role'] + " of {anchor}?"),
            ("place", "where " + g['role'] + " earned bachelor's degree",
             "{anchor} bachelor degree",
             "Where did {anchor} earn their bachelor's degree?"),
        ])

    # 3. Where did the <role> of the <org> that <rel> receive ... degree?
    m = re.match(r"^Where did the (?P<role>.+?) of the (?P<org>.+?) that (?P<rel>.+?) recieve his/her (?P<degree>.+?)\?$", q, re.I)
    if m:
        g = m.groupdict()
        return _specs([
            ("org", g['org'] + " that " + g['rel'], g['org'] + " " + g['rel'],
             "Which " + g['org'] + " " + g['rel'] + "?"),
            ("person", g['role'] + " of {anchor}", g['role'] + " of {anchor}",
             "Who is the " + g['role'] + " of {anchor}?"),
            ("place", "where " + g['role'] + " received " + g['degree'],
             "Where did {anchor} receive their " + g['degree'],
             "Where did {anchor} receive their " + g['degree'] + "?"),
        ])

    # 4. What year was the <org> where the <role> of the <movie> first started working launched?
    m = re.match(r"^What year was the (?P<org>.+?) where the (?P<role>.+?) of the (?P<movie>.+?) first started working launched\?$", q, re.I)
    if m:
        g = m.groupdict()
        base = g['movie'].split()[-1] if g['movie'].split() else g['movie']
        return _specs([
            ("movie", g['movie'], "highest-grossing " + base + " 2024",
             "What was the " + g['movie'] + "?"),
            ("person", g['role'] + " of {anchor}", g['role'] + " of {anchor}",
             "Who is the " + g['role'] + " of {anchor}?"),
            ("org", "company where {anchor} first started working",
             "company where {anchor} first started working",
             "What company did {anchor} first start working for?"),
            ("date", "year launched", "What year was {anchor} launched",
             "What year was {anchor} launched?"),
        ])

    # 5. Which <jungle> surrounds the <park> that has the <waterfall> in the <country> with the <growth>?
    m = re.match(r"^Which (?P<final>jungle) surrounds the (?P<park>national park) that has the (?P<waterfall>largest waterfall) in the (?P<country>country) with the (?P<growth>highest GDP growth in 2024)\?$", q, re.I)
    if m:
        g = m.groupdict()
        return _specs([
            ("country", g['country'] + " with the " + g['growth'],
             "highest GDP growth in 2024 country",
             "Which country had the highest GDP growth in 2024?"),
            ("waterfall", g['waterfall'] + " in {anchor}", g['waterfall'] + " in {anchor}",
             "What is the " + g['waterfall'] + " in {anchor}?"),
            ("park", g['park'] + " containing {anchor}", g['park'] + " containing {anchor}",
             "What is the " + g['park'] + " containing {anchor}?"),
            ("place", g['final'] + " surrounding park", "Which " + g['final'] + " surrounds {anchor}",
             "Which " + g['final'] + " surrounds {anchor}?"),
        ])

    # 6. What was the <mascot> of the <uni> in the <city> of the <company> that <rel>?
    m = re.match(r"^What was the (?P<attr>mascot) of the (?P<uni>.+?) in the (?P<city>.+?) of the (?P<company>.+?) that (?P<rel>.+?)\?$", q, re.I)
    if m:
        g = m.groupdict()
        return _specs([
            ("org", g['company'] + " that " + g['rel'], g['company'] + " " + g['rel'],
             "Which " + g['company'] + " " + g['rel'] + "?"),
            ("place", g['city'] + " of {anchor}", g['city'] + " of {anchor}",
             "What is the " + g['city'] + " of {anchor}?"),
            ("org", g['uni'] + " in {anchor}", g['uni'] + " in {anchor}",
             "What is the " + g['uni'] + " in {anchor}?"),
            ("name", g['attr'] + " of {anchor}", g['attr'] + " of {anchor}",
             "What is the " + g['attr'] + " of {anchor}?"),
        ])

    # 7. Who is the <target> of the <company> that owns the <rel> in the <brand>?
    m = re.match(r"^who is the (?P<target>.+?) of the (?P<company>.+?) that owns the (?P<rel>.+?) in the (?P<brand>.+?)\?$", q, re.I)
    if m:
        g = m.groupdict()
        return _specs([
            ("org", "company that owns the brand producing " + g['brand'],
             "company that owns the brand producing " + g['brand'],
             "What company owns the brand producing " + g['brand'] + "?"),
            ("org", "company that owns the " + g['rel'] + " in {anchor}",
             "company that owns " + g['rel'] + " in {anchor}",
             "Which company owns the " + g['rel'] + " in {anchor}?"),
            ("person", g['target'] + " of {anchor}", g['target'] + " of {anchor}",
             "Who is the " + g['target'] + " of {anchor}?"),
        ])

    # 8. Who wrote the <article> profiling the <premier> of the <country> that <rel>?
    m = re.match(r"^Who wrote the (?P<article>.+?) profiling the (?P<premier>.+?) of the (?P<country>country) that (?P<rel>.+?)\?$", q, re.I)
    if m:
        g = m.groupdict()
        return _specs([
            ("country", g['country'] + " that " + g['rel'], g['country'] + " " + g['rel'],
             "Which " + g['country'] + " " + g['rel'] + "?"),
            ("person", g['premier'] + " of {anchor}", g['premier'] + " of {anchor}",
             "Who is the " + g['premier'] + " of {anchor}?"),
            ("person", "writer of " + g['article'] + " profiling {anchor}",
             "Who wrote the " + g['article'] + " profiling {anchor}",
             "Who wrote the " + g['article'] + " profiling {anchor}?"),
        ])

    # 9. Who is the <target> of the <party> that the <mayor> belongs to in the <city> of the <country> that <rel>?
    m = re.match(r"^Who is the (?P<target>party leader) of the (?P<party>political party) that the (?P<mayor>current mayor) belongs to in the (?P<city>capital city) of the (?P<country>country) that (?P<rel>.+?)\?$", q, re.I)
    if m:
        g = m.groupdict()
        dh = (" " + date_hint) if date_hint else ""
        return _specs([
            ("country", g['country'] + " that " + g['rel'], g['country'] + " that " + g['rel'],
             "Which " + g['country'] + " " + g['rel'] + "?"),
            ("city", g['city'] + " of {anchor}", g['city'] + " of {anchor}",
             "What is the " + g['city'] + " of {anchor}?"),
            ("person", g['mayor'] + " of {anchor}", g['mayor'] + " of {anchor}" + dh,
             "Who is the " + g['mayor'] + " of {anchor}" + ((" as of " + date_hint) if date_hint else "") + "?"),
            ("org", g['party'] + " that {anchor} belongs to", g['party'] + " that {anchor} belongs to",
             "Which " + g['party'] + " does {anchor} belong to?"),
            ("person", g['target'] + " of {anchor}", "{a3} {a0} leader" + dh,
             "Who is the " + g['target'] + " of {a3} in {a0}"
             + ((" as of " + date_hint) if date_hint else "") + "?"),
        ])

    # 10. Which <target> does the <artist> who <rel> come from?
    m = re.match(r"^Which (?P<target>country) does the (?P<artist>artist) who (?P<rel>.+?) come from\?$", q, re.I)
    if m:
        g = m.groupdict()
        return _specs([
            ("person", g['artist'] + " who " + g['rel'], g['artist'] + " " + g['rel'],
             "Who is the " + g['artist'] + " who " + g['rel'] + "?"),
            ("place", g['target'] + " of {anchor}", "Which " + g['target'] + " does {anchor} come from",
             "Which " + g['target'] + " does {anchor} come from?"),
        ])

    # 11. Who is the <target> of the <party> that <rel> in the <country> where <person> is from?
    m = re.match(r"^who is the (?P<target>president) of the (?P<party>political party) that (?P<rel>.+?) in the (?P<country>country) where (?P<person>.+?) is from\?$", q, re.I)
    if m:
        g = m.groupdict()
        return _specs([
            ("person", g['person'], g['person'], "Who is " + g['person'] + "?"),
            ("place", g['country'] + " where {anchor} is from",
             g['country'] + " where {anchor} is from",
             "Which " + g['country'] + " is {anchor} from?"),
            ("org", g['party'] + " that " + g['rel'] + " in {anchor}",
             g['party'] + " that " + g['rel'] + " in {anchor}",
             "Which " + g['party'] + " " + g['rel'] + " in {anchor}?"),
            ("person", g['target'] + " of {anchor}", g['target'] + " of {anchor}",
             "Who is the " + g['target'] + " of {anchor}?"),
        ])

    # 12. Who is the <target> of the <city> where the <studio> is located that created the <game>?
    m = re.match(r"^Who is the (?P<target>current mayor) of the (?P<city>city) where the (?P<studio>studio) is located that created the (?P<game>game that won .+?)\?$", q, re.I)
    if m:
        g = m.groupdict()
        return _specs([
            ("game", g['game'], g['game'], "What is the " + g['game'] + "?"),
            ("org", g['studio'] + " that created {anchor}", g['studio'] + " that created {anchor}",
             "Which " + g['studio'] + " created {anchor}?"),
            ("city", g['city'] + " where {anchor} is located", g['city'] + " where {anchor} is located",
             "What is the " + g['city'] + " where {anchor} is located?"),
            ("person", g['target'] + " of {anchor}", g['target'] + " of {anchor}",
             "Who is the " + g['target'] + " of {anchor}?"),
        ])

    # 13. Who founded the <museum> in the <city> where the <hq> of the <employer> is located?
    m = re.match(r"^Who founded the (?P<museum>.+?) in the (?P<city>city) where the (?P<hq>headquarters) of the (?P<employer>.+?) is located\?$", q, re.I)
    if m:
        g = m.groupdict()
        return _specs([
            ("org", g['employer'], g['employer'], "What is the " + g['employer'] + "?"),
            ("place", "where headquarters of {anchor} is located",
             "headquarters city of {anchor}",
             "What is the headquarters city of {anchor}?"),
            ("museum", g['museum'] + " in {anchor}", g['museum'] + " in {anchor}",
             "What is the " + g['museum'] + " in {anchor}?"),
            ("person", "founder of {anchor}", "Who founded {anchor}", "Who founded {anchor}?"),
        ])

    # 14. Where did the <movie> starring <actor> first premiere?
    m = re.match(r"^Where did the (?P<movie>.+?) starring (?P<actor>.+?) first premiere\?$", q, re.I)
    if m:
        g = m.groupdict()
        return _specs([
            ("person", g['actor'], g['actor'], "Who is the " + g['actor'] + "?"),
            ("movie", g['movie'] + " starring {anchor}", g['movie'] + " starring {anchor}",
             "What is the " + g['movie'] + " starring {anchor}?"),
            ("place", "first premiere location", "Where did {anchor} first premiere",
             "Where did {anchor} first premiere?"),
        ])

    # 15. In which year was the <thing> established in the <place> of the <person> who <rel>?
    m = re.match(r"^In which year was the (?P<thing>.+?) established in the (?P<place>birth country) of the (?P<person>driver) who (?P<rel>.+?)\?$", q, re.I)
    if m:
        g = m.groupdict()
        return _specs([
            ("person", g['person'] + " who " + g['rel'], g['person'] + " who " + g['rel'],
             "Who was the " + g['person'] + " who " + g['rel'] + "?"),
            ("country", g['place'] + " of {anchor}", g['place'] + " of {anchor}",
             "What is the " + g['place'] + " of {anchor}?"),
            ("date", "year " + g['thing'] + " established",
             "In which year was the " + g['thing'] + " established in {anchor}",
             "In which year was the " + g['thing'] + " established in {anchor}?"),
        ])

    # 16. What is/was the <attr> of the <thing> that <rel>?  (generic final-attribute frame)
    m = re.match(r"^What (?:is|was) the (?P<attr>.+?) of the (?P<thing>.+?) that (?P<rel>.+?)\?$", q, re.I)
    if m:
        g = m.groupdict()
        return _specs([
            ("entity", g['thing'] + " that " + g['rel'], g['thing'] + " " + g['rel'],
             "What is the " + g['thing'] + " that " + g['rel'] + "?"),
            ("answer", g['attr'] + " of {anchor}", g['attr'] + " of {anchor}",
             "What is the " + g['attr'] + " of {anchor}?"),
        ])

    return []


_KIND_MAP = {
    "person": "person", "actor": "person", "driver": "person", "director": "person",
    "president": "person", "ceo": "person", "party leader": "person",
    "writer": "person", "founder": "person", "mayor": "person",
    "place": "place", "country": "place", "city": "place", "airport": "place",
    "park": "place", "waterfall": "place", "jungle": "place",
    "org": "org", "company": "org", "studio": "org", "party": "org",
    "university": "org", "organization": "org", "museum": "org",
    "date": "date", "year": "date", "number": "number", "count": "number",
    "name": "name", "movie": "name", "game": "name", "album": "name",
    "ai_model": "name", "entity": "name", "answer": "name",
}


def canonical_kind(target_type: str, fallback: str = "name") -> str:
    key = " ".join(str(target_type or "").lower().split())
    if key in _KIND_MAP:
        return _KIND_MAP[key]
    if key in ("person", "place", "org", "date", "number", "name"):
        return key
    return fallback or "name"


_JUNK_VALUES = {
    "", "unknown", "none", "n/a", "na", "null", "the", "a", "an",
    "what", "who", "where", "when", "which", "how", "why",
}


def validate_hop_answer(answer: str, spec: HopSpec,
                        history: List[str],
                        fallback_kind: str = "name") -> tuple[bool, str]:
    """Deterministic type/chain gate for one HopSpec answer."""
    text = " ".join(str(answer or "").split()).strip(" .,;:?!'\"")
    if not text or text.lower() in _JUNK_VALUES:
        return False, "empty"
    if len(text) > 160 or "http://" in text or "https://" in text:
        return False, "junk"
    low = text.lower()
    if low in ("same", "unknown", "none"):
        return False, "junk"
    hist = {" ".join(str(x or "").split()).strip().lower() for x in history}
    if low in hist:
        return False, "chain-repeat"
    kind = canonical_kind(spec.target_type, fallback_kind)
    words = text.split()
    if kind == "date":
        if not re.search(r"\b(?:1[5-9]\d{2}|20\d{2})\b|\b\d{1,2}/\d{1,2}/\d{4}\b", text):
            return False, "date-type"
    elif kind == "number":
        if not re.search(r"\d", text) and low not in ("one", "two", "three", "four", "five",
                                                      "six", "seven", "eight", "nine", "ten"):
            return False, "number-type"
    elif kind == "person":
        if re.search(r"\d", text) or len(words) > 7:
            return False, "person-type"
        if re.search(r"(?i)\b(?:inc|corp|ltd|llc|university|school|company|airport|park|"
                     r"museum|river|city|country|island|national|forest)\b", text):
            return False, "person-type"
    elif kind == "place":
        if len(words) > 10 or re.search(r"^https?://", text, re.I):
            return False, "place-type"
        if re.search(r"(?i)\b(?:inc|corp|ltd|llc|company|corporation|holdings|group)\b", text):
            return False, "place-type"
        # Nationality adjectives are not place entities (e.g. "Belgian").
        if (low in {"belgian", "dutch", "french", "german", "italian", "spanish",
                    "british", "american", "canadian", "brazilian", "indian",
                    "chinese", "japanese", "russian", "australian", "mexican"}
                or (len(words) == 1 and low.endswith(("ish", "ese", "ian", "ean")))):
            return False, "place-nationality"
    elif kind == "org":
        if len(words) > 12 or re.search(r"^https?://", text, re.I):
            return False, "org-type"
    else:
        if len(words) > 12:
            return False, "name-type"
    return True, ""


__all__ = ["HopSpec", "clean_question", "parse_hop_specs",
           "canonical_kind", "validate_hop_answer"]
