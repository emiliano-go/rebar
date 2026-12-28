"""State resolution over the structured ledger: the latest stated value.

A conversation restates a changing quantity: "I've written four short
stories so far" in May, "I've completed seven" in June.  The ordinary reader
is a best-single-span decision, so it can return the May number from a
sentence that scores slightly higher; the archive, however, already knows
which statement is later.

This module reads the ledger's typed entries (the same sidecar the archive
builds at ingest) and returns dated candidates for one question:

* entries are the person's own statements (user speaker, positive polarity);
* a number is a candidate when it sits near one of the question's content
  terms, with extra weight when the asked unit or the counted noun follows
  it ("10 pounds", "7 short stories") and weight falling with distance;
* a recurrence phrase ("every week") is a candidate for "how often";
* the best candidate is the highest-scoring one, ties broken by date.

It is a candidate generator, not a verdict: ``best_state`` returns one dated
row and the caller decides whether a later statement may replace an answer.
Besides numbers, it reads the ledger's dated sentences for non-numeric state
values (a name, a company, a place, a preference), ordered by date and
message order and aware of update cues (now/currently/recently/changed/
back to/again); a previous/initial question reads the earlier statement.
It never looks anything up and never sees the gold.
"""
from core_py.loud import fell_back as _fell_back
import re

_NUMWORD = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
            "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
            "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
            "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
            "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}
_NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![\w.])")
_YEAR = re.compile(r"^(?:19|20)\d\d$")
_REC = re.compile(r"\b(every (?:day|week|month|year|other week)|daily|weekly|"
                  r"monthly|yearly|once a (?:day|week|month)|twice a "
                  r"(?:day|week|month))\b", re.I)
_OFTEN = re.compile(r"\bhow often\b", re.I)
_TOTAL = re.compile(r"\b(?:in total|total|altogether|combined|overall|sum)\b",
                    re.I)
_UNITS = {
    "money": r"\$|dollars?|bucks|euros?",
    "weight": r"pounds?|lbs?|kg|kilograms?|ounces?|oz",
    "distance": r"miles?|km|kilometers?",
    "duration": r"days?|weeks?|months?|years?|hours?|minutes?",
}


def _stems(text):
    try:
        from .consumer_aggregate import _stems as f
    except ImportError:
        from consumer_aggregate import _stems as f
    return f(text)


def _topical_stems(q):
    try:
        from .consumer_aggregate import _topical_stems as f
    except ImportError:
        from consumer_aggregate import _topical_stems as f
    return f(q)


def _demand(q):
    try:
        from .consumer_aggregate import demand, _counted_noun
    except ImportError:
        from consumer_aggregate import demand, _counted_noun
    unit, op, _head = demand(q)
    counted = (_counted_noun(q) or "").split()
    return unit, op, (counted[-1].rstrip("s") if counted else "")


def _tight(text, pos, end, terms):
    """Distance from one number to the nearest matched question term."""
    low = text.lower()
    best = 99
    for st in terms:
        for m in re.finditer(re.escape(st), low):
            best = min(best, abs(m.start() - pos), abs(m.end() - end))
    return best


def _numbers(text, terms):
    """[(surface, position)] numbers near a matched term in one entry text."""
    out = []
    low = text.lower()
    for m in _NUM.finditer(text):
        raw = m.group(1)
        if _YEAR.match(raw):
            continue
        before = text[max(0, m.start() - 12):m.start()]
        if re.search(r"\d[-/]$", before) or re.match(r"^[-/]\d", text[m.end():]):
            continue
        if not any(st in low[max(0, m.start() - 45):m.end() + 45]
                   for st in terms):
            continue
        out.append((raw, m.start()))
    for word, _value in _NUMWORD.items():
        for m in re.finditer(r"\b%s\b" % word, low):
            if any(st in low[max(0, m.start() - 45):m.end() + 45]
                   for st in terms):
                out.append((word, m.start()))
    return out


def _entry_text(entry):
    text = " ".join(str(entry.get(k) or "") for k in
                    ("subject", "attribute", "predicate", "value"))
    span = entry.get("evidence_span") or {}
    if isinstance(span, dict):
        text += " " + str(span.get("text") or "")
    return text


def state_rows(q, led):
    """Every dated candidate this question's ledger entries state.

    A row is ``{"date", "value", "score", "kind"}``.  ``date`` is the
    entry's ISO day (the day the statement was made), so a caller can tell
    whether a candidate is newer than the answer it would replace.
    """
    if not led:
        return []
    try:
        from . import ledger as LED
    except ImportError:
        import ledger as LED
    if isinstance(led, dict):
        led = LED.LedgerIndex.from_dict(led)
    terms = _topical_stems(q)
    if not terms:
        return []
    unit, _op, noun = _demand(q)
    unit_rx = re.compile(_UNITS.get(unit, r"(?!)"), re.I)
    often = bool(_OFTEN.search(q or ""))
    out = []
    for entry in getattr(led, "entries", []) or []:
        if entry.get("speaker") not in ("", "user"):
            continue
        if int(entry.get("polarity", 1)) <= 0:
            continue
        text = _entry_text(entry)
        if not (_stems(text) & terms):
            continue
        date = str(entry.get("date") or "")
        if often:
            for m in _REC.finditer(text):
                out.append({"date": date, "value": m.group(1),
                            "score": 3.0, "kind": "recurrence"})
            continue
        for raw, pos in _numbers(text, terms):
            end = pos + len(raw)
            tail = text[end:end + 24]
            unit_hit = int(bool(unit_rx.search(tail)))
            noun_hit = int(bool(noun) and noun in _stems(tail))
            score = 3 * unit_hit + 2 * noun_hit + 1.0 / (
                1 + _tight(text, pos, end, terms))
            out.append({"date": date, "value": raw, "score": score,
                        "kind": str(entry.get("kind") or "")})
    return out


# ------------------------------------------------- non-numeric state values
# State updates are not only counts.  A conversation also restates a name,
# a company, a place or a preference ("my old name was Johnson, but now it's
# Winters"; "moved to a new apartment in the city" then "moved back to the
# suburbs again").  The numeric candidates above cannot see those; the
# sentences come from the ledger's claim log (and entry evidence), dated and
# ordered by the message they were said in.
_UPDATE_RX = re.compile(
    r"\b(?:now|current(?:ly)?|recent(?:ly)?|just|today|these days|"
    r"new(?:est)?|latest|changed?|switch(?:ed)?|updated?|back to|again|"
    r"no longer|used to|previously|formerly|old)\b", re.I)
_PREV_RX = re.compile(
    r"\b(?:previous(?:ly)?|before|used to|earlier|prior|initially|"
    r"originally|at first|old|former(?:ly)?)\b", re.I)
_CLAUSE_CUT = re.compile(
    r"\s*[,;]\s*|\s+(?:but|so|however|although|though|because|while|"
    r"whereas)\b", re.I)
_REL_CUT = re.compile(r"\s+(?:that|which|who|whom|where|when)\b", re.I)
_TAIL_CUT = re.compile(
    r"\s+(?:again|now|too|anymore|lately|recently|currently|yet|"
    r"as a family)\b.*$|\s+for\s+(?:storage|safekeeping|keeping)\b.*$",
    re.I)
_SPEAKER_RX = re.compile(
    r"^\s*(User|Assistant|System|Human|AI)\s*:\s*", re.I)
_GENERIC_Q = frozenset(
    "what which who where when how did do does have has had was were is are "
    "the a an my me i you your".split())


def _strip_speaker(text):
    s = str(text or "").strip()
    m = _SPEAKER_RX.match(s)
    if m:
        return s[m.end():].strip()
    return s


def _is_assistant(text, speaker=""):
    if str(speaker or "").lower() in ("assistant", "ai", "system"):
        return True
    return bool(re.match(r"^\s*(?:assistant|ai|system)\s*:", str(text or ""),
                         re.I))


def _clip_tail(sentence, end):
    seg = str(sentence or "")[end:]
    seg = _CLAUSE_CUT.split(seg, maxsplit=1)[0]
    seg = _REL_CUT.split(seg, maxsplit=1)[0]
    seg = _TAIL_CUT.sub("", seg)
    return seg.strip(" .,;:!?\"'()")


def _raw_statements(led):
    """Every dated, ordered sentence the ledger saw, claims first."""
    out, seen = [], set()

    def add(text, date, turn, speaker, doc, seq):
        text = str(text or "").strip()
        if not text or text.startswith("#"):
            return
        norm = _strip_speaker(text)
        key = (str(date or ""), " ".join(norm.lower().split()))
        if not norm or key in seen:
            return
        seen.add(key)
        out.append({"text": text, "date": str(date or ""),
                    "turn": int(turn or 0), "speaker": str(speaker or ""),
                    "doc": str(doc or ""), "seq": seq})

    for c in getattr(led, "claims", None) or []:
        if isinstance(c, dict):
            attrs = c.get("attrs") or {}
            text = c.get("sentence") or c.get("text") or ""
            date = c.get("session_date") or c.get("date") or ""
            turn = c.get("turn") or 0
            speaker = c.get("speaker") or ""
            doc = c.get("session_id") or (attrs.get("doc_id") if
                                          isinstance(attrs, dict) else "")
        else:
            attrs = getattr(c, "attrs", None) or {}
            text = getattr(c, "sentence", "") or getattr(c, "text", "")
            date = getattr(c, "session_date", "") or getattr(c, "date", "")
            turn = getattr(c, "turn", 0) or 0
            speaker = getattr(c, "speaker", "") or ""
            doc = getattr(c, "session_id", "") or (
                attrs.get("doc_id") if isinstance(attrs, dict) else "")
        add(text, date, turn, speaker, doc, len(out))
    for e in getattr(led, "entries", None) or []:
        span = e.get("evidence_span") or {}
        text = span.get("text") if isinstance(span, dict) else ""
        add(text, e.get("date"), e.get("turn_index"), e.get("speaker"),
            e.get("session_id") or (span.get("doc_id") if
                                    isinstance(span, dict) else ""),
            len(out))
    return out


def _question_kind(q):
    ql = str(q or "").lower()
    if re.search(r"\bhow often\b", ql):
        return "often"
    if re.search(r"\bwhere\b", ql):
        return "place"
    if re.search(r"\bwhen\b", ql):
        return "date"
    return "what"


def _entity_names(q):
    skip = {"What", "Which", "Who", "Where", "When", "How", "Why", "Did",
            "Do", "Does", "Have", "Has", "Was", "Were", "Is", "Are", "My",
            "I", "The", "A", "An"}
    return [w for w in re.findall(r"\b[A-Z][a-z]+\b", str(q or ""))
            if w not in skip]


def _value_clean(value):
    s = str(value or "").strip(" .,;:!?\"'()")
    s = _TAIL_CUT.sub("", s).strip(" .,;:!?\"'()")
    return s


def _trim_question_words(value, q):
    """Drop trailing question words from a value ("... BBQ sauce")."""
    stems = _topical_stems(q)
    words = str(value or "").split()
    while words and _stems(words[-1]) & stems:
        words.pop()
    return " ".join(words)


_PLACE_MOVE = re.compile(
    r"\b(?:moved|move|moving|relocated|relocating|went|go|going|gone|"
    r"stayed|stay|staying|live|living|lived|kept|keep|keeping|stored|"
    r"storing|hang|hanging|hung|put|placed|sitting|sat)\b"
    r"[^.;,!?]{0,48}?\b(back\s+)?(to|in|at|on|under|inside|near|into|"
    r"above|behind)\s+", re.I)
_PLACE_TRIP = re.compile(
    r"\b(?:trip|travel|vacation|traveled|travelled|holiday)\b"
    r"[^.;,!?]{0,30}?\b(to|in|at)\s+", re.I)
_KEEP_PREP = frozenset(("in", "under", "inside", "above", "behind"))


def _place_value(sent, q):
    for rx in (_PLACE_MOVE, _PLACE_TRIP):
        m = rx.search(sent)
        if not m:
            continue
        prep = (m.group(2) if rx is _PLACE_MOVE else m.group(1)).lower()
        val = _clip_tail(sent, m.end())
        val = _value_clean(val)
        if not val:
            continue
        if prep in _KEEP_PREP:
            val = prep + " " + val
        return val
    return None


def _company_value(sent, q):
    prims = (
        r"\b(?:currently|now)\s+(?:working\s+|works\s+)?(?:at|for|with)\s+",
        r"\b(?:working|works|work|employed|joined|employed by)\s+"
        r"(?:at|for|with)\s+",
        r"\b(?:company|employer)\s+(?:is|was)\s+",
    )
    for rx in prims:
        m = re.search(rx, sent, re.I)
        if m:
            val = _value_clean(_clip_tail(sent, m.end()))
            if val and not re.search(r"\b(?:conference|event|meetup|mixer|"
                                     r"workshop|summit)\b", val, re.I):
                return val
    # a proper name directly after "at"/"for", not a venue or an event
    for m in re.finditer(r"\b(?:at|for)\s+([A-Z][\w&.'-]*"
                         r"(?:\s+[A-Z][\w&.'-]*){0,2})", sent):
        val = _value_clean(m.group(1))
        if val and not re.search(r"\b(?:conference|company|university|"
                                 r"college|school|store|shop|restaurant|"
                                 r"hotel|airport|office|event)\b", val, re.I):
            return val
    return None


def _attribute_value(sent, q, intent):
    ql = str(q or "").lower()
    prev = intent in ("previous", "initial") or bool(_PREV_RX.search(ql))
    if re.search(r"\bname\b", ql):
        rxs = []
        if prev:
            rxs += [
                r"\b(?:old|previous|former|maiden)\s+(?:last\s+)?name\s+"
                r"(?:was|is)\s+([A-Z][\w'-]+)",
                r"\bused to be\s+([A-Z][\w'-]+)",
            ]
        rxs += [
            r"\b(?:now|currently)\s+(?:it'?s|it is|my name is|i'?m)\s+"
            r"([A-Z][\w'-]+)",
            r"\bname\s+(?:is|was)\s+([A-Z][\w'-]+)",
        ]
        for rx in rxs:
            m = re.search(rx, sent)
            if m:
                return m.group(1)
        return None
    if re.search(r"\b(?:company|employer|works?|working|job)\b", ql):
        return _company_value(sent, q)
    if re.search(r"\bstatus\b", ql):
        m = re.search(r"\b(?:eligible for|reach(?:ed)?|hit|attain(?:ed)?|"
                      r"earned?|got|get|is|are)\s+(?:a\s+|the\s+)?"
                      r"([A-Z][A-Za-z]*(?:\s+[A-Z][A-Za-z]*){0,3}?)"
                      r"\s+status\b",
                      sent)
        if not m:
            m = re.search(r"\b([A-Z][A-Za-z]*(?:\s+[A-Z][A-Za-z]*){0,2})"
                          r"\s+status\b", sent)
        return m.group(1) if m else None
    if re.search(r"\b(?:goal|level)\b", ql):
        m = re.search(r"\b(?:goal is(?: to)?|determined to|aiming to|"
                      r"aim to|planning to|reach(?:ed)?|hit)\s+"
                      r"((?:level\s+)?\d+)", sent, re.I)
        return m.group(1) if m else None
    if re.search(r"\b(?:brand|favorite|favourite|obsessed|prefer|love)\b", ql):
        # Follow the cue the question itself uses ("obsessed with" beats a
        # stray "loving ... grill" earlier in the same sentence) and take its
        # last mention, the speaker's current value.
        cues = []
        if "obsess" in ql:
            cues.append(r"obsessed with")
        if re.search(r"favorit|favourit", ql):
            cues.append(r"favourite|favorite")
        if "prefer" in ql:
            cues.append(r"prefer")
        if re.search(r"\blove\b", ql):
            cues.append(r"in love with|love|loving")
        all_cues = (r"obsessed with|favourite|favorite|in love with|"
                    r"love|loving|prefer")
        ms = []
        if cues:
            ms = list(re.finditer(r"\b(?:%s)\b" % "|".join(cues), sent, re.I))
        if not ms:
            ms = list(re.finditer(r"\b(?:%s)\b" % all_cues, sent, re.I))
        if ms:
            tail = sent[ms[-1].end():]
            m = re.match(r"\s*(?:is\s+|was\s+|are\s+)?(?:my\s+)?(?:new\s+)?"
                         r"([A-Z][\w&.'-]*(?:\s+[A-Z0-9][\w&.'-]*)*)", tail)
            if m:
                return _trim_question_words(_value_clean(m.group(1)), q)
        return None
    if re.search(r"\blens\b", ql):
        m = re.search(r"((?:[\w-]+(?:\s+|$)){0,3}lens)\b", sent)
        if m:
            val = _value_clean(m.group(1))
            val = re.sub(r"^(?:new|a|an|my|the|old|kit)\s+", "", val,
                         flags=re.I)
            return val or None
        return None
    if re.search(r"\b(?:gadget|device|appliance)\b", ql):
        m = re.search(r"\b(?:using|use|got|bought|purchased|invested in|"
                      r"new)\s+(?:my\s+)?(?:new\s+)?"
                      r"([A-Z][\w&.'-]*(?:\s+[A-Z0-9][\w&.'-]*)*)", sent)
        if m:
            return _value_clean(m.group(1))
        return None
    return None


def _state_value(sent, q, intent):
    kind = _question_kind(q)
    if kind == "place":
        got = _place_value(sent, q)
        if got:
            return got
    elif kind == "what":
        got = _attribute_value(sent, q, intent)
        if got:
            return got
        # A named attribute (status, company, name, brand, goal) is a typed
        # slot: when the slot pattern does not match this sentence, the
        # general reader's phrase is a different kind ("United Airlines" for
        # a status), not a value for the slot.
        if re.search(r"\b(?:name|company|employer|status|brand|favorite|"
                     r"favourite|obsessed|goal)\b", str(q or ""), re.I):
            return None
    # Fall back to the general reader's own extractor for shapes not named
    # above; it is the same phrase extractor the answer stage uses.  A place
    # fallback still needs a locative predicate, or a passing mention of a
    # city ("proximity to Tampa") would become the person's location.
    if kind == "place" and not (_PLACE_MOVE.search(sent)
                                or _PLACE_TRIP.search(sent)):
        return None
    try:
        try:
            from .episodic_extract import _extract
            from .episodic_scoring import _qterms, _qtype
        except ImportError:
            from episodic_extract import _extract
            from episodic_scoring import _qterms, _qtype
        val = _extract(sent, q, _qtype(q), _qterms(q))
    except Exception:
        _fell_back()
        val = None
    if val:
        val = _value_clean(val)
        if kind == "place" and val.lower().startswith(
                ("stay ", "go ", "went ")):
            val = re.sub(r"^(?:stay|go|went)\s+(?:to|on|in|at)\s+", "", val,
                         flags=re.I).strip()
    return val or None


def _intent(q):
    try:
        try:
            from . import state_keys as SK
        except ImportError:
            import state_keys as SK
        got = SK.intent(q) or "current"
        # "my previous company" can describe someone else while the question
        # asks where they work now ("currently working at").  A current cue on
        # the asked predicate wins over a bare "previous" modifier; an
        # explicit "before" still asks for the earlier state.
        if (got == "previous"
                and not re.search(r"\bbefore\b", str(q or ""), re.I)
                and re.search(r"\b(?:currently|now)\s+(?:working|work|at|"
                              r"living|live|keeping|keep|using|use|playing|"
                              r"play|staying|stay)\b", str(q or ""), re.I)):
            return "current"
        return got
    except Exception:
        _fell_back()
        return "previous" if _PREV_RX.search(str(q or "")) else "current"


def value_rows(q, led):
    """Dated non-numeric statements for this question, ordered as said.

    Every row is ``{"date", "value", "score", "kind", "intent", "order",
    "cued"}`` where ``order`` is the message order (session document, turn,
    sentence).  Relevant statements within the same subject band compete;
    the caller picks the latest (or earliest for a previous/initial
    question).  Update cues (now/currently/recently/changed/back to/again)
    raise a statement's confidence and let a same-date update win.
    """
    if not led:
        return []
    try:
        from . import ledger as LED
    except ImportError:
        import ledger as LED
    if isinstance(led, dict):
        led = LED.LedgerIndex.from_dict(led)
    # "How often" is a recurrence question, owned by the numeric/recurrence
    # arm above.  Its fallback extractor happily returns a bare count from a
    # passing sentence; that is not a later state value and must not fill an
    # abstention for an unanswerable frequency question.
    if _OFTEN.search(str(q or "")):
        return []
    q_stems = _topical_stems(q)
    if not q_stems:
        return []
    ents = _entity_names(q)
    intent = _intent(q)
    scored = []
    for st in _raw_statements(led):
        text = _strip_speaker(st["text"])
        if not text or text.rstrip().endswith("?"):
            continue
        if _is_assistant(st["text"], st["speaker"]):
            continue
        stems = _stems(text)
        hit = stems & q_stems
        if not hit:
            continue
        rel = len(hit)
        if ents and any(re.search(r"\b%s\b" % re.escape(e), text, re.I)
                        for e in ents):
            rel += 2.0
        cued = bool(_UPDATE_RX.search(text))
        if cued:
            rel += 0.5
        val = _state_value(text, q, intent)
        if not val:
            continue
        order = (st["date"], st["doc"], st["turn"], st["seq"])
        scored.append({"date": st["date"], "value": val, "rel": rel,
                       "kind": "state", "intent": intent, "order": order,
                       "cued": cued, "text": text})
    if not scored:
        return []
    top = max(r["rel"] for r in scored)
    # A previous/initial question often names the current state ("before I
    # updated my goal"), so the old statement shares fewer words with it;
    # keep every statement that names the attribute at all.
    floor = 1.0 if intent in ("previous", "initial") else max(1.0, top * 0.35)
    kept = [r for r in scored if r["rel"] >= floor]
    kept.sort(key=lambda r: r["order"])
    out = []
    seen = set()
    for r in kept:
        key = r["value"].lower()
        if key in seen:
            continue
        seen.add(key)
        r = dict(r)
        r["score"] = 2.5 + min(2.0, r["rel"] / 5.0)
        out.append(r)
    return out

def best_state(q, led):
    """The latest stated value for this question, or None.

    Numeric quantities keep the unit/noun score and date tie-break; other
    state values (a name, a company, a place, a preference) come from the
    ledger's dated sentences and resolve by date and message order, with a
    previous/initial question reading the earlier statement instead.
    """
    rows = state_rows(q, led)
    # A bare number that merely sits near a question word (a mileage figure
    # for a status question) is not a typed numeric state: only a row with
    # the asked unit or counted noun carries score above the distance-only
    # band, and the non-numeric value arm below may still answer.
    rows = [r for r in rows if float(r.get("score") or 0) > 1.0]
    if rows:
        intent = _intent(q)
        if intent in ("previous", "initial"):
            top = max(r["score"] for r in rows)
            near = [r for r in rows if r["score"] >= top * 0.8]
            near.sort(key=lambda r: (r["date"], r["value"]))
            return near[0]
        rows.sort(key=lambda r: (r["score"], r["date"], r["value"]))
        return rows[-1]
    vrows = value_rows(q, led)
    if not vrows:
        return None
    if vrows[0]["intent"] in ("previous", "initial"):
        return vrows[0]
    return vrows[-1]
