"""Episodic QA over a dated conversational archive: the general answer path.

The document consumer was built for prose archives (a manual, a contract, a
book): a question names a subject, the subject's section is retrieved, and
the handler for that question shape reads the value out of it. A
conversation archive is different in kind. The evidence is a turn: "User:
my commute is 45 minutes each way", "Assistant: the hostel is called
International Budget Hostel". The question is about the person's own
history, the answer is one phrase inside one turn, and the turn that
answers may be any of a hundred in the archive.

This module is that general path. It is deliberately not a table of
benchmark questions: it reads the retrieved turns, scores their sentences
against the question's own words, decides what SHAPE the question expects
(a date, a duration, a count, an amount, a name, a place, a preference),
and extracts that shape from the best sentence with the same deterministic
patterns the rest of the consumer uses. No answer is looked up and no
question id is known here.

Honest limits are the ones the shapes imply: a question whose answer is a
computed fact across many sessions (a total, a difference between two
events) is only as good as the aggregation it can find; a question asking
for advice has no single gold phrase at all. Those abstain or answer with
the best grounded phrase rather than inventing one.
"""
import math
import re

try:
    from . import consumer_calendar as CAL
    from .consumer_text import (DATE, _rs_stem_hits_many, content_words,
                                ranked_spans, token_stem)
    from .consumer_aggregate import (aggregate_answer, archive_spans,
                                     aggregate_intent, demand)
    from . import ledger as LED
except ImportError:  # loaded flat (script/test path inserts the package dir)
    import consumer_calendar as CAL
    from consumer_text import (DATE, _rs_stem_hits_many, content_words,
                               ranked_spans, token_stem)
    from consumer_aggregate import (aggregate_answer, archive_spans,
                                    aggregate_intent, demand)
    import ledger as LED

# ---------------------------------------------------------------- turns

_SESSION_RE = re.compile(r"^#\s+Session\s+(\S+)\s*-\s*(.+?)\s*$", re.M)
_TURN_RE = re.compile(r"^##\s+(?:\d+\s+)?([A-Za-z]+)\s*\((.*)\)\s*$", re.M)
_FILE_HDR_RE = re.compile(r"^###\s+(\S+)\s+\(([^)]*)\)\s*$", re.M)
_DATE_IN_TEXT = re.compile(
    r"\b(\d{4})[/-](\d{1,2})[/-](\d{1,2})\b"
    r"|\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b")


def _date_key(text):
    """(y, m, d) from the first date in text, or None.

    The archive's session stamps are the only clock an episodic question
    can be ordered by, so a turn without one is honestly undated rather
    than assigned today.
    """
    return CAL.parse_ref(text)


_ASST_VOICE = re.compile(
    r"\b(?:i'?d be happy to|happy to help|here are|here'?s|let me know|"
    r"hope (?:this|that) helps|great question|you'?re welcome|feel free|"
    r"would you like|is there anything)\b", re.I)

_TOKEN_RE = re.compile(r"[a-z0-9']+")
_LIST_MARK_RE = re.compile(r"\s*(?:\d{1,3}[.)]|[-*+])\s")
_FIRST_PERSON_RE = re.compile(r"\b(?:i|i'm|i've|i'd|my|me|we|our)\b")
_SECOND_PERSON_RE = re.compile(r"\b(?:you|you're|you've|your|yours)\b")
_SPEAKER_ASST_RE = re.compile(
    r"\b(?:remind me|you (?:told|said|recommended|suggested|mentioned)|"
    r"your (?:previous|earlier|last)? ?(?:answer|response|list|table|"
    r"message|recommendation)s?|"
    r"what did you|our (?:previous|last) (?:chat|conversation))\b", re.I)
_SPEAKER_USER_RE = re.compile(r"\b(?:i|my|me|mine|we|our)\b", re.I)


def _lit_positions(hay, needle):
    """Non-overlapping literal match starts: what finditer returns for
    re.escape(needle), without compiling a pattern per word."""
    out = []
    if not needle:
        return out
    i = hay.find(needle)
    while i >= 0:
        out.append(i)
        i = hay.find(needle, i + len(needle))
    return out


def _guess_speaker(text):
    """Who likely wrote an excerpt that lost its heading.

    The turn heading carries the speaker, but the retrieved window can start
    inside a long turn and drop it. A conservative read of the voice
    recovers the common case: assistant boilerplate plus more second-person
    than first-person address is the assistant; a plainly first-person
    statement is the person. Anything mixed stays unknown rather than
    guessing a side.
    """
    low = text.lower()
    first = len(_FIRST_PERSON_RE.findall(low))
    second = len(_SECOND_PERSON_RE.findall(low))
    if second > first and _ASST_VOICE.search(text):
        return "assistant"
    if first > second and not _ASST_VOICE.search(text):
        return "user"
    return ""


_SECTION_TURN_RE = re.compile(r">\s*\d+\s+([A-Za-z]+)\s+\((.*)\)\s*$")
_SECTION_SESSION_RE = re.compile(r"^Session\s+(\S+)")


def _section_turn(sec, text):
    """Turn fields from a section's own heading chain, not from its excerpt."""
    name = str(sec.get("section") or "")
    m = _SECTION_TURN_RE.search(name)
    speaker = m.group(1).lower() if m else ""
    stamp = m.group(2).strip() if m else ""
    sm = _SECTION_SESSION_RE.match(name)
    session = sm.group(1) if sm else ""
    if not speaker:
        # the heading is inside the section text when the section starts at
        # the turn; read it there before giving up on the role
        head = _TURN_RE.search(text[:600])
        if head:
            speaker = head.group(1).lower()
            stamp = head.group(2).strip()
    return {"session": session, "speaker": speaker,
            "date": _date_key(stamp) or _date_key(name[:400]),
            "date_text": stamp}


def _sections_of(ctx):
    """The archive's section table as (file, start, end, section) tuples."""
    if isinstance(ctx, dict):
        cached = ctx.get("_sections_t")
        if cached is not None:
            return cached
    secs = (ctx or {}).get("sections") or []
    out = [(s.get("file"), int(s.get("start", 0)), int(s.get("end", 0)),
            str(s.get("section") or "")) for s in secs
           if isinstance(s, dict)]
    if isinstance(ctx, dict):
        ctx["_sections_t"] = out
    return out


def _expand_span(tx, fname, ctx):
    """The full section a retrieved excerpt came from, or None.

    Retrieval returns a byte window: the excerpt usually starts in the
    middle of a turn, so the role heading and the date are gone and the
    fragment reads as if nobody said it. The section table holds the exact
    range and heading of every section, so a fragment is matched back by
    its own text and the turn is returned whole.
    """
    doc = (ctx or {}).get("doc")
    secs = _sections_of(ctx)
    if doc is None or not secs:
        return None
    body = tx.split("\n", 1)[1] if tx.startswith("### ") else tx
    probe = " ".join(body.split())[:70]
    if len(probe) < 12:
        return None
    for sec_file, start, end, name in secs:
        if fname and sec_file and sec_file != fname:
            continue
        try:
            raw = doc[start:end]
        except Exception:
            continue
        text = (raw.decode("latin-1") if isinstance(raw, (bytes, bytearray))
                else str(raw))
        flat = " ".join(text.split())
        if probe in flat:
            return {"file": sec_file, "start": start, "end": end,
                    "section": name, "text": text}
    return None


def _turns(spans, ctx=None):
    """Retrieved spans -> turn records.

    A span is one archive section. Session ingestion gives every turn its
    own heading, so a span is normally exactly one turn; a coarser archive
    (a whole session per section) is split here instead of being treated
    as one giant turn.

    When the archive's section table is on ctx, a retrieved window is first
    expanded back to the whole section it came from: a fragment loses the
    role heading (who spoke) and the date, and both decide which turn a
    question is about. The same turn retrieved twice is kept once.
    """
    out = []
    seen = set()
    for rank, (tx, fname) in enumerate(spans):
        if not isinstance(tx, str):
            continue
        header = tx.split("\n", 1)[0] if tx.startswith("### ") else ""
        body = tx.split("\n", 1)[1] if tx.startswith("### ") else tx
        full = _expand_span(tx, fname, ctx)
        if full is not None:
            key = (full["file"], full["start"])
            if key in seen:
                continue
            seen.add(key)
            meta = _section_turn(full, full["text"])
            # the text stays the retrieved excerpt: it is the window the
            # organ ranked, and widening it to the whole turn diluted the
            # answer on single-fact questions. What the fragment was missing
            # is metadata - who spoke it and when - and that comes from the
            # section table.
            out.append({"rank": rank, "file": full["file"],
                        "session": meta["session"],
                        "speaker": meta["speaker"], "date": meta["date"],
                        "date_text": meta["date_text"],
                        "text": body.strip()})
            continue
        # the span header can carry the session date kept at ingest time;
        # it is the fallback for a window that lost the turn heading
        _dm = re.search(r"\[session:\s*([^\]]+)\]", header)
        session_date = _date_key(_dm.group(1)) if _dm else None
        heads = list(_TURN_RE.finditer(body))
        session = ""
        m = _SESSION_RE.search(body)
        if m:
            session = m.group(1)
        pieces = []
        if heads:
            for i, h in enumerate(heads):
                end = heads[i + 1].start() if i + 1 < len(heads) else len(body)
                pieces.append((h.group(1), h.group(2), body[h.end():end]))
        else:
            pieces.append(("", "", body))
        for speaker, stamp, text in pieces:
            text = text.strip()
            if not text:
                continue
            out.append({"rank": rank, "file": fname, "session": session,
                        "speaker": speaker.lower() or _guess_speaker(text),
                        "date": (_date_key(stamp) or session_date
                                 or _date_key(body[:400])),
                        "date_text": stamp.strip(),
                        "text": text})
    return out


def _sentences(text):
    """Sentence-ish units: keep list lines whole, split prose on stops."""
    out = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if re.match(r"^(?:[-*+]|\d+[.)])\s+", line) or line.startswith("|"):
            out.append(line)
            continue
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(*])", line):
            s = s.strip()
            if len(s) >= 3:
                out.append(s)
    return _merge_abbrev(out)


_ABBREV = re.compile(
    r"\b(?:st|mr|mrs|ms|dr|jr|sr|vs|etc|e\.g|i\.e|approx|fig|no|inc|ltd|co|"
    r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.$", re.I)


def _merge_abbrev(sents):
    """Re-join a sentence that was split after an abbreviation.

    "St. Mary's Church on February 5th" is one sentence; a splitter that
    treats every period as a boundary reads "St." alone and loses the date
    that belongs to the event named before it.
    """
    out = []
    for s in sents:
        if out and _ABBREV.search(out[-1]):
            out[-1] = out[-1] + " " + s
        else:
            out.append(s)
    return out


# ------------------------------------------------------------ question shape

_QTYPE_RX = [
    # an interrogative the question OPENS with owns the shape: "where did I
    # redeem a $5 coupon" is a place question that happens to contain an
    # amount, not a money question. Amount/count shapes are read only after
    # the leading wh-word has had its chance.
    ("when", re.compile(r"^\s*when\b|\bwhat (?:date|day|month|year|time)\b|\bwhich (?:date|day|month|year)\b", re.I)),
    ("who", re.compile(r"^\s*who\b|\bwhose\b", re.I)),
    ("where", re.compile(r"^\s*where\b", re.I)),
    ("money", re.compile(r"\bhow much (?:money|did i (?:pay|spend|cost))|\bhow much\b.*\b(?:pay|paid|spend|spent|cost|price|worth)\b|\bprice of\b", re.I)),
    ("duration", re.compile(r"\bhow long\b|\bhow (?:many|much) (?:days?|weeks?|months?|years?|hours?|minutes?)\b|\bhow old\b|\bduration\b|\b(?:best|fastest|slowest|personal best) time\b|\btime of\b", re.I)),
    ("count", re.compile(r"\bhow many\b|\bnumber of\b|\bhow often\b", re.I)),
    ("preference", re.compile(r"\brecommend\b|\bsuggest\b|\badvice\b|\bshould i\b|\bany (?:tips|ideas|resources)\b|\bdo you think\b|\bwhat do you think\b|\bhelp me (?:choose|decide)\b", re.I)),
    ("choice", re.compile(r"\bwhich\b.*\b(?:first|last|earlier|later|before|after|older|newer)\b|\b(?:first|last|earlier|later)\b.*\bor\b", re.I)),
    ("yesno", re.compile(r"^\s*(?:is|are|was|were|do|does|did|have|has|had|will|would|should)\b|^\s*(?:can|could) you (?:help|tell|remind|suggest|recommend|give)\b", re.I)),
    ("what", re.compile(r"^\s*(?:what|which|remind me|tell me)\b", re.I)),
]

_WH_RX = {
    "money": re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s*(?:dollars|USD|EUR|euros?)\b", re.I),
    "duration": re.compile(r"\b\d{1,2}:\d{2}\b|\b(?:\d+(?:\.\d+)?|an?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|fifty)\s*(?:-|to\s+)?\d*\s*(?:minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?)\b", re.I),
    "count": re.compile(r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|hundred)\b", re.I),
    "when": DATE,
    "who": re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b"),
    "where": re.compile(r"\b(?:at|in|from|to|near)\s+([A-Z][A-Za-z0-9'&.-]*(?:\s+(?:[A-Z][A-Za-z0-9'&.-]*|of|the|de|del))*)"),
}


def _qtype(q):
    for name, rx in _QTYPE_RX:
        if rx.search(q):
            return name
    return "what"


# ---------------------------------------------------- expected answer type
#
# The question names the kind of value it expects: "how much" wants an
# amount, "what day" a date, "who" a person, "where" a place. That kind is
# grammar, not topic - it comes from the interrogative and from attribute
# nouns any question can use - so reading it is general. Extraction reads it
# first and then prefers a value of that kind, instead of returning the first
# leftover phrase: "Wells Fargo" was the answer to "what amount was I
# pre-approved for ... from Wells Fargo" because the bank name was the
# longest residual, not because it was an amount.
_WANT_RX = (
    ("phone", re.compile(r"\b(?:phone|telephone|fax)\s*(?:number)?\b|"
                         r"\bcontact number\b", re.I)),
    ("email", re.compile(r"\be-?mail(?:\s+address)?\b", re.I)),
    ("date", re.compile(r"^\s*when\b|\bwhat (?:date|day|month|year|time)\b|"
                        r"\bwhich (?:date|day|month|year)\b|\bwhat time\b|"
                        r"\bhow long ago\b|"
                        r"\bhow (?:many|much) days? (?:ago|before|after)\b",
                        re.I)),
    ("duration", re.compile(r"\bhow long\b|\bhow (?:many|much) "
                            r"(?:days?|weeks?|months?|years?|hours?|minutes?|"
                            r"seconds?)\b|\bduration\b|\bhow old\b", re.I)),
    ("money", re.compile(r"\bhow much\b|\b(?:amount|price|cost|balance|"
                         r"salary|income|fee|charge|discount|worth)\b|"
                         r"\$\s?\d", re.I)),
    ("count", re.compile(r"\bhow many\b|\bhow often\b|\bnumber of\b", re.I)),
    ("person", re.compile(r"^\s*who\b|\bwhom\b|\bwhose\b", re.I)),
    ("place", re.compile(r"^\s*where\b", re.I)),
    ("role", re.compile(r"\b(?:occupation|profession|job|role|position)\b",
                        re.I)),
    ("org", re.compile(r"\b(?:company|employer|organization|organisation|"
                       r"brand|manufacturer|airline)\b", re.I)),
    ("name", re.compile(r"\bname\b|\bcalled\b|\btitled\b|\bwhich (?:play|song|"
                        r"book|movie|film|show|series|restaurant|hotel|hostel|"
                        r"deli|store|shop|game|podcast)\b", re.I)),
    ("color", re.compile(r"\bcolou?r\b", re.I)),
    ("yesno", re.compile(r"^\s*(?:is|are|was|were|do|does|did|have|has|had|"
                         r"can|could|would|should|will)\b", re.I)),
    ("preference", re.compile(r"\brecommend\b|\bsuggest\b|\badvice\b|"
                              r"\bshould i\b|\bany (?:tips|ideas|resources)\b|"
                              r"\bwhat do you think\b", re.I)),
)

# Kinds whose value has a checkable surface form. A candidate of the wrong
# shape is not this question's answer even when it is topically close.
_STRICT_WANTS = {"phone", "email", "money", "date", "duration", "count",
                 "yesno", "color"}

_WEEKDAY_RX = re.compile(
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.I)
_MONTH_RX = re.compile(
    r"\b(?:january|february|march|april|may|june|july|august|september|"
    r"october|november|december)\b", re.I)
_NUM_WORD = (r"(?:\d[\d,]*|one|two|three|four|five|six|seven|eight|nine|ten|"
             r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|"
             r"eighteen|nineteen|twenty|thirty|forty|fifty|hundred)")
_MONEY_VALUE = re.compile(
    r"\$\s?\d(?:[\d,]*\d)?(?:\.\d+)?|"
    r"\b\d(?:[\d,]*\d)?(?:\.\d+)?\s*(?:dollars|USD|euros?|EUR|bucks)\b|"
    r"\b\d+(?:\.\d+)?\s?%", re.I)
_TIME_VALUE = re.compile(
    r"\b\d{1,2}:\d{2}(?:\s*[ap]\.?m\.?)?\b|"
    r"\b\d{1,2}\s*(?:[ap]\.?m\.?|o'clock)\b", re.I)
_PHONE_VALUE = re.compile(
    r"(?:\+\d[\d\s()./-]{6,}\d|\b\d{3}[\s.-]\d{3}[\s.-]\d{4}\b)")
_EMAIL_VALUE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_DUR_VALUE = re.compile(
    r"\b" + _NUM_WORD + r"\s*(?:-|to\s+)?\d*\s*(?:seconds?|minutes?|mins?|"
    r"hours?|hrs?|days?|weeks?|months?|years?)\b", re.I)


_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
              "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
              "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
              "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
              "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
              "hundred": 100}


def _want(q):
    for name, rx in _WANT_RX:
        if rx.search(q):
            return name
    return "what"


def _fits(value, want):
    """Does this value have the surface form the question asked for?"""
    if not value:
        return False
    v = str(value).strip()
    if want == "phone":
        return len(re.sub(r"\D", "", v)) >= 7
    if want == "email":
        return bool(_EMAIL_VALUE.search(v))
    if want == "money":
        return bool(_MONEY_VALUE.search(v)) or (
            "$" in v and bool(re.search(r"\d", v)))
    if want == "date":
        return bool(DATE.search(v) or _WEEKDAY_RX.search(v)
                    or _MONTH_RX.search(v) or _TIME_VALUE.search(v)
                    or re.search(r"\b(?:yesterday|today|tomorrow|last|next|"
                                 r"this)\b", v, re.I))
    if want == "duration":
        return bool(_DUR_VALUE.search(v))
    if want == "count":
        return bool(re.search(r"\b" + _NUM_WORD + r"\b", v, re.I))
    if want == "yesno":
        return bool(re.match(r"^(?:yes|no|correct|right|exactly|not really)\b",
                             v, re.I))
    if want == "color":
        return bool(re.search(
            r"\b(?:gray|grey|white|black|red|blue|green|yellow|orange|purple|"
            r"pink|brown|beige|teal|navy|turquoise|gold|silver|ivory|maroon|"
            r"violet|indigo|magenta|cyan)\b", v, re.I))
    if want in ("name", "org", "person"):
        return bool(re.search(r"[A-Z]", v)) or bool(re.search(r"[\"']", v))
    if want == "place":
        return bool(re.search(r"\b(?:at|in|on|under|inside|near|from|to|by|"
                             r"next to|behind)\b", v, re.I)
                    or re.search(r"[A-Z]", v))
    if want == "role":
        return len(v.split()) >= 2 or bool(re.search(r"\b(?:at|for|as)\b",
                                                     v, re.I))
    return True


def _nearest_m(s, rx, terms):
    """The rx match closest to one of the question's focus words, if any.

    A sentence can state several values of the same kind ("pre-approved for
    $400,000 from Wells Fargo", "it opens at 9 and closes at 5"): the one
    beside the words the question echoes is the one being asked about.
    """
    matches = list(rx.finditer(s))
    if not matches:
        return None
    if not terms:
        return matches[0]
    focus = []
    low = s.lower()
    for w in terms.values():
        focus.extend(_lit_positions(low, w.lower()))
    if not focus:
        return matches[0]
    return min(matches, key=lambda m: min(abs(m.start() - p) for p in focus))


def _nearest(s, rx, terms):
    m = _nearest_m(s, rx, terms)
    return m.group(0).strip() if m else None


def _typed_value(s, want, terms, q=""):
    """The value of the kind the question asked for, read out of one sentence."""
    if want == "phone":
        return _nearest(s, _PHONE_VALUE, terms)
    if want == "email":
        return _nearest(s, _EMAIL_VALUE, terms)
    if want == "money":
        return _nearest(s, _MONEY_VALUE, terms)
    if want == "date":
        return (_nearest(s, _TIME_VALUE, terms) or _nearest(s, DATE, terms)
                or _nearest(s, _WEEKDAY_RX, terms))
    if want == "duration":
        m = _nearest_m(s, _DUR_VALUE, terms)
        if not m:
            return None
        v = m.group(0).strip()
        after = s[m.end():]
        more = re.match(r"\s*(?:and|,)\s*((?:\d+|a|an|one|two|three|four|five|"
                        r"ten|twenty|thirty|forty|fifty)\s*(?:seconds?|minutes?|"
                        r"hours?|days?|weeks?|months?|years?))", after, re.I)
        if more:
            return (v + " and " + more.group(1)).strip()
        qual = re.match(r"\s*(each way|one way|round trip|per day|a day|"
                        r"daily|every day|a week|per week|weekly|a month|"
                        r"per month|monthly|a year|per year|yearly)", after,
                        re.I)
        return (v + (" " + qual.group(1) if qual else "")).strip()
    if want == "count":
        m = None
        for cand in re.finditer(r"\b(" + _NUM_WORD + r")\b", s, re.I):
            if _list_item_at(s, cand.start()):
                continue
            m = cand
            break
        if not m:
            return None
        raw = m.group(1)
        # a frequency answer is the whole rate ("three times a week"); a
        # "how many" answer is the number, written as a numeral because
        # that is how a count is stated back
        if re.search(r"\bhow often\b", q, re.I):
            after = s[m.end():]
            unit = re.match(r"\s*(times?\s+(?:a|per|each)\s+"
                            r"(?:day|week|month|year)|"
                            r"(?:a|per|each)\s+(?:day|week|month|year)|"
                            r"daily|weekly|monthly|yearly)", after, re.I)
            return (raw + (" " + unit.group(1) if unit else "")).strip()
        # the archive's own surface form is kept: it writes "four bikes"
        # or "4 bikes", and rewriting one into the other would guess the
        # gold's notation instead of quoting the evidence
        return raw
    if want == "color":
        return _nearest(s, re.compile(
            r"\b((?:(?:a|an|the)\s+)?(?:(?:lighter|darker|light|dark|brighter|"
            r"deeper|softer|warm|cool)\s+)?(?:shade of\s+)?(?:gray|grey|white|black|red|blue|"
            r"green|yellow|orange|purple|pink|brown|beige|teal|navy|turquoise|"
            r"gold|silver|ivory|maroon|violet|indigo|magenta|cyan))\b", re.I),
            terms)
    return None


# ---------------------------------------------------------------- scoring

_STOP = set("""a an the i my me we our us you your he she it they them his her
their this that these those is are was were be been being am do does did done
have has had having can could would should will shall may might must of in on
at to from for with about into over under between after before during since
until while as by and or but not no yes so if then than there here what which
who whom whose when where why how many much more most some any all each every
both few other another such own same too very just also only ever still yet
again once twice time times told tell said say says asked ask like want wanted
think thought know knew remember remind go went going get got make made take
took give gave put see saw look looked feel felt seem seemed one ones thing
things something anything nothing everything someone anyone everyone
currently recently last first next new old now today yesterday tomorrow
please thanks thank hi hello hey quick question wondering wonder curious
exactly really actually maybe possibly right bit little lot lots
""".split())


def _list_item_at(s, pos):
    """Is position pos inside a numbered/bulleted list item?

    A list marker is layout, not a value: "1. **Flavor profile**: ..." states
    no count of one, and a name in item 4 of a list is not more relevant than
    the same name in prose.
    """
    line_start = s.rfind("\n", 0, pos) + 1
    return bool(_LIST_MARK_RE.match(s[line_start:pos]))


def _qterms(q):
    """The question's own content stems, in order, with their surface word."""
    out = {}
    for w in content_words(q):
        if w in _STOP or len(w) < 2:
            continue
        out.setdefault(token_stem(w), w)
    return out


def _stem_seq(text):
    return [token_stem(w) for w in _TOKEN_RE.findall(text.lower())]


def _speaker_target(q):
    """Whose turns a question is about, or None when it does not say."""
    if _SPEAKER_ASST_RE.search(q):
        return "assistant"
    if _SPEAKER_USER_RE.search(q):
        return "user"
    return None


def _date_ord(turn):
    d = turn.get("date")
    return d[0] * 10000 + d[1] * 100 + d[2] if d else 0


def _score(sent, terms, idf, turn, q, qtype, seq=None):
    if seq is None:
        seq = _stem_seq(sent)
    stems = set(seq)
    hits = [st for st in terms if st in stems]
    if not hits:
        return 0.0
    # BM25-shaped: idf mass of matched question terms, saturating with the
    # number of distinct matches. A stem every turn repeats weighs little.
    score = sum(idf.get(st, 1.0) for st in hits)
    score *= 1.0 + 0.3 * (len(hits) - 1)
    # phrase proximity: adjacent question words adjacent in the sentence
    qorder = [st for st in terms]
    for a, b in zip(qorder, qorder[1:]):
        if a in stems and b in stems:
            for i in range(len(seq) - 1):
                if seq[i] == a and seq[i + 1] == b:
                    score *= 1.25
                    break
    # the speaker the question is about
    target = turn.get("_target")
    sp = turn.get("speaker") or ""
    if target and sp:
        score *= 2.2 if sp == target else 0.55
    # earlier retrieved turns are more likely to be the subject
    score /= 1.0 + 0.05 * turn.get("rank", 0)
    # knowledge updates: when a topic is stated in several sessions, the
    # later statement is the current state. A dated archive can say which
    # is later, so recency is a general prior, not a guess.
    score *= 1.0 + 0.45 * turn.get("_recency", 0.0)
    # a sentence carrying the expected answer shape is more than topical
    if qtype in _WH_RX and _WH_RX[qtype].search(sent):
        score *= 1.5
    # an enumerated tip list is advice ABOUT a topic, not a statement of
    # the person's life
    if re.match(r"^\s*(?:[-*+]|\d+[.)])\s", sent) or "**" in sent:
        score *= 0.6
    # a first-person statement is the archive's factual voice
    if re.match(r"^\s*(?:so |well |by the way,? )?i\b", sent, re.I) or \
            re.search(r"\bmy\b", sent, re.I):
        score *= 1.25
    # meta/offer sentences are the assistant talking about the answer
    if re.search(r"\b(?:let me know|would you like|feel free|i can help|"
                 r"is there anything|hope (?:this|that) helps|"
                 r"let's|i'd suggest|here are|here's)\b", sent, re.I):
        score *= 0.55
    # a list introducer ends in a colon and promises items; it is not itself
    # the item that answers the question
    if sent.rstrip().endswith(":") and re.search(
            r"\b(?:here are|here's|following|options|list|some)\b", sent, re.I):
        score *= 0.5
    # the assistant performing the recommendation is the answer to
    # "what did you recommend", not the heading that summarises it
    if re.search(r"\b(?:i (?:would |'d )?(?:recommend|suggest)|"
                 r"i'd go with|my recommendation)\b", sent, re.I):
        score *= 1.6
    if sent.rstrip().endswith("?"):
        score *= 0.7
    return score


# ------------------------------------------------------------- extraction

_CLAUSE_CUT = re.compile(
    r"\s*(?:[;,]|\b(?:but|however|though|although|because|so that)\b)", re.I)
_TRAIL = re.compile(
    r"\s+(?:from|with|in|at|on|for|to|by|of|which|that|and|but|who|where|"
    r"when|while|as|since|because)\s*$", re.I)


def _trim(v, n=14):
    v = re.sub(r"\s+", " ", v or "").strip()
    # a value ends where the next sentence (or a label) begins: "Roscioli. It
    # has ..." answers with the name, not with the assistant's continuation
    v = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", v)[0]
    v = re.split(r"\s+(?:It has|It is|It's|This is|These are|You can|You should|"
                 r"Which|Here are|Here's)\b", v)[0]
    v = v.strip(" \t\n\"'`.,;:!?-")
    v = re.sub(r"^(?:that|the|a|an|it|is|was|were|are|am|be|been|in|at|from|"
               r"of|with|to|for|on|by|about|as)\s+", "", v, flags=re.I)
    v = re.sub(r"^(?:actually|really|just|also|probably|definitely|simply|"
               r"basically)\s+", "", v, flags=re.I)
    v = re.sub(r"^i\s+(?:used to be|have been|was|am|got|bought|gave|"
               r"purchased|made)\s+(?:her|him|them|it|us|a|an|the)?\s*", "", v,
               flags=re.I)
    v = _TRAIL.sub("", v)
    words = v.split()
    return " ".join(words[:n]).strip()


# ------------------------------------------------------- attribute focus
#
# Some questions ask for a named field of the person's history: their
# company, their occupation, the title of the play, the thing they bought.
# The field word is ordinary English and the answer is a phrase of a
# matching kind, so each field gets a reader that knows where that kind of
# phrase sits in a sentence (a company after "at/for", a title after a
# naming verb or in quotes, an object after "bought"). This is the general
# form of the "read the asked attribute, not the first leftover" rule.

_HYPOTHETICAL = re.compile(
    r"\b(?:i'?m|i am|we'?re|we are)\s+(?:thinking|considering|planning|"
    r"wondering|curious)\b|\bif you (?:were|decide|want)\b|"
    r"\bwould (?:be|like|you)\b|\byou (?:might|may|could)\b", re.I)

_FOCUS_KINDS = (
    ("org", re.compile(r"\b(?:company|employer|brand|manufacturer|"
                       r"organization|organisation|firm)\b", re.I)),
    ("role", re.compile(r"\b(?:occupation|profession|job|role|position)\b",
                        re.I)),
    ("title", re.compile(r"\b(?:play|song|book|movie|film|show|series|game|"
                         r"podcast|album|playlist|restaurant|hotel|hostel|"
                         r"deli|event|workshop|webinar|certification)\b",
                         re.I)),
    ("object", re.compile(r"\bwhat did i (?:buy|get|purchase|order|make|"
                          r"receive|give)\b", re.I)),
    ("stance", re.compile(r"\b(?:stance|opinion|belief|view|outlook)\b",
                          re.I)),
    ("place", re.compile(r"^\s*where\b|\b(?:place|location|address)\b",
                         re.I)),
)

_ORG_SUFFIX = re.compile(
    r"\b(?:Corp(?:oration)?|Inc|LLC|Ltd|Labs?|University|College|Hospital|"
    r"Bank|Agency|Studio|Technologies|Tech|Systems|Group|Foundation|Center|"
    r"Centre|Clinic|School|Institute)\b")
_PAST_CUES = re.compile(
    r"\b(?:previous|previously|former|formerly|initially|originally|"
    r"used to|back then|at first|earlier|before|old)\b", re.I)
_NOW_CUES = re.compile(
    r"\b(?:currently|now|these days|still|at the moment|most recent|"
    r"latest|today|recently)\b", re.I)


def _temporal_clause(sent, q):
    """The clause of a sentence that matches the question's time direction.

    A turn often states the old value and the new one together ("I used to
    be a staunch atheist, but now I'm exploring Buddhism"). For a question
    about the previous state the clause before the contrast is the
    evidence; for a current-state question it is the one after.
    """
    parts = re.split(r"\b(?:but now|but|however|though|although|these days|"
                     r"nowadays|now)\b", sent, maxsplit=1, flags=re.I)
    if len(parts) < 2:
        return sent
    if _PAST_CUES.search(q) and not _NOW_CUES.search(q):
        return parts[0]
    return parts[1] if parts[1].strip() else parts[0]


def _read_org(s, terms):
    cands = _entities(s)
    low = s.lower()
    focus = []
    for w in (terms or {}).values():
        focus += _lit_positions(low, w.lower())
    best = None
    for e in cands:
        sc = 0.0
        if _ORG_SUFFIX.search(e):
            sc += 3
        if re.search(r"\b(?:at|for|from|with|join(?:ed)?|work(?:s|ing)?)\s+"
                     r"(?:the\s+)?" + re.escape(e), s, re.I):
            sc += 2.5
        sc += 0.6 * len(e.split())
        if focus:
            pos = low.find(e.lower())
            sc += 1.2 / (1.0 + min(abs(pos - f) for f in focus) / 40.0)
        if e.lower() in _STOP:
            sc -= 3
        if best is None or sc > best[0]:
            best = (sc, e)
    if best and best[0] > 0:
        return _trim(best[1], 8)
    return None


def _read_role(s, q):
    m = re.search(r"\b(?:work(?:ed|ing)?|employed|serve[sd]?)\s+as\s+"
                  r"(?:a\s+|an\s+|the\s+)?([a-z][^.;!?]{2,60})", s, re.I)
    if not m:
        m = re.search(r"\b(?:i (?:am|was|'m)|my (?:job|role|occupation|"
                      r"position|profession) (?:is|was))\s+(?:a\s+|an\s+|"
                      r"the\s+)?([a-z][^.;!?]{2,60})", s, re.I)
    if not m:
        return None
    v = _CLAUSE_CUT.split(m.group(1))[0]
    return _trim(v, 10)


def _read_title(s, q):
    m = re.search(r"\b(?:recommend(?:ed|s)?|suggest(?:ed|s)?|called|named|"
                  r"titled|is called|known as|attended|saw|watched|read|"
                  r"listened to|played)\s+(?:a\s+|an\s+|the\s+)?"
                  r"([A-Z][A-Za-z0-9'&-]*(?:\s+[A-Z][A-Za-z0-9'&-]*){0,4})", s)
    if m:
        return _trim(m.group(1), 10)
    quoted = re.search(r"[\"\u201c]([^\"\u201d]{2,60})[\"\u201d]", s)
    if quoted:
        return _trim(quoted.group(1), 10)
    return _read_org(s, _qterms(q))


def _read_object(s, q):
    m = re.search(r"\b(?:bought|got|purchased|ordered|received|made|gave)\s+"
                  r"((?:a|an|the|my|her|his|some|two|three|four|five)?\s*"
                  r"[^.;!?]{2,60})", s, re.I)
    if not m:
        return None
    v = re.split(r"\s+(?:at|from|for|in|on|with|because|which|that|and|but)\s+",
                 m.group(1))[0]
    return _trim(v, 10)


def _read_stance(s, q):
    cl = _temporal_clause(s, q)
    m = re.search(r"\b(?:i (?:was|am|'m|used to be|considered myself|felt like|"
                  r"believed in|identified as))\s+((?:a|an|the)?\s*"
                  r"[^.;!?]{2,60})", cl, re.I)
    if not m:
        return None
    return _trim(m.group(1), 12)


def _read_place(s, q):
    m = re.search(r"\b(?:at|in|on|under|inside|near|by|to|from)\s+"
                  r"((?:(?:the|my|our|your|his|her|their|a|an)\s+)?"
                  r"[A-Za-z0-9][^.,;!?]{1,50})", s)
    if not m:
        return None
    obj = _trim(_CLAUSE_CUT.split(m.group(1))[0], 8)
    if not obj:
        return None
    # "by helping me become more patient" is a means clause, not a place:
    # a gerund after the preposition names an action, not a location.
    if re.match(r"^(?:\w+ing|me|you|it|them)\b", obj):
        return None
    prep = re.match(r"[A-Za-z]+", m.group(0))
    prep = prep.group(0).lower() if prep else ""
    if obj[:1].isupper():
        return obj
    if prep in ("at", "in", "on", "from", "to"):
        return re.sub(r"^(?:a|an|the)\s+", "", obj)
    # "under my bed" is a location phrase whose preposition carries the
    # meaning; "at the gym" is just the place. Keep the preposition only
    # when the object is not a plain named/articled place.
    return _trim(prep + " " + obj, 10)


def _focus_value(s, q, terms):
    for kind, rx in _FOCUS_KINDS:
        if not rx.search(q):
            continue
        if kind == "org":
            v = _read_org(s, terms)
        elif kind == "role":
            v = _read_role(s, q)
        elif kind == "title":
            v = _read_title(s, q)
        elif kind == "object":
            v = _read_object(s, q)
        elif kind == "stance":
            v = _read_stance(s, q)
        elif kind == "place":
            v = _read_place(s, q)
        else:
            v = None
        if v:
            return v
    return None


def _entities(sent):
    """Capitalised runs that are not merely the sentence's first word."""
    out = []
    # a name never crosses a sentence boundary ("Roscioli. It has" is a
    # name and the next sentence's opening); abbreviations are not ends
    chunks = _merge_abbrev(re.split(r"(?<=[.!?])\s+(?=[A-Z])", sent or ""))
    for chunk in chunks:
        for m in re.finditer(r"\b([A-Z][A-Za-z0-9'&-]+(?:\s+(?:[A-Z][A-Za-z0-9'&-]+|of|the|de|del|and))*)", chunk):
            e = m.group(1).strip()
            if m.start() == 0:
                # sentence-initial capital is grammar, not a name; keep it
                # only if the next word is also capitalised (a proper noun)
                if not re.match(r"^[A-Z][A-Za-z0-9'&-]+\s+[A-Z]", e):
                    continue
            if e.lower() in _STOP or len(e) < 2:
                continue
            out.append(e)
    return out


def _residual(sent, terms):
    """What is left of a sentence after the question's own words are removed.

    "What degree did I graduate with?" against "I graduated with a degree in
    Business Administration, which has helped me" marks graduated/degree and
    reads the longest unmarked run with content in it: "Business
    Administration". This is general - the question's words are the ones the
    answer sentence echoes, and the answer is the part it does not echo - and
    it needs no per-question pattern.
    """
    words = re.findall(r"[A-Za-z0-9'$%./:-]+", sent)
    if not words:
        return None
    marked = [False] * len(words)
    for i, w in enumerate(words):
        if token_stem(w.lower()) in terms:
            marked[i] = True
    runs, cur = [], []
    for i, w in enumerate(words):
        if marked[i]:
            if cur:
                runs.append(cur)
                cur = []
        else:
            cur.append((i, w))
    if cur:
        runs.append(cur)
    best = None
    for ri, run in enumerate(runs):
        txt = " ".join(w for _, w in run)
        content = [w for w in txt.split() if w.lower() not in _STOP]
        if not content:
            continue
        score = (len(content) + 0.5 * sum(1 for w in content if w[:1].isupper())) \
            / (1.0 + 0.12 * ri)
        if best is None or score > best[0]:
            best = (score, txt)
    if best is None:
        return None
    tail = re.split(r"\s+(?:which|that|who|whom|where|when|and|but|so|because|"
                    r"have you|do you|did you|is there|if you)\s+", best[1], 1)[0]
    tail = re.sub(r"^([A-Z][\w'.-]+)\s+(?:has|have|had|is|was|were)\s+.*$",
                  r"\1", tail)
    tail = re.sub(r"^(?:[a-z]+\s+)?as\s+(?:a|an|the)\s+", "", tail, flags=re.I)
    return _trim(tail, 10)


def _named_answer(sent, terms):
    """The name-like phrase a what/which question is pointing at.

    A person asking "what song", "which game", "the name of that shop" is
    asking for a NAME, and the sentence that answers it names the thing:
    at the start of a list item ("The Sugar Factory - ..."), after a
    recommending verb ("I would recommend Roscioli"), before a colon or
    dash label ("Hoop Dance - ..."). Entities are scored by proximity to
    the question's focus words, so the right name wins over a nearby
    other one.
    """
    cands = []

    def add(text, pos, bonus=0.0):
        text = _trim(text, 10)
        if not text or len(text) < 2:
            return
        cands.append((text, pos, bonus))

    m = re.match(r"^\s*(?:\d+[.)]\s*)?([A-Z][^:\-\u2013,(.\n]{1,60}?)\s*(?:-|\u2013|:|$)", sent)
    if m:
        lead = _trim(m.group(1), 6)
        lw = lead.split()
        # a sentence can start with a capital for grammar, not because a
        # name is there: "I graduated ...", "The play I attended ...",
        # "By the way ...". A real leading name is either several
        # capitalised words ("The Sugar Factory") or a single proper noun
        # followed by a label separator, and never a pronoun/determiner
        # followed by ordinary lowercase prose.
        det = {"i", "we", "it", "this", "that", "these", "those", "you",
               "your", "he", "she", "they", "there", "here", "also", "by",
               "for", "in", "on", "and", "but", "so", "if", "then", "when",
               "what", "which", "who", "how", "why", "not", "the", "a", "an",
               "my", "our", "as", "at", "to", "of", "with", "from"}
        ok = bool(lw) and lw[0].lower() not in det
        if not ok and len(lw) >= 2:
            ok = lw[1][:1].isupper()
        labelled = bool(re.search(r"[-\u2013:]\s*", sent[m.end(1):m.end(1) + 2]))
        if not labelled and len(lw) > 5:
            ok = False
        if ok and any(w.lower() not in _STOP for w in lw):
            add(lead, m.start(1), 1.0)
    for m in re.finditer(r"[\"\u201c]([^\"\u201d]{2,120})[\"\u201d]", sent):
        if not _list_item_at(sent, m.start(1)):
            add(m.group(1), m.start(1), 0.8)
    for m in re.finditer(
            r"\b(?:recommend|suggest|called|named|known as|titled|title|is|was|are|"
            r"were)\s+(?:the\s+|a\s+|an\s+)?([A-Z][A-Za-z0-9'&\-]*(?:\s+"
            r"[A-Z][A-Za-z0-9'&\-]*){0,6})", sent):
        add(m.group(1), m.start(1), 0.9)
    for m in re.finditer(r"([A-Z][A-Za-z0-9'&.\-]*(?:\s+[A-Z][A-Za-z0-9'&.\-]*)*)\s*(?:-|\u2013|:)", sent):
        add(m.group(1), m.start(1), 0.7)
    for m in re.finditer(r"\b([A-Z][A-Za-z0-9'&.\-]+(?:\s+[A-Z][A-Za-z0-9'&.\-]+)*)", sent):
        add(m.group(1), m.start(1), 0.45)
    if not cands:
        return None
    stems = set(_stem_seq(sent))
    focus_pos = []
    low = sent.lower()
    for st, w in terms.items():
        if st in stems:
            focus_pos.extend(_lit_positions(low, w.lower()))
    best = None
    for text, pos, bonus in cands:
        near = min((abs(pos - fp) for fp in focus_pos), default=500)
        score = bonus + 1.0 / (1.0 + near / 40.0) + 0.05 * len(text.split())
        if best is None or score > best[0]:
            best = (score, text)
    return best[1] if best and best[0] >= 0.85 else None


def _after_focus(sent, terms, qtype):
    """The phrase a wh-question's own words point at inside a sentence."""
    low = sent.lower()
    focus = [w for st, w in terms.items() if st in set(_stem_seq(sent))]
    best = None
    for w in sorted(focus, key=lambda x: (-len(x), x)):
        for p in _lit_positions(low, w.lower()):
            after = sent[p + len(w.lower()):]
            if len(after.strip()) < 2:
                continue
            cand = _trim(_CLAUSE_CUT.split(after)[0])
            if cand and (best is None or len(cand) < len(best)):
                best = cand
    return best


def _extract(sent, q, qtype, terms):
    """The answer-shaped phrase of one sentence/window, or None."""
    s = sent.strip()
    want = _want(q)
    if want != "preference" and _HYPOTHETICAL.search(s):
        return None
    # "the bike or the car": the answer is one of the things the question
    # offers. A sentence naming exactly one of them names the answer; a
    # sentence naming both is evidence for the ordering, not an answer.
    alts = _alternatives(q)
    if len(alts) >= 2 and qtype in ("choice", "what", "yesno"):
        hits = [a for a in alts
                if re.search(r"\b" + re.escape(a) + r"\b", s, re.I)]
        if len(hits) == 1:
            return hits[0]
    typed = _typed_value(s, want, terms, q)
    if typed and _fits(typed, want):
        return typed
    focused = _focus_value(s, q, terms)
    if focused and _plausible(focused, qtype, q, terms):
        return focused
    if re.search(r"\b(?:name of|named|called|what is the name)\b", q, re.I):
        for e in _entities(s):
            e = _trim(e, 12)
            if e:
                return e
    if qtype == "money":
        m = _WH_RX["money"].search(s)
        return m.group(0).strip() if m else None
    if qtype == "duration":
        m = _WH_RX["duration"].search(s)
        if m:
            v = m.group(0).strip()
            after = s[m.end():]
            more = re.match(r"\s*(?:and|,)\s*((?:\d+|a|an|one|two|three|four|five|ten|twenty|thirty|forty|fifty)\s*(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?))", after, re.I)
            if more:
                return (v + " and " + more.group(1)).strip()
            qual = re.match(r"\s*(each way|one way|round trip|per day|a day|"
                            r"daily|every day|a week|per week|weekly)", after, re.I)
            return (v + (" " + qual.group(1) if qual else "")).strip()
        m = re.search(r"\b(?:half|quarter|a couple of)\s+(?:an?\s+)?(?:hour|day|week|month|year)s?\b", s, re.I)
        return m.group(0) if m else None
    if qtype == "count":
        # a number attached to the asked-for object is a count of it;
        # a bare number may be a list marker or an unrelated quantity
        obj = [w for st, w in terms.items() if len(w) > 2]
        for w in sorted(obj, key=len, reverse=True):
            m = re.search(r"\b(\d+|one|two|three|four|five|six|seven|eight|"
                          r"nine|ten|eleven|twelve)\b(?:\s+[\w'-]+){0,2}\s+"
                          + re.escape(w), s, re.I)
            if m:
                return m.group(1)
        m = _WH_RX["count"].search(s)
        if m and not re.match(r"^\d+[.)]\s", s):
            return m.group(0)
        return None
    if qtype == "when":
        if re.search(r"\bwhat time\b", q, re.I):
            ts = CAL.clock_times(s)
            if ts:
                h, mi = ts[0]
                hh = h % 12 or 12
                return "%d:%02d %s" % (hh, mi, "AM" if h < 12 else "PM")
        m = DATE.search(s)
        if m:
            return m.group(0)
        m = re.search(r"\b(?:yesterday|today|last (?:week|month|year)|"
                      r"this (?:week|month|year)|next (?:week|month|year))\b", s, re.I)
        return m.group(0) if m else None
    if qtype == "who":
        m = _WH_RX["who"].search(s)
        return m.group(1) if m else None
    if qtype == "where":
        m = _WH_RX["where"].search(s)
        if m:
            return _trim(m.group(1))
        m = re.search(r"\b(?:at|in|from|to|near)\s+(?:(?:the|a|an)\s+)?"
                      r"([A-Za-z][^.,;!?]{2,40})", s)
        if m:
            return _trim(_CLAUSE_CUT.split(m.group(1))[0])
        ents = _entities(s)
        return ents[0] if ents else None
    # what/choice/yesno/preference and the fallback: the phrase after the
    # focus word, else after a copula, else the clause itself
    if qtype == "yesno":
        m = re.search(r"\b(yes|no|correct|right|exactly|not really)\b", s, re.I)
        if m:
            return m.group(1).capitalize()
    if re.search(r"\b(?:say|said|says|according to|quote|wrote|write)\b", q, re.I):
        m = re.search(r"[\"\u201c]([^\"\u201d]{4,200})[\"\u201d]", s)
        if m:
            return _trim(m.group(1), 40)
    if qtype in ("what", "choice", "yesno"):
        enum = _enumeration(s, q)
        if enum:
            return enum
        if re.search(r"\b(?:discount|percentage|percent)\b", q, re.I):
            m = re.search(r"\b\d+(?:\.\d+)?\s?%", s)
            if m:
                return m.group(0).strip()
        if re.search(r"\bwhat colou?r\b", q, re.I):
            m = re.search(r"\b((?:(?:a|an|the)\s+)?(?:(?:lighter|darker|light|dark|"
                          r"brighter|deeper|softer|warm|cool)\s+)?(?:shade of\s+)?"
                          r"(?:gray|grey|white|black|red|blue|green|yellow|orange|"
                          r"purple|pink|brown|beige|teal|navy|turquoise|gold|"
                          r"silver|ivory|maroon|violet|indigo|magenta|cyan)\b)",
                          s, re.I)
            if m:
                return m.group(1).strip()
        if re.search(r"\b(?:what|how much|how many|what percent)\b", q, re.I):
            m = re.search(r"\b(?:\d[\d,.]*\s*-\s*)?\d[\d,.]*\s*"
                          r"(?:%|Mbps|Gbps|GB|MB|TB|kWh|mph|km/h|kg|lbs?|"
                          r"inches|feet|ft|cm|mm|dollars?|USD)\b", s, re.I)
            if m:
                v = m.group(0).strip()
                # "what type/model of lens" asks for the whole noun phrase:
                # "70-200mm zoom lens", not the bare measurement
                if re.search(r"\b(?:type|kind|model|brand|make) of\b", q, re.I):
                    tail = re.match(r"\s+((?:[A-Za-z][\w-]*)(?:\s+[A-Za-z][\w-]*){0,3})",
                                    s[m.end():])
                    if tail:
                        v = (v + " " + tail.group(1)).strip()
                return v
        nv = _named_answer(s, terms)
        if nv:
            return nv
    v = _residual(s, terms)
    if v and len(v) >= 2:
        return v
    v = _after_focus(s, terms, qtype)
    if v:
        return v
    m = re.search(r"\b(?:is|was|were|are|means?|called|named)\s+(.{2,80})", s, re.I)
    if m:
        return _trim(_CLAUSE_CUT.split(m.group(1))[0])
    return _trim(s)


_META_VALUE = re.compile(
    r"^(?:here'?s a start|let me know|would you like|feel free|i can help|"
    r"is there anything|hope (?:this|that) helps|click\b|use\b|note\b|"
    r"remember\b|sure\b|of course\b|congratulations\b|great\b|okay\b|"
    r"hmm\b|i'?m\b|i'?ve\b|i'?d\b|i (?:think|would|can|will|just)\b)", re.I)


def _plausible(value, qtype, q="", terms=None):
    """Reject an extraction that is only question syntax or archive chrome.

    Three general rejections: a value with no content word left after the
    stopword list ("Do", "I'm"), a markdown heading or bold list label
    ("**Device capacities"), and a value made only of the question's own
    words - it adds no information, so it cannot be the answer to it.
    """
    if not value:
        return False
    v = str(value).strip()
    if not v or v.endswith(("?", ",", ";", ":")):
        return False
    if v.startswith(("**", "#")) or re.match(r"^[-*+]\s", v):
        return False
    if _META_VALUE.match(v):
        return False
    words = [w for w in re.findall(r"[a-z0-9]+", v.lower())
             if w not in _STOP]
    if not words or not any(len(w) > 1 or w.isdigit() for w in words):
        return False
    if terms:
        stems = {token_stem(w) for w in words}
        if stems and stems <= set(terms):
            return False
    want = _want(q) if q else ""
    if want in _STRICT_WANTS and not _fits(v, want):
        return False
    return True


def _ranked_sentences(turns, q, qtype, terms):
    n = max(1, len(turns))
    term_list = list(terms)
    df = {}
    turn_idx = _rs_stem_hits_many([t["text"] for t in turns], term_list)
    for ti, t in enumerate(turns):
        if turn_idx is not None:
            seq = {term_list[j] for j in turn_idx[ti] if j >= 0}
        else:
            seq = set(_stem_seq(t["text"]))
        for st in seq:
            if st in terms:
                df[st] = df.get(st, 0) + 1
    # BM25 idf: a word every turn repeats weighs almost nothing and a word
    # one turn carries decides the ranking. This is what lets "romantic
    # dinner" outrank "Italian restaurants in Rome" in a Rome restaurant
    # question, where the common words are all shared by the wrong turn.
    idf = {st: math.log(1.0 + (n - df.get(st, 0) + 0.5)
                        / (df.get(st, 0) + 0.5)) for st in terms}
    target = _speaker_target(q)
    dated = sorted({_date_ord(t) for t in turns if _date_ord(t)})
    for t in turns:
        t["_target"] = target
        d = _date_ord(t)
        t["_recency"] = (dated.index(d) / max(1, len(dated) - 1)) if d and len(dated) > 1 else 0.0
    # One batched call for every sentence's stem indices: per-sentence FFI
    # costs more than the Python loop, and returning strings only to decode
    # them here costs more again.
    work = []
    for t in turns:
        sents = _sentences(t["text"])
        for i, sent in enumerate(sents):
            work.append((t, i, sent, sents))
    idx_seqs = _rs_stem_hits_many([w[2] for w in work], term_list)
    scored = []
    for k, (t, i, sent, sents) in enumerate(work):
        seq = None
        if idx_seqs is not None:
            seq = [term_list[j] if j >= 0 else "" for j in idx_seqs[k]]
        sc = _score(sent, terms, idf, t, q, qtype, seq=seq)
        if sc <= 0:
            continue
        window = sent
        if i + 1 < len(sents):
            window = sent + " " + sents[i + 1]
        scored.append((sc, window, t))
    scored.sort(key=lambda x: -x[0])
    return scored, target


_MONEY_RX = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s*(?:dollars|USD|euros?|EUR)\b", re.I)


def _amount(text):
    m = _MONEY_RX.search(text)
    if not m:
        return None
    raw = re.sub(r"[^0-9.]", "", m.group(0))
    try:
        return float(raw)
    except ValueError:
        return None


def _sum_money(turns, terms):
    """Total of the amounts stated across sessions for one topic.

    "How much total money have I spent on bike-related expenses" is not a
    lookup: the amounts are scattered over the conversation, one per
    purchase, and the answer is their sum. A sentence contributes only
    when it is about the question's subject (at least one question stem)
    and states an amount; identical statements are counted once, because
    the same purchase is often repeated in a later session.
    """
    seen = set()
    total = 0.0
    found = 0
    for t in turns:
        for sent in _sentences(t["text"]):
            amt = _amount(sent)
            if amt is None:
                continue
            stems = set(_stem_seq(sent))
            if not any(st in stems for st in terms):
                continue
            # the same purchase is often restated in a later session: count
            # an amount once per object it was paid for ("bike lights $40"
            # twice is one pair of lights; lights $40 and helmet $120 are two).
            before = sent[:sent.lower().find(re.sub(r"[^0-9.]", "", str(amt)))] \
                if str(amt) in sent else sent
            head_words = [w for w in re.findall(r"[A-Za-z][A-Za-z'-]*", before)
                          if w.lower() not in _STOP]
            key = (amt, head_words[-1].lower() if head_words else "")
            if key in seen:
                continue
            seen.add(key)
            total += amt
            found += 1
    if not found:
        return None
    if abs(total - round(total)) < 0.005:
        return "$%d" % round(total)
    return "$%.2f" % total


_ALT_SEP = re.compile(r"\s*(?:,|\bor\b|\bvs\.?\b|\bversus\b)\s*", re.I)


def _alternatives(q):
    """The two things a comparison question asks to order, as written.

    Quoted titles first ("the 'Effective Time Management' workshop"), then
    the "the X or the Y" shape, then capitalised names. Returned in the
    question's own words so the answer reads like the question.
    """
    quoted = []
    for m in re.finditer(r"[\"\u201c']([^\"\u201d']{2,60})[\"\u201d']", q):
        # the noun after a quoted title belongs to it: "'Data Analysis using
        # Python' webinar" is the event, not the title alone.
        tail = re.match(r"\s+([A-Za-z]+)", q[m.end():])
        word = tail.group(1) if tail else ""
        if word and (word.lower() in _STOP or word.lower() in _ALT_TAIL_SKIP):
            word = ""
        quoted.append(m.group(1) + (" " + word if word else ""))
    if len(quoted) >= 2:
        return [quoted[0], quoted[1]]
    m = re.search(r"\bbetween\s+(?:the\s+)?(.+?)\s+and\s+(?:the\s+)?"
                  r"(.+?)\s*[?.!]?$", q, re.I)
    if m and len(m.group(1)) < 50 and len(m.group(2)) < 50:
        return [_alt_clean(m.group(1)), _alt_clean(m.group(2))]
    m = re.search(r"\b(?:the\s+)?([A-Za-z0-9][\w'’ .-]{1,40}?)\s+or\s+(?:the\s+)?"
                  r"([A-Za-z0-9][\w'’ .-]{1,40}?)\s*[?.!]?$", q, re.I)
    if m:
        a = re.sub(r"^(?:did|do|have|had|was|were|is|are|got|get|take|took|attend|attended|complete|completed|buy|bought|start|started|finish|finished|read|set up|fix|fixed|trim|trimmed|host|hosted|book|booked|watch|watched|visit|visited|take care of|work on|worked on)\s+", "", m.group(1).strip(), flags=re.I)
        b = re.sub(r"^(?:did|do|have|had|was|were|is|are|got|get|take|took|attend|attended|complete|completed|buy|bought|start|started|finish|finished|read|set up|fix|fixed|trim|trimmed|host|hosted|book|booked|watch|watched|visit|visited)\s+", "", m.group(2).strip(), flags=re.I)
        a = re.sub(r"\b(?:first|last|earlier|later|before|after)\b", "", a).strip(" ,")
        b = re.sub(r"\b(?:first|last|earlier|later|before|after)\b", "", b).strip(" ,")
        if a and b and len(a) < 50 and len(b) < 50:
            return [_alt_clean(a), _alt_clean(b)]
    caps = [c for c in _entities(q) if len(c) > 2]
    if len(caps) >= 2:
        return [_alt_clean(c) for c in caps[:2]]
    return []


_MONTH_NUM = {m: i + 1 for i, m in enumerate(
    "january february march april may june july august september october "
    "november december".split())}

_REL_AGO = re.compile(
    r"\b(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|"
    r"twelve|a couple of|couple of|few)\s+(day|week|month|year)s?\s+ago\b",
    re.I)
_REL_WORD_NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4,
                 "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
                 "ten": 10, "eleven": 11, "twelve": 12, "a couple of": 2,
                 "couple of": 2, "few": 3}


def _shift_date(anchor, days=0, months=0):
    import datetime as _dt
    y, m, d = anchor
    day = _dt.date(y, m, d)
    if months:
        total = (y * 12 + (m - 1)) + months
        y2, m2 = divmod(total, 12)
        m2 += 1
        for dd in range(day.day, 0, -1):
            try:
                day = _dt.date(y2, m2, dd)
                break
            except ValueError:
                continue
    if days:
        day = day + _dt.timedelta(days=days)
    return (day.year, day.month, day.day)


def _mention_date(text, anchor):
    """(y, m, d) of the event date written inside a turn, or None.

    The archive dates every turn, but a turn talks about events dated in
    its prose ("in mid-February", "Monday, February 27th", "three weeks
    ago"). An ordering question is about those events, so the explicit
    date wins over the conversation date; a month without a day is read at
    mid-month, and a weekday as the latest one on or before the turn.
    """
    if not anchor or not text:
        return None
    m = _REL_AGO.search(text)
    if m:
        raw = m.group(1).lower()
        n = int(raw) if raw.isdigit() else _REL_WORD_NUM.get(raw, 1)
        unit = m.group(2).lower()
        if unit == "day":
            return _shift_date(anchor, days=-n)
        if unit == "week":
            return _shift_date(anchor, days=-7 * n)
        if unit == "month":
            return _shift_date(anchor, months=-n)
        return _shift_date(anchor, months=-12 * n)
    if re.search(r"\byesterday\b", text, re.I):
        return _shift_date(anchor, days=-1)
    if re.search(r"\btoday\b", text, re.I):
        return anchor
    mon_names = "|".join(_MONTH_NUM)
    m = (re.search(r"\b(" + mon_names + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?"
                   r"(?:,?\s*(\d{4}))?", text, re.I)
         or re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(" + mon_names +
                      r")\.?(?:,?\s*(\d{4}))?", text, re.I))
    if m:
        g = m.groups()
        if g[0].isdigit():
            day_, mon_, year_ = int(g[0]), g[1], g[2]
        else:
            mon_, day_, year_ = g[0], int(g[1]), g[2]
        mo = _MONTH_NUM.get(mon_.lower())
        yr = int(year_) if year_ else anchor[0]
        if not year_ and mo > anchor[1]:
            yr -= 1
        try:
            import datetime as _dt
            d = _dt.date(yr, mo, day_)
            return (d.year, d.month, d.day)
        except ValueError:
            return None
    m = re.search(r"\b(?:mid|early|late)?[\s-]*(" + mon_names + r")\b",
                  text, re.I)
    if m:
        word = m.group(0).lower()
        mo = _MONTH_NUM[m.group(1).lower()]
        day_ = 25 if "late" in word else 5 if "early" in word else 15
        yr = anchor[0] - (1 if mo > anchor[1] else 0)
        return (yr, mo, day_)
    m = _WEEKDAY_RX.search(text)
    if m:
        names = ["monday", "tuesday", "wednesday", "thursday", "friday",
                 "saturday", "sunday"]
        want = names.index(m.group(0).lower())
        import datetime as _dt
        d = _dt.date(*anchor)
        back = (d.weekday() - want) % 7
        d = d - _dt.timedelta(days=back)
        return (d.year, d.month, d.day)
    return None


def _dates_of_mention(turns, phrase, want_month=None):
    """Every event date the turns attach to mentions of ``phrase``."""
    stems = {token_stem(w) for w in re.findall(r"[a-z0-9]+", phrase.lower())
             if w not in _STOP}
    if not stems:
        return []
    out = []
    for t in turns:
        anchor = t.get("date")
        if want_month and anchor and anchor[1] != want_month:
            continue
        for sent in _sentences(t["text"]):
            st = set(_stem_seq(sent))
            if len(stems & st) * 2 < len(stems) + 1:
                continue
            d = _mention_date(sent, anchor) or anchor
            if d:
                out.append(d)
    return out


def _date_of_mention(turns, phrase, want_month=None):
    """The earliest event date attached to a mention of ``phrase``."""
    ds = _dates_of_mention(turns, phrase, want_month)
    return min(ds) if ds else None

_ALT_TAIL_SKIP = {"first", "last", "earlier", "later", "before", "after",
                  "most", "recently", "older", "newer", "happened", "did"}


def _alt_clean(s):
    """A named alternative without the question's scaffolding around it."""
    s = " ".join((s or "").split()).strip(" ,.;:?!'\"")
    s = re.sub(r"^(?:the\s+)?narrator'?s?\s+", "", s, flags=re.I)
    s = re.sub(r"^(?:of|in|on|at|to|for|with|about|from)\s+", "", s, flags=re.I)
    return s.strip()


def _phrase_stems(phrase):
    return {token_stem(w) for w in re.findall(r"[a-z0-9']+", phrase.lower())
            if w not in _STOP}


def _mentioned(turns, phrase, extra_terms=(), qdate=None, target=None):
    """Dated mentions of a phrase: [(date, lo, hi, score, sent, turn)].

    A mention is a sentence that names the phrase (its content stems) and a
    calendar expression in the same sentence, resolved against the turn's
    own date. The turn date is the fallback when the sentence names no date
    of its own. Words the question shares with the sentence beyond the
    phrase itself raise the score, so "the bike" in a bike-repair sentence
    outranks "the bike" in a passing aside.
    """
    pst = _phrase_stems(phrase)
    if not pst:
        return []
    extra = set(extra_terms) - pst
    out = []
    for t in turns:
        ref = t.get("date") or qdate
        sp = t.get("speaker") or ""
        # the person's own turns state their life; an assistant turn
        # recommends, repeats and lists. Both can carry the event, but the
        # person's sentence is the evidence unless the question is about
        # what the assistant said.
        if target == "assistant":
            # "can you remind me what you recommended": the assistant's
            # turn is the evidence, the person's question is not.
            voice = 1.2 if sp == "assistant" else 0.85
        elif target == "user":
            voice = 1.2 if sp in ("user", "") else 0.85
        else:
            voice = 1.2 if sp in ("user", "") else 0.9
        sents = _sentences(t["text"])
        for i, sent in enumerate(sents):
            st = set(_stem_seq(sent))
            hit = len(pst & st)
            if not hit or (len(pst) > 1 and hit * 2 < len(pst)):
                continue
            score = (2.0 * hit / len(pst) + 0.25 * len(extra & st)) * voice
            dated = CAL.mentions(sent, ref) if ref else []
            if not dated and i + 1 < len(sents):
                # the date often follows in the next sentence ("... St.
                # Mary's Church. It was on February 5th.")
                dated = CAL.mentions(sent + " " + sents[i + 1], ref) if ref else []
            if not dated and i > 0:
                # ... or precedes it ("Back in February I did X. It was hard.")
                dated = CAL.mentions(sents[i - 1] + " " + sent, ref) if ref else []
            if dated:
                for m in dated:
                    out.append((m["date"], m["lo"], m["hi"], score + 0.5,
                                sent, t))
            elif t.get("date"):
                d = t["date"]
                out.append((d, d, d, score, sent, t))
    return out


def _pick_date(mentions, first=True, mode=None):
    """The date of the best-scoring mentions.

    ``mode`` is "first"/"last" for an ordering (earliest/latest of the
    equally good mentions) or "best" for one event (the highest score wins,
    because a passing later mention must not outrank the event itself).
    """
    if not mentions:
        return None
    if mode == "best":
        top = max(m[3] for m in mentions)
        best = [m for m in mentions if m[3] >= top - 1e-9]
        return min(m[0] for m in best)
    top = max(m[3] for m in mentions)
    good = [m for m in mentions if m[3] >= top * 0.8]
    good.sort(key=lambda m: m[0], reverse=not first)
    return good[0][0]


def _overlaps(lo, hi, want_lo, want_hi):
    return lo <= want_hi and want_lo <= hi


def _temporal_choice(q, turns, terms=None, qdate=None):
    """Order two named things by the dates of the events that mention them."""
    alts = _alternatives(q)
    if len(alts) < 2:
        return None
    want_first = bool(re.search(r"\b(first|earliest|earlier|older|before)\b",
                                q, re.I))
    win = _target_window(q, qdate)
    target = _speaker_target(q)
    ma = _mentioned(turns, alts[0], terms or (), qdate, target)
    mb = _mentioned(turns, alts[1], terms or (), qdate, target)
    if win:
        # "first in February" is an ordering inside a named month: an event
        # outside it is not the event the question asks to order.
        lo, hi = win[0], win[1]
        fa = [m for m in ma if _overlaps(m[1], m[2], lo, hi)]
        fb = [m for m in mb if _overlaps(m[1], m[2], lo, hi)]
        if fa and fb:
            ma, mb = fa, fb
    da = _pick_date(ma, first=want_first)
    db = _pick_date(mb, first=want_first)
    if not da or not db or da == db:
        return None
    a_first = da < db
    return alts[0] if (a_first == want_first) else alts[1]


# ----------------------------------------------------- relative windows

def _target_window(q, qdate):
    """(lo, hi, label): the days a question's own relative date names.

    "two weeks ago", "last Saturday", "the past three months" resolve
    against the day the question is asked, not against a session's date.
    A weekday and an offset in one question ("the Wednesday two months
    ago") snap the offset day to that weekday, because the person is
    naming one day, not two.
    """
    if not qdate:
        return None
    ms = CAL.mentions(q, qdate)
    if not ms:
        return None
    offs = [m for m in ms if m["kind"] in ("ago", "ahead", "dayword",
                                          "period", "past")]
    wds = [m for m in ms if m["kind"] == "weekday"]
    if offs:
        m = offs[0]
        lo, hi = m["lo"], m["hi"]
        if wds and lo == hi:
            import datetime as _dt
            delta = (_dt.date(*wds[0]["date"]).weekday()
                     - _dt.date(*lo).weekday()) % 7
            if delta > 3:
                delta -= 7
            lo = hi = CAL.add_days(lo, delta)
        return lo, hi, m["text"]
    if wds:
        m = wds[0]
        return m["lo"], m["hi"], m["text"]
    return None


def _in_window(turn, lo, hi, slack=3):
    d = turn.get("date")
    if not d:
        return False
    return CAL.day_diff(lo, d) >= -slack and CAL.day_diff(hi, d) <= slack


# --------------------------------------------------------- durations

_DUR_Q = re.compile(
    r"\bhow (?:many|much) (?:days?|weeks?|months?|years?|hours?|minutes?)\b"
    r"|\bhow long\b|\bhow old\b", re.I)


def _duration_anchors(q):
    """(kind, a, b): the event phrases a duration question relates.

    ``kind`` says how the two are related - ``between`` (|a-b|),
    ``before`` (a-b), ``after`` (b-a), ``since`` (b-a from a's start),
    ``take`` (a's own first-to-last span) or ``ago`` (question date - a).
    """
    m = re.search(r"\bbetween\s+(.+?)\s+and\s+(.+?)\s*[?.!]?$", q, re.I)
    if m:
        return ("between", m.group(1), m.group(2))
    m = re.search(r"\bfrom\s+(.+?)\s+to\s+(.+?)\s*[?.!]?$", q, re.I)
    if m:
        return ("between", m.group(1), m.group(2))
    m = re.search(r"\bhow many\s+\w+\s+(?:before|prior to)\s+(.+?)\s+did\s+i\s+"
                  r"(.+?)\s*[?.!]?$", q, re.I)
    if m:
        return ("before", m.group(1), m.group(2))
    m = re.search(r"\bhow many\s+\w+\s+after\s+(.+?)\s+did\s+i\s+"
                  r"(.+?)\s*[?.!]?$", q, re.I)
    if m:
        return ("after", m.group(1), m.group(2))
    m = re.search(r"\bhow many\s+\w+\s+did\s+it\s+take\s+(?:for\s+me\s+)?to\s+"
                  r"(.+?)\s+after\s+(.+?)\s*[?.!]?$", q, re.I)
    if m:
        return ("after", m.group(2), m.group(1))
    m = re.search(r"\bhow many\s+\w+\s+had\s+passed\s+since\s+(?:i\s+)?"
                  r"(.+?)\s+when\s+i\s+(.+?)\s*[?.!]?$", q, re.I)
    if m:
        return ("since", m.group(1), m.group(2))
    m = re.search(r"\bhow (?:many\s+\w+|long)\s+(?:have|had)\s+i\s+been\s+"
                  r"(.+?)\s+(?:when|before)\s+i\s+(.+?)\s*[?.!]?$", q, re.I)
    if m:
        return ("since", m.group(1), m.group(2))
    m = re.search(r"\bhow many\s+\w+\s+before\s+(.+?)\s+did\s+(.+?)\s*[?.!]?$",
                  q, re.I)
    if m:
        return ("before", m.group(1), m.group(2))
    m = re.search(r"\bhow long\s+(?:did|does|do)\s+i\s+take\s+to\s+"
                  r"(.+?)\s*[?.!]?$", q, re.I)
    if m:
        return ("take", m.group(1), None)
    m = re.search(r"\bhow long\s+had\s+i\s+been\s+(.+?)\s+when\s+i\s+"
                  r"(.+?)\s*[?.!]?$", q, re.I)
    if m:
        return ("since", m.group(1), m.group(2))
    m = re.search(r"\bhow long\s+(?:did|have)\s+i\s+use\s+(.+?)\s+before\s+"
                  r"(.+?)\s*[?.!]?$", q, re.I)
    if m:
        return ("since", m.group(1), m.group(2))
    m = re.search(r"\bhow many\s+\w+\s+ago\s+did\s+i\s+(.+?)\s*[?.!]?$", q, re.I)
    if m:
        return ("ago", m.group(1), None)
    return None


def _duration_answer(q, turns, terms, qdate):
    got = _duration_anchors(q)
    if not got:
        return None
    kind, a, b = got
    target = _speaker_target(q)
    ta = _mentioned(turns, a, terms, qdate, target)
    da = _pick_date(ta, mode="best")
    if kind == "ago":
        if not da or not qdate:
            return None
        return _dur_text(CAL.day_diff(da, qdate), q, da, qdate, ago=True)
    if kind == "take":
        # a single event's duration: first date to last date of its mentions
        if not ta:
            return None
        first = _pick_date(ta, first=True)
        last = _pick_date(ta, first=False)
        if first == last:
            return None
        return _dur_text(CAL.day_diff(first, last), q, first, last)
    if not b:
        return None
    tb = _mentioned(turns, b, terms, qdate, target)
    db = _pick_date(tb, mode="best")
    hint = None
    if kind == "since":
        # "how long had I been doing X": the start of X, not the day the
        # archive happens to mention it - a statement "I've been doing X for
        # two months" dates the start two months before it was said
        da = _since_start(ta)
        for m in sorted(ta, key=lambda x: -x[3]):
            hint = _stated_unit(m[4])
            if hint:
                break
    if not da or not db:
        return None
    if kind == "between":
        return _dur_text(abs(CAL.day_diff(da, db)), q, min(da, db), max(da, db))
    if kind == "before":
        return _dur_text(abs(CAL.day_diff(db, da)), q, min(da, db),
                         max(da, db))
    if kind == "after":
        return _dur_text(abs(CAL.day_diff(da, db)), q, min(da, db),
                         max(da, db))
    return _dur_text(CAL.day_diff(da, db), q, da, db, hint=hint)




def _stated_start(sent, d):
    """The day an activity began, from a sentence said on day d.

    "I've been bird watching for two months" said at the workshop dates the
    start two months earlier; without this the statement's own day is read
    as the start and the answer is zero.
    """
    m = _FOR_DUR.search(sent or "")
    if not m:
        return d
    n = CAL._num(m.group('n'))
    unit = m.group('unit').lower()
    if not n:
        return d
    if unit == "month":
        return CAL.add_months(d, -n)
    if unit == "year":
        return CAL.add_months(d, -12 * n)
    return CAL.add_days(d, -n * (7 if unit == "week" else 1))


def _stated_unit(sent):
    """The unit a sentence states a duration in ("for three months")."""
    m = _FOR_DUR.search(sent or "")
    return m.group("unit").lower() if m else None


def _since_start(mentions):
    """Earliest start of an activity across every mention of it.

    Not the best-scored mention: the sentence that states the start ("I've
    been doing X for two months") rarely matches the question as well as
    the sentence that names the later event, and the later event is the
    wrong end of the span.
    """
    if not mentions:
        return None
    return min(_stated_start(m[4], m[0]) for m in mentions)


_UNIT_Q = re.compile(r"\bhow (?:many|much)\s+"
                     r"(days?|weeks?|months?|years?|hours?|minutes?)\b", re.I)


def _months_between(a, b):
    """Whole calendar months from a to b."""
    if not a or not b:
        return 0
    lo, hi = (a, b) if a <= b else (b, a)
    n = (hi[0] - lo[0]) * 12 + hi[1] - lo[1]
    if (hi[2], ) < (lo[2], ):
        n -= 1
    return max(0, n)


def _dur_text(days, q, start=None, end=None, ago=False, hint=None):
    """A computed span, said in the unit the question asked for.

    The archive answers in the unit it was asked in ("how many days" gets
    days even when the span is a whole number of weeks), so a caller can
    compare the answer with the way a person stated it.
    """
    days = int(round(days or 0))
    m = _UNIT_Q.search(q)
    unit = m.group(1).lower().rstrip("s") if m else hint
    if unit == "week":
        weeks = round(days / 7.0, 1)
        if abs(weeks - round(weeks)) < 0.2:
            weeks = float(round(weeks))
        txt = ("%d week%s" % (weeks, "" if weeks == 1 else "s")
               if float(weeks).is_integer() else "%.1f weeks" % weeks)
    elif unit == "month":
        n = _months_between(start, end) if start and end else days // 30
        txt = "%d month%s" % (n, "" if n == 1 else "s")
    elif unit == "year":
        txt = CAL.human_span(start, end) if start and end else "%d years" % (days // 365)
    elif unit == "hour":
        txt = "%d hours" % (days * 24)
    elif unit == "minute":
        txt = "%d minutes" % (days * 1440)
    else:
        txt = "%d day%s" % (days, "" if days == 1 else "s")
    return txt + " ago" if ago else txt


_ORD_WORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
             "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
             "last": -1, "final": -1}
_ITEM_RX = re.compile(
    r"(?:^|\n)\s*(?:(\d{1,3})[.)]|([-*+]))\s+([^\n]{2,200})")


def _ordinal_pick(q, turns, terms):
    """The Nth item of the list the question's ordinal points at.

    "What was the fifth bottle", "the 27th parameter", "the 7th job in the
    list": the archive contains an enumerated list and the question asks for
    one position in it. Read the numbered items of the most relevant turn
    and return item N (or the last item for "last"). This is list algebra,
    not a lookup: it works for any enumerated answer.
    """
    # "the fifth bottle", "the 7th job": the ordinal names a list position.
    # A bare "last" is usually a time ("last time", "last week") or an
    # ordering between two alternatives ("which did I do first, X or Y"),
    # neither of which is a list, so the determiner is required.
    m = re.search(r"\bthe\s+(first|second|third|fourth|fifth|sixth|seventh|"
                  r"eighth|ninth|tenth|last|final|\d{1,3}(?:st|nd|rd|th))\b",
                  q, re.I)
    if not m:
        return None
    if (re.search(r"\b(?:which|what)\b.*\b(?:first|last|earlier|later)\b.*"
                 r"\bor\b", q, re.I)
            or re.match(r"\s*(?:time|week|month|year|night|day|summer|winter|"
                        r"spring|autumn|fall|monday|tuesday|wednesday|thursday|"
                        r"friday|saturday|sunday)\b", q[m.end():], re.I)):
        return None
    w = m.group(1).lower()
    if w in _ORD_WORD:
        want = _ORD_WORD[w]
    else:
        want = int(re.match(r"\d+", w).group(0))
    best = None
    for t in turns:
        items = _items_of(t["text"])
        if not items:
            continue
        rel = len(set(_stem_seq(t["text"])) & set(terms))
        if best is None or rel > best[0]:
            best = (rel, items)
    if not best:
        return None
    items = best[1]
    pos = max(items) if want == -1 else want
    if pos not in items:
        return None
    txt = items[pos]
    # a list item is usually "Name: detail" or "Name - detail"; keep the
    # whole item when no such label exists, because the detail is part of
    # the answer then ("Sound effects (e.g., ambient, ...)"). A separator
    # inside parentheses is part of the detail, not a label boundary.
    name = _label_cut(txt).strip()
    return _trim(name or txt, 12)


def _items_of(text):
    """The enumerated items of a turn: {position: item text}."""
    items = {}
    bullet = 0
    for im in _ITEM_RX.finditer(text or ""):
        bullet += 1
        pos = int(im.group(1)) if im.group(1) else bullet
        items.setdefault(pos, im.group(3).strip())
    return items


def _list_item_answer(q, turns, terms, target=None):
    """The list item whose own words best match what the question describes.

    "that dessert shop with the giant milkshakes" is one item of an
    assistant's numbered list; the question does not name it, it describes
    it. Score every item by how much of the question it covers and return
    the winner's label ("The Sugar Factory - A sweet shop ..." -> "The
    Sugar Factory"). A single shared word is not enough: the description
    must cover several, or it is just a topical list.
    """
    if not re.search(r"\b(?:name|what|which|who|remind)\b", q, re.I):
        return None
    want = set(terms)
    if not want:
        return None
    n = max(1, len(turns))
    df = {}
    for t in turns:
        for st in set(_stem_seq(t["text"])):
            if st in want:
                df[st] = df.get(st, 0) + 1
    idf = {st: math.log(1.0 + (n - df.get(st, 0) + 0.5)
                        / (df.get(st, 0) + 0.5)) for st in want}
    # a question word the archive never uses cannot be covered by any item:
    # it must not dilute the coverage of the words the answer is made of.
    total = sum(v for st, v in idf.items() if df.get(st, 0)) or 1.0
    # the words that can tell one item from another: the rarest question
    # terms the archive actually uses somewhere
    distinctive = {st for st, _ in sorted(
        ((st, v) for st, v in idf.items() if df.get(st, 0)),
        key=lambda kv: -kv[1])[:3]}
    best = None
    nonlist = 0.0
    for t in turns:
        sp = t.get("speaker") or ""
        if target and sp not in (target, ""):
            continue
        items = _items_of(t["text"])
        if len(items) < 3:
            continue
        for sent in _sentences(t["text"]):
            if _ITEM_RX.match(sent):
                continue
            nonlist = max(nonlist, sum(idf[st] for st in set(_stem_seq(sent)) & want) / total)
        for txt in items.values():
            st = set(_stem_seq(txt))
            hits = st & want
            if not hits:
                continue
            # the rare words are what the description is made of: a list of
            # restaurants all share "restaurant" and "Rome", so only the
            # item that also carries "romantic"/"dinner" can be the answer
            cover = sum(idf[st] for st in hits) / total
            score = len(hits) + cover
            label = _label_cut(_trim(txt, 30)).strip()
            if not (hits & distinctive):
                # a list of restaurants shares "restaurant"/"Rome" with the
                # question; only the item carrying a distinctive word is it
                continue
            if label and (best is None or score > best[0]):
                best = (score, label, cover)
    # a list item answers only when it covers the question better than the
    # prose around it: otherwise the prose sentence (which names the answer
    # directly) is the better reader of the same turn.
    if best and best[0] >= 3 and best[2] >= 0.4 and best[2] >= nonlist + 0.05:
        return _trim(best[1], 12)
    return None


def _label_cut(txt):
    depth = 0
    for i, ch in enumerate(txt):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif depth == 0 and ch in ":\u2013":
            return txt[:i]
        elif (depth == 0 and ch == "-" and i and txt[i - 1] == " "
              and txt[i + 1:i + 2] == " "):
            return txt[:i]
    return txt


_NUM_RX = re.compile(
    r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)"
    r"\b", re.I)

_FOR_DUR = re.compile(
    r"\b(?:for|over|in)\s+(?:about|around|roughly|nearly|almost|more than|"\
    r"the (?:past|last))?\s*(?P<n>" + _NUM_RX.pattern + r")\s+"
    r"(?P<unit>day|week|month|year)s?\b", re.I)


def _stated_count(turns, terms, q):
    """The number the archive itself states for the asked-for object.

    A count question in a conversation is usually answered by the person:
    "I now have four bikes", "I bought 3 plants". Read number mentions that
    sit next to the question's object words, and choose by the question's
    own shape: a current state takes the latest statement, an explicit
    total takes the sum, and a single stated number is the answer. The
    surface form found in the text is returned ("four" stays "four"),
    because the archive's own wording is the honest answer.
    """
    obj = {st for st in terms}
    if not obj:
        return None
    found = []
    for t in turns:
        d = _date_ord(t)
        for sent in _sentences(t["text"]):
            words = re.findall(r"[A-Za-z0-9']+", sent)
            low = [w.lower() for w in words]
            for i, w in enumerate(words):
                if not _NUM_RX.fullmatch(w):
                    continue
                win = low[i + 1:i + 4]
                if not (set(token_stem(x) for x in win) & obj):
                    continue
                found.append((d, w, sent))
    if not found:
        return None
    if re.search(r"\b(?:currently|now|still|at the moment)\b", q, re.I):
        found.sort(key=lambda x: (x[0], -x[2].find(x[1])))
        return found[-1][1]
    if re.search(r"\b(?:total|altogether|combined|in all)\b", q, re.I):
        total = 0
        for _, w, _ in found:
            try:
                total += int(w)
            except ValueError:
                total += {"one":1,"two":2,"three":3,"four":4,"five":5,"six":6,
                          "seven":7,"eight":8,"nine":9,"ten":10}.get(w.lower(), 0)
        return str(total) if total else None
    distinct = {w.lower() for _, w, _ in found}
    if len(distinct) == 1:
        return found[0][1]
    found.sort(key=lambda x: x[0])
    return found[-1][1]


def _preference_statement(turns, terms):
    """The person's own preference sentence on the question's topic.

    Advice questions have no single gold phrase - the answer is what the
    person would prefer - so return the turn where they state a preference
    (like/love/prefer/enjoy/usually/always/never) about the topic words,
    which is the grounded part of the answer.
    """
    best = None
    for t in turns:
        if t.get("speaker") not in ("user", ""):
            continue
        for sent in _sentences(t["text"]):
            stems = set(_stem_seq(sent))
            if not any(st in stems for st in terms):
                continue
            m = re.search(r"\b(?:i (?:really )?(?:like|love|prefer|enjoy|hate|"
                          r"usually|always|never|tend to)|my (?:favorite|"
                          r"favourite)|i've been|i am|i'm)\b", sent, re.I)
            if not m:
                continue
            score = len(stems & set(terms))
            if best is None or score > best[0]:
                best = (score, sent)
    return best[1] if best else None


_PREF_CUE = re.compile(
    r"\b(?:i (?:really )?(?:like|love|prefer|enjoy|use|own|have|tend to|"
    r"usually|always|'m into|am into|'ve been)|my (?:favorite|favourite)|"
    r"i've got)\b", re.I)


def _preference_summary(turns, terms, qdate=None):
    """A composed preference profile from the person's own statements.

    An advice question has no single gold phrase: the answer is what the
    person would prefer, and that is stated piecemeal across turns ("I
    have a Sony body", "I love shooting birds", "I edit in Premiere").
    Gather those statements, rank them by how much of the question they
    share, and say them back as one profile - grounded in the record, not
    invented advice.
    """
    facts = []
    for t in turns:
        if t.get("speaker") not in ("user", ""):
            continue
        for sent in _sentences(t["text"]):
            if sent.rstrip().endswith("?"):
                continue
            st = set(_stem_seq(sent))
            rel = len(st & set(terms))
            cue = 1 if _PREF_CUE.search(sent) else 0
            ents = len(_entities(sent))
            if not (rel or cue):
                continue
            # a stated preference is the profile; a topical statement is
            # the fallback when the person never said "I like"; a named
            # product is what the gold usually names
            score = 2.0 * rel + 1.5 * cue + 1.0 * min(ents, 3)
            piece = _trim(sent, 26)
            if not piece or len(piece.split()) < 3:
                continue
            if any(piece == f for _, f in facts):
                continue
            facts.append((score, piece))
    if not facts:
        return None
    facts.sort(key=lambda x: -x[0])
    chosen = []
    for _, f in facts:
        if f not in chosen:
            chosen.append(f)
        if len(chosen) >= 5:
            break
    return ("The user would prefer responses that build on: "
            + "; ".join(chosen) + ".")


_ENUM_AFTER = re.compile(
    r"\b(?:include[sd]?|involve[sd]?|consist(?:s|ed)?\s+of|comprise[sd]?|"
    r"such as|are|were)\s*:?\s+(.+)$", re.I)
_ENUM_Q = re.compile(
    r"\b(?:what|which|list)\b.*\b(?:kind|kinds|types?|processes|things|items|"
    r"ways|steps|options|features|factors|examples?)\b", re.I)


def _enumeration(sent, q):
    """A multi-item list the sentence states, when the question asks for one.

    "what kind of processes ... include: A, B, C, and D" is answered by the
    whole list, not by its first item - the clause split that keeps a single
    answer short must not cut an enumeration the question asked for.
    """
    if not _ENUM_Q.search(q or ""):
        return None
    m = _ENUM_AFTER.search(sent)
    if not m:
        return None
    body = re.split(r"(?<=[.!?])\s", m.group(1))[0].strip(" .")
    if body.count(",") < 2:
        return None
    return body


# ------------------------------------------------------- event ordering

_ORDER_Q = re.compile(
    r"\bwhat is the order\b|\bin what order\b|\border of\b|"
    r"\bwhich .* happened in the order\b|\bfrom earliest to latest\b", re.I)
_ORD_NUM = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
            "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def _listed_items(q):
    """The events a question enumerates for an ordering, as written."""
    quoted = re.findall(r"[\"\u201c']([^\"\u201d']{2,90})[\"\u201d']", q)
    if len(quoted) >= 2:
        return quoted
    m = re.search(r"\border of (?:the )?(.+?)(?:\s+(?:from|starting)\b|[?.!]|$)",
                  q, re.I)
    if m:
        parts = re.split(r"\s*,\s*|\s+and\s+", m.group(1))
        parts = [p.strip(" .") for p in parts if len(p.split()) >= 2]
        if len(parts) >= 2:
            return parts
    return []


def _order_events(q, turns, terms, qdate):
    """An ordered list of the events the question names, earliest first.

    Two shapes are read. A question that ENUMERATES its events is dated
    item by item. A question that names a KIND and a number ("the six
    museums I visited") is read off the archive: every named event of that
    kind with a date, deduplicated, earliest first, cut to the asked count.
    """
    if not _ORDER_Q.search(q):
        return None
    target = _speaker_target(q)
    items = _listed_items(q)
    if items:
        dated = []
        for it in items:
            d = _pick_date(_mentioned(turns, it, terms, qdate, target),
                           mode="best")
            if not d:
                return None
            dated.append((d, it))
        dated.sort()
        return ", ".join(it for _, it in dated)
    m = re.search(r"\border of the (?:(\d+)|(\w+)) ([a-z]+)", q, re.I)
    if not m:
        return None
    try:
        n = int(m.group(1)) if m.group(1) else _ORD_NUM.get(m.group(2).lower(), 0)
    except (TypeError, ValueError):
        n = 0
    kind = (m.group(3) or "").rstrip("s")
    if not kind:
        return None
    seen = {}
    for t in turns:
        for sent in _sentences(t["text"]):
            if kind not in sent.lower():
                continue
            ds = CAL.mentions(sent, t.get("date") or qdate)
            if not ds:
                continue
            ents = _entities(sent)
            label = ents[0] if ents else _trim(sent, 8)
            if label and label not in seen:
                seen[label] = ds[0]["date"]
    if len(seen) < 2:
        return None
    ordered = sorted((d, lab) for lab, d in seen.items())
    if n:
        ordered = ordered[:n]
    return ", ".join(lab for _, lab in ordered)


_PAST_ORDER = re.compile(
    r"\b(?:first|last|before|after|earlier|later|at the time|back then|used to|"
    r"in the past|that time|which .* or|previous|previously|former|formerly|"
    r"initially|originally|old)\b", re.I)


def _state_question(q, qtype):
    """True when the question asks what is true now, so the latest stated
    value is the answer. Explicitly historical/ordering questions are not:
    "which did I do first" wants the old event, not the newest mention."""
    if qtype in ("choice", "when"):
        return False
    return not _PAST_ORDER.search(q)


def _latest_value(scored, q, qtype, terms):
    """Among near-top candidate values, the one stated latest in the log.

    A knowledge update is only visible if the older value loses: the archive
    states "125" in July and "120" in August, and both sentences match the
    question equally well. For a state question the later statement is the
    current belief, so conflicts are settled by the turn date - keeping only
    candidates close enough to the best score to be the same subject.
    """
    if not scored:
        return None
    floor = scored[0][0] * 0.45
    cands = []
    for sc, window, turn in scored[:24]:
        if sc < floor:
            break
        v = _extract(window, q, qtype, terms)
        if not _plausible(v, qtype, q, terms):
            continue
        # the event date written in the sentence beats the session date:
        # a March conversation recalls "in February I had 125 stars" and
        # the update to 120 may be stated in the same session.
        d = _mention_date(window, turn.get("date")) or turn.get("date")
        cands.append((d[0] * 10000 + d[1] * 100 + d[2] if d else 0, sc, v))
    if not cands:
        return None
    values = {c[2] for c in cands}
    if len(values) > 1:
        cands.sort(key=lambda c: (c[0], c[1]))
        if _PAST_CUES.search(q) and not _NOW_CUES.search(q):
            return cands[0][2]
        return cands[-1][2]
    return None


# ---- whole-log evidence ---------------------------------------------------
# Reading every section is linear in the archive; past this size the
# retrieval window is the only sane source and the caller keeps it.
WHOLE_ARCHIVE_MAX_BYTES = 8 * 1024 * 1024


def _all_turns(ctx):
    """Every turn of the archive, when the archive is small enough to read.

    A conversation archive's questions are about events scattered over the
    whole log: an interval needs two events that retrieval may rank far
    apart, and a total sums one purchase per session. A top-k window is the
    wrong unit for that kind of question - it is a context bound, not a
    fact about the archive - so for a small archive the section table
    itself is the evidence set, read in document order with each turn's
    role and date intact. A large archive keeps the retrieval path.
    """
    doc = (ctx or {}).get("doc")
    secs = _sections_of(ctx)
    if doc is None or not secs:
        return None
    total = max(end for _f, _s, end, _n in secs)
    if total > WHOLE_ARCHIVE_MAX_BYTES:
        return None
    try:
        raw = doc[:total]
    except Exception:
        return None
    text = (raw.decode("latin-1") if isinstance(raw, (bytes, bytearray))
            else str(raw))
    out, seen = [], set()
    for file, start, end, name in secs:
        body = text[start:end]
        if not body.strip():
            continue
        meta = _section_turn({"section": name}, body)
        if not meta["speaker"]:
            # a file header or a prose section: not a turn, and mixing it in
            # would let the session title outrank the turns it titles
            continue
        key = (file, start)
        if key in seen:
            continue
        seen.add(key)
        if body.startswith("### "):
            body = body.split("\n", 1)[1] if "\n" in body else ""
        # the turn heading is metadata, not content: left in, its timestamp
        # ("13:53") is read as a number the person stated
        body = _TURN_RE.sub("", body, count=1).strip()
        out.append({"rank": 0, "file": file, "session": meta["session"],
                    "speaker": meta["speaker"], "date": meta["date"],
                    "date_text": meta["date_text"], "text": body.strip()})
    return out or None


_FULL_EVIDENCE_RE = re.compile(
    r"\b(?:total|altogether|combined|in all|how many|how often|number of|"
    r"between|ago|in what order|which .*\b(?:first|last|earlier|later)\b|"
    r"recommend|suggest|advice|should i|what do you think|both)\b", re.I)


def _needs_full_evidence(q):
    """True for shapes that read the whole log, not one retrieved window."""
    return bool(_FULL_EVIDENCE_RE.search(q or ""))


# ---- table lookup ---------------------------------------------------------

def _table_blocks(text):
    """Contiguous markdown table blocks as (header cells, data rows)."""
    blocks, cur = [], []
    for line in text.splitlines():
        if line.strip().startswith("|"):
            cur.append(line)
        else:
            if len(cur) >= 2:
                blocks.append(cur)
            cur = []
    if len(cur) >= 2:
        blocks.append(cur)
    out = []
    for block in blocks:
        rows = [[c.strip() for c in ln.strip().strip("|").split("|")]
                for ln in block]
        header = rows[0]
        body = [r for r in rows[1:]
                if not all(re.fullmatch(r":?-{2,}:?", c or "") for c in r)]
        if header and body:
            out.append((header, body))
    return out


def _table_lookup(q, turns, terms):
    """The cell where the question's row and column meet, or None.

    "What was the rotation for Admon on a Sunday" over a shift table: the
    question names a row (Admon, Sunday) and a column (rotation) and the
    answer is one cell. A cell is only read when BOTH its column header and
    its row label share a question stem, so a table that merely contains one
    of them cannot answer.
    """
    target = _speaker_target(q)
    best = None
    for t in turns:
        if target and t.get("speaker") not in (target, ""):
            continue
        for header, rows in _table_blocks(t["text"]):
            hstems = [set(_stem_seq(h)) for h in header]
            for row in rows:
                if len(row) < 2:
                    continue
                rowscore = len(set(_stem_seq(" ".join(row[:1]))) & set(terms))
                if not rowscore:
                    continue
                for ci, cell in enumerate(row[1:], 1):
                    if ci >= len(hstems) or not cell:
                        continue
                    colscore = len(hstems[ci] & set(terms))
                    if not colscore:
                        continue
                    score = colscore + rowscore
                    if best is None or score > best[0]:
                        best = (score, cell)
    return best[1] if best else None


# ---- dates in words and numbers, and interval arithmetic ------------------

_MONTH_KEY = {m: i + 1 for i, m in enumerate(
    "january february march april may june july august september october "
    "november december".split())}
_MONTH_KEY.update({m[:3]: i for m, i in _MONTH_KEY.items()})
_SHORT_DATE_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})\b(?![/-]\d)")
_MONTH_DATE_RE = re.compile(
    r"\b(%s)\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?\b"
    r"|\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(%s)(?:,?\s+(\d{4}))?\b"
    % ("|".join(_MONTH_KEY), "|".join(k for k in _MONTH_KEY if len(k) > 3)),
    re.I)


def _valid_date(d):
    import datetime as _dt
    try:
        _dt.date(d[0], d[1], d[2])
        return True
    except (TypeError, ValueError):
        return False


def _dates_in(text, ref=None):
    """Every absolute date in text, as (y, m, d), in reading order.

    Numeric dates and month-name dates both count, because a conversation
    writes "on 3/22" and "March 15th" in the same paragraph. A date without
    a year takes the reference year and, when that would put it in the
    future, the year before: "in December" said in January is last year.
    """
    text = text or ""
    ry = ref[0] if ref else None
    found = []
    taken = []
    for m in _DATE_IN_TEXT.finditer(text):
        if m.group(1):
            d = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
        else:
            a, b, y = int(m.group(4)), int(m.group(5)), int(m.group(6))
            if y < 100:
                y += 2000
            d = (y, b, a) if a > 12 else (y, a, b)
        found.append((m.start(), d))
        taken.append(m.span())
    # a month/day with no year ("on 3/22") is a date in a conversation; the
    # year comes from the reference and rolls back when it would be future
    for m in _SHORT_DATE_RE.finditer(text):
        if any(a <= m.start() < b or a < m.end() <= b for a, b in taken):
            continue
        mon, day = int(m.group(1)), int(m.group(2))
        if not (1 <= mon <= 12 and 1 <= day <= 31) or ry is None:
            continue
        y = ry - 1 if ref and (mon, day) > (ref[1], ref[2]) else ry
        found.append((m.start(), (y, mon, day)))
    for m in _MONTH_DATE_RE.finditer(text):
        if m.group(1):
            mon = _MONTH_KEY[m.group(1).lower()[:3]]
            day, year = int(m.group(2)), m.group(3)
        else:
            day, mon = int(m.group(4)), _MONTH_KEY[m.group(5).lower()[:3]]
            year = m.group(6)
        y = int(year) if year else ry
        if y is None:
            continue
        if not year and ref and (mon, day) > (ref[1], ref[2]):
            y -= 1
        found.append((m.start(), (y, mon, day)))
    found.sort(key=lambda x: x[0])
    return [d for _, d in found if _valid_date(d)]


def _days_between(a, b):
    import datetime as _dt
    try:
        da = _dt.date(*a[:3])
        db = _dt.date(*b[:3])
    except (TypeError, ValueError):
        return None
    return (db - da).days


def _interval(q):
    """(unit, phrase_a, phrase_b) when the question asks for an interval.

    Three shapes are read: "how many days between A and B", "how many days
    after/before A did B" (B optional: "how long since A"), and "how many
    days ago did A". The phrases stay in the question's own words; matching
    them to the archive is the same stem overlap the rest of this module
    uses.
    """
    m = re.search(r"\bhow (?:many|long)\s+(days?|weeks?|months?|years?)\b",
                  q, re.I)
    if not m:
        return None
    unit = m.group(1).lower().rstrip("s")
    tail = q[m.end():]
    mm = re.search(r"\bbetween\s+(.+?)\s+and\s+(.+?)\s*[?.!]*$", tail, re.I)
    if mm:
        return unit, mm.group(1), mm.group(2)
    mm = re.search(r"\bago\b", q, re.I)
    if mm:
        ev = re.search(r"\bago\s+(?:did|was|were|had|have)?\s*(?:i|we)?\s*(.+?)\s*[?.!]*$",
                       q, re.I)
        if ev:
            return unit, ev.group(1), None
    mm = re.search(r"\b(?:after|before|since|from)\s+(.+?)\s*[?.!]*$",
                   tail, re.I)
    if mm:
        rest = mm.group(1)
        spl = re.split(r"\s+(?:did|was|were|had|have|does|do)\s+"
                       r"(?:i|we|you)\s+", rest, maxsplit=1, flags=re.I)
        if len(spl) == 2:
            return unit, spl[0], spl[1]
        # "how many weeks since the dental appointment": one event, measured
        # against the question's own date
        return unit, rest, None
    return None


def _turn_mention_date(turns, phrase, ref):
    """(date, sentence) of the archive's best mention of phrase, or None.

    Overlap is counted on content stems and must cover the phrase's words
    (half of them, rounded up), so "the dentist appointment" does not match
    a sentence that only says "appointment". The date is the sentence's own
    when it states one, else the turn's session date.
    """
    stems = {token_stem(w) for w in re.findall(r"[a-z0-9]+", phrase.lower())
             if w not in _STOP and len(w) > 1}
    if not stems:
        return None
    best = None
    for t in turns:
        for sent in _sentences(t["text"]):
            st = set(_stem_seq(sent))
            hit = len(stems & st)
            if hit * 2 < len(stems) + 1:
                continue
            dates = _dates_in(sent, ref)
            if not dates and t.get("date"):
                dates = [t["date"]]
            if not dates:
                continue
            key = (hit / len(stems), -t.get("rank", 0))
            if best is None or key > best[0]:
                best = (key, dates[-1], sent)
    return (best[1], best[2]) if best else None


def _fmt_days(days, unit):
    if unit == "day":
        return "%d %s" % (days, "day" if days == 1 else "days")
    if unit == "week":
        if days % 7 == 0:
            return "%d weeks" % (days // 7)
        return "%.1f weeks" % (days / 7.0)
    if unit == "month":
        n = int(round(days / 30.0))
        return "%d months" % n
    if unit == "year":
        if days % 365 == 0:
            return "%d years" % (days // 365)
        return "%.1f years" % (days / 365.0)
    return "%d days" % days


def _answer_interval(q, turns, ref):
    """A computed interval between two dated events, or None."""
    parsed = _interval(q)
    if not parsed:
        return None
    unit, a, b = parsed
    ma = _turn_mention_date(turns, a, ref)
    if not ma:
        return None
    if b is None:
        if not re.search(r"\b(?:ago|since)\b", q, re.I):
            return None
        if not ref:
            return None
        days = _days_between(ma[0], ref)
        if days is None or days < 0:
            return None
        return _fmt_days(days, unit)
    mb = _turn_mention_date(turns, b, ref)
    if not mb:
        return None
    days = _days_between(ma[0], mb[0])
    if days is None:
        return None
    return _fmt_days(abs(days), unit)


# ---- missing-evidence abstention ------------------------------------------

def _archive_vocab(ctx, turns):
    """Every stem the archive contains, for the missing-evidence gate.

    Judged over the whole archive when it is small enough to read: a subject
    absent from the log is absent whatever the retrieval window happened to
    keep, and that is the difference between "I don't know" and inventing the
    nearest thing. A large archive falls back to the retrieved turns.
    """
    doc = (ctx or {}).get("doc")
    secs = _sections_of(ctx)
    if doc is not None and secs:
        total = max(end for _f, _s, end, _n in secs)
        if total <= WHOLE_ARCHIVE_MAX_BYTES:
            # the archive text and its stems do not change while this view is
            # loaded, and every question asks for the same vocabulary: keep it
            # on ctx instead of re-reading and re-stemming the archive per turn
            key = (id(doc), total)
            cached = ctx.get("_archive_vocab_cache") if isinstance(ctx, dict) else None
            if cached is not None and cached[0] == key:
                return cached[1]
            try:
                raw = doc[:total]
                text = (raw.decode("latin-1")
                        if isinstance(raw, (bytes, bytearray)) else str(raw))
                freq = _freq_of(_stem_seq(text))
                if isinstance(ctx, dict):
                    ctx["_archive_vocab_cache"] = (key, freq)
                return freq
            except Exception:
                pass
    vocab = []
    for t in turns:
        vocab.extend(_stem_seq(t["text"]))
    return _freq_of(vocab)


def _freq_of(tokens):
    from collections import Counter
    return Counter(tokens)


# stems, because the question terms are stems: a raw "current" here would
# never filter the term "curre" and every "my current X" would look absent
_QFRAME = {token_stem(w) for w in """long current currently recent recently
name trip plan planning going went visit visiting time times day days week
weeks month months year years old new first last next many much often""".split()}


def _subject_terms(q, terms, freq):
    """The question's subject terms, rarest-first.

    The subject is not the rarest word blindly - "how long", "my current
    apartment", "planning my trip" all carry words the archive rarely says
    without being what is asked about. Two signals are used: the first
    content word after a possessive ("my hamster"), and the rarest term that
    is not question framing. Either being absent from the log means the log
    does not hold what was asked.
    """
    out = []

    def add(t):
        if t and t not in out:
            out.append(t)

    if re.search(r"\b(?:my|our)\b", q or "", re.I):
        for m in re.finditer(r"\b(?:my|our)\s+((?:[A-Za-z0-9'-]+\s+){0,4})",
                            q, re.I):
            for w in re.findall(r"[A-Za-z0-9'-]+", m.group(1)):
                st = token_stem(w.lower())
                if st in terms and st not in _QFRAME:
                    add(st)
                    break
    cands = [t for t in terms if t not in _QFRAME] or list(terms)
    if cands:
        add(min(cands, key=lambda t: freq.get(t, 0)))
    return out


# ------------------------------------------------------------- ledger
#
# The structured sidecar (ledger.py) is the archive read once at ingest
# into typed statements: dated events, state changes, counts, sums,
# preferences and attributes, each with its session, speaker and
# supersession link. A question about a history asks a COMPUTATION over
# those statements - a count, a total, the current value or the previous
# one, an ordering, a span - and the turn reader would have to re-derive
# that computation from a few retrieved windows on every question. These
# arms run it on the whole sidecar. Each returns None when the sidecar
# cannot support a confident answer, and the ordinary reader is then the
# fallback, so a question the ledger does not understand is answered
# exactly as it was before.

_LED_STATE = ("attribute", "state", "preference")
# Verbs that ask about a state rather than an action.
_LED_STATE_VERBS = {"have", "has", "had", "own", "weigh", "cost", "like",
                     "love", "prefer", "want", "need", "use", "live", "work",
                     "feel", "drive", "keep"}


def _led_stems(text):
    """Content stems with singular/plural folded together.

    The archive writes "wedding" once and the question says "weddings";
    the stemmer strips one suffix, so both forms are added on both sides
    instead of changing the shared stemmer for everyone.
    """
    out = set()
    for w in re.findall(r"[a-z0-9']+", str(text).lower()):
        if w in _STOP or len(w) < 2:
            continue
        out.add(token_stem(w))
        # only words inflect: '13' and '13s' are different tokens (a model
        # number versus a count), and folding them together made a date's
        # day match the number in a device name.
        if w.isalpha():
            out.add(token_stem(w[:-1] if w.endswith("s") and len(w) > 3
                               else w + "s"))
    return out


def _led_name_stems(text):
    """Stems of the words in a name; a bare number is not a name.

    "Dell XPS 13" must not match an entry that merely mentions 13, so the
    numeric stems are dropped whenever the name has word stems to match on.
    """
    allst = _led_stems(text)
    alpha = {s for s in allst if not s.isdigit()}
    return alpha or allst


def _led_text(e):
    return " ".join(str(e.get(f) or "") for f in
                    ("subject", "predicate", "value", "unit"))


def _led_fmt(value, unit):
    unit = (unit or "").lower()
    if unit in ("dollars", "dollar", "usd"):
        return ("$%d" % round(value) if abs(value - round(value)) < 0.005
                else "$%.2f" % value)
    if unit == "days":
        return "%g days" % value
    return "%g" % value


def _led_order(q, led):
    """Which of the named alternatives happened first (or last)."""
    alts = _alternatives(q)
    if len(alts) < 2:
        return None
    low = q.lower()
    first = bool(re.search(r"\b(?:first|earlier|before|older)\b", low))
    if not first and not re.search(r"\b(?:last|later|after|newer|"
                                   r"most recent)\b", low):
        return None
    if _DUR_Q.search(q) or re.search(r"\bhow (?:many|much|long)\b", low):
        return None  # a duration question asks for a span, not a pick
    qst = _led_stems(q)
    dated = []
    for alt in alts:
        want = _led_name_stems(alt)
        if not want:
            return None
        cands = [e for e in led.entries if e["speaker"] in ("", "user")
                 and LED.entry_date(e)
                 and want & _led_name_stems(" ".join(
                     (e["subject"], str(e["value"]))))]
        if not cands:
            return None
        # the question's own verb/context says WHICH mention of the entity it
        # means: "which device did I GOT first" is the acquisition, not an
        # earlier turn that merely planned to bring the same device along.
        best = max(len(_led_stems(_led_text(e)) & qst) for e in cands)
        days = sorted(LED.entry_date(e) for e in cands
                      if len(_led_stems(_led_text(e)) & qst) >= best)
        dated.append((days[0] if first else days[-1], alt))
    dated.sort()
    if len({d for d, _ in dated}) < len(dated):
        return None  # a tie is not an ordering
    return dated[0][1] if first else dated[-1][1]


def _led_ago(q, led, today):
    """How many <unit> ago did I <event>: event date to the question date."""
    m = re.search(r"\bhow (?:many|long)\s+(\w+)\s+ago\b", q, re.I)
    if not m or not today:
        return None
    skip = _led_stems("how many much long ago did do have has had the a an "
                      "of in on at to for i my me")
    want = {s for s in _qterms(q) if s not in skip}
    if not want:
        return None
    cands = [e for e in led.entries if LED.entry_date(e)
             and want & _led_stems(_led_text(e))]
    if not cands:
        return None
    past = _PAST_CUES.search(q) and not _NOW_CUES.search(q)
    e = led.earliest(cands) if past else led.latest(cands)
    d = LED.entry_date(e)
    if not d:
        return None
    days = CAL.day_diff(d, today)
    if days < 0:
        return None
    return _dur_text(days, q, d, today, ago=True, hint=m.group(1).lower())


def _led_day(led, phrase):
    """The day best supported for a phrase: most shared stems, then first.

    A phrase from the question is not a document line, so it is matched
    against the entry's whole statement and the best overlap wins; a tie
    goes to the earlier day, because a memory question about a first
    occurrence should not be answered by a later restatement.
    """
    want = _led_stems(phrase)
    if not want:
        return None
    cands = []
    for e in led.entries:
        if not LED.entry_date(e):
            continue
        shared = want & _led_stems(_led_text(e))
        # a phrase with several content words needs more than one shared word:
        # "Walk for Hunger event" and "Coastal Cleanup event" both say "event"
        if len(shared) < min(2, len(want)):
            continue
        cands.append(e)
    if not cands:
        return None
    best = max(cands, key=lambda e: (
        len(want & _led_stems(_led_text(e))),
        tuple(-x for x in LED.entry_date(e))))
    return LED.entry_date(best)


def _led_interval(q, led, today):
    """The span a duration question asks for, from the dated statements."""
    got = _duration_anchors(q)
    if not got:
        return None
    kind, a, b = got
    if kind == "ago":
        return _led_ago(q, led, today)
    da = _led_day(led, a)
    if not b:
        # one activity: the span of its dated mentions ("how long did it take")
        want = _led_stems(a)
        cands = [e for e in led.entries if LED.entry_date(e)
                 and want & _led_stems(_led_text(e))]
        days = sorted(LED.entry_date(e) for e in cands)
        if len(days) < 2:
            return None
        return _dur_text(CAL.day_diff(days[0], days[-1]), q, days[0], days[-1])
    db = _led_day(led, b)
    if not da or not db:
        return None
    if kind == "since":
        # "how long had I been X when I Y": the start of X, not the day the
        # archive happens to mention it - a statement "I've been doing X for
        # two months" dates the start two months before it was said.
        want = _led_stems(a)
        cands = [e for e in led.entries if LED.entry_date(e)
                 and want & _led_stems(_led_text(e))]
        for e in sorted(cands, key=LED.entry_date):
            day = LED.entry_date(e)
            start = _stated_start((e.get("evidence_span") or {}).get("text")
                                  or "", day)
            if start and start != day:
                da = start
                break
    return _dur_text(abs(CAL.day_diff(da, db)), q, min(da, db), max(da, db))


def _led_state(q, led, qtype):
    """The current - or explicitly previous - value of a named state."""
    if not _state_question(q, qtype):
        return None
    # an aggregation question ("how many X do I have") is computed by the
    # count arm; reading it as one state's value would answer a total with
    # the last single statement.
    if qtype in ("count", "money", "duration", "choice") or re.search(
            r"\bhow (?:many|much)\b", q, re.I):
        return None
    # "what did I bake for the party" asks about an ACTION, not about a
    # state: an attribute entry that merely shares the party words (the
    # party "was a huge hit") is context, not the answer. Only a verb the
    # state model actually reads keeps the arm open.
    m = re.search(r"\b(?:did|do|does|have|had)\s+i\s+([a-z]+)\b", q, re.I)
    if m and m.group(1).lower() not in _LED_STATE_VERBS:
        return None
    terms = set(_qterms(q))
    if not terms:
        return None
    entries = [e for e in led.entries if e["kind"] in _LED_STATE
               and terms & _led_stems(_led_text(e))]
    if not entries:
        return None
    groups = {}
    for e in entries:
        groups.setdefault((e["subject"], e["predicate"]), []).append(e)

    def score(group):
        subj = _led_stems(group[0]["subject"])
        return (len(subj & terms) * 3
                + max(len(_led_stems(str(e["value"])) & terms) for e in group)
                + (1 if any(e["supersedes"] for e in group) else 0))

    key = max(groups, key=lambda k: (score(groups[k]),
                                    max(LED.entry_date(e) or (0, 0, 0)
                                        for e in groups[k])))
    group = groups[key]
    prev = bool(re.search(r"\b(?:previous|previously|used to|before|earlier|"
                          r"former|formerly|last time)\b", q, re.I)) \
        and not _NOW_CUES.search(q)
    e = led.latest(group, offset=1 if prev else 0)
    if not e or not e["value"] or e["value"].lower() in ("yes", "no"):
        return None
    if e["polarity"] < 0:
        return None  # a negated state's value is not the value
    val = e["value"]
    if e["unit"] and e["unit"] != "count" and re.match(r"^-?\d", val):
        val = "%s %s" % (val, e["unit"])
    return val


_ANCHOR_Q = re.compile(
    r"\b(before|after|since|prior to|by the time)\b\s+(?:the\s+)?"
    r"(.{2,70}?)(?:\s*[?.!]|$)", re.I)


def _led_anchor(led, q):
    """(date, side) for a before/after/since anchor the question names.

    "How many charity events did I attend before the Run for the Cure"
    is a count over a date window, and the window's edge is the anchor
    event's own date - the filter_date operation of the ledger.
    """
    m = _ANCHOR_Q.search(q)
    if not m:
        return None, ""
    raw = m.group(1).lower()
    side = "before" if raw in ("before", "prior to", "by the time") else raw
    return _led_day(led, m.group(2)), side


def _led_count(q, led, head):
    """Distinct events, or the total of stated counts, for "how many"."""
    hst = _led_stems(head or "")
    if not hst:
        return None
    anchor, side = _led_anchor(led, q)

    def keep(e):
        if not anchor:
            return True
        d = LED.entry_date(e)
        if not d:
            return False
        if side == "before":
            return d < anchor
        if side == "after":
            return d > anchor
        return d <= anchor

    counts = [e for e in led.entries
              if e["kind"] == "count" and e["speaker"] in ("", "user")
              and keep(e) and hst & _led_stems(e["subject"])]
    if counts:
        return "%d" % led.count(counts)
    states = [e for e in led.entries
              if e["kind"] == "state" and e["predicate"] == "have"
              and e["speaker"] in ("", "user") and keep(e)
              and hst & _led_stems(e["subject"])]
    if states:
        groups = {}
        for e in states:
            groups.setdefault(e["subject"], []).append(e)
        total, found = 0.0, False
        for group in groups.values():
            e = led.latest(group)
            n = CAL._num(e["value"]) if e and e["value"] else None
            if n is not None:
                total += n
                found = True
        if found:
            return "%g" % total
    evs = [e for e in led.entries
           if e["kind"] in ("temporal", "event") and e["speaker"] in ("", "user")
           and keep(e) and hst & _led_stems(e["subject"])]
    if evs:
        # restatements of one event share most of their subject words; a
        # greedy Jaccard cluster counts "Rachel's wedding was beautiful"
        # once with "attended Rachel's wedding"
        clusters = []
        for e in evs:
            st = _led_stems(e["subject"])
            for c in clusters:
                if len(st & c) / float(max(1, len(st | c))) >= 0.5:
                    c |= st
                    break
            else:
                clusters.append(set(st))
        if clusters:
            return "%d" % len(clusters)
    return None


def _led_sum(q, led, terms, unit, op):
    """The total of the typed amounts that match the question's topic."""
    if op != "sum":
        return None
    entries = [e for e in led.entries
               if e["kind"] == "sum" and e["speaker"] in ("", "user")
               and set(terms) & _led_stems(_led_text(e))]
    if len(led._distinct(entries)) < 2:
        return None  # one statement is a lookup, not an aggregation
    got = led.sum(entries, unit)
    if not got:
        return None
    value, u = got
    return _led_fmt(value, u)


def ledger_answer(q, led, today=None):
    """One answer computed from the structured sidecar, or None.

    None is the contract: it means the ledger has no confident answer, not
    that the question is unanswerable, and the caller keeps its ordinary
    reader. The arms run from the most specific question shape to the most
    general, because a count question can also look like a state question.
    """
    if not led:
        return None
    try:
        led = LED.LedgerIndex.from_dict(led)
    except Exception:
        return None
    if not led:
        return None
    today = today or CAL.today()
    terms = set(_qterms(q))
    if not terms:
        return None
    unit, op, head = demand(q)
    qtype = _qtype(q)
    for arm in (
            lambda: _led_order(q, led),
            lambda: _led_interval(q, led, today),
            lambda: _led_count(q, led, head) if op == "count" else None,
            lambda: _led_sum(q, led, terms, unit, op),
            lambda: _led_state(q, led, qtype),
    ):
        got = arm()
        if got:
            return got
    return None


def _claim_turns(q, led, turns):
    """The ledger's matching claims rendered as extra evidence turns.

    Retrieval returns a few windows; the turn that states the answer may not
    be one of them. The claim log in the ledger holds every turn read once,
    so its matches are shaped exactly like retrieved turns (speaker, date,
    file, text) and can be handed to the same reader. A claim whose sentence
    is already inside a retrieved turn is dropped: the reader must not read
    the same sentence twice and call it corroboration.

    ``led`` is read through its own interface rather than rebuilt with
    ``LedgerIndex.from_dict``: the consumer is importable both as a package
    and flat, and a process can hold two copies of this module whose classes
    are the same code but not the same object. An interface call works for
    both; an isinstance rebuild would silently return an empty ledger.
    """
    try:
        if isinstance(led, dict):
            led = LED.LedgerIndex.from_dict(led)
        rows = led.evidence(q)
    except Exception:
        return []
    if not rows:
        return []
    seen = {(t.get("text") or "").strip().lower() for t in turns}
    out = []
    for i, row in enumerate(rows):
        text = (row.get("text") or "").strip()
        low = text.lower()
        if not text or any(low in s or s in low for s in seen if s):
            continue
        seen.add(low)
        out.append({"rank": 1000 + i,
                    "file": row.get("doc_id") or "",
                    "session": row.get("session_id") or "",
                    "speaker": row.get("speaker") or "",
                    "date": _date_key(row.get("date") or ""),
                    "date_text": row.get("date") or "",
                    "text": text})
    return out


def answer_episodic(q, L, ctx, k=None):
    """Answer a conversational-memory question from the dated archive.

    Returns answer()'s triple: ("answer", value, span), or an abstention
    that names what was missing.
    """
    spans = ranked_spans(q, L, ctx, k=k or 40)
    if not spans:
        return ("abstain", "no document retrieved", None)
    turns = _turns(spans, ctx)
    if not turns:
        return ("abstain", "no conversational turn retrieved", None)
    terms = _qterms(q)
    if not terms:
        return ("abstain", "question names no subject", None)
    whole = _all_turns(ctx) if _needs_full_evidence(q) else None
    # Arithmetic over the log (a total, a difference, an average) is not a
    # single-span act: run the aggregation mechanism first on the whole
    # archive, and let it answer only when it actually computed a value.
    # Counts are not in this arm - a count is also how an update question
    # ("how many Korean restaurants have I tried") is phrased, and the
    # ordinary reader is the better judge of a state count.
    if aggregate_intent(q):
        unit, op, _head = demand(q)
        if unit != "count" and op in ("sum", "diff", "avg", "min", "max"):
            agg = aggregate_answer(q, _archive_turns(ctx) or turns)
            if agg:
                return ("answer", agg, ("", ""))
    r = _answer_from_turns(q, turns, terms, ctx, whole)
    if r[0] == "answer":
        return r
    if aggregate_intent(q):
        agg = aggregate_answer(q, _archive_turns(ctx) or turns)
        if agg:
            return ("answer", agg, ("", ""))
    # The turn reader had nothing to say. The structured sidecar may still
    # know: it holds every dated statement of the archive, not only the
    # retrieved windows, so a count spread over sessions or a previous value
    # whose update was never retrieved is exactly what it can settle.
    led = (ctx or {}).get("ledger") if isinstance(ctx, dict) else None
    if led:
        la = ledger_answer(q, led)
        if la:
            return ("answer", la, ("", ""))
        # The ledger's query arms did not settle it, but its claim log still
        # holds the archive's own sentences: offer the matching ones to the
        # same reader as extra evidence. Only an actual answer replaces the
        # named abstention, so a question the claims cannot answer is
        # reported exactly as it was before.
        extra = _claim_turns(q, led, turns)
        if extra:
            again = _answer_from_turns(q, turns + extra, terms, ctx, whole)
            if again[0] == "answer":
                return again
    return r


def _answer_from_turns(q, turns, terms, ctx=None, whole=None):
    """The general path's decision over already-retrieved turns.

    Separated from retrieval so the same decision can be measured and
    tested directly on a fixed turn list (no organ round trip).
    """
    qtype = _qtype(q)
    qdate = CAL.today()
    # A question that points at a time ("two weeks ago", "last Saturday")
    # narrows the turns to that window first: the answer is what happened
    # then, and scoring every turn on the topic alone loses it among the
    # many that mention the same thing later.
    win = _target_window(q, qdate)
    if win:
        near = [t for t in turns if _in_window(t, win[0], win[1])]
        if near:
            turns = near
    # "which did I do first, A or B" is an ordering, not a list position: an
    # ordinal followed by alternatives must not be read as "item 1" of some
    # enumerated list that merely shares a topic word.
    if len(_alternatives(q)) < 2:
        ord_pick = _ordinal_pick(q, turns, terms)
    else:
        ord_pick = None
    if ord_pick:
        return ("answer", ord_pick, ("", ""))
    cell = _table_lookup(q, whole or turns, terms)
    if cell:
        return ("answer", cell, ("", ""))
    if qtype == "choice" or re.search(
            r"\b(?:which|what)\b.*\b(?:first|last|earlier|later|before|after|older|newer)\b.*\bor\b",
            q, re.I):
        pick = _temporal_choice(q, turns, terms, qdate)
        if pick:
            return ("answer", pick, ("", ""))
    if _DUR_Q.search(q):
        dur = _duration_answer(q, turns, terms, qdate)
        if dur:
            return ("answer", dur, ("", ""))
    order = _order_events(q, turns, terms, qdate)
    if order:
        return ("answer", order, ("", ""))
    li = _list_item_answer(q, turns, terms, _speaker_target(q))
    if li:
        return ("answer", li, ("", ""))
    # Aggregation is a cross-session act: a total or a distinct-object count
    # only makes sense when the evidence really spans several documents. In
    # one session the number is stated where it is asked about, and summing
    # every amount near the topic would turn "how much was the helmet" into
    # the whole shopping trip.
    _multi = len({t.get("file") for t in turns}) >= 2
    if qtype == "money" and (_multi or re.search(
            r"\b(?:total|altogether|combined|in all)\b", q, re.I)):
        total = _sum_money(turns, terms)
        if total:
            return ("answer", total, ("", ""))
    interval = _answer_interval(q, whole or turns, qdate)
    if interval:
        return ("answer", interval, ("", ""))
    if qtype == "preference":
        pref = _preference_summary(turns, terms, qdate)
        if pref:
            return ("answer", pref, ("", ""))
    # Missing-evidence abstention: a question whose subject words are not in
    # the archive at all cannot be answered from it, and inventing the
    # nearest thing is worse than saying so. It is checked after the
    # computing mechanisms (an interval or a total can be right even when a
    # subject word is paraphrased away) and before free extraction from the
    # nearest sentence, which is exactly what invents an answer. A recall
    # question ("can you remind me what you said about X") is about the
    # assistant's own earlier words and the person paraphrases them, so an
    # absent subject is not missing evidence there.
    _freq = _archive_vocab(ctx, whole or turns)
    _vocab = set(_freq)
    _subjects = _subject_terms(q, terms, _freq)
    _recall = _speaker_target(q) == "assistant"
    if (not _recall and any(_freq.get(t, 0) == 0 for t in _subjects)):
        return ("abstain", "subject not in archive: %s"
                % ", ".join(sorted(set(terms) - _vocab)), None)
    scored, target = _ranked_sentences(turns, q, qtype, terms)
    if target:
        # the preferred speaker's evidence is the archive's point of view;
        # fall back to the mixed list only when it has too little to read
        preferred = [x for x in scored if x[2].get("speaker") == target]
        if len(preferred) >= 3:
            scored = preferred
    if _state_question(q, qtype):
        latest = _latest_value(scored, q, qtype, terms)
        if latest:
            return ("answer", latest, ("", ""))
    best = _best_candidate(scored, q, qtype, terms)
    if best:
        # Grounding: the window that produced the value must echo at least
        # two of the question's own terms (one when it has only one). A
        # value read from a window that shares nothing but a topic word is
        # a coincidence, and a confident wrong answer is worse than "I do
        # not know" for a question the archive never answered.
        cover = len(set(_stem_seq(best[2])) & set(terms))
        if cover >= min(2, len(terms)):
            return ("answer", best[1], (best[2], best[3].get("file") or ""))
    return ("abstain", "no answer-shaped phrase in the retrieved turns", None)


def _best_candidate(scored, q, qtype, terms, limit=12):
    """The best-supported answer value among the top windows.

    Taking the first window that yields any plausible phrase answers with
    whatever the highest-scoring sentence happens to contain. The question
    knows what KIND of value it asked for, so a candidate of that kind
    outranks a topically closer one of the wrong kind, and a value carrying
    more information than the question already stated outranks a fragment
    of the question itself. Ranking the candidates instead of accepting
    the first is what lets "Where do I take yoga classes?" skip the
    "stress and anxiety" sentence and reach "Serenity Yoga".
    """
    want = _want(q)
    cands = []
    for rank, (sc, window, turn) in enumerate(scored[:limit]):
        v = _extract(window, q, qtype, terms)
        if not _plausible(v, qtype, q, terms):
            continue
        cands.append((rank, sc, v, window, turn))
    # support: a value several turns agree on is better evidence than a
    # one-off phrase, and agreement across turns (not repeated sentences in
    # one turn) is what counts.
    support = {}
    for _rank, _sc, v, _w, turn in cands:
        key = tuple(_stem_seq(v))
        support.setdefault(key, set()).add(turn.get("rank"))
    best = None
    seen = set()
    for rank, sc, v, window, turn in cands:
        key = tuple(_stem_seq(v))
        if key in seen:
            continue
        seen.add(key)
        new = len({token_stem(w) for w in re.findall(r"[a-z0-9]+", v.lower())
                   if w not in _STOP} - set(terms))
        quality = sc
        if want in _STRICT_WANTS or want in ("name", "org", "person", "place",
                                             "role"):
            quality *= 1.6 if _fits(v, want) else 0.55
        quality *= 1.0 + 0.12 * min(new, 4)
        quality *= 1.0 + 0.18 * (len(support.get(key, ())) - 1)
        quality /= 1.0 + 0.06 * rank
        if best is None or quality > best[0]:
            best = (quality, v, window, turn)
    return best


    for sc, window, turn in scored[:6]:
        value = _extract(window, q, qtype, terms)
        if not _plausible(value, qtype):
            continue
        # Confidence: the sentence that answers must carry more of the
        # question than a passing topical overlap. One shared word is a
        # coincidence; two, or half the question, is evidence. Without this
        # the best-looking sentence of a barely related archive is answered
        # from, which turns "not on record" into a confident wrong value.
        shared = set(_stem_seq(window)) & set(terms)
        if len(terms) >= 2 and not (len(shared) >= 2
                                   or len(shared) * 2 >= len(terms)):
            continue
        return ("answer", value, (window, turn.get("file") or ""))
    if aggregate_intent(q):
        agg = aggregate_answer(q, _archive_turns(ctx) or turns)
        if agg:
            return ("answer", agg, ("", ""))
    return ("abstain", "no answer-shaped phrase in the retrieved turns", None)


def _archive_turns(ctx):
    """Dated turns of the whole archive, or None when the context has none."""
    spans = archive_spans(ctx)
    return _turns(spans, ctx) if spans else None
