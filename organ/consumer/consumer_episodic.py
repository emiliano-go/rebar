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
import re

try:
    from .consumer_text import (DATE, _rs_stem_hits_many, content_words,
                                ranked_spans, token_stem)
    from .consumer_aggregate import (aggregate_answer, archive_spans,
                                     aggregate_intent, demand)
except ImportError:  # loaded flat (script/test path inserts the package dir)
    from consumer_text import (DATE, _rs_stem_hits_many, content_words,
                               ranked_spans, token_stem)
    from consumer_aggregate import (aggregate_answer, archive_spans,
                                    aggregate_intent, demand)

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
    m = _DATE_IN_TEXT.search(text or "")
    if not m:
        return None
    if m.group(1):
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    a, b, y = int(m.group(4)), int(m.group(5)), int(m.group(6))
    if y < 100:
        y += 2000
    if a > 12:          # dd/mm/yy
        return (y, b, a)
    return (y, a, b)


_ASST_VOICE = re.compile(
    r"\b(?:i'?d be happy to|happy to help|here are|here'?s|let me know|"
    r"hope (?:this|that) helps|great question|you'?re welcome|feel free|"
    r"would you like|is there anything)\b", re.I)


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
    first = len(re.findall(r"\b(?:i|i'm|i've|i'd|my|me|we|our)\b", low))
    second = len(re.findall(r"\b(?:you|you're|you've|your|yours)\b", low))
    if second > first and _ASST_VOICE.search(text):
        return "assistant"
    if first > second and not _ASST_VOICE.search(text):
        return "user"
    return ""


def _turns(spans):
    """Retrieved spans -> turn records.

    A span is one archive section. Session ingestion gives every turn its
    own heading, so a span is normally exactly one turn; a coarser archive
    (a whole session per section) is split here instead of being treated
    as one giant turn.
    """
    out = []
    for rank, (tx, fname) in enumerate(spans):
        if not isinstance(tx, str):
            continue
        header = tx.split("\n", 1)[0] if tx.startswith("### ") else ""
        body = tx.split("\n", 1)[1] if tx.startswith("### ") else tx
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
        for m in re.finditer(re.escape(w.lower()), low):
            focus.append(m.start())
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
    return bool(re.match(r"\s*(?:\d{1,3}[.)]|[-*+])\s", s[line_start:pos]))


def _qterms(q):
    """The question's own content stems, in order, with their surface word."""
    out = {}
    for w in content_words(q):
        if w in _STOP or len(w) < 2:
            continue
        out.setdefault(token_stem(w), w)
    return out


def _stem_seq(text):
    return [token_stem(w) for w in re.findall(r"[a-z0-9']+", text.lower())]


def _speaker_target(q):
    """Whose turns a question is about, or None when it does not say."""
    if re.search(r"\b(?:remind me|you (?:told|said|recommended|suggested|mentioned)|"
                 r"your (?:previous|earlier|last) (?:answer|response|list|message)|"
                 r"what did you|our (?:previous|last) (?:chat|conversation))\b", q, re.I):
        return "assistant"
    if re.search(r"\b(?:i|my|me|mine|we|our)\b", q, re.I):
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
        focus += [m.start() for m in re.finditer(re.escape(w.lower()), low)]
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
    # A capitalised run is a name, not a sentence: the token class has no
    # '.', so "Roscioli. It has" reads as "Roscioli" and the next sentence
    # is not swallowed into the name.
    for m in re.finditer(r"\b([A-Z][A-Za-z0-9'&-]+(?:\s+(?:[A-Z][A-Za-z0-9'&-]+|"
                         r"of|the|de|del|and))*)", sent):
        e = m.group(1).strip()
        if m.start() == 0:
            # sentence-initial capital is grammar, not a name; keep it only
            # if the next word is also capitalised (a real proper noun)
            if not re.match(r"^[A-Z][A-Za-z0-9'&.-]+\s+[A-Z]", e):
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
            r"were)\s+(?:the\s+|a\s+|an\s+)?([A-Z][A-Za-z0-9'&-]*"
            r"(?:\s+[A-Z][A-Za-z0-9'&-]*){0,4})", sent):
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
            for m in re.finditer(re.escape(w.lower()), low):
                focus_pos.append(m.start())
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
        for m in re.finditer(re.escape(w.lower()), low):
            after = sent[m.end():]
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
    idf = {st: 1.0 + (n / (1.0 + df.get(st, 0))) ** 0.5 for st in terms}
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
    quoted = re.findall(r"[\"\u201c']([^\"\u201d']{2,60})[\"\u201d']", q)
    if len(quoted) >= 2:
        return [quoted[0], quoted[1]]
    m = re.search(r"\b(?:the\s+)?([A-Za-z0-9][\w'’ .-]{1,40}?)\s+or\s+(?:the\s+)?"
                  r"([A-Za-z0-9][\w'’ .-]{1,40}?)\s*[?.!]?$", q, re.I)
    if m:
        a = re.sub(r"^(?:did|do|have|had|was|were|is|are|got|get|take|took|attend|attended|complete|completed|buy|bought|start|started|finish|finished|read|set up|fix|fixed|trim|trimmed|host|hosted|book|booked|watch|watched|visit|visited|take care of|work on|worked on)\s+", "", m.group(1).strip(), flags=re.I)
        b = re.sub(r"^(?:did|do|have|had|was|were|is|are|got|get|take|took|attend|attended|complete|completed|buy|bought|start|started|finish|finished|read|set up|fix|fixed|trim|trimmed|host|hosted|book|booked|watch|watched|visit|visited)\s+", "", m.group(2).strip(), flags=re.I)
        a = re.sub(r"\b(?:first|last|earlier|later|before|after)\b", "", a).strip(" ,")
        b = re.sub(r"\b(?:first|last|earlier|later|before|after)\b", "", b).strip(" ,")
        if a and b and len(a) < 50 and len(b) < 50:
            return [a, b]
    caps = [c for c in _entities(q) if len(c) > 2]
    if len(caps) >= 2:
        return caps[:2]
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


_MONTH_NUM = {m: i + 1 for i, m in enumerate(
    "january february march april may june july august september october "
    "november december".split())}


def _temporal_choice(q, turns):
    """Order two named things by the dates of the turns that mention them."""
    alts = _alternatives(q)
    if len(alts) < 2:
        return None
    want_first = bool(re.search(r"\b(first|earliest|earlier|older|before)\b", q, re.I))
    qmon = None
    mm = re.search(r"\bin (january|february|march|april|may|june|july|august|"
                   r"september|october|november|december)\b", q, re.I)
    if mm:
        qmon = _MONTH_NUM.get(mm.group(1).lower())
    dsa = _dates_of_mention(turns, alts[0], qmon)
    dsb = _dates_of_mention(turns, alts[1], qmon)
    if not dsa or not dsb:
        return None
    # "which did I do first" compares each thing's earliest event; "which
    # did I do last" its latest. The same mentions serve both, read from
    # the end the question names.
    if want_first:
        da, db = min(dsa), min(dsb)
        pick = alts[0] if da < db else alts[1]
    else:
        da, db = max(dsa), max(dsb)
        pick = alts[0] if da > db else alts[1]
    if da == db:
        return None
    return pick


_ORD_WORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
             "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
             "last": -1, "final": -1}
_ITEM_RX = re.compile(r"(?:^|\n)\s*(\d{1,3})[.)]\s+([^\n]{2,200})")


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
    if re.search(r"\b(?:which|what)\b.*\b(?:first|last|earlier|later)\b.*"
                 r"\bor\b", q, re.I):
        return None
    w = m.group(1).lower()
    if w in _ORD_WORD:
        want = _ORD_WORD[w]
    else:
        want = int(re.match(r"\d+", w).group(0))
    best = None
    for t in turns:
        items = {}
        for im in _ITEM_RX.finditer(t["text"]):
            items.setdefault(int(im.group(1)), im.group(2).strip())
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
    name = re.split(r"\s*(?::| - |\u2013|\.\s)", txt)[0].strip()
    return _trim(name or txt, 12)


_NUM_RX = re.compile(
    r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)"
    r"\b", re.I)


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


def answer_episodic(q, L, ctx, k=None):
    """Answer a conversational-memory question from the dated archive.

    Returns answer()'s triple: ("answer", value, span), or an abstention
    that names what was missing.
    """
    spans = ranked_spans(q, L, ctx, k=k or 40)
    if not spans:
        return ("abstain", "no document retrieved", None)
    turns = _turns(spans)
    if not turns:
        return ("abstain", "no conversational turn retrieved", None)
    terms = _qterms(q)
    if not terms:
        return ("abstain", "question names no subject", None)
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
    r = _answer_from_turns(q, turns, terms)
    if r[0] == "answer":
        return r
    if aggregate_intent(q):
        agg = aggregate_answer(q, _archive_turns(ctx) or turns)
        if agg:
            return ("answer", agg, ("", ""))
    return r


def _answer_from_turns(q, turns, terms):
    """The general path's decision over already-retrieved turns.

    Separated from retrieval so the same decision can be measured and
    tested directly on a fixed turn list (no organ round trip).
    """
    qtype = _qtype(q)
    ord_pick = _ordinal_pick(q, turns, terms)
    if ord_pick:
        return ("answer", ord_pick, ("", ""))
    if qtype == "choice" or re.search(
            r"\b(?:which|what)\b.*\b(?:first|last|earlier|later|before|after|older|newer)\b.*\bor\b",
            q, re.I):
        pick = _temporal_choice(q, turns)
        if pick:
            return ("answer", pick, ("", ""))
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
    if qtype == "preference":
        pref = _preference_statement(turns, terms)
        if pref:
            return ("answer", _trim(pref, 24), (pref, ""))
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
        if _plausible(value, qtype):
            return ("answer", value, (window, turn.get("file") or ""))
def _archive_turns(ctx):
    """Dated turns of the whole archive, or None when the context has none."""
    spans = archive_spans(ctx)
    return _turns(spans) if spans else None
