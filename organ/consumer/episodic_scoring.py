"""episodic submodule: episodic_scoring (split of consumer_episodic.py)."""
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
try:
    from .episodic_turns import _LIST_MARK_RE, _SESSION_RE, _SPEAKER_ASST_RE, _SPEAKER_USER_RE, _TOKEN_RE, _TURN_RE, _date_key, _expand_span, _guess_speaker, _lit_positions, _section_turn  # noqa: F401
except ImportError:  # loaded flat (script/test path)
    from episodic_turns import _LIST_MARK_RE, _SESSION_RE, _SPEAKER_ASST_RE, _SPEAKER_USER_RE, _TOKEN_RE, _TURN_RE, _date_key, _expand_span, _guess_speaker, _lit_positions, _section_turn  # noqa: F401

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
                            r"seconds?)\b|\bduration\b|\bhow old\b|"
                            r"\bhow much (?:time|(?:\w+\s+)?time|longer|faster|earlier|later|"
                            r"shorter|older|more time)\b", re.I)),
    ("money", re.compile(r"\bhow much\b|\b(?:amount|price|cost|balance|"
                         r"salary|income|fee|charge|discount|worth)\b|"
                         r"\$\s?\d", re.I)),
    ("count", re.compile(r"\bhow many\b|\bhow often\b|\bnumber of\b|"
                         r"\bscore\b|\bpoints?\b", re.I)),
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

_STRICT_WANTS = {"phone", "email", "money", "date", "duration", "count",
                 "yesno", "color"}

_WEEKDAY_RX = re.compile(
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.I)

# A pronoun or contraction is never the name-like answer a what/which
# question asks for. The capitalised-entity regex below matches "I'd" inside
# "which I'd been meaning to do", and that fragment used to win over the
# real noun phrase in the same sentence and starve the reader of the answer.
_PRONOUN_LIKE = frozenset("""
i i'm i've i'd i'll me my mine myself we we're we've we'd we'll us our ours
you you're you've you'd you'll your yours he he's he'd he'll him his she
she's she'd she'll her hers it it's it'd it'll its they they're they've
they'd they'll them their theirs that that's this these those there here
and but or so if then what which who whom whose when where why how not no
yes the a an also by for in on at to of with from as
""".split())

# A candidate whose FIRST word is a pronoun/contraction/discourse marker is
# the reader talking ("I've actually had a lot", "Speaking of which"), not a
# name-like answer. Determiners ("The Grand Ballroom", "A ...") stay valid.
_PRONOUN_FIRST = frozenset("""
i i'm i've i'd i'll me my mine we we're we've we'd we'll us our ours you
you're you've you'd you'll your yours he he's he'd he'll him his she she's
she'd she'll her hers it it's it'd it'll its they they're they've they'd
they'll them their theirs this that that's these those there here and but
so if then also speaking thinking talking anyway well sure okay maybe
actually basically honestly definitely
""".split())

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
    # is later, so recency is a general prior, not a guess. A question that
    # asks for the FIRST/earliest/original statement reverses the prior:
    # the same archive also records the older value as history, and a
    # one-directional recent bias made "the first X" answer with the last.
    _rec = turn.get("_recency", 0.0)
    if re.search(r"\b(?:first|earliest|original(?:ly)?|initial(?:ly)?|"
                 r"oldest|before|prior|used to|previously|earlier)\b",
                 q or "", re.I):
        _rec = 1.0 - _rec
    score *= 1.0 + 0.45 * _rec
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
    pat = re.compile(
        r"\b(?:at|in|on|under|inside|near|by|to|from)\s+"
        r"((?:(?:the|my|our|your|his|her|their|a|an)\s+)?"
        r"[A-Za-z0-9][^.,;!?]{1,50})")
    for m in pat.finditer(s):
        obj = _trim(_CLAUSE_CUT.split(m.group(1))[0], 8)
        obj = re.split(r"\s+(?:for|to|and|but|so|because)\s+", obj)[0]
        if not obj:
            continue
        # "by helping me become more patient" is a means clause, not a
        # place: a gerund after the preposition names an action.
        if re.match(r"^(?:\w+ing|me|you|it|them)\b", obj):
            continue
        prep = re.match(r"[A-Za-z]+", m.group(0))
        prep = prep.group(0).lower() if prep else ""
        # "I need to take care of my sneakers, keeping them under my bed":
        # the first preposition is the infinitive "to take", not a place.
        # A bare lowercase word after "to" (no article/possessive) is an
        # infinitive; keep scanning for the real location.
        if prep == "to" and not re.match(
                r"^(?:the|my|our|your|his|her|their|a|an|[A-Z])\b", obj):
            continue
        if obj[:1].isupper():
            return obj
        def _place_tail(v):
            return re.sub(r"\s+(?:again|too|soon|now|recently|yesterday|"
                          r"today|tomorrow)\b.*$", "", v, flags=re.I).strip()
        if prep in ("at", "in", "on", "from", "to"):
            core = _trim(obj, 8)
            art = re.match(r"^(a|an|the)\s+", obj, re.I)
            if art and not re.match(
                    r"^(?:a|an|the)\b", core, re.I):
                core = art.group(1) + " " + core
            return _place_tail(core)
        # "under my bed" is a location phrase whose preposition carries the
        # meaning; "at the gym" is just the place. Keep the preposition only
        # when the object is not a plain named/articled place.
        return _place_tail(_trim(prep + " " + obj, 10))
    return None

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
        low = text.lower().strip(" '\".,;:!?-")
        if not low or low in _PRONOUN_LIKE:
            return
        if low.split()[0] in _PRONOUN_FIRST:
            return
        if not any(w.lower() not in _STOP and len(w) > 1
                   for w in re.findall(r"[A-Za-z0-9]+", low)):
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
