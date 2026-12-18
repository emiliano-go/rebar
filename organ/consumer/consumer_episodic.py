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
        body = tx.split("\n", 1)[1] if tx.startswith("### ") else tx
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
                        "speaker": speaker.lower(),
                        "date": _date_key(stamp) or _date_key(body[:400]),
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
    v = re.sub(r"\s+", " ", v or "").strip(" \t\n\"'`.,;:!?-")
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


def _entities(sent):
    """Capitalised runs that are not merely the sentence's first word."""
    out = []
    for m in re.finditer(r"\b([A-Z][A-Za-z0-9'&.-]+(?:\s+(?:[A-Z][A-Za-z0-9'&.-]+|[a-z]{2,}|of|the|de|del))*)", sent):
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
        add(m.group(1), m.start(1), 0.8)
    for m in re.finditer(
            r"\b(?:recommend|suggest|called|named|known as|titled|title|is|was|are|"
            r"were)\s+(?:the\s+|a\s+|an\s+)?([A-Z][A-Za-z0-9'&.\- ]{1,50})", sent):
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
    if re.search(r"\b(?:name of|named|called|what is the name)\b", q, re.I):
        for e in _entities(s):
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
            m = re.search(r"\b\d[\d,.]*\s*(?:%|Mbps|Gbps|GB|MB|TB|kWh|mph|"
                          r"km/h|kg|lbs?|inches|feet|ft|cm|mm|dollars?|USD)\b", s, re.I)
            if m:
                return m.group(0).strip()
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


def _plausible(value, qtype):
    """Reject an extraction that is only question syntax."""
    if not value:
        return False
    words = [w for w in re.findall(r"[a-z0-9]+", value.lower())
             if w not in _STOP]
    return bool(words) and not value.strip().endswith(("?",))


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


def _date_of_mention(turns, phrase, want_month=None):
    stems = {token_stem(w) for w in re.findall(r"[a-z0-9]+", phrase.lower())
             if w not in _STOP}
    if not stems:
        return None
    best = None
    for t in turns:
        d = t.get("date")
        if not d:
            continue
        if want_month and d[1] != want_month:
            continue
        st = set(_stem_seq(t["text"]))
        if len(stems & st) * 2 < len(stems) + 1:
            continue
        key = (d, -t.get("rank", 0))
        if best is None or key < best:
            best = key
    return best[0] if best else None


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
    da = _date_of_mention(turns, alts[0], qmon)
    db = _date_of_mention(turns, alts[1], qmon)
    if not da or not db or da == db:
        return None
    a_first = da < db
    pick = alts[0] if (a_first == want_first) else alts[1]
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
    m = re.search(r"\b(first|second|third|fourth|fifth|sixth|seventh|eighth|"
                  r"ninth|tenth|last|final|\d{1,3}(?:st|nd|rd|th))\b", q, re.I)
    if not m:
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
    r"in the past|that time|which .* or)\b", re.I)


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
        if not _plausible(v, qtype):
            continue
        cands.append((_date_ord(turn), sc, v))
    if not cands:
        return None
    values = {c[2] for c in cands}
    if len(values) > 1:
        cands.sort(key=lambda c: (c[0], c[1]))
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
    for sc, window, turn in scored[:6]:
        value = _extract(window, q, qtype, terms)
        if _plausible(value, qtype):
            return ("answer", value, (window, turn.get("file") or ""))
    if aggregate_intent(q):
        agg = aggregate_answer(q, _archive_turns(ctx) or turns)
        if agg:
            return ("answer", agg, ("", ""))
    return ("abstain", "no answer-shaped phrase in the retrieved turns", None)


def _archive_turns(ctx):
    """Dated turns of the whole archive, or None when the context has none."""
    spans = archive_spans(ctx)
    return _turns(spans) if spans else None
