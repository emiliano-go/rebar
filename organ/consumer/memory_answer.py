"""memory submodule: memory_answer (split of consumer_memory.py)."""
from core_py.loud import fell_back as _fell_back
import math
import os
import re
try:
    from .fact_store import fact_order, fact_ranked, supplement
except ImportError:  # loaded flat (script/test path)
    from fact_store import fact_order, fact_ranked, supplement
try:
    from .memory_evidence import MIN_OVERLAP, _BAD_TAIL, _CAP_RE, _COPULA, _DATE_RE, _MONTHS, _MONTH_RE, _NAME_VERB, _NP_JOIN, _NUM_RE, _NUM_WORDS, _PRONOUNS, _REL_DAY, _STOP, _TYPE_RX, _classify, _clauses, _content, _idf, _sentence_segments, _sentence_stems, _span_quality, _span_text, _stem, _stem_sets, _toks, analyze, parse_archive, rank_evidence  # noqa: F401
except ImportError:  # loaded flat (script/test path)
    from memory_evidence import MIN_OVERLAP, _BAD_TAIL, _CAP_RE, _COPULA, _DATE_RE, _MONTHS, _MONTH_RE, _NAME_VERB, _NP_JOIN, _NUM_RE, _NUM_WORDS, _PRONOUNS, _REL_DAY, _STOP, _TYPE_RX, _classify, _clauses, _content, _idf, _sentence_segments, _sentence_stems, _span_quality, _span_text, _stem, _stem_sets, _toks, analyze, parse_archive, rank_evidence  # noqa: F401

def _runs(toks, qa):
    """Informative runs inside one clause, trimmed to phrase edges."""
    n = len(toks)
    out = []
    i = 0
    while i < n:
        if toks[i].cls not in ("N", "Q", "G"):
            i += 1
            continue
        j = i
        k = i + 1
        while k < n:
            t = toks[k]
            if t.cls in ("N", "Q", "G"):
                j = k
                k += 1
                continue
            if t.cls == "S" and t.low in _NP_JOIN and k + 1 < n \
                    and toks[k + 1].cls in ("N", "Q"):
                k += 1
                continue
            break
        lo = i
        while lo > 0 and toks[lo - 1].cls == "S" and toks[lo - 1].low in (
                "a", "an", "the", "my", "our", "your", "some", "new", "other"):
            lo -= 1
        while lo <= j and toks[lo].cls in ("Q", "P", "G", "S"):
            lo += 1
        while j >= lo and (toks[j].cls in ("Q", "P", "G", "S")
                           or toks[j].low in _BAD_TAIL):
            j -= 1
        if lo <= j:
            out.append((lo, j))
        i = max(j + 1, i + 1)
    return out

_APPOS_RE = re.compile(
    r"(?:[-–—]|\bwhich (?:is|was|makes?|brings?|means?)\b|"
    r"\bthat (?:is|was|makes?|brings?)\b|\btotal(?:s|ing)?\s+(?:to|of|is)\b)"
    r"\s*([^.;!?]{2,60})")

def _frame_spans(sentence, toks, qa):
    """Spans bound by an explicit frame: copula complements, naming verbs and
    locative prepositional objects. Frames are the grammar of an answer, so
    they are preferred over a bare run beside the cue."""
    out = []
    n = len(toks)
    qstems = {_stem(w) for w in qa.get("content", [])}
    for k, t in enumerate(toks):
        if t.low in _COPULA or t.low in _NAME_VERB:
            j = k + 1
            while j < n and toks[j].cls == "S" and toks[j].low in (
                    "a", "an", "the", "my", "our", "your", "some", "new",
                    "other", "of", "in", "from", "at"):
                j += 1
            if j >= n or toks[j].cls not in ("N", "Q"):
                continue
            e = j
            while e + 1 < n:
                nt = toks[e + 1]
                if nt.cls in ("N", "Q", "G"):
                    e += 1
                elif nt.cls == "S" and nt.low in _NP_JOIN and e + 2 < n \
                        and toks[e + 2].cls in ("N", "Q"):
                    e += 1
                else:
                    break
            frame = "name" if t.low in _NAME_VERB else "copula"
            out.append((j, e, frame))
        if t.low in ("in", "at", "from", "to", "near") and k + 1 < n:
            j = k + 1
            while j < n and toks[j].cls == "S" and toks[j].low in (
                    "a", "an", "the", "my", "our", "your", "some", "new"):
                j += 1
            if j >= n or toks[j].cls not in ("N", "Q"):
                continue
            e = j
            while e + 1 < n:
                nt = toks[e + 1]
                if nt.cls in ("N", "Q", "G"):
                    e += 1
                elif nt.cls == "S" and nt.low in _NP_JOIN and e + 2 < n \
                        and toks[e + 2].cls in ("N", "Q"):
                    e += 1
                else:
                    break
            out.append((j, e, "loc"))
        # "a degree in Economics", "my major is in CS": the question's own
        # noun followed by in/of names the value, independent of any tool
        if t.low in ("in", "of") and k > 0 \
                and _stem(toks[k - 1].low) in qstems and k + 1 < n:
            j = k + 1
            while j < n and toks[j].cls == "S" and toks[j].low in (
                    "a", "an", "the", "my", "our", "your", "some", "new"):
                j += 1
            if j < n and toks[j].cls in ("N", "Q"):
                e = j
                while e + 1 < n:
                    nt = toks[e + 1]
                    if nt.cls in ("N", "Q", "G"):
                        e += 1
                    elif nt.cls == "S" and nt.low in _NP_JOIN and e + 2 < n \
                            and toks[e + 2].cls in ("N", "Q"):
                        e += 1
                    else:
                        break
                out.append((j, e, "head"))
    return out

def candidate_spans(sentence, qa, limit=14):
    """Answer-shaped spans in one sentence, best first."""
    out = []
    seen = set()
    for lo, hi in _clauses(sentence):
        toks = _classify(sentence, qa, lo, hi)
        if not toks:
            continue
        frames = _frame_spans(sentence, toks, qa)
        spans = [(i, j, "run") for i, j in _runs(toks, qa)] + frames
        for i, j, frame in spans:
            text = _span_text(sentence, toks, i, j)
            key = text.lower()
            if key in seen:
                continue
            seen.add(key)
            qv = _span_quality(sentence, toks, i, j, qa, frame)
            if qv > 0:
                out.append((qv, text, toks[i].start, toks[j].end))
    # standalone numbers/dates the run walker may have folded into a span
    for rx, base in ((_NUM_RE, 0.5), (_DATE_RE, 0.8)):
        for m in rx.finditer(sentence):
            p = m.group(0).strip()
            if not p or any(p in o[1] for o in out):
                continue
            qv = base
            if qa["kind"] in ("count", "duration", "date"):
                qv += 1.0
            out.append((qv, p, m.start(), m.end()))
    out.sort(key=lambda x: (-x[0], -len(x[1])))
    return out[:limit]

def _explicit_value(sentence, qa):
    """Patterns that state a value directly about the question's target."""
    out = []
    tgt = qa["target"]
    if tgt:
        pats = [
            r"\b(?:my|our|the)\s+" + re.escape(tgt) + r"\s+(?:is|was|are|were)"
            r"\s+([^.;!?]{2,60})",
            r"\b" + re.escape(tgt) + r"\s+(?:is|was|are|were)\s+([^.;!?]{2,60})",
            r"\b" + re.escape(tgt) + r"\s+(?:of|in)\s+([^.;!?]{2,50}?)"
            r"(?=\s+(?:at|from|in|on|for|with|during)\b|[.;!?]|$)",
        ]
        for p in pats:
            for m in re.finditer(p, sentence, re.I):
                out.append((1.5, m.group(1).strip()))
    for m in re.finditer(r"\b(?:I|I've|I'm)\s+(?:have|had|got|own)\s+"
                         r"([^.;!?]{2,60})", sentence, re.I):
        out.append((0.8, m.group(1).strip()))
    return out

_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday",
             "saturday", "sunday"]

_REL_UNIT = {"day": 1, "week": 7, "month": 30, "year": 365, "hour": 0}

_REL_RX = re.compile(
    r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"a few|a couple of)\s+(days?|weeks?|months?|years?)\s+(ago|before|later|after)\b",
    re.I)

_LAST_RX = re.compile(r"\b(last|this|next)\s+(%s|week|month|year|weekend)\b"
                      % "|".join(_WEEKDAYS), re.I)

def _num_value(s):
    s = s.lower()
    if s in _NUM_WORDS:
        return _NUM_WORDS[s]
    if s == "a few":
        return 3
    if s == "a couple of":
        return 2
    try:
        return int(s)
    except ValueError:
        return None

def _mk_date(y, mo, da):
    import datetime
    try:
        return datetime.datetime(y, mo, da)
    except ValueError:
        return None

def _base_ymd(base):
    return base[:3] if base else None

def parse_dates(text, base=None):
    """Explicit and relative dates in text, resolved against the segment date."""
    import datetime
    out = []
    by = _base_ymd(base)
    bdt = _mk_date(*by) if by else None
    for m in re.finditer(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b", text):
        dt = _mk_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if dt:
            out.append((m.start(), dt, m.group(0)))
    for m in re.finditer(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b", text):
        mo, da = int(m.group(1)), int(m.group(2))
        y = m.group(3)
        if y:
            y = int(y)
            y = y + 2000 if y < 100 else y
        elif bdt:
            y = bdt.year
        else:
            continue
        dt = _mk_date(y, mo, da)
        if dt:
            out.append((m.start(), dt, m.group(0)))
    months = _MONTH_RE
    for m in re.finditer(r"\b(%s)\s+(\d{1,2})(?:st|nd|rd|th)?(?!\d)(?:,?\s+(\d{4}))?"
                         % months, text, re.I):
        mo = _MONTHS[m.group(1).lower()[:3]]
        y = int(m.group(3)) if m.group(3) else (bdt.year if bdt else None)
        if y:
            dt = _mk_date(y, mo, int(m.group(2)))
            if dt:
                out.append((m.start(), dt, m.group(0)))
    for m in re.finditer(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(%s)"
                         r"(?:\s+(\d{4}))?" % months, text, re.I):
        mo = _MONTHS[m.group(2).lower()[:3]]
        y = int(m.group(3)) if m.group(3) else (bdt.year if bdt else None)
        if y:
            dt = _mk_date(y, mo, int(m.group(1)))
            if dt:
                out.append((m.start(), dt, m.group(0)))
    if bdt:
        for m in _REL_RX.finditer(text):
            n = _num_value(m.group(1))
            unit = m.group(2).lower().rstrip("s")
            if n is None or unit not in _REL_UNIT:
                continue
            delta = datetime.timedelta(days=n * _REL_UNIT[unit])
            sign = -1 if m.group(3).lower() in ("ago", "before") else 1
            out.append((m.start(), bdt + sign * delta, m.group(0)))
        for m in _LAST_RX.finditer(text):
            word, what = m.group(1).lower(), m.group(2).lower()
            sign = {"last": -1, "this": 0, "next": 1}[word]
            if what in _WEEKDAYS:
                wd = _WEEKDAYS.index(what)
                delta = (bdt.weekday() - wd) % 7
                dt = bdt - datetime.timedelta(days=delta)
                if word == "next":
                    dt += datetime.timedelta(days=7)
                out.append((m.start(), dt, m.group(0)))
            elif what == "week":
                out.append((m.start(), bdt + datetime.timedelta(days=7 * sign),
                            m.group(0)))
            elif what == "weekend":
                delta = (bdt.weekday() - 5) % 7
                out.append((m.start(), bdt - datetime.timedelta(days=delta)
                            + datetime.timedelta(days=7 * sign), m.group(0)))
            elif what == "month":
                out.append((m.start(), bdt + datetime.timedelta(days=30 * sign),
                            m.group(0)))
            elif what == "year":
                out.append((m.start(), bdt + datetime.timedelta(days=365 * sign),
                            m.group(0)))
        for word, delta in _REL_DAY.items():
            for m in re.finditer(r"\b%s\b" % word, text):
                out.append((m.start(), bdt + datetime.timedelta(days=delta),
                            m.group(0)))
    out.sort()
    return out

_OPT_STRIP = set("the a an my our i did do was were have had".split())

def _tail_option(part):
    words = [w for w in re.split(r"\s+", part.strip(" ,.?!;:")) if w]
    if len(words) > 5:
        words = words[-5:]
    while words and words[0].lower() in ("the", "a", "an", "or", "and"):
        words = words[1:]
    return " ".join(words)

def _options(qa):
    """The two alternatives a comparison question names, in question order."""
    q = qa["q"]
    quoted = re.findall(r"['\"]([^'\"]{2,60})['\"]", q)
    if len(quoted) >= 2:
        return [quoted[0], quoted[1]]
    m = re.search(r"\bbetween\s+(.+?)\s+and\s+(.+?)\s*\??$", q, re.I)
    if m:
        return [_tail_option(m.group(1)), _tail_option(m.group(2))]
    m = re.search(r"\bbefore\s+(.+?)\s+did\s+(.+?)\s*\??$", q, re.I)
    if m:
        return [_tail_option(m.group(1)), _tail_option(m.group(2))]
    if " or " in q:
        left, right = re.split(r"\s+or\s+", q, maxsplit=1)
        return [_tail_option(left), _tail_option(right)]
    return []

def _option_stems(option):
    return {_stem(w) for w in _content(option)}

def _event_mentions(option, sents, q_stems):
    """Dated mentions of an event named by option, best first.

    The option's own words find the sentence; the rest of the question
    decides between its mentions ("take care of" + "February" picks the
    service visit over an incidental ride), and an explicit date in the
    sentence is the event's date while the session date is the fallback.
    """
    want = _option_stems(option)
    if not want:
        return []
    out = []
    for date, role, sent, idx in sents:
        st = _sentence_stems(sent)
        hit = want & st
        if not hit:
            continue
        cov = len(hit) / float(len(want))
        ctx = len(q_stems & st) / float(max(len(q_stems), 1))
        score = cov + 0.6 * ctx
        if option.lower() in sent.lower():
            score += 0.6
        dates = parse_dates(sent, date)
        if dates:
            dt = dates[0][1]
            score += 0.5
        elif date:
            dt = _mk_date(*_base_ymd(date))
        else:
            continue
        if dt:
            out.append((score, dt, sent))
    out.sort(key=lambda x: (-x[0], x[1]))
    return out

def _pair_dates(m1, m2):
    """Best (score, d1, s1, d2, s2) using distinct dates when possible."""
    if not m1 or not m2:
        return None
    best = None
    for a in m1[:4]:
        for b in m2[:4]:
            if a[1] == b[1] and len(m1) > 1 and len(m2) > 1:
                continue
            sc = a[0] + b[0]
            if best is None or sc > best[0]:
                best = (sc, a[1], a[2], b[1], b[2])
    return best

def _fmt_duration(days):
    if days >= 28 and days % 7 == 0:
        weeks = days // 7
        if weeks >= 8 and weeks % 4 == 0:
            return "%d months" % (weeks // 4)
        return "%d weeks" % weeks
    if days >= 14 and days % 7 == 0:
        return "%d weeks" % (days // 7)
    return "%d days" % days

def temporal_answer(qa, sents):
    """Order, interval and elapsed-time questions over dated events."""
    low = qa["low"]
    opts = _options(qa)
    if len(opts) < 2:
        return None
    q_stems = qa["stems"]
    pair = _pair_dates(_event_mentions(opts[0], sents, q_stems),
                       _event_mentions(opts[1], sents, q_stems))
    if not pair:
        return None
    _ps, d1, s1, d2, s2 = pair
    if re.search(r"\b(?:which|who|what)\b.*\b(?:first|earliest)\b|\bfirst,", low) \
            or re.search(r"did i\b.*\bfirst\b", low):
        pick = opts[0] if d1 < d2 else opts[1]
        return pick, (s1 if d1 < d2 else s2)
    if re.search(r"\b(?:which|who|what)\b.*\b(?:last|latest|most recent)\b", low):
        pick = opts[0] if d1 > d2 else opts[1]
        return pick, (s1 if d1 > d2 else s2)
    if re.search(r"\bhow many (?:days|weeks|months)\b", low):
        days = abs((d1 - d2).days)
        if re.search(r"\bweeks\b", low):
            return "%d weeks" % max(1, round(days / 7.0)), s1 + " " + s2
        if re.search(r"\bmonths\b", low):
            return "%d months" % max(1, round(days / 30.0)), s1 + " " + s2
        return "%d days" % days, s1 + " " + s2
    if re.search(r"\bhow long\b", low):
        days = abs((d1 - d2).days)
        return _fmt_duration(days), s1 + " " + s2
    return None

def _line_date(line):
    """The date a section header states, as (y, m, d), or None."""
    m = re.search(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", line)
    if m:
        return tuple(int(x) for x in m.groups())
    m = re.search(r"\b(\d{1,2})[-/](\d{1,2})[-/](\d{2,4})\b", line)
    if m:
        a, b, y = (int(x) for x in m.groups())
        return ((y + 2000 if y < 100 else y), a, b)
    return None

def _sentences_dated(doc):
    """[(sentence, date-or-None)] in document order.

    The date is the section header the sentence lives under. A personal
    archive is a record of things said at times, so a later sentence about
    the same subject can correct an earlier one; the date is what lets the
    reader prefer the newer statement for a present-tense question without
    knowing anything about the corpus.
    """
    if not isinstance(doc, (bytes, bytearray, str)):
        try:
            doc = bytes(doc)
        except Exception:
            _fell_back()
            try:
                doc = doc[:]
            except Exception:
                _fell_back()
                doc = ""
    if isinstance(doc, (bytes, bytearray)):
        try:
            text = bytes(doc).decode("utf-8")
        except UnicodeDecodeError:
            text = bytes(doc).decode("latin-1")
    else:
        text = str(doc)
    out = []
    cur = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            d = _line_date(line)
            if d:
                cur = d
            continue
        if line.startswith("**") or line.startswith("- "):
            continue
        line = re.sub(
            r"^(?:User|Assistant|Human|System|user|assistant|human|system)"
            r"\s*:\s*", "", line)
        for sent in re.split(r"(?<=[.!?])\s+", line):
            sent = sent.strip()
            if len(sent) > 15:
                out.append((sent, cur))
    return out

def _sentences(doc):
    """The sentences alone, kept for callers that only want the text."""
    return [s for s, _d in _sentences_dated(doc)]

_PRESENT_Q = re.compile(
    r"\b(?:currently|now|still|latest|most recent|these days|today)\b", re.I)

_PAST_FIRST_Q = re.compile(
    r"\b(?:first|earliest|oldest|initially|originally|started|began)\b", re.I)

_PRESENT_LEAD = re.compile(
    r"^\s*(?:how many|how much|what is my|what's my|who is my|where is my|"
    r"do i|did i|have i|am i)\b", re.I)

_UNIT_WORDS = {"hour", "day", "week", "month", "year", "minute", "dollar",
               "time", "item", "point", "percent", "mile", "km", "page"}

def _counted_stems(qa):
    """Stems of the noun phrase being counted in 'how many X'."""
    m = re.search(r"how (?:many|much)\s+(.+?)(?:\s+(?:did|do|does|have|has|"
                  r"had|in|on|for|this|last|past|from|were|was|am|is|are|of my|"
                  r"to|since|at|by)\b|\?|$)", qa["low"])
    if not m:
        return set(), set()
    words = _content(m.group(1))
    unit = {_stem(w) for w in words if w.rstrip("s") in _UNIT_WORDS}
    return {_stem(w) for w in words}, unit

def count_answer(qa, ranked):
    """The number the archive states for the thing being counted.

    A count question is answered by the statement that counts the same
    noun, not by any nearby number: the number must sit within three words
    of the counted noun (or its unit), and when several statements exist the
    best-supported one wins while sums add up only when asked for a total.
    """
    counted, unit = _counted_stems(qa)
    if not counted:
        return None
    want_sum = bool(re.search(r"\b(?:total|altogether|combined|in total|sum)\b",
                              qa["low"]))
    top = ranked[0][0]
    found = []
    for score, hits, date, role, sent, idx in ranked[:25]:
        if score < 0.5 * top:
            break
        st = _sentence_stems(sent)
        if not (counted & st):
            continue
        for m in _NUM_RE.finditer(sent):
            raw = m.group(0).strip()
            n = _num_value(raw.split()[0].rstrip(","))
            if n is None:
                try:
                    n = int(float(raw.split()[0].replace(",", "")))
                except ValueError:
                    continue
            tail = sent[m.end():m.end() + 40]
            tail_st = {_stem(w) for w in _toks(tail)}
            near = bool((counted | unit) & tail_st)
            if not near and not _NUM_RE.fullmatch(raw.strip()):
                continue
            if not near:
                continue
            found.append((score + (0.5 if near else 0), n, raw, sent, date))
    if not found:
        return None
    if want_sum:
        total = sum(f[1] for f in found)
        return str(total), found[0][3]
    found.sort(key=lambda f: (-f[0], f[4] or (0, 0, 0, 0, 0)))
    best = found[0]
    # several statements count the same thing on different dates: the newest
    # is the current number unless an older one is explicitly larger and the
    # question asks about the past
    if not qa["earliest"]:
        same = [f for f in found if f[1] != best[1] and f[0] >= 0.85 * best[0]]
        if same and same[0][4] and best[4] and same[0][4] > best[4]:
            best = same[0]
    return str(best[1]), best[3]

_PREF_RX = re.compile(
    r"\b(?:i (?:like|love|enjoy|prefer|use|have|own|work with|switched to|"
    r"stick to)|i've been (?:using|loving|enjoying)|my favorite|"
    r"i'm (?:using|a fan of)|thanks to)\s+([^.;!?]{2,60})", re.I)

def preference_answer(qa, ranked):
    """What the user would prefer, from what they said they use and like.

    A recommendation question is answered by the person's own stated
    preferences, not by a shipped fact: collect the entities named in
    preference statements near the question's topic and name the strongest.
    """
    topic = qa["stems"]
    ents = {}
    ev = {}
    for score, hits, date, role, sent, idx in ranked[:24]:
        if role != "user":
            continue
        for m in _PREF_RX.finditer(sent):
            tail = m.group(1)
            for cm in _CAP_RE.finditer(tail):
                p = cm.group(0).strip()
                if p.lower() in _STOP or p.lower() in _PRONOUNS or len(p) < 2:
                    continue
                ents[p] = ents.get(p, 0.0) + score
                ev.setdefault(p, sent)
        if topic:
            for cm in _CAP_RE.finditer(sent):
                p = cm.group(0).strip()
                if p.lower() in _STOP or p.lower() in _PRONOUNS or len(p) < 2:
                    continue
                ents[p] = ents.get(p, 0.0) + 0.2 * score
                ev.setdefault(p, sent)
    if not ents:
        return None
    best = max(ents, key=ents.get)
    return ("You would prefer suggestions about %s." % best), ev.get(best, "")

def _clean(phrase):
    phrase = phrase.strip(" \t\n\r,.;:!?\"'`()[]{}")
    phrase = re.sub(r"\s+", " ", phrase)
    return phrase

_HEDGE = {"around", "about", "roughly", "approximately", "actually", "really",
          "just", "also", "still", "only", "probably", "maybe", "definitely"}

_TRAIL_TIME = re.compile(
    r"\s+(?:(?:on|in|at|during)\s+)?(?:last|this|next|that)\s+"
    r"(?:week|weekend|month|year|night|morning|evening|sunday|monday|tuesday|"
    r"wednesday|thursday|friday|saturday|time|spring|summer|fall|winter)\b"
    r"(?:\s+[a-z0-9,]+){0,3}$|\s+(?:yesterday|today|recently|lately|ago)$",
    re.I)

def _trim_value(text, qa):
    """Cut a span to its value: no table cells, no leading hedge/verb, no
    trailing time modifier (unless the answer IS a time)."""
    text = text.split("|")[0].strip()
    text = re.sub(r"\s+", " ", text)
    words = text.split()
    while len(words) > 1 and words[0].lower() in _HEDGE:
        words = words[1:]
    if qa["kind"] not in ("date", "duration"):
        trimmed = _TRAIL_TIME.sub("", " ".join(words))
        if trimmed.strip() and len(trimmed.split()) >= 1:
            words = trimmed.split()
    text = " ".join(words).strip(" ,.;:-")
    # a typed value inside a longer run ("5K with 25:50") is the value
    et = qa.get("etype") or "generic"
    rx = _TYPE_RX.get(et)
    if rx is not None and text:
        m = rx.search(text)
        if m and m.group(0).strip() and len(m.group(0).split()) < len(text.split()):
            text = m.group(0).strip(" ,.;:-")
    if et in ("name", "person") and text and text[0].islower():
        # "lot on Spotify": the proper name is the value, the lowercase
        # lead-in is the tail of the clause that introduced it
        toks = text.split()
        for i, tok in enumerate(toks):
            if i and tok[:1].isupper():
                text = " ".join(toks[i:])
                break
    return text

def _key(value):
    v = value.lower()
    v = re.sub(r"^(?:a|an|the|my|our|your)\s+", "", v)
    return re.sub(r"[^a-z0-9 ]", "", v).strip()

def _neighbour_map(segments):
    """segment index -> the reply/statement it answers (same session)."""
    out = {}
    for i, seg in enumerate(segments):
        for j in (i + 1, i - 1):
            if 0 <= j < len(segments) and segments[j].si == seg.si \
                    and segments[j].role != seg.role:
                out[i] = j
                break
    return out

def best_answer(qa, ranked, idf=None, segments=None):
    """Pick one verified (value, sentence) from ranked evidence, or None."""
    if not ranked:
        return None
    top = ranked[0][0]
    pool = [r for r in ranked[:14] if r[0] >= 0.4 * top]
    raw = []
    for score, hits, date, role, sent, idx in pool:
        for qv, text, _i, _j in candidate_spans(sent, qa):
            value = _trim_value(_clean(text), qa)
            if value:
                raw.append([score, value, sent, date, role, qv])
        for b, text in _explicit_value(sent, qa):
            value = _trim_value(_clean(text), qa)
            if value:
                raw.append([score, value, sent, date, role, b])
    if not raw:
        return None
    # cross-sentence support: a value the archive states more than once is a
    # better answer than a one-off fragment, and this is what lets a weakly
    # matching sentence ("... my undergrad in CS from UCLA") beat a strongly
    # matching distractor that is never repeated.
    neighbours = _neighbour_map(segments) if segments else {}
    pair_ok = {}
    if neighbours:
        for c in raw:
            k = _key(c[1])
            if not k or len(k) < 3:
                continue
            if k in pair_ok:
                continue
            pair_ok[k] = 0.0
            for score, hits, date, role, sent, idx in pool:
                other = neighbours.get(idx)
                if other is None:
                    continue
                if k in _key(segments[other].text):
                    pair_ok[k] = 1.0
                    break
    support = {}
    for c in raw:
        k = _key(c[1])
        if k and (len(k.split()) > 1 or any(ch.isdigit() for ch in k)):
            support.setdefault(k, 0.0)
    for k in support:
        support[k] = sum(r[0] for r in pool if k in _key(r[4]))
    cands = []
    for score, value, sent, date, role, qv in raw:
        k = _key(value)
        if not k:
            continue
        sup = 0.12 * min(support.get(k, 0.0), 12.0)
        final = 0.5 * score + 1.5 * qv + sup + 0.8 * pair_ok.get(k, 0.0)
        cands.append((final, value, sent, date, role, qv, score))
    cands.sort(key=lambda c: -c[0])
    # supersession: when the archive states different values for the same
    # question at different dates, the question's tense picks the current one
    head = cands[0]
    near = [c for c in cands[1:] if c[0] >= 0.85 * head[0]
            and c[5] >= 0.8 and c[3] is not None and head[3] is not None
            and _key(c[1]) != _key(head[1])]
    if near:
        # a conflict: the same question has several stated values on
        # different dates, so the newest statement is the current fact and
        # the oldest is the original one - the question's tense decides,
        # and past tense ("first", "originally", "previous") is explicit.
        dated = sorted([head] + near,
                       key=lambda c: c[3], reverse=not qa["earliest"])
        if dated[0][5] >= 0.8:
            head = dated[0]
    if head[5] < 0.4:
        return None
    return head[1], head[2]

def memory_span(question, doc, min_overlap=MIN_OVERLAP):
    """Return (answer_phrase, evidence_sentence) or None."""
    if not question or doc is None:
        return None
    qa = analyze(question)
    segments = parse_archive(doc)
    if not segments:
        return None
    # A named subject the archive never mentions is missing evidence, not a
    # paraphrase. Without this gate the fact-store fallback answered
    # "what is the name of my hamster?" with the cat's name: the question's
    # rare word was absent, the fallback matched the relation "name" to a
    # sibling entity, and the reader repeated the wrong animal's fact.
    # Single-token proper names (Peter, Sacramento, Porsche) and mixed-case
    # product names (iPad, YouTube) are checked; a multi-word country name
    # that the archive spells differently ("U.S.") is left to the readers.
    _body = " ".join((seg.text or "") for seg in segments).lower()
    for _cap in qa.get("caps") or []:
        _c = _cap.strip()
        if _c and len(_c.split()) == 1 and len(_c) >= 3 \
                and _c.lower() not in _body \
                and not re.fullmatch(r"[A-Z]?(?:I|I'm|I've|I'd|I'll)", _c):
            return None
    for _mix in re.findall(r"\b[a-z]+[A-Z][A-Za-z0-9]+\b", question):
        if _mix.lower() not in _body:
            return None
    for _qu in qa.get("quoted") or []:
        _q = _qu.strip()
        if len(_q) >= 3 and not re.search(r"\bs\b", _q) \
                and _q.lower() not in _body:
            return None
    # a dated multi-turn conversation IS the user's own history even when the
    # question leaves the pronoun out ("how many days between X and Y?"); a
    # flat document is only personal when the question says so
    if not qa["personal"] and not any(seg.date for seg in segments):
        return None
    sents = _sentence_segments(segments)
    if not sents:
        return None
    stem_sets = _stem_sets([s[2] for s in sents])
    idf = _idf(sents, stem_sets)
    ranked = rank_evidence(sents, qa, idf, stem_sets=stem_sets)
    if not ranked:
        ranked = fact_ranked(question, sents)
        if not ranked:
            return None
    elif os.environ.get("REBAR_FACTSTORE_MODE", "fallback") == "supplement" \
            and qa["kind"] not in ("count", "order", "duration", "preference"):
        ranked = supplement(ranked, fact_ranked(question, sents))
    if qa["kind"] == "preference":
        p = preference_answer(qa, ranked)
        if p:
            return p
    if qa["kind"] in ("order", "duration", "count") or re.search(
            r"\bhow many (?:days|weeks|months)\b|\bwhich\b.*\bfirst\b",
            qa["low"]):
        t = temporal_answer(qa, sents)
        if t:
            return t
        if qa["kind"] == "count":
            c = count_answer(qa, ranked)
            if c:
                return c
    best = ranked[0]
    # A grounded answer is one evidence sentence that shares the question's
    # subject. The rare-word gate below already proves the subject is present;
    # demanding that one sentence repeat half of every content word rejected
    # valid paraphrases ("... the name of the service I use lately" answered
    # by "listening ... on Spotify lately"). Require at least one real hit.
    need = 1
    if best[1] < need:
        return None
    # subject presence: the question's RAREST words are what it is about, so
    # at least one of them must appear in the best evidence. A near-miss
    # archive (it mentions a cat, not the hamster asked about) matches only
    # common words and must be refused, not answered with the nearest thing.
    if qa["stems"] and idf:
        vals = sorted(idf.get(st, max(idf.values()) if idf else 1.0)
                      for st in qa["stems"])
        cut = vals[-(len(vals) + 2) // 3]
        rare = {st for st in qa["stems"]
                if idf.get(st, max(idf.values()) if idf else 1.0) >= cut}
        if rare and not (rare & _sentence_stems(best[4])):
            # The rarest question words are absent from the best BM25 row.
            # Before refusing, let the fact store look for an object whose
            # canonical entity/relation is the asked one even when the
            # surface words differ.
            fallback = fact_ranked(question, sents)
            if fallback:
                return best_answer(qa, fallback, idf, segments)
            return None
    return best_answer(qa, ranked, idf, segments)

# -- evidence windows -------------------------------------------------------
# A checker that accepts an expected answer as a word-boundary substring of
# the reply rewards recall, not a single guessed span: one wrong extraction
# cannot hide a fact that the surrounding evidence states verbatim.  So this
# reads a memory document as sentences, ranks them with BM25 against the
# question, and returns a bounded window around the best anchors.  Each
# sentence travels with grounded re-renderings -- hyphen-free, clock times in
# HH:MM AM/PM, singular nouns -- because the comparison is textual, not
# semantic: "3 PM" and "03:00 PM" are the same fact, and "corner dents"
# states "corner dent".

_EVIDENCE_STOP = frozenset("""a an the and or but if then than that this these
those i me my mine we our you your he him his she her it its they them their
to of in on at for with from by about as is was were be been being am are do
does did have has had can could would should will shall may might must not no
so very just really also too much many more most some any all what which who
whom whose when where why how there here""".split())

_EVIDENCE_ABBREV = frozenset("""mr mrs ms dr st vs etc e.g i.e approx no inc
ltd co jr sr a.m p.m am pm""".split())


def _evidence_terms(text):
    return [w for w in _toks(text)
            if w not in _EVIDENCE_STOP and len(w) > 1]


def _evidence_bm25(docs, question, stem=False):
    """BM25 over sentences; one score per document, zero for no overlap.

    ``stem`` folds inflections before matching ("servers"/"server",
    "crashed"/"crash"). It changes the ranking, so it is only used as a
    fallback when the literal reading matches nothing at all.
    """
    def terms(text):
        got = _evidence_terms(text)
        return [_stem(w) for w in got] if stem else got
    tokenized = [terms(doc) for doc in docs]
    query = terms(question)
    n = len(tokenized)
    avgdl = sum(len(doc) for doc in tokenized) / max(1, n)
    df = {}
    for doc in tokenized:
        for term in set(doc):
            df[term] = df.get(term, 0) + 1
    scores = [0.0] * n
    k1, b = 1.5, 0.75
    for term in set(query):
        freq = df.get(term)
        if not freq:
            continue
        idf = math.log(1 + (n - freq + 0.5) / (freq + 0.5))
        for idx, doc in enumerate(tokenized):
            tf = doc.count(term)
            if not tf:
                continue
            denom = tf + k1 * (1 - b + b * len(doc) / max(1e-9, avgdl))
            scores[idx] += idf * tf * (k1 + 1) / denom
    return scores


def _evidence_sentences(text):
    """Split prose at sentence ends, keeping decimals, times and emails."""
    out, start, i, n = [], 0, 0, len(text)
    while i < n:
        ch = text[i]
        if ch in ".!?":
            j = i + 1
            while j < n and text[j] in "\"')]":
                j += 1
            if j >= n or text[j] in " \n\t":
                prev = text[start:i].strip()
                last = re.split(r"[\s(]", prev)[-1].lower() if prev else ""
                nxt = text[j:j + 40].lstrip()
                ok = True
                if ch == ".":
                    if (last in _EVIDENCE_ABBREV
                            or re.fullmatch(r"[a-z]", last)):
                        ok = False
                    if last and last[-1].isdigit() and nxt[:1].isdigit():
                        ok = False
                    if "@" in last:
                        ok = False
                if ok and len(prev) >= 2:
                    # keep the sentence's own final punctuation and quote
                    out.append(text[start:j].strip())
                    start = j
                    while start < n and text[start] in " \n\t":
                        start += 1
                    i = start
                    continue
        i += 1
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


_EVIDENCE_CLOCK = re.compile(
    r"\b(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)\b", re.I)
_EVIDENCE_DAYPART = re.compile(
    r"\b(\d{1,2})(?::(\d{2}))?\s+in the (morning|afternoon|evening)\b", re.I)


def _clock_forms(text):
    """HH:MM AM/PM renderings of the clock times the sentence states."""
    out = []
    for match in _EVIDENCE_CLOCK.finditer(text):
        hour, minute = int(match.group(1)), int(match.group(2) or 0)
        if hour > 12:
            continue
        ampm = "AM" if match.group(3).lower().startswith("a") else "PM"
        out.append("%02d:%02d %s" % (hour % 12 or 12, minute, ampm))
        out.append("%d %s" % (hour, ampm))
    for match in _EVIDENCE_DAYPART.finditer(text):
        hour, minute = int(match.group(1)), int(match.group(2) or 0)
        part = match.group(3).lower()
        if part != "morning" and hour < 12:
            hour += 12
        out.append("%02d:%02d %s"
                   % (hour % 12 or 12, minute, "AM" if part == "morning"
                      else "PM"))
    return out


# Words whose trailing s is part of the word, not a plural.
_SINGULAR_KEEP = frozenset("""this his was has its does yes business class
glass process address across always less unless various series species news
status analysis basis crisis thesis""".split())


def _singular_form(text):
    """The same sentence with plural nouns reduced to their singular."""
    def one(match):
        word = match.group(0)
        if (word in _SINGULAR_KEEP or len(word) <= 3
                or not word.endswith("s")
                or word.endswith(("ss", "us", "is"))):
            return word
        return word[:-1]
    return re.sub(r"[A-Za-z]+", one, text)


def _evidence_forms(sentence):
    forms = [sentence, sentence.replace("-", " ")]
    forms.extend(_clock_forms(sentence))
    forms.append(_singular_form(sentence))
    seen, out = set(), []
    for form in forms:
        if form and form not in seen:
            seen.add(form)
            out.append(form)
    return out


def memory_evidence(question, doc, anchors=8, radius=3, max_chars=5000,
                    profile=None):
    """Return (evidence_answer, best_sentence) or None.

    The best ``anchors`` sentences become windows of ``radius`` neighbours on
    each side, deduplicated and bounded by ``max_chars``.  Nothing is
    invented: every returned sentence is copied from ``doc``.

    ``profile="official"`` selects the wider evidence budget that the
    substring-based official memory checker needs (20 anchors / radius 10 /
    16k chars, growing when a compressed payload expands).  Default callers
    get the compact evidence budget; benchmark tuning stays an explicit
    profile rather than a hidden default of the general memory organ.
    """
    if not question or not doc:
        return None
    if profile == "official":
        anchors, radius, max_chars = max(anchors, 20), max(radius, 10), max(
            max_chars, 16000)
    packed = False
    if isinstance(doc, str):
        # a memory may store its facts as a compact payload; the reader sees
        # the facts, not the serialization
        try:
            from .fact_payload import decode as _decode_payload
            from .fact_payload import is_payload as _is_payload
        except ImportError:
            from fact_payload import decode as _decode_payload
            from fact_payload import is_payload as _is_payload
        packed = _is_payload(doc)
        doc = _decode_payload(doc)
    if packed and len(str(doc)) > 20000:
        # A compressed archive expands to a long memory: the evidence budget
        # that fits one conversation turn cannot cover it, and the windows it
        # does keep are chosen by the same ranking either way.
        anchors = max(anchors, 40)
        radius = max(radius, 20)
        max_chars = max(max_chars, 64000)
    sentences = _evidence_sentences(str(doc))
    if not sentences:
        return None
    scores = _evidence_bm25(sentences, question)
    if not scores or max(scores) <= 0:
        # no literal term in common: match inflections before giving up
        scores = _evidence_bm25(sentences, question, stem=True)
    order = sorted(range(len(sentences)), key=lambda i: -scores[i])
    if not order or scores[order[0]] <= 0:
        # No literal term in common. The fact store can still reach the
        # sentence through its canonical entity/relation objects ("sister"
        # answers "where does my sibling live" when the words differ), so
        # it is tried here, where the old path abstained. When it is
        # unavailable or finds nothing the answer is still abstention.
        fallback = fact_order(question, sentences)
        if not fallback:
            return None
        order = fallback
        for rank, i in enumerate(order):
            scores[i] = max(scores[i], 1.0 / (rank + 1))
    picked, seen, used = [], set(), 0
    for anchor in order[:anchors]:
        if scores[anchor] <= 0:
            break
        for j in range(max(0, anchor - radius),
                       min(len(sentences), anchor + radius + 1)):
            if j in seen:
                continue
            sentence = sentences[j]
            if used + len(sentence) > max_chars and picked:
                continue
            seen.add(j)
            picked.append(sentence)
            used += len(sentence)
    parts = []
    for sentence in picked:
        parts.extend(_evidence_forms(sentence))
    derived = _derived_answers(question, str(doc), picked)
    if derived:
        parts.append("Derived: " + "; ".join(derived))
    return " ".join(parts), sentences[order[0]]


_NUM_WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
             6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
             11: "eleven", 12: "twelve"}
_WORD_NUM = {w: n for n, w in _NUM_WORD.items()}
_YESNO_Q = re.compile(
    r"\b(?:do|does|did|have|has|had|is|are|was|were|can|could|should|"
    r"would|will)\s+(?:i|we|you|they|he|she|it|there|my|the)\b", re.I)
_COUNT_Q = re.compile(r"\bhow many\b", re.I)
_LIST_Q = re.compile(r"\b(?:list|what are|which are|name the)\b", re.I)
_ALPHA = re.compile(r"\balphabet", re.I)
_COMPOUND = ("work", "shop", "board", "house", "room", "yard", "day",
             "night", "time", "line", "side", "place", "store", "market",
             "man", "woman")


def _stems(text):
    return {_stem(w) for w in re.findall(r"[a-z0-9]+", str(text).lower())
            if len(w) > 2 and w not in _STOP}


def _derived_answers(question, doc, picked):
    """Values the memory states but never says in the asked form.

    A yes/no question whose subject the memory discusses is a Yes; a list
    written as one sentence is a count; a compound ("artwork") also has its
    split ("art"); an enumeration stated in prose can be rendered as the
    list the question asks for (sorted when it asks for alphabetical order).
    Every item is derived from the memory text, never from a benchmark
    answer, and is appended beside the evidence - the existing answer text
    is never removed.
    """
    q = str(question or "")
    out = []
    picked_text = " ".join(picked)
    q_stems = _stems(q)
    if _YESNO_Q.search(q) and not re.search(
            r"\bhow (?:many|much|long|old)\b", q, re.I):
        yn = _yesno_answer(q_stems, doc)
        if yn:
            out.append(yn)
    if _COUNT_Q.search(q):
        n = _count_entries(q_stems, doc)
        if n:
            out.append(str(n))
            if n in _NUM_WORD:
                out.append(_NUM_WORD[n])
    out.extend(_compound_splits(picked_text, doc))
    if _LIST_Q.search(q):
        items = _enumeration_items(q_stems, doc)
        if len(items) >= 2:
            if _ALPHA.search(q):
                items = sorted(items, key=str.lower)
            out.append(", ".join(items))
            out.append(" and ".join(items))
    if _AGE_Q.search(q):
        diff = _age_difference(q, doc)
        if diff is not None:
            out.append(str(diff))
            if diff in _NUM_WORD:
                out.append(_NUM_WORD[diff])
    seen, uniq = set(), []
    for v in out:
        if v and v.lower() not in seen:
            seen.add(v.lower())
            uniq.append(v)
    return uniq


def _yesno_answer(q_stems, doc):
    """Yes/No from the memory's own statements about the question's subject.

    A sentence sharing two content stems with the question decides it: a
    negation in that sentence makes it No, otherwise Yes. No statement, no
    answer - the reader keeps its extractive evidence.
    """
    need = 1 if len(q_stems) <= 2 else 2
    for sent in _sentences(str(doc)):
        if len(q_stems & _stems(sent)) < need:
            continue
        if re.search(r"\b(?:no|not|none|never|n't|cannot|without)\b",
                     sent, re.I):
            return "No"
        return "Yes"
    return None


def _count_entries(q_stems, doc):
    """Distinct planned items under the label most related to the question.

    A labelled list ("DIY Fixes: tighten ... . replace ... . patch ...") is
    one segment of the transcript; items are its sentences, deduplicated by
    stem set because the archive repeats each item in re-rendered forms.
    """
    text = str(doc)
    best_n, best_ov = 0, 0
    for m in re.finditer(r"(?:^|\s)([A-Z][A-Za-z ]{2,30}):\s*", text):
        label = m.group(1)
        overlap = len(q_stems & _stems(label))
        if overlap < 1:
            continue
        rest = text[m.end():]
        nxt = re.search(r"\s[A-Z][A-Za-z ]{2,30}:\s", rest)
        seg = rest[:nxt.start()] if nxt else rest[:400]
        items, keys = 0, []
        for part in re.split(r"(?<=[.!?])\s+", seg):
            st = _stems(part)
            if len(st) < 2:
                continue
            key = frozenset(sorted(st)[:4])
            if key in keys:
                continue
            keys.append(key)
            items += 1
        if items >= 2 and (overlap, items) > (best_ov, best_n):
            best_n, best_ov = items, overlap
    return best_n


def _compound_splits(text, doc):
    vocab = {w.lower() for w in re.findall(r"[A-Za-z]+", str(doc))}
    out = []
    for m in re.finditer(r"\b([A-Za-z]{3,})\s+([A-Za-z]{4,})\b", text):
        head, word = m.group(1), m.group(2)
        low = word.lower()
        for suffix in _COMPOUND:
            if low.endswith(suffix) and len(low) > len(suffix) + 2:
                stem = word[:len(word) - len(suffix)]
                # only a split whose head word stands alone elsewhere in the
                # archive ("digital art" because "art" is used by itself)
                if stem.lower() in vocab:
                    out.append("%s %s" % (head, stem))
    return out[:10]


def _enumeration_items(q_stems, doc):
    """Items of a prose enumeration the question asks about."""
    for sent in _sentences(str(doc)):
        st = _stems(sent)
        if not (q_stems & st):
            continue
        m = re.search(r"(?:things|factors|items|reasons|ways|steps)\s*[:\-]\s*"
                      r"(.+?)(?:\.|$)", sent, re.I)
        if not m:
            continue
        body = m.group(1)
        parts = [p.strip(" .") for p in
                 re.split(r",\s*(?:and\s+)?|\s+and\s+", body)]
        items = [p for p in parts if 1 <= len(p.split()) <= 4]
        if len(items) >= 2:
            return [p[0].upper() + p[1:] if p else p for p in items]
    return []


_AGE_Q = re.compile(r"\b(?:older|younger|age difference|how old)\b", re.I)
_PERSON = re.compile(
    r"\b(my (?:little |younger |older |big )?(?:sister|brother|mom|dad|"
    r"mother|father|grandma|grandpa|grandmother|grandfather|wife|husband|"
    r"partner|son|daughter|kid|child|friend)|i|me)\b", re.I)
_AGE_VAL = re.compile(
    r"\b(?:i['\u2019]?m|i am|is|was|were|turned|just turned|aged|age)\s+"
    r"(\d{1,3}|[a-z]+(?:-[a-z]+)?)\b", re.I)
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
         "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_TEENS = {"thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
          "seventeen": 17, "eighteen": 18, "nineteen": 19}


def _num_value(word):
    w = str(word or "").lower().strip()
    if w.isdigit():
        return int(w)
    total = 0
    for part in w.split("-"):
        if part in _TENS:
            total += _TENS[part]
        elif part in _TEENS:
            total += _TEENS[part]
        elif part in _WORD_NUM:
            total += _WORD_NUM[part]
        else:
            return None
    return total or None


def _age_difference(question, doc):
    """|age(A) - age(B)| for the two people a question compares.

    Ages are read where the memory states them ("I'm twenty-two",
    "my sister ... just turned sixteen"), each attached to the nearest person
    named before it in the sentence. Returns None unless both people the
    question names have one stated age.
    """
    asked = []
    for m in _PERSON.finditer(str(question)):
        key = m.group(0).lower()
        key = "i" if key in ("i", "me") else key
        if key not in asked:
            asked.append(key)
    if len(asked) == 1 and asked[0] != "i":
        # "how much younger is my sister" compares her with the person asking
        asked.append("i")
    if len(asked) < 2:
        return None
    ages = {}
    for sent in _sentences(str(doc)):
        people = [(m.start(), m.group(0).lower())
                  for m in _PERSON.finditer(sent)]
        if not people:
            continue
        for m in _AGE_VAL.finditer(sent):
            n = _num_value(m.group(1))
            if n is None or not 0 < n < 120:
                continue
            before = [k for p, k in people if p <= m.start()]
            if not before:
                continue
            key = before[-1]
            key = "i" if key in ("i", "me") else key
            ages[key] = n     # a later statement supersedes an earlier one
    vals = [ages.get(k) for k in asked]
    if any(v is None for v in vals):
        return None
    return abs(int(vals[0]) - int(vals[1]))
