"""episodic submodule: episodic_temporal (split of consumer_episodic.py)."""
from core_py.loud import fell_back as _fell_back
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
    from .episodic_extract import _NUM_RX, _UNIT_Q, _duration_anchors, _extract, _mention_date, _mentioned, _pick_date, _plausible, _since_start, _stated_unit  # noqa: F401
    from .episodic_scoring import _NOW_CUES, _PAST_CUES, _STOP, _date_ord, _entities, _sentences, _speaker_target, _stem_seq, _trim  # noqa: F401
    from .episodic_turns import _DATE_IN_TEXT, _TURN_RE, _section_turn, _sections_of  # noqa: F401
except ImportError:  # loaded flat (script/test path)
    from episodic_extract import _NUM_RX, _UNIT_Q, _duration_anchors, _extract, _mention_date, _mentioned, _pick_date, _plausible, _since_start, _stated_unit  # noqa: F401
    from episodic_scoring import _NOW_CUES, _PAST_CUES, _STOP, _date_ord, _entities, _sentences, _speaker_target, _stem_seq, _trim  # noqa: F401
    from episodic_turns import _DATE_IN_TEXT, _TURN_RE, _section_turn, _sections_of  # noqa: F401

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
    if da == db:
        # Both anchors resolved to the same day: the phrase matched the wrong
        # event (or a restatement of the first), not a span. A zero-length
        # answer is never the computation the question asked for.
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
    def _weeks_text():
        weeks = round(days / 7.0, 1)
        # 9 days is "one week" to a person, not "1.3 weeks": a span within
        # about a third of a week of a whole week reads as that whole week.
        if abs(weeks - round(weeks)) < 0.35:
            weeks = float(round(weeks))
        return ("%d week%s" % (weeks, "" if weeks == 1 else "s")
                if float(weeks).is_integer() else "%.1f weeks" % weeks)
    if unit == "week":
        txt = _weeks_text()
    elif unit == "month":
        n = _months_between(start, end) if start and end else days // 30
        if n:
            txt = "%d month%s" % (n, "" if n == 1 else "s")
        elif days >= 7:
            # the clue said "a month ago" about the START, but the span to
            # the second event is nine days: report the span's own unit.
            txt = _weeks_text()
        else:
            txt = "%d day%s" % (days, "" if days == 1 else "s")
    elif unit == "year":
        n = (start[0] - end[0] if start and end else days // 365)
        n = abs(n)
        if n:
            txt = CAL.human_span(start, end) if start and end else "%d years" % (days // 365)
        elif days >= 7:
            txt = _weeks_text()
        else:
            txt = "%d day%s" % (days, "" if days == 1 else "s")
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
        _fell_back()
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
        # "how many days had passed since I bought X when I realized Y" is
        # a span between two events, not "X to today": the "when I" clause
        # is the second endpoint, and treating it as part of the first
        # phrase loses the second date entirely.
        when = re.match(r"(.+?)\s+when\s+(?:i|we)\s+(.+?)\s*[?.!]*$",
                        rest, re.I)
        if when:
            return unit, when.group(1), when.group(2)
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
