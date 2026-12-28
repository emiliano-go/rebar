"""Whole-archive event inventory and typed aggregation for memory QA.

A multi-session question is answered by a computation over every dated
statement in the archive, not by one retrieved sentence.  This organ builds
that inventory once from the archive text:

* ``turns_from_doc`` parses the full document into dated turns (the archive
  the memory reader already holds), so a computation is not bounded by the
  retrieval window;
* ``extract_events`` reads verb-object events from the user's own clauses
  (``I got a new silver necklace`` -> verb ``got``, object ``new silver
  necklace``), with a closed-class English action lexicon for verb
  paraphrases and restatement clustering by object stems;
* ``count_events`` counts distinct event/object clusters for a count
  question, preferring an explicitly stated total when one exists;
* ``aggregate_for_doc`` runs the typed arithmetic (sum/diff/avg/min/max)
  over the full archive and falls back to the event count.

Nothing here reads a question id, a gold answer or a corpus table.
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

import os
import re

try:
    from . import consumer_aggregate as A
    from . import event_ledger as EL
    from .consumer_text import token_stem
    from .memory_evidence import parse_archive, _text
except ImportError:  # flat import path (script/test)
    import consumer_aggregate as A
    import event_ledger as EL
    from consumer_text import token_stem
    from memory_evidence import parse_archive, _text

#: Closed-class English action verbs, grouped by the general action they
#: name.  A question's stem can match any member of its group; this is how a
#: "bought" statement answers a "purchased/acquired" question.
ACTION_GROUPS = (
    ("acquire", "got get bought buy purchased purchase received receive "
                "inherited inherit acquired acquire ordered order collected "
                "collect found made obtain obtained scored won"),
    ("attend", "attended attend went go been visited visit joined join"),
    ("visit", "visited visit went go been saw see"),
    ("watch", "watched watch saw see finished finish completed complete "
              "started start"),
    ("read", "read finished finish completed complete started start"),
    ("cook", "cooked cook made make baked bake prepared prepare tried try "
             "ate eat ordered order"),
    ("travel", "traveled travelled travel visited visit went go took take "
               "drove drive flew fly stayed stay hiked hike walked walk "
               "camped camp"),
    ("work", "worked work led lead managed manage built build created "
             "create made make completed complete finished finish"),
    ("fix", "fixed fix repaired repair serviced service replaced replace "
            "assembled assemble sold sell mended mend"),
    ("play", "played play did do"),
    ("use", "used use tried try"),
    ("ride", "rode ride ridden rode"),
    ("spend", "spent spend paid pay cost"),
    ("take", "took take spent spend"),
    ("write", "wrote write written wrote completed complete finished "
              "finish"),
    ("lead", "led lead managed manage ran run"),
    ("bake", "baked bake made make cooked cook"),
    ("buy", "bought buy purchased purchase got get ordered order"),
)

_GROUP_BY_STEM = {}
for _name, _words in ACTION_GROUPS:
    _stems = {token_stem(w) for w in _words.split()}
    for _st in _stems:
        _GROUP_BY_STEM.setdefault(_st, set()).update(_stems)
        _GROUP_BY_STEM[_st].add(_st)

_SKIP_VERBS = set(
    "think thought guess mean wonder know remember hope want wanted need "
    "needed would could should can will just also really actually recently "
    "finally then still already usually probably maybe have had has was "
    "were am is are be been being do did does don't didn't not never seem "
    "seems seemed feel feels felt look looks looked like love hate prefer "
    "enjoy try trying plan planning going get back".split())

_ADV = (r"(?:also|just|recently|actually|finally|already|now|currently|still|"
        r"even|only|once|twice|often|never|usually|really|totally|absolutely|"
        r"then|last|first|again|recently|somehow|definitely|probably|maybe)")
_FIRST_VERB = re.compile(
    r"\bi(?:'ve|'m|'d|'ll|\s+have|\s+had|\s+was|\s+am)?"
    r"(?:\s+" + _ADV + r")*\s+([a-z]+)\b", re.I)

_OBJ_CUT = re.compile(
    r"\s+(?:on|in|at|from|for|with|about|of|and|but|because|when|while|"
    r"during|last|this|next|yesterday|today|tomorrow|after|before|since|"
    r"which|that|who|where|to|by)\b.*$", re.I)
_LEAD_OBJ = re.compile(
    r"^(?:to|a|an|the|my|your|our|his|her|their|some|any|another|this|that|"
    r"these|those|up|out|back|over|around|through|down|into|it|them|new|old|"
    r"favorite|favourite|favourite)\s+", re.I)


def turns_from_doc(doc):
    """The full archive document as dated turn records."""
    if doc is None:
        return []
    if isinstance(doc, (bytes, bytearray)):
        try:
            doc = doc.decode("latin-1")
        except Exception:
            _fell_back()
            return []
    try:
        segs = parse_archive(doc)
    except Exception:
        _fell_back()
        return []
    turns = []
    for i, seg in enumerate(segs):
        role = str(getattr(seg, "role", "") or "").lower()
        speaker = "assistant" if role.startswith("a") else (
            "user" if role.startswith("u") else role)
        date = getattr(seg, "date", None)
        if isinstance(date, (tuple, list)) and len(date) > 3:
            date = tuple(date[:3])
        turns.append({
            "rank": i, "file": "s%03d" % int(getattr(seg, "si", 0) or 0),
            "session": "s%03d" % int(getattr(seg, "si", 0) or 0),
            "speaker": speaker, "date": date,
            "text": str(getattr(seg, "text", "") or ""),
        })
    return turns


def _object_phrase(text):
    s = " ".join(str(text or "").split()).strip(" .,;:!?\"'()")
    prev = None
    while prev != s:
        prev = s
        s = _LEAD_OBJ.sub("", s)
    s = _OBJ_CUT.sub("", s).strip(" .,;:!?\"'()")
    if not s or len(s) > 80 or len(s.split()) > 12:
        return ""
    return s


def _action_stems(q):
    words = re.findall(r"[a-z]+", str(q or "").lower())
    out = set()
    for w in words:
        st = token_stem(w)
        if st in _GROUP_BY_STEM:
            out.add(st)
    return out


def _question_noun_stems(q):
    noun = A._counted_noun(q) or A._head_phrase(q) or ""
    return A._stem_variants(noun) if noun else set()


def extract_events(turns, q=""):
    """Verb-object event records from user clauses, restatements merged.

    Returns dicts with verb, object, stems, date, session, sentence.  A
    restatement of the same object with the same verb group on the same day
    is one event; two different objects are two.
    """
    events = []
    for t in turns or []:
        if (t.get("speaker") or "") not in ("user", ""):
            continue
        for sent in A._sentences(t.get("text") or ""):
            for m in _FIRST_VERB.finditer(sent):
                verb = m.group(1).lower()
                if verb in _SKIP_VERBS or len(verb) < 2:
                    continue
                st = token_stem(verb)
                if st not in _GROUP_BY_STEM:
                    continue
                obj = _object_phrase(sent[m.end():])
                if not obj:
                    continue
                ost = A._stems(obj)
                if not ost:
                    continue
                day = t.get("date")
                merged = False
                for e in events:
                    if e["date"] != day:
                        continue
                    if not (st in e["verb_stems"] or
                            e["verb_stems"] & _GROUP_BY_STEM.get(st, {st})):
                        continue
                    if len(ost & e["stems"]) / float(max(1, len(ost | e["stems"]))) >= 0.5:
                        e["stems"] |= ost
                        e["count"] += 1
                        merged = True
                        break
                if not merged:
                    events.append({"verb": verb, "verb_stems": set(
                        _GROUP_BY_STEM.get(st, {st})) | {st},
                        "object": obj, "stems": ost, "date": day,
                        "session": t.get("session"), "sentence": sent,
                        "count": 1})
    return events


def count_events(q, turns):
    """Distinct event/object clusters for a count question, or None."""
    noun = A._counted_noun(q) or ""
    if not noun:
        return None
    nst = A._stem_variants(noun)
    acts = _action_stems(q)
    events = extract_events(turns, q)
    clusters = []
    for e in events:
        rel = bool(e["stems"] & nst) or (
            bool(acts) and bool(e["verb_stems"] & acts))
        if not rel:
            continue
        # When the question names a concrete category and the event does
        # not mention it, require an action match; a generic action match
        # alone is too loose unless the object shares a question word.
        if nst and not (e["stems"] & nst) and not (
                acts and (e["verb_stems"] & acts)):
            continue
        merged = False
        for c in clusters:
            if len(e["stems"] & c["stems"]) / float(
                    max(1, len(e["stems"] | c["stems"]))) >= 0.5:
                c["stems"] |= e["stems"]
                merged = True
                break
        if not merged:
            clusters.append({"stems": set(e["stems"])})
    if not clusters:
        return None
    return str(len(clusters))


def aggregate_for_doc(q, doc, today=None):
    """Typed whole-archive answer over the document text, or None."""
    if subject_missing(q, doc):
        return None
    turns = turns_from_doc(doc)
    if not turns:
        return None
    try:
        got = A.aggregate_answer(q, turns, today=today)
    except Exception:
        _fell_back()
        got = None
    if got:
        return got
    try:
        _unit, _op, _head = A.demand(q)
    except Exception:
        _fell_back()
        _unit, _op = "", ""
    # Spans composed from two stated durations (total career minus tenure,
    # booking lead time plus time since the trip) are typed arithmetic, not
    # a sum of dates, and are only computed when the question asks for a
    # duration.
    if _unit == "duration":
        for _fn in (EL.answer_duration_difference, EL.answer_booking_advance):
            try:
                got = _fn(q, turns)
            except Exception:
                _fell_back()
                got = None
            if got:
                return got
    # A count of events answers "how many <things>", not "how many days /
    # hours / months": the unit of a span or total is duration/money, and
    # counting the archive's verbs there answers a different question.
    if A.aggregate_intent(q) and _unit == "count" and _op == "count":
        got = None
        try:
            got = count_events(q, turns)
        except Exception:
            _fell_back()
            got = None
        if got:
            return got
        # The verb-object count above is one reading. The typed ledger keeps
        # every dated event with its entity and action, so a count spread
        # over sessions (or phrased with an "or") can be computed from the
        # records when the cluster reading found nothing.
        try:
            return EL.answer_count(q, EL.build_ledger(turns))
        except Exception:
            _fell_back()
            return None
    return None


def evidence_sentence(q, doc, value=""):
    """The archive sentence that best supports a computed answer.

    The docs layer requires the cited material to mention the question's
    subject; a computed value has no retrieval span, so name the sentence
    whose words overlap the question most (preferring one that states the
    value itself).  None when no sentence is available.
    """
    turns = turns_from_doc(doc)
    if not turns:
        return ""
    terms = A._stems(q)
    val = str(value or "").strip().lower()
    best, best_score = "", -1.0
    for t in turns:
        for sent in A._sentences(t.get("text") or ""):
            st = A._stems(sent)
            score = float(len(st & terms))
            if val and val in sent.lower():
                score += 4.0
            if score > best_score:
                best, best_score = sent, score
    return best[:600]


_MONTHS = ("january", "february", "march", "april", "may", "june", "july",
           "august", "september", "october", "november", "december")
_FRAME_OBJ = frozenset("""
a an the my our your his her their its this that these those some any all
in on at for with from since last this past over during before after
up out back over around through down off
""".split())
_GENERIC_OBJ = frozenset("""
something anything stuff things one ones item items piece pieces time times
""".split())


def subject_missing(q, doc):
    """Whether a named subject/entity the question asks about is absent.

    Used before a whole-archive aggregate may answer: a computation over
    the archive must not answer a question about an entity the archive
    never mentions ("how many days before I bought my iPad..." when only
    the iPhone is in the log).  Only specific evidence of absence counts:
    a mixed-case product name, a quoted title, a calendar month, a counted
    noun's head, or the object of a "how many times did I <verb> X"
    question.  A paraphrase the archive writes with other words is not
    proof of absence, so only these concrete signals gate.
    """
    # ``doc`` may be a rust virtual document, bytes or text; _text is the
    # one decoder the memory reader uses, so the gate sees the same archive
    # text the reader reads.
    text = _text(doc)
    low = str(text or "").lower()
    if not low:
        return True
    stems = set()
    for w in re.findall(r"[a-z0-9]+", low):
        stems.add(token_stem(w))
    qq = str(q or "")
    ql = qq.lower()
    for mix in re.findall(r"\b[a-z]+[A-Z][A-Za-z0-9]+\b", qq):
        if mix.lower() not in low:
            return True
    for quo in re.findall(r"[\"\u201c]([^\"\u201d]{2,40})[\"\u201d]", qq):
        if quo.strip().lower() not in low:
            return True
    for mon in _MONTHS:
        if re.search(r"\b%s\b" % mon, ql) and mon not in low:
            return True
    noun = A._counted_noun(qq)
    if noun:
        words = noun.split()
        first = words[0].rstrip("s")
        head = words[-1].rstrip("s")
        if first not in ("time", "day", "week", "month", "year", "hour",
                         "minute", "second") and head not in (
                "time", "day", "week", "month", "year", "hour", "minute",
                "thing", "item", "piece"):
            if head not in low and token_stem(head) not in stems:
                return True
    m = re.search(
        r"\bhow many times\b.*?\b(?:did|do|does|have|had)\s+(?:i|we)\s+"
        r"([a-z]+)\s+([a-z][a-z -]{2,40}?)(?:\s+(?:in|on|at|for|with|from|"
        r"since|last|this|past|over|during|before|after)\b|[?.!]|$)",
        qq, re.I)
    if m:
        obj = [w for w in re.findall(r"[a-z]+", m.group(2).lower())
               if w not in _FRAME_OBJ]
        if obj and not all(w in _GENERIC_OBJ for w in obj):
            if any(token_stem(w) not in stems and not re.search(r"\b%s\b" % re.escape(w), low) for w in obj):
                return True
    return False
