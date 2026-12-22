"""The record the last turn touched, kept as structured context.

A conversation is not a list of unrelated sentences: "schedule a meeting with
Ana on Friday at 3pm" followed by "also schedule one with Bob at the same time"
is one request whose second half is defined by the first. The engine already
remembers *which* record a turn touched (the anaphor slot in the tools layer),
but a label is not a fact: "the same time" needs the time, and the time is a
field of the record, not part of its name.

This module keeps the last record's declared fields as a small, bounded
referent and expands the explicit references that point back at it:

    at the same time      -> at 15:00
    on the same day       -> on 2026-12-18
    with the same person  -> with Ana
    at the same place     -> in room B12

Only explicit reference phrases are expanded, and only when the referent
actually holds the field. Nothing is inferred: a reference with no value
behind it is left in the text for the ordinary pipeline to refuse or ask
about, which is what keeps this from turning "same" into a guess.

The referent is session state on the controller, like the pending gate, so it
survives a turn and is replaced by the next record a turn touches. It holds
declared record fields only - never the whole store, never another user's
rows - and is capped so a pathological record cannot grow it without bound.
"""
import re

from core_py.shared import (CREATE_VERBS, DELETE_VERBS, EDIT_VERBS,
                            QUERY_VERBS, _verb_hit)
from core_py.session_referents import (MAX_BASH_CHARS, MAX_SEARCH_RESULTS,
                                      MAX_SPAN_CHARS, Resolution,
                                      SessionReferents, format_trace,
                                      journal_path, last_resolution,
                                      session_table, take_offer)

#: A reference is expanded only inside a request. "Is it the same time in
#: Tokyo?" mentions the same words and asks about a clock, not about the last
#: record: rewriting it would answer a question nobody asked.
_REQUEST_VERBS = CREATE_VERBS + EDIT_VERBS + DELETE_VERBS + QUERY_VERBS

#: The most fields and the longest value a referent keeps. A record is a row
#: of declared fields; anything past this is not context a later sentence can
#: use, and keeping it would only make the referent a second copy of the store.
MAX_FIELDS = 24
MAX_VALUE_CHARS = 160

_TIME_REF = re.compile(r"\b(?:at\s+)?(?:the\s+)?same\s+time\b", re.I)
_DATE_REF = re.compile(r"\b(?:on\s+)?(?:the\s+)?same\s+(?:day|date)\b", re.I)
_PERSON_REF = re.compile(r"\b(?:with\s+)?(?:the\s+)?same\s+(?:person|contact|"
                         r"someone)\b", re.I)
_PLACE_REF = re.compile(r"\b(?:in\s+|at\s+)?(?:the\s+)?same\s+(?:place|room|"
                        r"location)\b", re.I)
_HER_HIM = re.compile(r"\bwith\s+(?:her|him)\b", re.I)

#: Words that already place a sentence on a day. "at the same time" carries
#: the time only when the sentence names a day of its own; otherwise the
#: referent's day is the only day that instant can mean, and a bare time is
#: not a scheduling request at all (it is refused for the missing date).
_DAY_EXPR = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b|"
    r"\b(?:today|tomorrow|yesterday|tonight|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"next\s+\w+|this\s+\w+|in\s+\d+\s+(?:day|week|month)s?)\b", re.I)


def _clean(value):
    """A field value as a short string, or None when it carries nothing."""
    if value is None or isinstance(value, (dict, list, bool)):
        return None
    text = str(value).strip()
    if not text:
        return None
    return text[:MAX_VALUE_CHARS]


def from_result(result):
    """The referent a turn's result leaves behind, or None.

    A result that carries no record (a question, a refusal, a small talk
    reply) leaves the previous referent in place: "move it to Monday" after
    an edit is still about the thing the edit named, and a lookup that
    answered nothing must not erase what the person was talking about.
    """
    if not isinstance(result, dict):
        return None
    tool = result.get("tool")
    record = result.get("record")
    if not isinstance(record, dict):
        record = next((row for row in (result.get("records") or [])
                       if isinstance(row, dict) and row.get("id")), None)
    if not isinstance(record, dict) and isinstance(result.get("changes"),
                                                     dict):
        # A write waiting at the confirm gate has no saved row yet, but the
        # person has already said what it is about: "add a note with Ana"
        # then "another one with the same person" refers to Ana even while
        # the first note is still a question. The id says it is not a record
        # in the store, so nothing downstream can treat it as one.
        record = dict(result["changes"])
        record.setdefault("id", "pending")
    if not tool or not isinstance(record, dict) or not record.get("id"):
        return None
    fields = {}
    for key, value in record.items():
        if str(key).startswith("_"):
            continue
        cleaned = _clean(value)
        if cleaned is not None:
            fields[str(key)] = cleaned
        if len(fields) >= MAX_FIELDS:
            break
    label = (record.get("item") or record.get("title")
             or record.get("who") or record.get("id"))
    return {"tool": str(tool), "id": record.get("id"), "label": str(label),
            "fields": fields}


def remember(ctl, result):
    """Keep the record a turn touched and the session referents it left."""
    ref = from_result(result)
    if ref is not None:
        ctl._last_referent = ref
    table = session_table(ctl)
    table.observe(result)
    _ensure_advice(table, result)
    try:
        # Hold the object, not its id: a freed dict's id can be reused by the
        # next result, which would make the late observation look duplicate.
        ctl._referent_observed_result = result
    except AttributeError:
        pass
    table.tick()
    return ref


def observe(ctl, result):
    """Record a result produced after the turn's first bookkeeping pass.

    A turn is remembered when the pipeline returns, but the turn is not over
    then: the auto-web fallback, the CQ fallback and the definition rescue run
    after it and can replace the result. Their output is what the person
    actually saw, so it is what the next sentence must be able to point at.
    This observes it without counting a second turn.
    """
    table = session_table(ctl)
    if getattr(ctl, "_referent_observed_result", None) is result:
        return table
    table.observe(result)
    _ensure_advice(table, result)
    try:
        ctl._referent_observed_result = result
    except AttributeError:
        pass
    return table


def _ensure_advice(table, result):
    """Give a dead-end refusal a next step, so it is not a dead end.

    A ``no_tool`` abstain means nothing understood the sentence. The honest
    reply says what the person can do next, drawn from what the session
    actually holds (a search list, earlier content) rather than a generic
    apology. A result that already carries an offer keeps it.
    """
    if not isinstance(result, dict):
        return None
    if result.get("status") != "abstain" or result.get("reason") != "no_tool":
        return None
    if any(result.get(key) for key in ("advice", "offer", "offers",
                                      "options", "question", "suggestion")):
        return None
    if table.last_search_results:
        advice = ("I can summarize one of the last search results "
                  "(#1..#%d) - which one?" % len(table.last_search_results))
    elif table.last_content:
        advice = ("I can summarize or quote the last content - say what "
                  "you need from it.")
    else:
        ask = str(result.get("ask") or "").strip()
        if ask.endswith("?") or re.match(
                r"^(?:who|what|when|where|which|why|how)\b", ask, re.I):
            advice = "I can search the web for it - want me to?"
        else:
            advice = ("Name the file, tool or record you mean and I'll try "
                      "again.")
    result["advice"] = advice
    return advice


def current(ctl):
    ref = getattr(ctl, "_last_referent", None)
    return ref if isinstance(ref, dict) else None


def _sub_once(pattern, text, value, prefix):
    """Replace one reference phrase with the value it points at."""
    if not value:
        return text, None
    m = pattern.search(text)
    if not m:
        return text, None
    # Keep the sentence's own preposition when the reference already carries
    # one ("at the same time"), and supply the field's natural one otherwise.
    said = m.group(0)
    lead = re.match(r"(?:at|on|in|with)\s+", said, re.I)
    use = lead.group(0) if lead else prefix
    return (text[:m.start()] + use + value + text[m.end():],
            "%s -> %s" % (said.strip(), value))


def _time_reference(text, fields):
    """(new_text, step) for "same time", carrying the day it needs."""
    time = fields.get("time")
    if not time:
        return text, None
    m = _TIME_REF.search(text)
    if not m:
        return text, None
    day = fields.get("date")
    if day and not _DAY_EXPR.search(text):
        # an instant needs a day; the sentence named none, so the referent's
        # day is the only one it can mean.
        rep = "on %s at %s" % (day, _said_time(time))
        step = "%s -> %s %s" % (m.group(0).strip(), day, time)
    else:
        said = m.group(0)
        lead = re.match(r"at\s+", said, re.I)
        rep = (lead.group(0) if lead else "at ") + _said_time(time)
        step = "%s -> %s" % (said.strip(), time)
    return text[:m.start()] + rep + text[m.end():], step


def _said_time(value):
    """A stored 24-hour time written the way the extractor reads it back.

    The rewrite is a sentence handed to the same pipeline, and the pipeline
    reads "at 3pm on Monday" but not "at 15:00 on Monday" - a bare 24-hour
    clock next to a day is read as a figure, not a time. Saying it in the
    am/pm form people type keeps the rewritten sentence in the language the
    extractor already owns, instead of adding a second dialect for context.
    """
    m = re.match(r"^(\d{1,2}):(\d{2})$", str(value or "").strip())
    if not m:
        return str(value)
    hour, minute = int(m.group(1)), int(m.group(2))
    if hour == 12 and minute == 0:
        return "noon"
    if hour == 0 and minute == 0:
        return "midnight"
    suffix = "am" if hour < 12 else "pm"
    hour12 = hour % 12 or 12
    return "%d%s" % (hour12, suffix if minute == 0
                     else ":%02d%s" % (minute, suffix))


def _field(fields, *names):
    """The first of several registry spellings that holds a value.

    The same idea is a different field name per tool: a person is ``who`` on
    a meeting, ``contact`` on a note and ``recipient`` on a message. A
    reference is about the idea, not the column, so it reads all of them.
    """
    for name in names:
        value = fields.get(name)
        if value:
            return value
    return None


def expand(ctl, text):
    """Rewrite explicit references to the last record and session, in place.

    Returns ``(text, steps)``. ``steps`` is the rationale ("same time ->
    15:00", "#2 -> https://... [search_results[2].url]"), empty when nothing
    was rewritten. The function never guesses: a reference with no live value
    behind it is left untouched and its clarifying offer is stored on the
    controller for the routing entry point (:func:`take_offer`).
    """
    if not text:
        return text, []
    resolution = session_table(ctl).resolve(text)
    try:
        ctl._referent_resolution = resolution
        ctl._referent_offer = resolution.offer
    except AttributeError:
        pass
    text = resolution.text
    steps = [format_trace(entry) for entry in resolution.trace]
    ref = current(ctl)
    if not ref or not _verb_hit(text.lower(), _REQUEST_VERBS):
        return text, steps
    fields = ref.get("fields") or {}
    text, step = _time_reference(text, fields)
    if step:
        steps.append(step)
    for pattern, key, prefix in (
            (_DATE_REF, "date", "on "),
            (_PERSON_REF, ("who", "contact", "person", "recipient"), "with "),
            (_PLACE_REF, ("location", "place", "city"), "in ")):
        names = (key,) if isinstance(key, str) else key
        text, step = _sub_once(pattern, text, _field(fields, *names), prefix)
        if step:
            steps.append(step)
    person = _field(fields, "who", "contact", "person", "recipient")
    if person:
        text, step = _sub_once(_HER_HIM, text, person, "with ")
        if step:
            steps.append(step)
    return text, steps
