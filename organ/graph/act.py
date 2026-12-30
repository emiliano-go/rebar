"""Act on a typed request through the engine's own guarded writes.

Looking up and totalling run at once. Adding, changing and removing are prepared here and run
only after the person says yes. Values are the person's words; code types them or asks.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from core_py import attest, voice_lines as voice
from core_py.shared_words import _vocabulary, possessive_tail
from organ.internal.think import _words
from organ.internal.timex import read_when
from organ.graph.leftover import ALSO
from organ.graph.understand import Request, Tool

_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
# an answer is made of answer words only: "yes, add it" agrees, "yes, and add milk" asks for more
_TAIL = r"(?:[\s,.!]+(?:please|thanks|thank you|do it|do that|go ahead|go on|that's right|thats right|%s))*[\s.!]*$"
_YES = re.compile(r"^\s*(?:yes|y|yep|yeah|yup|ok|okay|sure|do it|go ahead|confirm|please do)"
                  + _TAIL % r"(?:add|save|delete|remove|change|cancel) (?:it|that)|yes|sure", re.I)
_NO = re.compile(r"^\s*(?:no|n|nope|cancel|stop|don't|dont|keep it|leave it|never ?mind)"
                 + _TAIL.replace("do it|do that|go ahead|go on|", "") % r"keep it|leave it|don't|dont|cancel(?: it| that)?|never ?mind|leave it as it is", re.I)


@dataclass
class Pending:
    action: str
    tool: str
    fields: dict[str, Any] = field(default_factory=dict)
    record: dict[str, Any] | None = None
    shown: str = ""         # the record as the person will read it once it is done
    records: list[dict[str, Any]] = field(default_factory=list)     # several at once, listed and counted before the yes


@dataclass
class Reply:
    text: str
    status: str
    pending: Pending | None = None
    computed: bool = False  # a figure worked out, not the records read back
    about: str = ""         # the one record it is about, for "and her email?"
    shown: list[dict[str, Any]] | None = None   # the records read back, for "export this list"


def _n(rows: list[dict[str, Any]]) -> int:
    """How many records there are, counted on the ledger by their ids."""
    attest.counted(str(r.get("id")) for r in rows)
    return len(rows)


def answer_to(text: str) -> bool | None:
    """True for yes, False for no, None for anything else."""
    return True if _YES.match(text) else False if _NO.match(text) else None


def main_field(tool: Tool) -> str:
    return next((n for n in ("title", "item") if n in tool.fields), "")


def typed(request: Request, tool: Tool) -> tuple[dict[str, Any], str]:
    """(fields ready to store, name of the first value that could not be read)."""
    out: dict[str, Any] = {}
    for name, value in request.values.items():
        kind = tool.fields[name].split("@")[0]
        if kind in ("money", "number"):
            found = _NUMBER.search(value)
            if not found:
                return out, name
            number = float(found.group().replace(",", "."))
            out[name] = int(number) if number.is_integer() else number
        elif kind in ("date", "time"):
            if name not in request.when:
                return out, name
            out[name] = request.when[name]
        else:
            out[name] = value
    return out, ""


def _shown(record: dict[str, Any], tool: Tool) -> str:
    """In the order of its fields: each value once, times without seconds, not where it came from."""
    said: list[str] = []
    for n, kind in tool.fields.items():
        if kind == "source" or record.get(n) in (None, "") or isinstance(record[n], bool):
            continue
        one = str(record[n])[:5] if kind == "time" else _repeats(str(record[n])) if kind == "value@repeat" else str(record[n])
        if not any(re.search(r"(?<!\w)%s(?!\w)" % re.escape(one), s, re.I) for s in said):
            said.append(one)
    return ", ".join(said + ([str(record[ALSO])] if record.get(ALSO) else []))


def _repeats(rule: str) -> str:
    """"weekly:0" as people say it."""
    kind, _, day = rule.partition(":")
    if kind == "weekly" and day.isdigit():
        return "every " + ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")[int(day) % 7]
    return "monthly on day " + day if kind == "monthly" and day else rule


def _matching(records: list[dict[str, Any]], wanted: dict[str, Any]) -> list[dict[str, Any]]:
    return [r for r in records
            if all(str(v).lower() in str(r.get(k, "")).lower() for k, v in wanted.items())]


def _bare(fields: dict[str, Any], tool: Tool) -> bool:
    """An expense with no amount, a fact with no value."""
    dated = "date" in tool.fields.values()     # a reminder is for its day: what it is about may be left out
    kinds = {n: k for n, k in tool.fields.items() if k == "money" or k == "value" and not dated}
    return bool(kinds) and not any(n in fields for n in kinds)


def _subject(request: Request, tool: Tool) -> str:
    """What was looked for, to say it was not found."""
    subject = request.values.get(main_field(tool)) or possessive_tail(request.text) or ""
    return subject if subject and subject.rstrip("s") != tool.name.rstrip("s") else voice.say(None, "act.that")


def named_in(records: list[dict[str, Any]], tool: Tool, text: str) -> list[dict[str, Any]]:
    """The records whose own name is in the words, by word stems: "my dogs name" names "dog"."""
    name, said = main_field(tool), _words(text)
    return [r for r in records if (own := _words(str(r.get(name) or ""))) and own <= said]


def _subject_words(value: str) -> set[str]:
    owner = re.match(r"(.+?)(?:'s|s')\s+\S", value)       # "sarah's number": whose it is
    return _words(owner.group(1) if owner else value)


def called(records: list[dict[str, Any]], tool: Tool, value: str, spec: dict | None = None) -> list[dict[str, Any]]:
    """The records a part of their name points at: "the physio" for "physio appointment". Every
    word said has to be the record's own or a word for that kind of record: "sister in law" is
    not the record "sister"."""
    kinds = [ALSO, *(n for n, k in tool.fields.items() if n == main_field(tool) or k in ("place", "person"))]
    own = [set().union(*(_words(str(r.get(n) or "")) for n in kinds)) for r in records]
    known = set().union(*(_words(w) for w in (tool.name, *tool.words, *tool.fields, *_vocabulary(spec))))
    said = _subject_words(value)
    naming = {w for w in said if any(w in words for words in own)}
    if not naming or said - naming - known:
        return []
    return [r for r, words in zip(records, own) if naming <= words]


def _other(record: dict[str, Any], tool: Tool, value: str, known: set[str]) -> bool:
    """Does the name asked for say more than this record's: "great aunt" is not the aunt?"""
    own, said = _words(str(record.get(main_field(tool)) or "")), _subject_words(value)
    return bool(own & said) and bool(said - own - known)


def partly_named(records: list[dict[str, Any]], tool: Tool, text: str) -> bool:
    """Is at least half of some record's name in the words?"""
    said = _words(text)
    return any((own := _words(str(r.get(main_field(tool)) or ""))) and 2 * len(own & said) >= len(own) for r in records)


def _touching(records: list[dict[str, Any]], tool: Tool, text: str) -> list[dict[str, Any]]:
    """The records with a place or a person that is in the words: "my madrid trip". What a store kept
    beside its fields counts by its parts: "at Lidl, with Ana" is in "what did I buy at Lidl"."""
    said = _words(text)
    kinds = [n for n, k in tool.fields.items() if k in ("place", "person")]
    parts = lambda r: [*(str(r.get(n) or "") for n in kinds), *str(r.get(ALSO) or "").split(", ")]
    return [r for r in records if any((own := _words(p)) and own <= said for p in parts(r))]


def kept_with(records: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    """The entries saved with something the words name and no field takes: the shop, the reason."""
    said = _words(text)
    return [r for r in records if any((own := _words(p)) and own <= said for p in str(r.get(ALSO) or "").split(", "))]


def _owned(records: list[dict[str, Any]], tool: Tool, text: str) -> list[dict[str, Any]]:
    """The records of whoever the words say something belongs to: "sarah's number" is in Sarah Lopez."""
    owner = re.search(r"(\w+)(?:'s|s')\s", text)
    return [r for r in records if owner and owner.group(1).lower() in
            re.findall(r"\w+", str(r.get(main_field(tool)) or "").lower())]


def _asked_about(records: list, request: Request, tool: Tool, wanted: dict, spec: dict | None = None) -> list:
    """Narrowed by the day read from the words; none when they ask about a thing no record mentions."""
    for name, day in request.when.items():
        if tool.fields.get(name) == "date":
            last = request.until.get(name, day)[:10]
            records = [r for r in records if day[:10] <= str(r.get(name) or "")[:10] <= last]
    if wanted:
        return records
    known = {tool.name, tool.name.rstrip("s"), *tool.fields, *_vocabulary(spec)}
    subject = possessive_tail(request.text)
    if not subject or subject in known or read_when(subject, datetime.now().astimezone()).day:
        return records
    return [r for r in records if subject.rstrip("s") in " ".join(map(str, r.values())).lower()]


def agenda(ctl: Any, request: Request, tools: list[Tool]) -> Reply | None:
    """What is on over a day or a period: every store of planned things, not only the one the words
    sound like. None when the question is about something else."""
    own = next((t for t in tools if t.name == request.tool), None)
    if own is None or not own.planned or request.action != "query" or not request.when or request.ask:
        return None
    day = next((d for n, d in request.when.items() if own.fields[n] == "date"), "")
    if not day or main_field(own) in request.values:
        return None
    last = next(iter(request.until.values()), day)[:10]
    rows = []
    for tool in (t for t in tools if t.planned):
        column = next(n for n, k in tool.fields.items() if k == "date")
        rows += [(str(r[column])[:10], str(r.get("time") or ""), _shown(r, tool)) for r in ctl._read(tool.name) or []
                 if r.get(column) and day[:10] <= str(r[column])[:10] <= last]
    say = lambda key, **slots: voice.say(None, key, _extra=(request.text,), **slots)
    if not rows:
        return Reply(say("act.free"), "done")
    return Reply(say("act.agenda", items=voice.join_words([text for *_, text in sorted(rows)[:12]])), "done")


_AVERAGE = re.compile(r"\b(?:average|mean|on average)\b", re.I)
_MOST = re.compile(r"\b(?:most|highest|biggest|largest|dearest|max(?:imum)?)\b", re.I)
_LEAST = re.compile(r"\b(?:least|lowest|smallest|cheapest|min(?:imum)?)\b", re.I)
_COUNT = re.compile(r"\bhow many (?!days|weeks|months|years|hours)\S+", re.I)
_YEARLY = re.compile(r"\b(?:(?:a|per|every|each) year|yearly|annual(?:ly)?)\b", re.I)
_DIFFERENCE = re.compile(r"\b(?:more|less|fewer|higher|lower)\b.*?\b(?P<than>than)\s+(?P<other>.+)", re.I)
_SAID_EACH = re.compile(r"(\d+(?:\.\d+)?)\s+(?:a|per|each|every)\s+month\b", re.I)
_WITHOUT = re.compile(r"\b(?:without|except|excluding|not counting|apart from|besides|minus)\s+(.+)", re.I)


_APART = re.compile(r"\bhow (?:many (?P<unit>days|weeks|nights)|long)\b", re.I)
_UNTIL = re.compile(r"\b(?:till|until|til|before|to go)\b", re.I)
_LEFT = re.compile(r"\b(?:left|remaining|remain)\b", re.I)
_IF = re.compile(r"\bif\b(.+)", re.I)


def _span(text: str, found: list, tool: Tool, say) -> str:
    """Days until a planned thing, or how long it lasts from its two dates."""
    asked = _APART.search(text)
    first = next((n for n, k in tool.fields.items() if k == "date"), "")
    last = next((n for n, k in tool.fields.items() if k == "date@return"), "")
    if not asked or not tool.planned or not first:
        return ""
    today = datetime.now().astimezone().date()
    coming = sorted((r for r in found if str(r.get(first) or "")[:10] >= today.isoformat()), key=lambda r: str(r[first]))
    if not coming:
        return ""
    start = date.fromisoformat(str(coming[0][first])[:10])
    if _UNTIL.search(text):
        days = (start - today).days
        if asked["unit"] == "weeks":
            return say("act.until_weeks", weeks=days // 7, days=days % 7, what=_shown(coming[0], tool))
        return say("act.until", days=days, what=_shown(coming[0], tool))
    if last and coming[0].get(last):
        return say("act.nights", nights=(date.fromisoformat(str(coming[0][last])[:10]) - start).days, what=_shown(coming[0], tool))
    return ""


def _left(text: str, held: list, tool: Tool, say) -> str:
    """How much or how many remain, also after what an "if" takes away. An amount is a total to
    draw from when its record is named after the store itself ("annual leave" in leave)."""
    if not _LEFT.search(text):
        return ""
    taken = _IF.search(text)
    column = next((n for n, k in tool.fields.items() if k == "number"), "")
    if column:
        whole = [r for r in held if tool.name.rstrip("s") in str(r.get(main_field(tool)) or "").lower()]
        if not whole and not tool.listed:
            return ""
    if column and whole:
        used = sum(float(r.get(column) or 0) for r in held if r not in whole)
        more = _NUMBER.search(taken.group(1)) if taken else None
        rest = sum(float(r.get(column) or 0) for r in whole) - used
        if more:
            return say("act.left_if", left=voice.number(rest - float(more.group())), more=more.group(), now=voice.number(rest), kind=tool.name)
        return say("act.left", left=voice.number(rest), whole=voice.number(rest + used), used=voice.number(used), kind=tool.name)
    if tool.listed and _COUNT.search(text):
        gone = named_in(held, tool, taken.group(1)) if taken else []
        rest = [r for r in held if r not in gone and not r.get("done")]
        return say("act.count", count=_n(rest), kind=tool.name, items=voice.join_words([_shown(r, tool) for r in rest[:12]]))
    return ""


def _figure(text: str, found: list, tool: Tool, say) -> str:
    """The one figure asked for over these records: how many, the average, the most, the least or the
    sum; for amounts that repeat every month, what they come to in a year when a year is asked."""
    left_out = _WITHOUT.search(text)
    if left_out:
        drop = named_in(found, tool, left_out.group(1))
        if not drop:
            return ""
        found = [r for r in found if r not in drop]
    column = next((n for n, k in tool.fields.items() if k.split("@")[0] in ("money", "number")), "")
    figures = [float(r[column]) for r in found if r.get(column) not in (None, "")]
    if _COUNT.search(text) and tool.fields.get(column) != "number":
        return say("act.count", count=_n(found), kind=tool.name, items=voice.join_words([_shown(r, tool) for r in found[:12]]))
    if not figures:
        return ""
    apart = _DIFFERENCE.search(text)
    if apart:
        sides = [named_in(found, tool, side) for side in (text[:apart.start("than")], apart["other"])]
        if not all(sides):
            return ""
        one, other = (sum(float(r.get(column) or 0) for r in side) for side in sides)
        big, small = sorted((one, other), reverse=True)
        attest.work([attest.spelled(big), attest.spelled(small), "-"])
        return say("act.difference", kind=tool.name, value=voice.number(round(abs(one - other), 2)), one=voice.number(one), other=voice.number(other))
    attest.counted(attest.spelled(f) for f in figures)
    if _AVERAGE.search(text):
        attest.average(figures)
        return say("act.average", kind=tool.name, value=voice.number(round(sum(figures) / len(figures), 2)), count=len(figures))
    for wanted, pick in ((_MOST, max), (_LEAST, min)):
        if wanted.search(text):
            return say("act.list", kind=tool.name, items=_shown(pick(
                (r for r in found if r.get(column) not in (None, "")), key=lambda r: float(r[column])), tool))
    total = sum(figures)
    if tool.per:        # "netflix at 15.49 a month plus streamflix": an amount said, not saved
        figures = [*figures, *(float(n) for n in _SAID_EACH.findall(text) if float(n) not in figures)]
        total = sum(figures)
    attest.total(figures)
    attest.counted(str(r.get("id")) for r in found)
    if tool.per == "month" and _YEARLY.search(text):
        attest.total(figures, times="12")
        return say("act.yearly", kind=tool.name, total=voice.number(round(total * 12, 2)), each=voice.number(total))
    if len(found) == 1:
        return say("act.list", kind=tool.name, items=_shown(found[0], tool))
    return say("act.total", kind=tool.name, total=voice.number(round(total, 2)), count=len(found),
               items=voice.join_words([_shown(r, tool) for r in found[:12]]))


SHOWN = 12      # entries read out before a yes; the rest are counted


def clear(ctl: Any, request: Request, tool: Tool, every: bool) -> Reply:
    """Remove many at once, after one yes to the list of what goes: `every` entry of the store, or
    those that hold what the message states. Which of the two is meant is read by the head."""
    say = lambda key, **slots: voice.say(None, key, _extra=(request.text,), **slots)
    fields, bad = typed(request, tool)
    if bad:
        return Reply(say("act.unreadable", what=bad, said=request.values[bad]), "ask")
    if not every and not fields:            # some of them, but which was not read: never all of them
        return Reply(say("act.what", kind=tool.name), "ask")
    held = ctl._read(tool.name)
    whole = lambda value: re.findall(r"\w+", str(value).lower())        # "food" is not "seafood": some of these are only counted
    found = held if every else [r for r in held if all(whole(v) and set(whole(v)) <= set(whole(r.get(k, ""))) for k, v in fields.items())]
    if not found:
        return Reply(say("act.none", kind=tool.name, what=_subject(request, tool)), "missing")
    items = [_shown(r, tool) for r in found[:SHOWN]]
    more = len(found) - len(items)
    return Reply(say("act.confirm_clear", n=_n(found), kind=tool.name, items=voice.join_words(
        items + ([say("act.more", n=_n(found[SHOWN:]))] if more else []))), "confirm",
        Pending("delete", tool.name, records=found, shown=say("act.many", n=_n(found), kind=tool.name)))


def act(ctl: Any, request: Request, tool: Tool, save: bool = False) -> Reply:
    """`save`: the message is known to state something new, so it is added at once. Changing or
    removing what is there always waits for a yes."""
    say = lambda key, **slots: voice.say(None, key, _extra=(request.text,), **slots)
    if request.ask and request.action in ("query", "total") and (what := possessive_tail(request.text)):
        return Reply(say("act.nothing", what=what), "missing")
    fields, bad = typed(request, tool)
    if bad and request.choices.get(bad):        # one thing is open and it has a name: ask that
        return Reply(say("act.which_time", said=request.values[bad],
                         items=voice.join_words_or([attest.read("clock", x) for x in request.choices[bad]])), "ask")
    if request.ask:
        return Reply(say("act.unsure", kind=tool.name), "ask")
    if bad:
        return Reply(say("act.unreadable", what=bad, said=request.values[bad]), "ask")
    name = main_field(tool)
    if request.action == "create":
        kept = {**fields, **({ALSO: request.also} if request.also else {})}      # what no field takes is kept as said
        if save and name and name not in fields and fields:     # a day or a place, but of what? perhaps not ours
            return Reply(say("act.what", kind=tool.name), "unsure")
        if name and name not in fields:
            return Reply(say("act.what", kind=tool.name), "ask")
        if save and tool.outbound:
            return Reply(say("act.confirm_draft", what=_shown(kept, tool)), "confirm",
                         Pending("create", tool.name, kept, shown=_shown(kept, tool)))
        clock = {"date", "time"} <= set(tool.fields.values())
        if tool.planned and clock and not any(tool.fields[n] in ("date", "value@repeat") for n in fields):     # when?
            return Reply(say("act.when", what=_shown(kept, tool)), "ask")
        if save and _bare(fields, tool):       # what the record is for was not read: not ours to save
            return Reply(say("act.unsure", kind=tool.name), "unsure")
        if set(kept) == {name} and any(str(r.get(name) or "").lower() == str(fields[name]).lower()
                                         for r in ctl._read(tool.name) or []):
            return Reply(say("record.duplicate", what=_shown(kept, tool)), "done", about=str(fields[name]))
        if save and fields:
            ctl.do_create(tool.name, kept)
            return Reply(say("act.saved", kind=tool.name, what=_shown(kept, tool)), "done")
        return Reply(say("act.confirm_add", kind=tool.name, what=_shown(kept, tool)), "confirm",
                     Pending("create", tool.name, kept, shown=_shown(kept, tool)))
    wanted = {name: fields[name]} if name in fields else {}
    held = ctl._read(tool.name)
    spec = (getattr(ctl, "tools", None) or {}).get(tool.name)
    found = _matching(held, wanted) or named_in(held, tool, request.text) or called(held, tool, str(fields.get(name) or ""), spec) \
        or _owned(held, tool, request.text) or _touching(held, tool, request.text)
    if fields.get(name) and not _matching(held, wanted):
        words = set().union(*(_words(w) for w in (tool.name, *tool.words, *tool.fields, *_vocabulary(spec))))
        found = [r for r in found if not _other(r, tool, str(fields[name]), words)]
    if found and not wanted and (named := named_in(found, tool, request.text)):
        found = named
        wanted = {name: named[0][name]}
    if request.action in ("query", "total"):
        if not wanted and (kept := kept_with(found, request.text)):        # "at Moor & Daughters": only what was bought there
            found = kept
        several = named_in(held, tool, _WITHOUT.sub("", request.text))
        if len({str(r.get(name)).lower() for r in several}) > 1:      # "on coffee and groceries together"
            found = several
        elif _WITHOUT.search(request.text):
            found, wanted = held, {}
        apart = _span(request.text, found or held, tool, say)
        if apart:
            return Reply(apart, "done", computed=True)
        left = _left(request.text, held, tool, say)
        if left:
            return Reply(left, "done", computed=True)
        found = _asked_about(found, request, tool, wanted or (_WITHOUT.search(request.text) and {name: ""}) or {}, (getattr(ctl, "tools", None) or {}).get(tool.name))
    if request.action in ("query", "total"):
        if not found:        # a read that found nothing: another organ may have it
            return Reply(say("act.none", kind=tool.name, what=_subject(request, tool)), "missing")
        special = next((n for n, k in tool.fields.items() if "@" in k and k.partition("@")[2] in _words(request.text)), "")
        if special and len(found) == 1 and not found[0].get(special):
            return Reply(say("act.no_field", what=special, name=found[0].get(name) or ""), "done", about=str(found[0].get(name) or ""))
        if (request.action == "total" or _WITHOUT.search(request.text) or _COUNT.search(request.text)) and (told := _figure(request.text, found, tool, say)):
            return Reply(told, "done", computed=True)
        money = next((n for n, k in tool.fields.items() if k == "money"), "")
        every = [float(r[money]) for r in found if money and r.get(money) not in (None, "")]
        return Reply(say("act.list_total" if len(every) > 1 else "act.list", kind=tool.name, total=voice.number(round(sum(every), 2)),
                         items=voice.join_words([_shown(r, tool) for r in found[:12]])), "done",
                     about=str(found[0].get(name) or "") if len(found) == 1 else "", shown=found)
    if not wanted:
        return Reply(say("act.what", kind=tool.name), "ask")
    if not found:       # `save`: known to be a change, so the words may be another organ's
        return Reply(say("act.none", kind=tool.name, what=_subject(request, tool)), "missing" if save else "done")
    if len(found) > 1:
        return Reply(say("act.which", items=voice.join_words([_shown(r, tool)
                                                              for r in found[:5]])), "ask")
    if request.action == "delete":
        return Reply(say("act.confirm_delete", kind=tool.name, what=_shown(found[0], tool)),
                     "confirm", Pending("delete", tool.name, record=found[0], shown=_shown(found[0], tool)))
    changes = {k: v for k, v in fields.items() if k != name} or _turned_into(request.text, found[0], tool)
    if not changes:
        return Reply(say("act.what_change", what=_shown(found[0], tool)), "ask")
    return Reply(say("act.confirm_edit", what=_shown(found[0], tool),
                     changes=_changes(changes, tool)),
                 "confirm", Pending("edit", tool.name, changes, found[0], _shown({**found[0], **changes}, tool)))


_INTO = re.compile(r"\s+(?:to|as|into)\s+(.+?)[\s.!?]*$", re.I)


def _turned_into(text: str, record: dict[str, Any], tool: Tool, rename: bool = True) -> dict[str, Any]:
    """"change lunch to 14", "move the dentist to 11am", "rename Ana to Anna": the new value goes to
    the one field that can hold it, and to the name when no typed field can."""
    into = _INTO.search(text)
    if not into:
        return {}
    said, kinds = into.group(1), {n: k.split("@")[0] for n, k in tool.fields.items()}
    first = lambda *wanted: next((n for n, k in kinds.items() if k in wanted and tool.fields[n] != k + "@" + tool.fields[n].partition("@")[2]), "")
    amount = re.fullmatch(r"\D{0,2}(\d+(?:[.,]\d+)?)(?:\s*[a-z]+)?", said.strip(), re.I)
    hour = re.fullmatch(r"(\d{1,2})(?::(\d\d))?", said.strip())
    before = str(record.get(first("time")) or "00")
    if hour and first("time") and int(hour[1]) < 24:       # "make it 7": the 7 in the same half of the day as before
        late = 12 if int(hour[1]) < 12 and int(before[:2]) >= 12 else 0
        return {first("time"): "%02d:%s:00" % (int(hour[1]) + late, hour[2] or "00")}
    when = read_when(said, datetime.now().astimezone())
    if when.problem is None and when.start and first("time"):
        day = {first("date"): when.day.isoformat()} if when.day_stated and first("date") else {}
        return {first("time"): when.start.isoformat(), **day}
    if when.problem is None and when.day and when.day_stated and first("date"):
        return {first("date"): when.day.isoformat()}
    if amount and first("money", "number"):
        number = float(amount.group(1).replace(",", "."))
        return {first("money", "number"): int(number) if number.is_integer() else number}
    name = main_field(tool)
    held = first("value")       # a fact is known by its topic: what changes is its value
    if not held and not rename:
        return {}
    return {held or name: said.strip()} if (held or name) and str(record.get(name)) != said.strip() else {}


_POINTED = re.compile(r"^(?:[a-z']+[\s,]+){0,4}(?:it|that|this|them)\b\s*(?:back\s+)?(?:(?:to|at|for|on|as|be)\s+)?(?P<said>.+?)(?:\s+(?:instead|please|then))*[\s.!]*$", re.I)


def repoint(ctl: Any, text: str, tool: Tool, name: str, waiting: Pending | None = None) -> Reply | None:
    """"make it 7", "put that back to 3 march": a new value for the thing last written or still
    waiting for a yes. None when the words are not that."""
    said = _POINTED.search(text)
    column = main_field(tool)
    record = next((r for r in reversed(ctl._read(tool.name) or []) if str(r.get(column) or "").lower() == name.lower()), None)
    if waiting and waiting.action == "create":
        record = waiting.fields
    if not said or record is None:
        return None
    changes = _turned_into(" to " + said["said"], record, tool, rename=False)
    if not changes:
        return None
    say = lambda key, **slots: voice.say(None, key, _extra=(text,), **slots)
    if waiting and waiting.action == "create":
        fields = {**waiting.fields, **changes}
        return Reply(say("act.confirm_add", kind=tool.name, what=_shown(fields, tool)), "confirm",
                     Pending("create", tool.name, fields, shown=_shown(fields, tool)))
    if waiting and waiting.action == "edit":
        changes = {**waiting.fields, **changes}
    return Reply(say("act.confirm_edit", what=_shown(record, tool), changes=_changes(changes, tool)), "confirm",
                 Pending("edit", tool.name, changes, record, _shown({**record, **changes}, tool)))


def _changes(changes: dict[str, Any], tool: Tool) -> str:
    return voice.join_words([voice.say(None, "act.field_now", name=attest.read("table", k), value=_shown({k: v}, tool) or v) for k, v in changes.items()])


def apply(ctl: Any, pending: Pending) -> Reply:
    """Run a change the person has just agreed to."""
    say = lambda key, **slots: voice.say(None, key, _extra=(pending.tool, pending.action), **slots)
    if pending.action == "create":
        ctl.do_create(pending.tool, dict(pending.fields))
    elif pending.action == "edit":
        if ctl.do_edit(pending.tool, pending.record, dict(pending.fields)) is None:
            return Reply(say("act.gone"), "done")
    elif pending.records:
        for n, record in enumerate(pending.records):
            if not ctl.do_delete(pending.tool, record):     # all or none: the turn's changes are undone
                raise RuntimeError("%s: entry %d of %d could not be removed" % (pending.tool, n + 1, len(pending.records)))
    elif not ctl.do_delete(pending.tool, pending.record):
        return Reply(say("act.gone"), "done")
    shown = {**(pending.record or {}), **pending.fields}
    return Reply("%s %s" % (say("act.done"), say(
        "act.now" if pending.action != "delete" else "act.removed", what=pending.shown or ", ".join(
            str(v) for v in shown.values() if v not in (None, "")))), "done")
