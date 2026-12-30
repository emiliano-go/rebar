"""Multi-step questions over what the user has said: split, find each part, work it out, show it.

    solve("how much older is Ana than me?", statements, today) -> Thought | None

A question is a plan: an operation over one or two described things. Each thing is looked for in
the saved sentences; code does the sums and records every step. Nothing is guessed: a part that
cannot be found is named, two different values are named, and a question whose parts are all
unknown is not ours (None).
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from decimal import Decimal

from core_py.voice_lines import say
from organ.internal.when import happened

MONTHS = ("january february march april may june july august september october november "
          "december").split()
_M = "|".join(MONTHS)
_DATE = re.compile(rf"\b(?:(\d{{4}})-(\d\d)-(\d\d)|(\d{{1,2}})(?:st|nd|rd|th)? (?:of )?({_M}),? (\d{{4}})"
                   rf"|({_M}) (\d{{1,2}})(?:st|nd|rd|th)?,? (\d{{4}}))\b", re.IGNORECASE)
_AMOUNT = re.compile(r"(?<![\w.])([£$€])?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?![\w])"
                     r"(?:\s*(pounds?|dollars?|euros?))?", re.IGNORECASE)
_CURRENCY = {"£": "pounds", "$": "dollars", "€": "euros"}
_FILLER = frozenset("a an the my i me did do does is are am was were be been have has had it of "
                    "to in on at for date day when since ago happen happened get got amount".split())
# words that name the same thing
_SAME = ({"birth", "born", "birthday"}, {"move", "moved", "live", "lived", "living"},
         {"salary", "earn", "earns", "make", "makes", "wage", "paid"},
         {"start", "started", "begin", "began", "join", "joined"}, {"cost", "costs", "price"},
         {"marry", "married", "wedding"}, {"buy", "bought"}, {"meet", "met"})
_MINE_BORN = re.compile(r"\bmy (?:birthday|date of birth)\b|\bi was born\b", re.IGNORECASE)
_ME = frozenset({"i", "me", "my age", "myself"})


@dataclass(frozen=True)
class Thing:
    value: object  # date or Decimal
    unit: str
    said: str  # the sentence it came from
    source: str


@dataclass
class Thought:
    text: str
    status: str  # done | missing | ambiguous
    steps: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)


class _Stop(Exception):
    def __init__(self, status: str, text: str) -> None:
        super().__init__(text)
        self.status, self.text = status, text


def _stem(word: str) -> str:
    word = word.removesuffix("'s")
    root = _bare(word)
    for group in _SAME:
        if word in group or root in {_bare(w) for w in group}:
            return min(group)
    return root


def _bare(word: str) -> str:
    for end in ("ing", "ed", "es", "s", "e"):
        if word.endswith(end) and len(word) - len(end) >= 3:
            return word[: -len(end)].removesuffix("e")
    return word


def _words(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[a-z']+", text.lower().replace("’", "'"))
            if w not in _FILLER}


def _dates(statement) -> list[date]:
    if getattr(statement, "dates", None) is not None:       # a record's own date
        return list(statement.dates)
    found = []
    for m in _DATE.finditer(statement.text):
        g = m.groups()
        if g[0]:
            y, mo, d = int(g[0]), int(g[1]), int(g[2])
        elif g[3]:
            y, mo, d = int(g[5]), MONTHS.index(g[4].lower()) + 1, int(g[3])
        else:
            y, mo, d = int(g[8]), MONTHS.index(g[6].lower()) + 1, int(g[7])
        try:
            found.append(date(y, mo, d))
        except ValueError:
            continue
    saved = getattr(statement, "saved_at", None)
    if not found and saved:
        said = date.fromisoformat(saved[:10])
        if (then := happened(statement.text, said)) != said:  # "yesterday", "two weeks ago"
            found.append(then)
    return found


def _amounts(statement) -> list[tuple[Decimal, str]]:
    if getattr(statement, "amounts", None) is not None:
        return list(statement.amounts)
    bare = _DATE.sub(" ", statement.text)
    return [(Decimal(m[2].replace(",", "") + (m[3] or "")),
             _CURRENCY.get(m[1], "") or (m[4] or "").lower().rstrip("s") + ("s" if m[4] else ""))
            for m in _AMOUNT.finditer(bare)]


class _Memory:
    def __init__(self, statements: Sequence, thought: Thought) -> None:
        self.statements, self.thought = statements, thought

    def find(self, phrase: str, kind: str) -> Thing:
        """The one saved value the phrase describes. `kind` is birth, date or amount."""
        phrase = phrase.strip(" ?.!,")
        low = phrase.lower()
        mine = low in _ME or bool(re.search(r"\b(?:my|i)\b", low))
        wanted = _words(low)
        if kind == "birth":
            wanted -= {_stem("born"), "old", "age"}
        things = []
        for s in self.statements:
            have = _words(s.text)
            if kind == "birth" and not wanted:
                if not (mine and _MINE_BORN.search(s.text)):
                    continue
            elif not wanted or not wanted <= have:
                continue
            elif kind == "birth" and _stem("born") not in have:
                continue
            # "my salary" is not Tom's, and "I moved" is not Tom moving; "my rent" may be
            # written "the rent"
            owned = re.search(r"\b(?:my|i)\b", s.text, re.IGNORECASE)
            if kind == "amount" and mine and (not owned or re.search(r"\b[A-Z]\w+'s\b(?<!It's)", s.text)):
                continue
            if kind == "date" and re.search(r"\bi\b", low) and not owned:
                continue
            values = [(v, "") for v in _dates(s)] if kind != "amount" else _amounts(s)
            if len(values) == 1:
                things.append(Thing(values[0][0], values[0][1], getattr(s, "said", "") or s.text, f"memory:{s.id}"))
        name = say(None, "think.your_birth") if kind == "birth" and mine and not wanted else phrase
        if not things:
            raise _Stop("missing", say(None, "think.unknown", what=name))
        if len({t.value for t in things}) > 1:
            raise _Stop("ambiguous", say(None, "think.several", what=name,
                                         sources="\"; \"".join(t.said for t in things[:4])))
        got = things[-1]
        self.thought.sources.append(got.source)
        self.thought.steps.append(say(None, "think.found", what=name, value=_show(got),
                                      source=got.said))
        return got


def _show(thing: Thing) -> str:
    if isinstance(thing.value, date):
        d = thing.value
        return f"{d.day} {MONTHS[d.month - 1].title()} {d.year}"
    return f"{thing.value:,} {thing.unit}".strip()


def _span(a: date, b: date) -> tuple[int, int, int]:
    """Whole years, months and days from a to b (a <= b), by the calendar."""
    months = (b.year - a.year) * 12 + b.month - a.month - (b.day < a.day)
    year, month = divmod(a.month - 1 + months, 12)
    day = a.day
    while True:
        try:
            anchor = date(a.year + year, month + 1, day)
            break
        except ValueError:
            day -= 1
    return months // 12, months % 12, (b - anchor).days


def _length(a: date, b: date, unit: str = "") -> str:
    a, b = sorted((a, b))
    days = (b - a).days
    years, months, rest = _span(a, b)
    if unit.startswith("day"):
        parts = [(days, "day")]
    elif unit.startswith("week"):
        parts = [(days // 7, "week"), (days % 7, "day")]
    elif unit.startswith("month"):
        parts = [(years * 12 + months, "month"), (rest, "day")]
    else:
        parts = [(years, "year"), (months, "month"), (rest, "day")]
    text = [say(None, f"think.{name}" + ("" if n == 1 else "s"), n=n) for n, name in parts if n]
    return ", ".join(text) or say(None, "think.days", n=0)


# -- the operations -------------------------------------------------------------
def _older(memory, today, a, b, word="older"):
    x, y = memory.find(a, "birth"), memory.find(b, "birth")
    if x.value == y.value:
        return say(None, "think.same_age", a=a, b=b)
    first = x.value < y.value
    who = a if first == (word == "older") else b
    return say(None, f"think.{word}", who=_cap(who), gap=_length(x.value, y.value))


def _is_older(memory, today, a, b, word):
    x, y = memory.find(a, "birth"), memory.find(b, "birth")
    holds = x.value < y.value if word == "older" else x.value > y.value
    return say(None, f"think.is_{word}" if holds else f"think.not_{word}", a=_cap(a), b=b,
               gap=_length(x.value, y.value))


def _extreme(memory, today, word):
    born = []
    for s in memory.statements:
        name = re.search(r"\b([A-Z][a-z]+)(?:'s (?:birthday|date of birth)| was born)", s.text)
        if _MINE_BORN.search(s.text):
            born.append("me")
        elif name and name[1] != "I":
            born.append(name[1])
    born = list(dict.fromkeys(born))
    if len(born) < 2:
        return None
    ages = [(memory.find(n, "birth").value, n) for n in born]
    pick = min(ages) if word == "oldest" else max(ages)
    return say(None, f"think.{word}", who=_cap(pick[1]), count=len(ages))


def _gap(memory, today, a, b, word="older"):
    x, y = memory.find(a, "birth"), memory.find(b, "birth")
    first = x.value <= y.value
    truth = word if first == (word == "older") else ("younger" if word == "older" else "older")
    return say(None, f"think.gap_{truth}", a=_cap(a), b=b, gap=_length(x.value, y.value))


def _age_at(memory, today, who, event):
    birth = memory.find(who, "birth")
    alone = re.fullmatch(r"(\w+) (?:was|were) born", event.strip(" ?."), re.IGNORECASE)
    then = memory.find(alone[1] if alone else event, "birth" if alone else "date")
    if then.value < birth.value:
        return say(None, "think.not_born", who=_cap(who))
    return say(None, "think.age_at", who=_cap(who), years=_span(birth.value, then.value)[0])


def _between(memory, today, a, b, unit=""):
    x, y = memory.find(a, "date"), memory.find(b, "date")
    return _length(x.value, y.value, unit) + "."


def _since(memory, today, event, unit=""):
    then = memory.find(event, "date")
    if then.value > today:
        return say(None, "think.not_yet", when=_show(then))
    return say(None, "think.since", length=_length(then.value, today, unit), when=_show(then))


def _next(day: date, today: date) -> date:
    """The day's next anniversary; 29 February falls on 1 March in a common year."""
    for year in (today.year, today.year + 1):
        try:
            then = day.replace(year=year)
        except ValueError:
            then = date(year, 3, 1)
        if then >= today:
            return then
    raise AssertionError("an anniversary comes every year")


def _until(memory, today, event, unit=""):
    yearly = _stem("born") in _words(event)
    then = memory.find(event, "birth" if yearly else "date")
    if yearly:          # a birthday comes round again
        then = replace(then, value=_next(then.value, today))
    if then.value < today:
        return say(None, "think.passed", when=_show(then))
    return say(None, "think.until", length=_length(today, then.value, unit), when=_show(then))


def _first(memory, today, a, b):
    x, y = memory.find(a, "date"), memory.find(b, "date")
    if x.value == y.value:
        return say(None, "think.same_day", when=_show(x))
    what, thing = (a, x) if x.value < y.value else (b, y)
    return say(None, "think.first", what=what.strip(" ?."), when=_show(thing))


def _before(memory, today, a, b, word):
    x, y = memory.find(a, "date"), memory.find(b, "date")
    holds = x.value < y.value if word == "before" else x.value > y.value
    return say(None, "think.yes" if holds else "think.no", a=_show(x), b=_show(y))


def _numbers(memory, a, b):
    x, y = memory.find(a, "amount"), memory.find(b, "amount")
    if x.unit and y.unit and x.unit != y.unit:
        raise _Stop("missing", say(None, "think.units", a=x.unit, b=y.unit))
    return x, y, x.unit or y.unit


def _sum(memory, today, a, b):
    x, y, unit = _numbers(memory, a, b)
    return f"{x.value + y.value:,} {unit}".strip() + "."


def _difference(memory, today, a, b):
    x, y, unit = _numbers(memory, a, b)
    more = "think.more" if x.value >= y.value else "think.less"
    return say(None, more, a=_cap(a), b=b, amount=f"{abs(x.value - y.value):,} {unit}".strip())


def _cap(name: str) -> str:
    name = name.strip(" ?.")
    return "You" if name.lower() in _ME else name[:1].upper() + name[1:]


_U = r"(?P<unit>days|weeks|months|years)"
_HOW = rf"how (?:long|many {_U})"
_PLANS = [(re.compile(p, re.IGNORECASE), run) for p, run in (
    (r"who(?:'s| is) (?P<word>older|younger)[,:]? (?P<a>.+?) or (?P<b>.+?)\?*$", _older),
    (r"who(?:'s| is) the (?P<word>oldest|youngest)\b.*", _extreme),
    (r"how much (?P<word>older|younger)(?: or (?:older|younger))? (?:is|am) (?P<a>.+?) than "
     r"(?P<b>.+?)\?*$", _gap),
    (r"how old (?:is|am) (?P<a>\w+) compared (?:to|with) (?P<b>\w+)\?*$", _gap),
    (r"(?:is|am) (?P<a>\w+) (?P<word>older|younger) than (?P<b>\w+)\?*$", _is_older),
    (r"(?:how old|what age) (?:was|were|am|is|will) (?P<who>\w+) (?:be )?when (?P<event>.+?)\?*$", _age_at),
    (rf"{_HOW}\b.*?\bbetween (?P<a>.+?) and (?P<b>.+?)\?*$", _between),
    (rf"{_HOW}\b.*?\bfrom (?P<a>.+?) (?:to|until|till) (?P<b>.+?)\?*$", _between),
    (rf"{_HOW} (?:is it |are there |do i have )?(?:left )?(?:until|till|before) (?P<event>.+?)\?*$",
     _until),
    (rf"{_HOW} (?:ago (?:did|was)|(?:has it been )?since|have i|has it been since) "
     r"(?P<event>.+?)\?*$", _since),
    (r"which (?:came|happened|was) first[,:]? (?P<a>.+?) or (?P<b>.+?)\?*$", _first),
    (r"(?:did|was) (?P<a>.+?) (?:happen )?(?P<word>before|after) (?P<b>.+?)\?*$", _before),
    (r"how much more (?:does|is|do) (?P<a>.+?)(?: earn| make| cost)? than (?P<b>.+?)\?*$",
     _difference),
    (r"(?:what(?:'s| is) )?the difference between (?P<a>.+?) and (?P<b>.+?)\?*$", _difference),
    (r"(?:what(?:'s| is) )?the (?:total|sum) of (?P<a>.+?) and (?P<b>.+?)\?*$", _sum),
    (r"(?:how much (?:is|are|do) )(?P<a>.+?) and (?P<b>.+?)(?: make| cost| come to)? "
     r"(?:together|combined|in total|altogether)\?*$", _sum),
)]


def solve(question: str, statements: Sequence, today: date) -> Thought | None:
    """The worked answer, or None when the question is not one of these or nothing is known."""
    text = " ".join(question.replace("’", "'").split())
    text = re.split(r"(?<=\?) (?=(?:how many|in) )", text, flags=re.IGNORECASE)[0]  # "... ? How many years?"
    for pattern, run in _PLANS:
        if not (match := pattern.match(text)):
            continue
        thought = Thought("", "done")
        args = {k: v for k, v in match.groupdict().items() if v is not None}
        try:
            answer = run(_Memory(statements, thought), today, **args)
        except _Stop as stop:
            if not thought.sources and stop.status == "missing":
                return None  # knows no part of it: someone else's question
            thought.text, thought.status = stop.text, stop.status
            return thought
        if answer is None:
            return None
        basis = "\"; \"".join(dict.fromkeys(
            s.text for s in statements if f"memory:{s.id}" in thought.sources))
        thought.text = answer + say(None, "memory.basis", source=basis)
        return thought
    return None
