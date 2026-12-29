"""One schedule turn over the graph: read -> plan -> executor -> checked reply.

Owns meetings, reminders, "what do I have" over a period, and "how many days until". Anything
else returns None and the caller's normal path handles it. A reminder is a standing job that
runs by itself, so it is saved only after the user says yes. A meeting is saved once the
sentence states its day and time. A missing value gets one question; an ambiguous one gets a
pick between the readings, and the chosen reading re-runs the original request.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, tzinfo
from typing import Any, Callable, Optional

from core_py.voice_lines import compose, say, weekday_name
from organ.graph.contracts import PlanDelta, TaskNode
from organ.graph.executor import Catalogue, Executor, Operation, OrganResult
from organ.graph.store import EvidenceStore
from organ.graph.trace import NULL_TURN, TurnTrace
from organ.internal import schedule as sched
from organ.internal.timex import (Ambiguous, Period, WEEKDAYS, answer_json, days_until,
                                  read_period, read_when, say_day, say_time)

_YES = frozenset({"yes", "yes please", "confirm", "yep", "yeah", "ok", "okay", "sure",
                  "do it", "ok do it"})
_NO = frozenset({"no", "cancel", "decline", "nope", "no thanks"})
_EVENT = re.compile(r"\b(meeting|meetings|call|appointment|lunch|dinner|coffee|breakfast|"
                    r"standup|stand-up|sync|session|interview|catch-up|catchup)\b")
_ADD_VERB = re.compile(r"\b(schedule|book|set up|setup|create|add|put|plan|arrange|set)\b")
_REMIND = re.compile(r"\b(remind (?:me|us)|reminder)\b")
# words that name the item or the verb, not the item's own title
_CANCEL_FILLER = frozenset({
    "cancel", "cancell", "delete", "remove", "drop", "stop", "forget", "unschedule", "the", "my",
    "a", "an", "that", "this", "one", "please", "reminder", "reminders", "remind", "me", "us",
    "to", "about", "on", "at", "for", "meeting", "meetings", "appointment", "event", "it",
    "can", "you", "could", "would", "i", "want", "need", "like", "from", "in", "and", "with"})
_WHEN_WORDS = frozenset({"today", "tomorrow", "tonight", "morning", "afternoon", "evening",
                         "night", "am", "pm", "noon", "midnight"})
_WORD = re.compile(r"[a-z0-9'\-]+")
_CLOCK_TOKEN = re.compile(r"\d{1,2}(?::\d{2})?(?:am|pm)?|\d{1,2}[ap]m")
_BULK = re.compile(r"\b(?:all|everything|each)\b|\bevery (?:one|reminder|meeting)s?\b")
_BOOK_VERB = re.compile(r"\b(?:schedule|book)\s+(.+)$")
_TITLE_STOP = re.compile(r"\s+(?:with|at|on|by|for|from|tomorrow|today|tonight|every|next|this|"
                         r"in|until|till)\b")
_ARTICLE = re.compile(r"^(?:a|an|the|my|our|some)\s+")
_QUERY = re.compile(
    r"\bwhat (?:do|did|have|am|are) (?:i|we)\b|\bwhat'?s (?:on|coming)\b|\bwhat is on\b|"
    r"\bwhat'?s up (?:today|tomorrow|this week|next week)\b|"
    r"\banything (?:on|planned|scheduled|today|tomorrow)\b|\bdo i have\b|\bam i (?:busy|free)\b|"
    r"\bmy (?:schedule|agenda|calendar)\b|\bagenda\b|\bcoming up\b|\bupcoming\b")
_DAYS = re.compile(r"\bhow many days?\s+(?:until|till|to|before|are there until|is it until)\s+"
                   r"(.+?)\s*\??$")
_WITH = re.compile(r"\bwith ([a-z][a-z'\-]*(?: [a-z][a-z'\-]*)?)")
_NOT_NAMES = frozenset({"at", "on", "by", "the", "a", "an", "tomorrow", "today", "tonight",
                        "every", "next", "this", "in", "for", "to", "me", "us"})
_NOTE_LEAD = re.compile(r"^.*?\bremind (?:me|us)(?:\s+to|\s+about)?\s+", re.I)
_NOTE_TAIL = re.compile(r"\s+(?:at|on|by|in|every|for|next|this|to)\s*$", re.I)
_NOTE_HEAD = re.compile(r"^\s*(?:(?:on|at|by|for|in|to|about)\s+)+", re.I)
ROUTES = ("not_ours", "days_reply", "query_reply", "new_item", "cancel_reminder")
PENDING = ("confirm_reminder", "cancel", "dropped")
CANCEL = ("confirm_cancel", "keep", "dropped")
DRAFT = ("fill", "discard")
_NOT_OURS = re.compile(r"\b(jobs?|digests?|standing orders?|applications?)\b"
                       r"|^\s*(?:add|take|make|write)(?: down)?(?: a| this)? note\b")
_TITLE = {"stand-up": "Standup", "catchup": "Catch-up", "catch-up": "Catch-up"}
_TITLE_SKIP = _CANCEL_FILLER | frozenset({
    "have", "has", "had", "got", "gotten", "am", "is", "are", "was", "were", "be"})


@dataclass
class Draft:
    """A request waiting for one value.

    `asked` is "note", "time", "day", "when" or "pick". A pick keeps the original sentence in
    `original`, the ambiguous text in `token`, the choices in `labels` and `values`, and what
    to do with the chosen reading in `then` ("route" re-reads the sentence, "fill" uses the
    value for the draft).
    """

    intent: str  # "meeting" | "reminder" | "query" | "days"
    fields: dict[str, Any] = field(default_factory=dict)
    asked: str = ""
    original: str = ""
    token: str = ""
    labels: tuple[str, ...] = ()
    values: tuple[str, ...] = ()
    then: str = ""


def _low(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold()).strip().rstrip(" .!")


_QUESTION_START = re.compile(r"^\s*(?:what|when|where|which|who|whose|how|do|does|did|is|are|am|"
                             r"can|could|should|will|would|tell|show|list)\b")
_MONEY = re.compile(r"\b(?:spent|spend|spending|paid|pay|paying|bought|buy|cost|costs|owe|dollars?"
                    r"|euros?|pounds?|expenses?)\b|[$€£]"
                    # a price with cents ("4.50"), unless it is a clock time ("at 12.30", "9.30am")
                    r"|(?<!\bat )(?<!\bby )(?<![\d.:])\b\d+\.\d\d\b(?!\s?(?:[ap]\.?m\b|h\b))")


def _is_stated_booking(text: str, low: str, now: datetime) -> bool:
    """An event named with a day or a time, said as a statement (not a question, not money)."""
    if "?" in text or _QUESTION_START.search(low) or _MONEY.search(low):
        return False
    if not _EVENT.search(low):
        return False
    reading = read_when(text, now)
    return reading.problem is None and (reading.day is not None or reading.start is not None)


#: A cancel that leads the request ("cancel the reminder ...", "please delete my meeting ...").
#: A cancel verb inside a "remind me to ..." clause, after "set a reminder to" or after a
#: "don't" is the words of a new item, not a request to cancel.
_ITEM_NOUN = re.compile(r"\b(?:reminders?|remind|meetings?|appointments?|events?)\b")
_CANCEL_LEAD = re.compile(
    r"^\s*(?:please\s+|(?:can|could|would) you\s+(?:please\s+)?|i (?:want|need|'d like) to\s+)?"
    r"(?:cancel|cancell|delete|remove|drop|unschedule|forget)\b")


def _is_cancel(low: str, other_domain: frozenset[str] = frozenset()) -> bool:
    """A cancel request about a reminder or an event (not about a list or a note)."""
    if other_domain and set(_WORD.findall(low)) & other_domain and not _ITEM_NOUN.search(low):
        return False
    return bool(_CANCEL_LEAD.search(low) and (_ITEM_NOUN.search(low) or _EVENT.search(low)))


def _iso(value: Optional[date]) -> str:
    return "" if value is None else value.isoformat()


def _clock(value: str) -> Optional[time]:
    return time.fromisoformat(value) if value else None


def _heading(label: str) -> str:
    return label[:1].upper() + label[1:]


def _event_title(text: str) -> str:
    """The event named by a meeting or booking sentence: a known noun, or the phrase after
    the schedule verb up to the first word that starts the when or the people."""
    low = _low(text)
    noun = _EVENT.search(low)
    if noun:
        plain = noun.group(1)
        base = _TITLE.get(plain, plain.capitalize())
        mods: list[str] = []
        for word in reversed(_WORD.findall(low[:noun.start()])):
            if word in _TITLE_SKIP or _ADD_VERB.search(word):
                if mods:
                    break
                continue
            mods.insert(0, word)
            if len(mods) == 2:
                break
        if mods:
            title_words = [w[:1].upper() + w[1:] for w in mods]
            return " ".join(title_words + [_TITLE.get(plain, plain).lower()])
        return base
    phrase = _BOOK_VERB.search(low).group(1)
    phrase = _TITLE_STOP.split(" " + phrase, maxsplit=1)[0].strip()
    phrase = _ARTICLE.sub("", phrase).strip()
    return phrase[:1].upper() + phrase[1:] if phrase else "Event"


def _listing(entries: list[sched.Entry], period: Period, today: date) -> str:
    multi = period.start != period.end
    lines = []
    for entry in entries:
        clock = say_time(entry.start) if entry.start \
            else say(None, "schedule.any_time")
        title = entry.title
        if entry.who:
            title = say(None, "schedule.line_with", title=title, who=entry.who)
        if multi:
            line = say(None, "schedule.line_day", day=say_day(entry.day, today),
                       clock=clock, title=title)
        else:
            line = say(None, "schedule.line", clock=clock, title=title)
        if entry.kind == "reminder":
            line = say(None, "schedule.line_reminder", line=line)
        lines.append(line)
    return compose(None, "schedule.listing", "\n".join(lines),
                   _extra=(period.label,), period=period.label)


class ScheduleTurn:
    """Schedule state for one user. `pending` holds a reminder waiting for yes or no;
    `cancelling` holds the one entry a cancel waits to remove."""

    def __init__(self, store: sched.Store, clock: Callable[[], datetime], tz: tzinfo) -> None:
        self.store = store
        self.clock = clock
        self.tz = tz
        self.pending: Optional[dict[str, Any]] = None
        self.cancelling: Optional[sched.Entry] = None
        # words that name another record kind (lists, expenses), from the registry
        self.other_domain: frozenset[str] = frozenset()
        self.draft: Optional[Draft] = None
        self._turn = 0
        self._trace: TurnTrace = NULL_TURN

    # -- organ operations ----------------------------------------------------
    def _add(self, args: dict[str, Any]) -> OrganResult:
        day = date.fromisoformat(args["day"])
        start = _clock(args["start"])
        repeat = args["repeat"] or None
        try:
            if args["kind"] == "meeting":
                record = sched.add_meeting(self.store, title=args["title"], day=day,
                                           start=start, who=args["who"])
            else:
                schedule = sched.reminder_schedule(day, start, repeat, self.tz)
                record = sched.add_reminder(self.store, note=args["title"], schedule=schedule)
        except sched.ScheduleError as error:
            return OrganResult("failed", reason=error.reason)
        ref = str(record.get("id", ""))
        return OrganResult("done", value={"ref": ref},
                           evidence=(("text", args["title"], {"uri": f"schedule:{ref}"}),))

    def _query(self, args: dict[str, Any]) -> OrganResult:
        start, end = date.fromisoformat(args["start"]), date.fromisoformat(args["end"])
        try:
            entries = sched.query(self.store, start, end, self.tz, floor=self._today())
        except sched.ScheduleError as error:
            return OrganResult("failed", reason=error.reason)
        if not entries:
            return OrganResult("missing", reason="nothing_scheduled")
        evidence = tuple(("text", e.title, {"uri": f"schedule:{e.ref}"}) for e in entries)
        return OrganResult("done", value={"count": len(entries)}, evidence=evidence)

    def _days(self, args: dict[str, Any]) -> OrganResult:
        today = self._today()
        if args.get("target"):
            target = date.fromisoformat(args["target"])
            return OrganResult("done", value={"days": days_until(target, today),
                                              "date": target.isoformat(),
                                              "label": args["label"]},
                               evidence=(("text", args["label"], {"uri": "schedule:date"}),))
        found = sched.find(self.store, args["words"], today, self.tz)
        if not found:
            return OrganResult("missing", reason="no_such_item")
        titles = sorted({e.title for e in found})
        if len({(e.kind, e.ref) for e in found}) > 1:
            return OrganResult("ambiguous", reason="several_items", value={"candidates": titles})
        entry = found[0]
        return OrganResult("done", value={"days": days_until(entry.day, today),
                                          "date": entry.day.isoformat(), "label": entry.title},
                           evidence=(("text", entry.title, {"uri": f"schedule:{entry.ref}"}),))

    def _catalogue(self) -> Catalogue:
        text = {"type": "string"}
        return Catalogue([
            Operation("schedule_add", {"type": "object", "properties": {
                "kind": text, "title": text, "day": text, "start": text, "end": text,
                "who": text,
                "repeat": text}, "required": ["kind", "title", "day", "start"]},
                "write", self._add, "schedule"),
            Operation("schedule_query", {"type": "object", "properties": {
                "start": text, "end": text}, "required": ["start", "end"]},
                "read", self._query, "schedule"),
            Operation("schedule_days", {"type": "object", "properties": {
                "target": text, "label": text, "words": text}},
                "read", self._days, "schedule"),
            Operation("schedule_remove", {"type": "object", "properties": {
                "archive": text, "ref": text, "title": text},
                "required": ["archive", "ref"]},
                "write", self._remove, "schedule"),
        ])

    def _remove(self, args: dict[str, Any]) -> OrganResult:
        """Remove one stored meeting or reminder job, through the owner's own delete."""
        archive, ref = args["archive"], args["ref"]
        row = next((r for r in self.store.load(archive) if str(r.get("id", "")) == ref), None)
        if row is None:
            return OrganResult("missing", reason="no_such_item")
        try:
            self.store.remove(archive, row)
        except sched.ScheduleError as error:
            return OrganResult("failed", reason=error.reason)
        return OrganResult("done", value={"ref": ref},
                           evidence=(("text", args.get("title", ""), {"uri": f"schedule:{ref}"}),))

    def _run(self, operation: str, arguments: dict[str, Any], confirmed: bool = False):
        """One plan, one node. A write needs the user's confirmation key to run."""
        self._turn += 1
        write = operation in ("schedule_add", "schedule_remove")
        key = f"{operation}-{self._turn}" if write else None
        evidence = EvidenceStore()
        executor = Executor(self._catalogue(), evidence,
                            confirmed={key} if (key and confirmed) else set(),
                            trace=self._trace)
        node = TaskNode("n1", operation, arguments, access="write" if write else "read",
                        idempotency_key=key)
        observation = executor.execute(PlanDelta(f"s{self._turn}", 0, (node,)))[0]
        return observation

    # -- turn ----------------------------------------------------------------
    def _choose(self, what: str, chosen: str, candidates: tuple[str, ...], reason: str) -> None:
        self._trace.decision("schedule_turn", what, chosen, candidates=list(candidates),
                             reason=reason)

    def handle(self, text: str, trace: Optional[TurnTrace] = None) -> Optional[dict[str, Any]]:
        """Reply to a schedule turn, or None when this message is not ours."""
        self._trace = trace or NULL_TURN
        answered = answer_json(text)
        if answered is not None:
            text = answered
        low = _low(text)
        if self.cancelling is not None:
            if low in _YES:
                self._choose("cancel", "confirm_cancel", CANCEL, "yes to a pending cancel")
                return self._confirm_cancel()
            if low in _NO:
                self._choose("cancel", "keep", CANCEL, "no to a pending cancel")
                self.cancelling = None
                return self._say(say(None, "schedule.kept"), "done")
            self._choose("cancel", "dropped", CANCEL, "neither yes nor no")
            self.cancelling = None
        if self.pending is not None:
            if low in _YES:
                self._choose("pending", "confirm_reminder", PENDING, "yes to a pending reminder")
                return self._confirm_reminder()
            if low in _NO:
                self._choose("pending", "cancel", PENDING, "no to a pending reminder")
                self.pending = None
                return self._say(say(None, "schedule.not_set"), "done")
            self._choose("pending", "dropped", PENDING, "neither yes nor no")
            self.pending = None
        if self.draft is not None:
            if not self._is_new_request(low):
                reply = self._fill(text)
                if reply is not None:
                    self._choose("draft", "fill", DRAFT, "message fills the open draft")
                    return reply
            self._choose("draft", "discard", DRAFT, "new request or unfilled draft")
            self.draft = None
        return self._route(text)

    def _is_new_request(self, low: str) -> bool:
        return bool(_DAYS.search(low) or _QUERY.search(low) or _REMIND.search(low)
                    or _is_cancel(low, self.other_domain))

    def _route(self, text: str) -> Optional[dict[str, Any]]:
        low = _low(text)
        if _NOT_OURS.search(low):
            # standing jobs, digests and applications are the jobs tools' own
            self._choose("route", "not_ours", ROUTES, "standing job, digest or application")
            return None
        days = _DAYS.search(low)
        if days:
            self._choose("route", "days_reply", ROUTES, "day-count question")
            return self._days_reply(days.group(1))
        if _is_cancel(low, self.other_domain):
            self._choose("route", "cancel_reminder", ROUTES, "cancel verb with a reminder or event")
            return self._cancel_reply(text)
        if _QUERY.search(low):
            # the "with <person>" part names an attendee, not a list: it never decides
            if self.other_domain and set(_WORD.findall(_WITH.sub(" ", low))) & self.other_domain:
                # "what's on my shopping list" asks a list, not the calendar
                self._choose("route", "not_ours", ROUTES, "listing question names another list")
                return None
            self._choose("route", "query_reply", ROUTES, "listing question")
            return self._query_reply(text)
        if _MONEY.search(low) and not _REMIND.search(low):
            # "add coffee 4.50" is money spent, not coffee with someone
            self._choose("route", "not_ours", ROUTES, "an amount of money, and no reminder")
            return None
        if _REMIND.search(low) or (_EVENT.search(low) and _ADD_VERB.search(low)):
            self._choose("route", "new_item", ROUTES, "reminder or event with an add verb")
            return self._new_item(text)
        if _BOOK_VERB.search(low) and (read_when(text, self._now()).day is not None
                                       or read_when(text, self._now()).start is not None):
            self._choose("route", "new_item", ROUTES, "booking verb with a day or time")
            return self._new_item(text)
        if _is_stated_booking(text, low, self._now()):
            # "I have a dentist appointment tomorrow at 10": a booking said as a fact
            self._choose("route", "new_item", ROUTES, "stated event with a day or time")
            return self._new_item(text)
        self._choose("route", "not_ours", ROUTES, "no schedule pattern matched")
        return None

    # -- replies -------------------------------------------------------------
    def _say(self, text: str, status: str, sources: tuple[str, ...] = (),
             question: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        return {"text": text, "status": status, "sources": list(sources), "question": question}

    def _today(self) -> date:
        return self.clock().astimezone(self.tz).date()

    def _now(self) -> datetime:
        return self.clock().astimezone(self.tz)

    def _days_reply(self, target_text: str) -> dict[str, Any]:
        reading = read_when(target_text, self._now())
        if reading.day is not None and reading.problem is None:
            observation = self._run("schedule_days", {
                "target": reading.day.isoformat(), "label": " ".join(target_text.split())})
        else:
            observation = self._run("schedule_days", {"words": target_text.strip()})
        if observation.status == "ambiguous":
            return self._say(say(None, "schedule.which_item",
                                 choices=" or ".join(observation.value["candidates"])),
                             "ambiguous")
        if observation.status != "done":
            return self._say(say(None, "schedule.no_date", target=target_text.strip()),
                             "missing")
        value = observation.value
        when = date.fromisoformat(value["date"])
        shown = say_day(when, self._today())
        days, label = value["days"], value["label"]
        if days == 0:
            text = say(None, "schedule.today", label=label)
        elif days == 1:
            text = say(None, "schedule.tomorrow", label=label)
        elif days > 0:
            text = say(None, "schedule.until", days=days, label=label,
                       shown=shown)
        else:
            text = say(None, "schedule.since", days=-days, label=label,
                       shown=shown)
        return self._say(text, "done", (f"schedule:{value['date']}",))

    def _query_reply(self, text: str) -> dict[str, Any]:
        today = self._today()
        period = read_period(text, self._now())
        if isinstance(period, Ambiguous):
            return self._pick(period, text, "query", "route")
        if period is None:
            period = Period(today, today, "today")
        observation = self._run("schedule_query", {
            "start": period.start.isoformat(), "end": period.end.isoformat()})
        if observation.status == "missing":
            return self._say(say(None, "schedule.empty", period=period.label), "done")
        if observation.status != "done":
            return self._say(say(None, "schedule.unreadable"), observation.status)
        entries = sched.query(self.store, period.start, period.end, self.tz, floor=today)
        return self._say(_listing(entries, period, today), "done",
                         tuple(f"schedule:{e.ref}" for e in entries))

    def _new_item(self, text: str) -> dict[str, Any]:
        reading = read_when(text, self._now())
        if reading.problem is not None:
            if reading.problem.reason == "unsupported_recurrence":
                return self._say(say(None, "schedule.repeat"), "abstain")
            return self._pick_or_abstain(reading.problem, text, "add")
        if reading.repeat and reading.repeat.startswith(("weekly", "monthly")) and \
                _REMIND.search(_low(text)):
            return self._say(say(None, "schedule.repeat"), "abstain")
        if _REMIND.search(_low(text)):
            note = _NOTE_HEAD.sub("", _NOTE_TAIL.sub("", _NOTE_LEAD.sub("", " " + reading.rest
                                                                    + " "))).strip(" ,.")
            draft = Draft("reminder", {"title": note})
        else:
            draft = Draft("meeting", {"title": _event_title(text)})
            with_match = _WITH.search(reading.rest.casefold())
            if with_match:
                names = [w for w in with_match.group(1).split() if w not in _NOT_NAMES]
                if names:
                    draft.fields["who"] = " ".join(names[:2]).title()
        draft.fields.update({"day": _iso(reading.day),
                             "start": reading.start.isoformat() if reading.start else "",
                             "end": reading.end.isoformat() if reading.end else "",
                             "repeat": reading.repeat or ""})
        self.draft = draft
        return self._continue(draft)

    def _continue(self, draft: Draft) -> dict[str, Any]:
        """Ask for the one missing value, or finish when nothing is missing."""
        fields = draft.fields
        if draft.intent == "reminder" and not fields["title"]:
            draft.asked = "note"
            return self._ask(say(None, "schedule.ask_note"))
        if not fields["start"] and not fields["day"]:
            draft.asked = "when"
            return self._ask(say(None, "schedule.ask_when_reminder" if draft.intent == "reminder"
                                 else "schedule.ask_when"))
        if not fields["start"]:
            draft.asked = "time"
            return self._ask(say(None, "schedule.ask_time_reminder" if draft.intent == "reminder"
                                 else "schedule.ask_time"))
        if not fields["day"]:
            draft.asked = "day"
            return self._ask(say(None, "schedule.ask_day"))
        draft.asked = ""
        return self._finish(draft)

    def _ask(self, question: str) -> dict[str, Any]:
        return self._say(question, "missing", question={"question": question, "options": []})

    def _pick_or_abstain(self, problem: Ambiguous, original: str, kind: str):
        if problem.values and problem.token:
            return self._pick(problem, original, kind, "route")
        return self._say(say(None, "schedule.bad_date"), "abstain")

    def _pick(self, problem: Ambiguous, original: str, kind: str, then: str) -> dict[str, Any]:
        self.draft = Draft(intent=kind, original=original, token=problem.token,
                           labels=problem.candidates, values=problem.values, asked="pick",
                           then=then)
        return self._pick_question()

    def _pick_question(self) -> dict[str, Any]:
        draft = self.draft
        options = " or ".join(draft.labels)
        question = {"question": say(None, "schedule.which_time"), "options": list(draft.labels)}
        return self._say(say(None, "schedule.pick", options=options), "ambiguous", question=question)

    def _fill(self, text: str) -> Optional[dict[str, Any]]:
        """Use the answer to the draft's question. None when the text is not an answer."""
        draft = self.draft
        if draft.asked == "pick":
            return self._fill_pick(text)
        if draft.asked == "note":
            draft.fields["title"] = text.strip(" .!")
            return self._continue(draft)
        reading = read_when(text, self._now())
        if reading.problem is not None:
            if reading.problem.values and reading.problem.token:
                # the answer names a time that is still ambiguous: pick again, then fill
                self.draft = Draft(intent=draft.intent, fields=draft.fields, original=text,
                                   token=reading.problem.token, labels=reading.problem.candidates,
                                   values=reading.problem.values, asked="pick", then="fill")
                return self._pick_question()
            return self._say(say(None, "schedule.bad_answer"), "abstain")
        if reading.day is None and reading.start is None:
            return None
        self._apply(draft, reading)
        return self._continue(draft)

    def _apply(self, draft: Draft, reading) -> None:
        """Copy what a reading states into the draft. A time-only day default is not stated."""
        if reading.start is not None:
            draft.fields["start"] = reading.start.isoformat()
        if reading.day is not None and (reading.day_stated or draft.intent == "reminder"):
            if reading.day_stated or not draft.fields.get("day"):
                draft.fields["day"] = reading.day.isoformat()
        if reading.repeat and not draft.fields.get("repeat"):
            draft.fields["repeat"] = reading.repeat

    def _fill_pick(self, text: str) -> Optional[dict[str, Any]]:
        draft = self.draft
        chosen = self._choice(text, draft, self._now())
        if chosen is None:
            # not an answer to the pick: the user moved on, so the question is dropped
            self.draft = None
            return self._route(text)
        if draft.then == "route":
            original = draft.original
            pattern = re.compile(re.escape(draft.token), re.I)
            rewritten = pattern.sub(chosen, original, count=1) if pattern.search(original) \
                else f"{original} {chosen}"
            self.draft = None
            return self._route(rewritten)
        # "fill": the chosen time or day is the value the draft was waiting for
        self.draft = None
        self._apply(draft, read_when(chosen, self._now()))
        self.draft = draft
        return self._continue(draft)

    @staticmethod
    def _choice(text: str, draft: Draft, now: datetime) -> Optional[str]:
        """The offered value that the answer names: its label, its value, or the same time/day."""
        low = _low(text)
        for label, value in zip(draft.labels, draft.values):
            if low in (label.casefold(), value.casefold()):
                return value
        reading = read_when(text, now)
        if reading.problem is None:
            for value in draft.values:
                if reading.day is not None and reading.day.isoformat() == value:
                    return value
                if reading.start is not None and say_time(reading.start) == value:
                    return value
        return None

    def _finish(self, draft: Draft) -> dict[str, Any]:
        fields = draft.fields
        day = date.fromisoformat(fields["day"])
        start = _clock(fields["start"])
        self.draft = None
        if draft.intent == "meeting":
            if fields.get("repeat"):
                return self._say(say(None, "schedule.no_repeat_meeting"), "abstain")
            observation = self._run("schedule_add", {
                "kind": "meeting", "title": fields["title"], "day": day.isoformat(),
                "start": fields["start"], "end": "", "who": fields.get("who", ""),
                "repeat": ""}, confirmed=True)
            if observation.status != "done":
                return self._say(say(None, "schedule.meeting_failed"), observation.status)
            what = fields["title"]
            if fields.get("who"):
                what = say(None, "schedule.line_with", title=what,
                           who=fields["who"])
            kept = ""
            if fields.get("end"):
                kept = " " + say(None, "schedule.end_dropped",
                                  end=say_time(_clock(fields["end"])))
            return self._say(say(None, "schedule.booked", _extra=(fields["title"],),
                                 what=what,
                                 when=self._when_text(fields, day, start)) + kept, "done",
                             (f"schedule:{observation.value['ref']}",))
        self.pending = dict(fields, day=day.isoformat())
        return self._say(say(None, "schedule.propose", what=fields["title"],
                             when=self._when_text(fields, day, start)),
                         "pending_confirm")

    def _when_text(self, fields: dict[str, Any], day: date, start: Optional[time]) -> str:
        repeat = fields.get("repeat") or ""
        kind, _, number = repeat.partition(":")
        if kind in ("daily", "weekdays"):
            when = say(None, "schedule." + kind)
        elif kind == "weekly":
            when = say(None, "schedule.weekly",
                       weekday=weekday_name(int(number)))
        elif kind == "monthly":
            when = say(None, "schedule.monthly", day=int(number))
        else:
            when = say_day(day, self._today())
        if start:
            when = say(None, "schedule.when_at", when=when,
                       time=say_time(start))
        return when

    def _cancel_reply(self, text: str) -> dict[str, Any]:
        """Name the one stored item the cancel means, then wait for yes before removing it."""
        today = self._today()
        tokens = re.findall(r"[a-z0-9'\-]+", _low(text))
        if _BULK.search(_low(text)):
            # one item per cancel: "delete all my reminders" never picks a row by accident
            return self._say(say(None, "schedule.cancel_one"), "ambiguous")
        reading = read_when(text, self._now())
        words = " ".join(t for t in tokens if t not in _CANCEL_FILLER and t not in _WHEN_WORDS
                         and not _CLOCK_TOKEN.fullmatch(t))
        found = sched.find(self.store, words, today, self.tz) if words else []
        if reading.start is not None:
            found = [e for e in found if e.start == reading.start]
        titles = sorted({e.title for e in found})
        if not found:
            return self._say(say(None, "schedule.cancel_none"), "missing")
        if len({(e.kind, e.ref) for e in found}) > 1:
            return self._say(say(None, "schedule.which_item", choices=" or ".join(titles)),
                             "ambiguous")
        entry = found[0]
        self.cancelling = entry
        if entry.kind == "reminder":
            # a standing reminder has no one day: its clock time is what the user knows
            when = say_time(entry.start) if entry.start else say(None, "schedule.any_time")
        else:
            when = say_day(entry.day, today) + (
                "" if entry.start is None else " " + say_time(entry.start))
        return self._say(say(None, "schedule.cancel_ask", what=entry.title, when=when),
                         "pending_confirm")

    def _confirm_cancel(self) -> dict[str, Any]:
        entry, self.cancelling = self.cancelling, None
        archive = sched.MEETINGS if entry.kind == "meeting" else sched.JOBS
        observation = self._run("schedule_remove", {
            "archive": archive, "ref": entry.ref, "title": entry.title}, confirmed=True)
        if observation.status != "done":
            return self._say(say(None, "schedule.cancel_failed"), observation.status)
        return self._say(say(None, "schedule.cancelled", what=entry.title), "done",
                         (f"schedule:{entry.ref}",))

    def _confirm_reminder(self) -> dict[str, Any]:
        spec, self.pending = self.pending, None
        observation = self._run("schedule_add", {
            "kind": "reminder", "title": spec["title"], "day": spec["day"],
            "start": spec["start"], "end": "", "who": "", "repeat": spec.get("repeat", "")},
            confirmed=True)
        if observation.status != "done":
            return self._say(say(None, "schedule.reminder_failed"), observation.status)
        day = date.fromisoformat(spec["day"])
        return self._say(say(None, "schedule.reminder_set", _extra=(spec["title"],),
                             what=spec["title"],
                             when=self._when_text(spec, day, _clock(spec["start"]))), "done",
                         (f"schedule:{observation.value['ref']}",))
