"""Schedule records: cancel of a stored item, listing questions about other lists, and parts
of the day in a time."""
from datetime import datetime
from zoneinfo import ZoneInfo

from organ.graph.schedule_turn import ScheduleTurn
from organ.internal.schedule import JOBS, MEETINGS
from tool_system.api_graph_schedule import other_domain_words

TZ = ZoneInfo("Europe/Madrid")
NOW = datetime(2026, 12, 27, 10, 0, tzinfo=TZ)


class Store:
    def __init__(self, jobs=(), meetings=()):
        self.archives = {MEETINGS: list(meetings), JOBS: list(jobs)}
        self.removed = []

    def load(self, archive):
        return [dict(row) for row in self.archives[archive]]

    def create(self, archive, record):
        row = dict(record, id=("m" if archive == MEETINGS else "j")
                   + str(len(self.archives[archive]) + 1))
        self.archives[archive] = self.archives[archive] + [row]
        return dict(row)

    def remove(self, archive, row):
        self.removed.append((archive, row["id"]))
        self.archives[archive] = [r for r in self.archives[archive] if r["id"] != row["id"]]


def reminder(ref, note, hh=8):
    return {"id": ref, "kind": "remind", "note": note, "enabled": True,
            "schedule": {"kind": "daily", "hh": hh, "mm": 0}}


SAMPLE_REGISTRY = {"tools": [
    {"name": "meetings", "archive": "meetings.json", "keywords": ["meeting", "lunch", "call"],
     "nouns": {"specific": ["lunch", "dentist"], "generic": ["meeting", "appointment"]}},
    {"name": "shopping", "archive": "shopping.json", "keywords": ["shopping", "list", "milk"],
     "nouns": {"specific": ["milk"], "generic": ["item"]}},
    {"name": "expenses", "archive": "expenses.json", "keywords": ["spend", "spent", "paid"],
     "nouns": {"specific": ["coffee", "lunch"], "generic": ["expense", "spending"]}},
    {"name": "contacts", "archive": "contacts.json", "keywords": ["contact"],
     "nouns": {"specific": ["ana"], "generic": ["contact"]}},
]}
OTHER = other_domain_words(SAMPLE_REGISTRY)


def turn(store):
    t = ScheduleTurn(store, lambda: NOW, TZ)
    t.other_domain = OTHER
    return t


# -- cancel -------------------------------------------------------------------

def test_cancel_names_the_item_and_removes_nothing_until_yes():
    store = Store(jobs=[reminder("j1", "call mom"), reminder("j2", "water plants")])
    t = turn(store)
    asked = t.handle("please cancel the reminder to call mom")
    assert asked["status"] == "pending_confirm" and "call mom" in asked["text"], asked
    assert store.removed == [] and len(store.archives[JOBS]) == 2


def test_no_keeps_the_item():
    store = Store(jobs=[reminder("j1", "call mom")])
    t = turn(store)
    t.handle("cancel the reminder to call mom")
    assert t.handle("no")["text"] == "Okay, I kept it."
    assert store.removed == [] and len(store.archives[JOBS]) == 1


def test_yes_removes_exactly_the_named_item():
    store = Store(jobs=[reminder("j1", "call mom"), reminder("j2", "water plants")])
    t = turn(store)
    t.handle("cancel the reminder to call mom")
    done = t.handle("yes")
    assert done["status"] == "done", done
    assert store.removed == [(JOBS, "j1")]
    assert [r["id"] for r in store.archives[JOBS]] == ["j2"]


def test_cancel_a_meeting_removes_the_meeting_archive_row():
    store = Store(meetings=[{"id": "m1", "title": "Dentist", "date": "2026-12-28",
                             "time": "09:30"}])
    t = turn(store)
    assert t.handle("cancel my dentist meeting")["status"] == "pending_confirm"
    t.handle("yes")
    assert store.removed == [(MEETINGS, "m1")]


def test_ambiguous_cancel_asks_which_and_removes_nothing():
    store = Store(jobs=[reminder("j1", "call mom"), reminder("j2", "call dad", hh=9)])
    t = turn(store)
    reply = t.handle("cancel the call reminder")
    assert reply["status"] == "ambiguous", reply
    assert "call dad" in reply["text"] and "call mom" in reply["text"]
    assert store.removed == []


def test_cancel_with_nothing_matching_says_so():
    store = Store(jobs=[reminder("j1", "call mom")])
    reply = turn(store).handle("cancel the reminder about the gym")
    assert reply["status"] == "missing" and store.removed == []


def test_delete_coffee_expense_is_not_a_meeting_cancel():
    store = Store(meetings=[{"id": "m1", "title": "Coffee", "date": "2026-12-28",
                             "time": "10:00"}])
    t = turn(store)
    assert t.handle("delete the coffee expense") is None
    assert t.cancelling is None and store.removed == []


def test_other_answer_drops_the_pending_cancel():
    store = Store(jobs=[reminder("j1", "call mom")])
    t = turn(store)
    t.handle("cancel the reminder to call mom")
    t.handle("what's on my calendar today")
    assert t.cancelling is None and store.removed == []
    assert t.handle("yes") is None and store.removed == []


# -- listing questions about other lists -------------------------------------

def test_listing_question_about_a_shopping_list_is_not_the_calendar():
    t = turn(Store())
    for text in ("What's on my shopping list?", "what is on my grocery list",
                 "What did I spend on coffee?", "what's on my expenses list this week"):
        assert t.handle(text) is None, text


def test_calendar_listing_still_answers():
    reply = turn(Store()).handle("what's on my calendar today?")
    assert reply is not None and reply["status"] in ("done", "missing")


# -- parts of the day ----------------------------------------------------------

def test_a_meeting_at_a_bare_hour_in_the_morning_is_booked_without_a_question():
    store = Store()
    reply = turn(store).handle("schedule a meeting with Ann tomorrow at 10 in the morning")
    assert reply["status"] == "done", reply
    assert "10:00" in str(store.archives[MEETINGS][0])


def test_a_reminder_in_the_evening_is_proposed_at_the_evening_hour():
    t = turn(Store())
    reply = t.handle("remind me to take my pills at 9 in the evening tomorrow")
    assert reply["status"] == "pending_confirm", reply
    assert "9pm" in reply["text"], reply["text"]


# -- memory: referents, substrings and records --------------------------------

from organ.graph.memory_turn import MemoryTurn  # noqa: E402
from organ.internal.fact_recall import Reading, StatementStore  # noqa: E402


def memory_turn(*sentences):
    def reader(question, contexts):
        return [None for _ in contexts]
    t = MemoryTurn(StatementStore(primary=reader, secondary=reader))
    for sentence in sentences:
        t.handle(sentence)
    return t


def texts(t):
    return [s.text.casefold() for s in t.memory.list_all()]


def test_about_mexico_is_not_a_question_about_me():
    t = memory_turn("I live in Leeds")
    reply = t.handle("And what about Mexico?")
    assert reply is None or "Here is what you have told me" not in reply["text"], reply
    assert t.handle("tell me about me")["text"].startswith("Here is what you have told me")


def test_about_me_still_lists():
    t = memory_turn("I live in Leeds")
    assert "- I live in Leeds" in t.handle("what do you know about me?")["text"]


def test_expenses_and_bookings_are_not_saved_as_facts():
    t = memory_turn()
    for sentence in ("I spent 23 dollars on lunch today", "I also paid 45 dollars for gas",
                     "I have a dentist appointment tomorrow at 10 in the morning"):
        assert t.handle(sentence) is None, sentence
    assert texts(t) == []


def test_facts_are_still_saved_and_said_to_be_noted():
    t = memory_turn()
    reply = t.handle("My favorite color is teal")
    assert reply["status"] == "done" and "noted" in reply["text"], reply
    assert t.handle("My sister's birthday is on May 3")["status"] == "done"
    assert texts(t) == ["my favorite color is teal", "my sister's birthday is on may 3"]


def test_correction_goes_to_the_statement_it_names():
    t = memory_turn("My sister's name is Priya", "My timer is 10 minutes",
                    "My favorite color is green")
    asked = t.handle("Actually, make that 15 minutes")
    assert asked["status"] == "pending_confirm" and "My timer is 15 minutes" in asked["text"]
    assert "My sister's name" not in asked["text"]
    t.handle("yes")
    assert "my timer is 15 minutes" in texts(t) and "my sister's name is priya" in texts(t)


def test_a_correction_naming_nothing_saved_is_left_to_the_other_organs():
    t = memory_turn("My sister's name is Priya", "My timer is 10 minutes",
                    "My favorite color is green")
    for text in ("Make it shorter", "Make that every evening instead",
                 "Make it a bit more polite", "make it 9pm"):
        assert t.handle(text) is None, text
        assert t.pending is None, text
    assert texts(t) == ["my sister's name is priya", "my timer is 10 minutes",
                        "my favorite color is green"]


def test_a_correction_that_ties_two_statements_asks_which_one():
    t = memory_turn("My timer is 10 minutes", "My break is 5 minutes")
    asked = t.handle("Actually, make that 15 minutes")
    assert asked["status"] == "missing" and "Which fact should I change" in asked["text"]
    assert "My timer is 10 minutes" in asked["text"] and "My break" in asked["text"]
    assert t.pending is None and texts(t) == ["my timer is 10 minutes", "my break is 5 minutes"]


def test_correction_with_a_whole_new_sentence_replaces_the_fact():
    t = memory_turn("My sister's name is Priya", "My favorite color is green")
    proposed = t.handle("Actually, my sister's name is Ana")
    assert proposed["status"] == "pending_confirm"
    assert "My sister's name is Ana" in proposed["text"], proposed["text"]
    assert "is my sister" not in proposed["text"]
    t.handle("yes")
    assert "my sister's name is ana" in texts(t)


def test_a_correction_with_no_saved_statement_is_not_a_proposal():
    t = memory_turn()
    assert t.handle("Actually, make it blue") is None
    assert t.pending is None


def test_record_sentences_are_not_claimed_when_the_user_says_remember():
    t = memory_turn()
    reply = t.handle("remember that I paid 45 dollars for gas")
    assert reply["status"] == "done" and texts(t) == ["i paid 45 dollars for gas"]


def test_a_stated_appointment_with_a_time_is_booked_by_the_schedule():
    store = Store()
    t = turn(store)
    reply = t.handle("I have a dentist appointment tomorrow at 10 in the morning")
    assert reply is not None and reply["status"] == "done", reply
    assert len(store.archives[MEETINGS]) == 1
    assert store.archives[MEETINGS][0]["title"] == "Dentist appointment"
    assert t.handle("cancel my dentist appointment")["status"] == "pending_confirm"


def test_questions_and_spending_are_not_booked_by_the_schedule():
    store = Store()
    t = turn(store)
    asked = t.handle("What meeting do I have tomorrow at 10?")
    assert asked is None or asked["status"] != "pending_confirm"
    assert t.handle("I spent 23 dollars on lunch today") is None
    assert store.archives[MEETINGS] == [] and store.archives[JOBS] == []


# -- parts of the day in the reader -------------------------------------------

from organ.internal.timex import read_when  # noqa: E402

NOW_LONDON = datetime(2026, 12, 27, 8, 0, tzinfo=ZoneInfo("Europe/London"))


def test_a_bare_hour_takes_the_part_of_the_day_it_names():
    cases = {"at 10 in the morning tomorrow": (28, 10), "at 7 tonight": (27, 19),
             "at 9 in the evening": (27, 21), "at 10 at night": (27, 22),
             "at 7 in the morning": (28, 7), "at 1 in the afternoon tomorrow": (28, 13)}
    for text, (day, hour) in cases.items():
        reading = read_when(f"remind me {text}", NOW_LONDON)
        assert reading.problem is None and reading.start.hour == hour, (text, reading)
        assert reading.day.day == day, (text, reading)


def test_the_part_of_the_day_is_not_left_in_the_note():
    assert read_when("remind me to take my pills in the morning at 9", NOW_LONDON).rest \
        .strip() == "remind me to take my pills"


def test_a_bare_hour_with_no_part_of_the_day_stays_ambiguous():
    reading = read_when("remind me at 6 this afternoon", NOW_LONDON)
    assert reading.problem is not None and reading.start is None


def test_a_count_is_not_read_as_a_clock_time_in_the_morning():
    reading = read_when("I have 3 meetings in the morning", NOW_LONDON)
    assert reading.start is None and reading.problem is None


def test_a_whole_sentence_about_something_new_is_a_new_fact_not_a_correction():
    t = memory_turn("My favorite color is green")
    reply = t.handle("Actually, my sister's name is Ana")
    assert reply["status"] == "done", reply
    assert texts(t) == ["my favorite color is green", "my sister's name is ana"]
    assert t.pending is None


def test_remind_me_to_stop_drop_or_remove_is_a_new_reminder_not_a_cancel():
    for text in ("remind me to stop by the pharmacy at 5pm",
                 "remind me to drop off the kids at 8",
                 "set a reminder to remove the chicken at 5"):
        store = Store()
        reply = turn(store).handle(text)
        assert reply is not None and "find anything" not in reply["text"], (text, reply)
        assert store.removed == [], text


def test_dont_forget_is_not_a_cancel():
    store = Store(jobs=[reminder("j1", "call mom")])
    reply = turn(store).handle("don't forget my dentist appointment tomorrow at 10")
    assert reply is None or "find anything" not in reply["text"], reply
    assert store.removed == []


def test_bulk_cancel_names_one_item_and_removes_nothing():
    store = Store(jobs=[reminder("j1", "call mom"), reminder("j2", "water plants")])
    reply = turn(store).handle("delete all my reminders")
    assert reply["status"] == "ambiguous" and "one item at a time" in reply["text"], reply
    assert store.removed == [] and len(store.archives[JOBS]) == 2


def test_cancel_matches_whole_words_only():
    store = Store(jobs=[reminder("j1", "install printer")])
    reply = turn(store).handle("cancel the reminder about call")
    assert reply["status"] == "missing" and store.removed == []


def test_cancel_with_a_time_picks_the_item_at_that_time():
    store = Store(jobs=[reminder("j1", "call mom", hh=8), reminder("j2", "call mom", hh=18)])
    t = turn(store)
    assert t.handle("cancel my 6pm reminder to call mom")["status"] == "pending_confirm"
    t.handle("yes")
    assert store.removed == [(JOBS, "j2")]


class EngineFake:
    """The engine's job request and its confirm, and its cancel for a standing job."""

    def __init__(self, cancel_ok=True):
        self.calls = []
        self.cancel_ok = cancel_ok

    def handle(self, text, **kw):
        self.calls.append(text)
        if text.startswith("cancel reminder"):
            return {"status": "pending_confirm" if self.cancel_ok else "abstain"}
        if text == "confirm":
            return {"status": "done"}
        return {"status": "abstain"}


def test_a_reminder_is_cancelled_through_the_jobs_tool_and_its_confirm():
    from tool_system.api_graph_schedule import ControllerStore
    from datetime import timezone
    ctl = EngineFake()
    ControllerStore(ctl, timezone.utc).remove(JOBS, {"id": "j4", "kind": "remind"})
    assert ctl.calls == ["cancel reminder j4", "confirm"]


def test_a_reminder_cancel_the_engine_refuses_is_an_error_not_done():
    from tool_system.api_graph_schedule import ControllerStore
    from organ.internal.schedule import ScheduleError
    from datetime import timezone
    import pytest
    with pytest.raises(ScheduleError):
        ControllerStore(EngineFake(cancel_ok=False), timezone.utc).remove(
            JOBS, {"id": "j4", "kind": "remind"})


def test_an_unsupported_refusal_renders_without_a_subject():
    import string
    from core_py.voice_lines import catalog, say
    assert "refusal.unsupported" in catalog()["messages"]
    text = say(None, "refusal.unsupported")
    assert text and "{" not in text
    for key in catalog()["messages"]:
        if not key.startswith("refusal.") or not isinstance(catalog()["messages"][key], list):
            continue
        for frame in catalog()["messages"][key]:
            fields = {f for _, f, _, _ in string.Formatter().parse(frame) if f}
            if key == "refusal.unsupported":
                assert not fields, (key, frame)


def test_a_person_named_in_a_calendar_question_does_not_send_it_to_contacts():
    reply = turn(Store()).handle("What's on my calendar with Ana today?")
    assert reply is not None and reply["status"] in ("done", "missing"), reply


def test_the_other_domain_comes_from_the_registry_nouns_not_a_fixed_list():
    assert {"shopping", "spent", "expense"} <= OTHER
    assert "lunch" not in OTHER and "meeting" not in OTHER and "reminder" not in OTHER


def test_a_correction_about_a_colour_finds_the_colour_fact():
    t = memory_turn("My sister's name is Priya", "My timer is 10 minutes",
                    "My favorite color is green")
    asked = t.handle("Actually, make it blue")
    assert asked["status"] == "pending_confirm" and "color is blue" in asked["text"], asked
