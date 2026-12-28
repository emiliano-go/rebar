"""Schedule turns over the graph: what it owns, what it asks, what it confirms."""
import json
from datetime import datetime
from zoneinfo import ZoneInfo

from organ.graph.schedule_turn import ScheduleTurn
from organ.internal.schedule import MEETINGS, JOBS

TZ = ZoneInfo("Europe/Madrid")
NOW = datetime(2026, 12, 27, 10, 0, tzinfo=TZ)


class MemoryStore:
    def __init__(self):
        self.archives = {MEETINGS: [], JOBS: []}

    def load(self, archive):
        return [dict(row) for row in self.archives[archive]]

    def create(self, archive, record):
        row = dict(record, id=("m" if archive == MEETINGS else "j")
                   + str(len(self.archives[archive]) + 1))
        self.archives[archive] = self.archives[archive] + [row]
        return dict(row)


def turn(store=None, now=NOW):
    return ScheduleTurn(store or MemoryStore(), lambda: now, TZ)


def test_unrelated_messages_are_not_ours():
    t = turn()
    for text in ("what's the weather", "Hi there", "add bananas to my shopping list at 5pm",
                 "tell me a joke"):
        assert t.handle(text) is None, text


def test_a_stated_meeting_is_saved_and_confirmed_briefly():
    store = MemoryStore()
    reply = turn(store).handle("schedule a meeting with Ann tomorrow at 3pm")
    assert reply["status"] == "done"
    assert all(p in reply["text"] for p in ('Meeting with Ann', 'tomorrow at 3pm')), reply["text"]
    assert store.archives[MEETINGS][0]["date"] == "2026-12-28"
    assert store.archives[MEETINGS][0]["who"] == "Ann"


def test_missing_time_gets_one_question_and_the_answer_completes_it():
    store = MemoryStore()
    t = turn(store)
    asked = t.handle("schedule a meeting with Ann tomorrow")
    assert asked["status"] == "missing" and asked["text"] == "What time is it?"
    assert asked["question"]["question"] == "What time is it?"
    assert store.archives[MEETINGS] == []
    done = t.handle("at 4pm")
    assert all(p in done["text"] for p in ('Meeting with Ann', 'tomorrow at 4pm')), done["text"]


def test_time_only_booking_means_its_next_occurrence_and_says_the_day():
    text = turn().handle("schedule a call at 4pm")["text"]
    assert all(p in text for p in ('Call', 'today at 4pm')), text


def test_missing_day_for_a_meeting_asks_which_day():
    t = turn()
    t.handle("schedule a meeting with Ann")
    assert "Which day" in t.handle("at 4pm")["text"]


def test_ambiguous_clock_time_offers_a_pick_then_re_reads_the_request():
    store = MemoryStore()
    t = turn(store)
    pick = t.handle("remind me to call mom on the 3rd at 9")
    assert pick["status"] == "ambiguous"
    assert pick["question"]["options"] == ["9am", "9pm"]
    confirm = t.handle("9pm")
    assert confirm["status"] == "pending_confirm"
    assert all(p in confirm["text"] for p in ('call mom', 'Sun 3 Jan at 9pm', 'yes')), confirm["text"]
    assert store.archives[JOBS] == []  # nothing runs until the user says yes


def test_reminder_is_saved_only_after_yes_and_is_a_job_record():
    store = MemoryStore()
    t = turn(store)
    t.handle("remind me to water the plants every day at 8am")
    assert store.archives[JOBS] == []
    done = t.handle("yes")
    assert all(p in done["text"] for p in ('water the plants', 'every day at 8am')), done["text"]
    job = store.archives[JOBS][0]
    assert job["kind"] == "remind" and job["note"] == "water the plants"
    assert job["schedule"] == {"kind": "daily", "hh": 8, "mm": 0}


def test_no_drops_a_pending_reminder():
    store = MemoryStore()
    t = turn(store)
    t.handle("remind me at 3pm to stretch")
    assert "won't set it" in t.handle("no")["text"]
    assert store.archives[JOBS] == []


def test_question_card_answer_is_read_from_its_json():
    t = turn()
    t.handle("schedule a meeting with Ann tomorrow")
    reply = t.handle(json.dumps({"answers": [{"id": "answer", "selected": ["4pm"]}]}))
    assert all(p in reply["text"] for p in ('Meeting with Ann', 'tomorrow at 4pm')), reply["text"]


def test_what_do_i_have_merges_meetings_and_reminders_for_the_period():
    store = MemoryStore()
    t = turn(store)
    t.handle("schedule a meeting with Ann tomorrow at 3pm")
    t.handle("remind me to call mom tomorrow at 9am")
    t.handle("yes")
    reply = t.handle("what do I have tomorrow?")
    assert reply["text"].split(":\n\n")[0].lower().endswith("tomorrow")
    assert reply["text"].endswith("- 9am call mom (reminder)\n- 3pm Meeting with Ann")


def test_empty_period_says_nothing_is_scheduled():
    text = turn().handle("what do I have next week")["text"]
    assert all(p in text for p in ('nothing scheduled', 'next week')), text


def test_days_until_a_date_and_a_saved_item():
    store = MemoryStore()
    t = turn(store)
    text = t.handle("how many days until 2027-01-01")["text"]
    assert all(p in text for p in ("5 days until 2027-01-01", "Fri 1 Jan")), text
    t.handle("schedule a dentist on the 4th at 10am")
    reply = t.handle("how many days until dentist")
    assert all(p in reply["text"] for p in ('8 days until Dentist', 'Mon 4 Jan')), reply["text"]


def test_days_until_something_unknown_asks_for_the_date():
    assert turn().handle("how many days until the trip")["text"] == \
        "I have no date for the trip. Give me the date."


def test_repeating_meeting_is_not_stored_as_a_single_one():
    store = MemoryStore()
    reply = turn(store).handle("every friday schedule a review at 10am")
    assert reply["status"] == "abstain" and "single meetings" in reply["text"]
    assert store.archives[MEETINGS] == []


def test_end_time_is_said_as_not_saved():
    store = MemoryStore()
    reply = turn(store).handle("schedule a call with Lee tomorrow 9-10am")
    assert all(p in reply["text"] for p in ('Call with Lee', 'tomorrow at 9am', 'end time')), reply["text"]
    assert "end" not in store.archives[MEETINGS][0]


def test_weekly_reminder_is_refused_with_the_supported_choices():
    reply = turn().handle("remind me every monday at 8am to plan")
    assert reply["status"] == "abstain"
    assert "daily or on weekdays" in reply["text"]


def test_standing_jobs_questions_are_left_to_the_jobs_tools():
    assert turn().handle("what jobs do I have") is None
    assert turn().handle("list my digests") is None


def test_the_note_drops_the_words_that_were_around_the_when():
    store = MemoryStore()
    t = turn(store)
    t.handle("remind me on 12/05 at 9am to file taxes")
    t.handle("Sun 5 Dec")
    text = t.handle("yes")["text"]
    assert all(p in text for p in ('file taxes', 'Sun 5 Dec at 9am')), text


def test_money_is_not_a_calendar_event_but_times_still_book():
    from organ.graph.schedule_turn import _MONEY

    for text in ("add coffee 4.50 today", "add a 45 euro expense for lunch"):
        assert _MONEY.search(text), text
    for text in ("add lunch with ana at 12.30 friday", "book dinner 9.30am monday", "add coffee with bo tomorrow at 10"):
        assert not _MONEY.search(text), text
