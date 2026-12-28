"""Meetings and reminders: stored in the record archives, queried with recurrence."""
from datetime import date, time
from zoneinfo import ZoneInfo

import pytest

from organ.internal import schedule as sched

TZ = ZoneInfo("Europe/Madrid")


class MemoryStore:
    def __init__(self):
        self.archives = {"meetings": [], "jobs": []}
        self.created = []

    def load(self, archive):
        return [dict(row) for row in self.archives[archive]]

    def create(self, archive, record):
        row = dict(record, id=("m" if archive == "meetings" else "j")
                   + str(len(self.archives[archive]) + 1))
        self.archives[archive] = self.archives[archive] + [row]
        self.created.append(archive)
        return dict(row)


def test_meeting_is_created_with_the_meetings_record_fields():
    store = MemoryStore()
    record = sched.add_meeting(store, title="Standup", day=date(2026, 12, 28), start=time(9),
                               who="Ann")
    assert record == {"id": "m1", "title": "Standup", "date": "2026-12-28", "time": "09:00",
                      "who": "Ann"}
    assert store.created == ["meetings"]


def test_meeting_without_a_time_is_refused():
    with pytest.raises(sched.ScheduleError) as error:
        sched.add_meeting(MemoryStore(), title="Standup", day=date(2026, 12, 28), start=None)
    assert error.value.reason == "missing_time"


def test_reminder_schedule_shapes_are_the_ones_the_jobs_runner_runs():
    once = sched.reminder_schedule(date(2026, 12, 28), time(15), None, TZ)
    assert once["kind"] == "once" and once["ts"] > 0
    assert sched.reminder_schedule(date(2026, 12, 28), time(8), "daily", TZ) == {
        "kind": "daily", "hh": 8, "mm": 0}
    assert sched.reminder_schedule(date(2026, 12, 28), time(8), "weekdays", TZ)["kind"] == \
        "weekdays"


def test_weekly_and_monthly_reminders_are_refused_not_stored_as_something_else():
    with pytest.raises(sched.ScheduleError) as weekly:
        sched.reminder_schedule(date(2026, 12, 28), time(8), "weekly:0", TZ)
    assert weekly.value.reason == "unsupported_recurrence"
    with pytest.raises(sched.ScheduleError) as missing:
        sched.reminder_schedule(date(2026, 12, 28), None, None, TZ)
    assert missing.value.reason == "missing_time"


def test_query_merges_meetings_and_reminders_in_order():
    store = MemoryStore()
    sched.add_meeting(store, title="Dentist", day=date(2026, 12, 28), start=time(16, 30))
    sched.add_reminder(store, note="call mom",
                       schedule=sched.reminder_schedule(date(2026, 12, 28), time(9), None, TZ))
    entries = sched.query(store, date(2026, 12, 28), date(2026, 12, 28), TZ)
    assert [(e.kind, e.title) for e in entries] == [("reminder", "call mom"),
                                                     ("meeting", "Dentist")]


def test_recurring_meeting_expands_on_its_days_and_not_before_its_first_day():
    store = MemoryStore()
    store.archives["meetings"] = [{"id": "m1", "title": "Standup", "date": "2026-12-28",
                                   "time": "09:00", "repeat": "weekly:0"}]
    days = [e.day for e in sched.query(store, date(2026, 12, 21), date(2027, 1, 11), TZ)]
    assert days == [date(2026, 12, 28), date(2027, 1, 4), date(2027, 1, 11)]


def test_daily_reminder_expands_and_respects_the_floor_for_the_past():
    store = MemoryStore()
    sched.add_reminder(store, note="water plants",
                       schedule=sched.reminder_schedule(date(2026, 12, 1), time(8), "daily", TZ))
    entries = sched.query(store, date(2026, 12, 25), date(2026, 12, 28), TZ,
                          floor=date(2026, 12, 27))
    assert [e.day for e in entries] == [date(2026, 12, 27), date(2026, 12, 28)]


def test_one_off_reminder_outside_the_period_is_not_listed():
    store = MemoryStore()
    sched.add_reminder(store, note="later",
                       schedule=sched.reminder_schedule(date(2027, 2, 1), time(8), None, TZ))
    assert sched.query(store, date(2026, 12, 27), date(2026, 12, 28), TZ) == []


def test_find_matches_titles_and_reports_ambiguity_by_record():
    store = MemoryStore()
    sched.add_meeting(store, title="Standup", day=date(2027, 1, 4), start=time(9))
    sched.add_meeting(store, title="Standup review", day=date(2027, 2, 1), start=time(9))
    found = sched.find(store, "standup", date(2026, 12, 27), TZ)
    assert {e.ref for e in found} == {"m1", "m2"}
    assert sched.find(store, "", date(2026, 12, 27), TZ) == []


def test_query_refuses_an_empty_period():
    with pytest.raises(sched.ScheduleError):
        sched.query(MemoryStore(), date(2026, 12, 28), date(2026, 12, 27), TZ)
