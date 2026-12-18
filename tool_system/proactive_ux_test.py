#!/usr/bin/env python3
"""Proactive UX contract units: quiet hours, task views, cancel, ack.

The end-to-end HTTP flow lives in proactive_api_test.py; these gates pin the
pure helpers it relies on, so a failure names the rule instead of a widget.
"""
import datetime
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ["REBAR_TZ"] = "UTC"

fails = 0


def check(name, cond, extra=""):
    global fails
    print(("ok   " if cond else "FAIL ") + name
          + ("" if cond else " :: " + str(extra)[:300]))
    if not cond:
        fails += 1


import proactive as pa  # noqa: E402
from rebartools.tool_ctl import ToolCtl  # noqa: E402

UTC = datetime.timezone.utc
ctl = ToolCtl(user="uxprotest", data=tempfile.mkdtemp())

# --- quiet hours ----------------------------------------------------------
defaults = pa.quiet_hours(ctl)
check("quiet hours default to off in the workspace zone",
      defaults["enabled"] is False and defaults["timezone"] == "UTC",
      defaults)
with_zone = pa.validate_quiet_hours(
    {"enabled": True, "start": "22:00", "end": "7:30",
     "timezone": "America/Montevideo"})
check("quiet hours normalise their times and keep the zone",
      with_zone == {"enabled": True, "start": "22:00", "end": "07:30",
                    "timezone": "America/Montevideo"}, with_zone)
for bad, why in (({"start": "25:00", "end": "07:00"}, "range"),
                 ({"start": "8", "end": "07:00"}, "shape"),
                 ({"start": "08:00", "end": "08:00"}, "same"),
                 ({"start": "08:00", "end": "09:00",
                   "timezone": "Nowhere/Land"}, "zone")):
    try:
        pa.validate_quiet_hours(dict({"enabled": True}, **bad))
        refused = False
    except ValueError:
        refused = True
    check("quiet hours refuse %s" % why, refused, bad)

ctl._settings_save({pa.QUIET_HOURS_KEY: {
    "enabled": True, "start": "22:00", "end": "07:00", "timezone": "UTC"}})
late = datetime.datetime(2026, 12, 18, 23, 0, tzinfo=UTC)
early = datetime.datetime(2026, 12, 18, 6, 0, tzinfo=UTC)
noon = datetime.datetime(2026, 12, 18, 12, 0, tzinfo=UTC)
check("a window that wraps midnight is quiet on both sides",
      pa.in_quiet_hours(ctl, late) and pa.in_quiet_hours(ctl, early)
      and not pa.in_quiet_hours(ctl, noon), (late, early, noon))
check("the quiet window end is the next local end time",
      pa.quiet_window_end(ctl, late) == datetime.datetime(
          2026, 12, 19, 7, 0, tzinfo=UTC),
      pa.quiet_window_end(ctl, late))

# --- notifications: held in quiet hours, released after -------------------
# The add uses the real clock, so this window covers it; the checks below
# read the stored end rather than assuming a date.
ctl._settings_save({pa.QUIET_HOURS_KEY: {
    "enabled": True, "start": "00:00", "end": "23:59", "timezone": "UTC"}})
held = pa.add_notification(ctl, "task", "Held note", status="failed")
held_until = pa._parse_dt(held.get("quiet_until"))
check("a note raised in quiet hours is held",
      held_until is not None, held)
check("a held note is not delivered while quiet",
      all(n["id"] != held["id"] for n in pa.notifications(
          ctl, now=held_until - datetime.timedelta(minutes=1))),
      pa.notifications(ctl, now=held_until - datetime.timedelta(minutes=1)))
check("a held note is still in the archive",
      any(n["id"] == held["id"] for n in pa.notifications(
          ctl, include_read=True, include_quiet=True)),
      pa.notifications(ctl, include_read=True, include_quiet=True))
check("a held note is delivered after the window",
      any(n["id"] == held["id"] for n in pa.notifications(
          ctl, now=held_until + datetime.timedelta(minutes=1))),
      pa.notifications(ctl, now=held_until + datetime.timedelta(minutes=1)))
urgent = pa.add_notification(ctl, "task", "Approval note",
                            status="awaiting_approval")
check("approval still bypasses quiet hours",
      urgent.get("quiet_until") is None, urgent)

acked = pa.acknowledge_notifications(ctl, [held["id"]])
archive = pa.notifications(ctl, include_read=True, include_quiet=True)
check("ack marks read and acknowledged",
      all(n["id"] != held["id"] for n in acked)
      and any(n["id"] == held["id"] and n["acknowledged"]
              and n["read"] for n in archive), archive)
pa.acknowledge_notifications(ctl, [urgent["id"]], dismiss=True)
check("ack with dismiss removes the note",
      all(n["id"] != urgent["id"] for n in pa.notifications(
          ctl, include_read=True, include_quiet=True)),
      pa.notifications(ctl, include_read=True, include_quiet=True))

# --- task views, cancel and resume ---------------------------------------
ctl._settings_save({"rebar_proactive_mode": "act"})
task = pa.save_task(ctl, {
    "name": "Hourly",
    "trigger": {"type": "time", "schedule": {
        "every": "interval_hours", "hours": 1}},
    "recipe": {"kind": "brief"},
    "last_run": "2026-12-18T10:00:00+00:00"})
view = pa.task_view(ctl, task, now=datetime.datetime(
    2026, 12, 18, 12, 0, tzinfo=UTC))
check("a task view carries zone, next run and state",
      view["timezone"] == "UTC" and view["next_run"] == "2026-12-18T13:00:00+00:00"
      and view["due"] is True and view["state"] == "active"
      and view["needs_approval"] is False, view)
cancelled = pa.cancel_task(ctl, task["id"])
check("cancel keeps the task but pauses it",
      cancelled is not None and cancelled["enabled"] is False
      and cancelled["state"] == "paused"
      and cancelled["paused_reason"] == "cancelled", cancelled)
resumed = pa.set_task_enabled(ctl, task["id"], True)
check("resume clears the cancel reason",
      resumed["enabled"] is True and resumed["paused_reason"] == ""
      and resumed["state"] == "active", resumed)

needs = pa.save_task(ctl, {
    "name": "Needs approval",
    "trigger": {"type": "time", "schedule": {"every": "day", "at": "09:00"}},
    "recipe": {"kind": "ask", "text": "summarise", "requires_approval": True}})
check("an unapproved task is visibly waiting",
      pa.task_view(ctl, needs)["state"] == "awaiting_approval"
      and pa.task_view(ctl, needs)["needs_approval"] is True,
      pa.task_view(ctl, needs))

print("\n%d fail(s)" % fails)
sys.exit(1 if fails else 0)
