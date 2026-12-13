#!/usr/bin/env python3
"""Proactive system tests (roadmap Phase 6): detection ladder,
approve/schedule, permission-tier ticks. Hermetic."""
import datetime
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
os.environ.setdefault("REBAR_TOTEM", "0")

fails = 0


def check(name, cond, extra=""):
    global fails
    print(("ok   " if cond else "FAIL ") + name
          + ("" if cond else " :: " + str(extra)[:200]))
    if not cond:
        fails += 1


import pipeline as pl  # noqa: E402
import proactive as pa  # noqa: E402
from rebartools.tool_ctl import ToolCtl  # noqa: E402

ctl = ToolCtl(user="protest", data=tempfile.mkdtemp())

entries = []
for i in range(6):
    entries.append({"tool": "lookup", "action": "search", "status": "done",
                    "ts": "2026-12-%02dT09:00:00+00:00" % (i + 1)})
    entries.append({"tool": "fetch", "action": "get", "status": "done",
                    "ts": "2026-12-%02dT09:01:00+00:00" % (i + 1)})
for i in range(3):
    entries.append({"tool": "clock", "action": "read", "status": "done",
                    "ts": "2026-12-%02dT10:00:00+00:00" % (i + 1)})

found = pa.detect(entries)
by_steps = {tuple((s["tool"], s["action"]) for s in c["steps"]): c
            for c in found}
pair = by_steps.get((("lookup", "search"), ("fetch", "get")))
check("detector finds repeated pair at established level",
      pair is not None and pair["count"] == 6
      and pair["confidence"] == "established"
      and pair["success_rate"] == 1.0, found)
single = by_steps.get((("clock", "read"),))
check("detector finds suspected single",
      single is not None and single["confidence"] == "suspected", found)

ctl._settings_load = lambda: {}
cards = pa.cards(ctl, entries)
card = next((c for c in cards if c["id"] == pair["id"]), None)
check("established pattern promoted to suggested card",
      card is not None and card["state"] == "suggested"
      and card["evidence"], cards)

approved = pa.approve(ctl, pair["id"], entries)
check("approve transitions state",
      approved is not None and approved["state"] == "approved", approved)
pipe = pa.schedule_pipeline(ctl, pair["id"],
                             {"every": "day", "at": "09:00"}, entries)
check("schedule saves pipeline file",
      pipe is not None and "proactive_" in pipe["name"]
      and pipe["name"] in pl.list_pipelines(ctl), pipe)

# observe tick: due pipeline is NOT executed
ctl._settings_load = lambda: {"rebar_proactive_mode": "observe"}
r = pa.tick(ctl)
check("observe mode executes nothing", r["actions"] == [], r)

# prepare tick: validates only
ctl._settings_load = lambda: {"rebar_proactive_mode": "prepare"}
r = pa.tick(ctl, now=datetime.datetime(2026, 12, 14, 10, 0,
                                       tzinfo=datetime.timezone.utc))
check("prepare mode validates due pipeline",
      len(r["actions"]) == 1 and r["actions"][0]["action"] == "prepared"
      and r["actions"][0]["valid"] is True, r)

print("\n%d fail(s)" % fails)
sys.exit(1 if fails else 0)
