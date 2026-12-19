#!/usr/bin/env python3
"""Pipeline creation UX: templates, plain-language composition, preview,
one-step creation, versioning, safe names, schedule phrases and the confirm
gate. Hermetic: a temporary workspace and a small general registry."""
import json
import os
import sys
import tempfile
import threading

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


import pipeline as pl  # noqa: E402
from rebartools.tool_ctl import ToolCtl  # noqa: E402

REG = {"tools": [
    {"name": "shopping", "keywords": ["shopping", "groceries"],
     "archive": "shopping.json",
     "actions": ["create", "query", "edit", "delete"], "id_prefix": "g",
     "fields": {"title": "keyword", "quantity": "number"},
     "required": ["title"], "nouns": {"specific": [], "generic": ["groceries"]},
     "phrasing": [["buy {title}", {"quantity": "quantity {v}"}]]},
    {"name": "meetings", "keywords": ["meeting", "calendar", "appointment"],
     "archive": "meetings.json",
     "actions": ["create", "query", "edit", "delete"], "id_prefix": "m",
     "fields": {"title": "keyword", "contact": "person", "date": "date"},
     "required": ["title"], "nouns": {"specific": [], "generic": ["meeting"]}},
    {"name": "notes", "keywords": ["memo"], "archive": "notes.json",
     "actions": ["create", "query"], "id_prefix": "n",
     "fields": {"title": "keyword"},
     "nouns": {"specific": [], "generic": []}},
]}

ctl = ToolCtl(user="pipecreate", data=tempfile.mkdtemp(), registry=REG)

# --- templates -------------------------------------------------------------
names = {t["name"] for t in pl.templates()}
check("templates are discoverable",
      {"chain", "create_then_verify", "daily_query"} <= names, names)
built = pl.from_template("create_then_verify",
                         {"tool": "shopping", "values": {"title": "milk"}})
check("template expands steps and a live id reference",
      built["steps"][0]["args"] == {"title": "milk"}
      and built["steps"][1]["args"]["id"] == "${s1.record.id}"
      and built["steps"][1]["depends_on"] == ["s1"], built)
try:
    pl.from_template("create_then_verify", {"tool": "shopping"})
    missing_refused = False
except ValueError as exc:
    missing_refused = "values" in str(exc)
check("a template refuses to leave a literal placeholder",
      missing_refused)
try:
    pl.from_template("no_such_template")
    unknown_refused = False
except ValueError as exc:
    unknown_refused = "unknown template" in str(exc)
check("an unknown template names the known ones", unknown_refused)

# --- plain-language composition -------------------------------------------
out = pl.compose_pipeline("add milk to shopping", ctl.tools)
check("a request becomes a create step with its value",
      out["ok"] and out["pipeline"]["steps"][0]["action"] == "create"
      and out["pipeline"]["steps"][0]["args"].get("title") == "milk", out)
out = pl.compose_pipeline(
    'create a meeting titled "standup" with bob@example.com on 2026-12-20',
    ctl.tools)
args = out["pipeline"]["steps"][0]["args"]
check("contact and date values land in the right fields",
      out["ok"] and args.get("title") == "standup"
      and args.get("contact") == "bob@example.com"
      and args.get("date") == "2026-12-20", out)
out = pl.compose_pipeline("buy eggs then list shopping", ctl.tools)
check("a sequence becomes chained steps",
      out["ok"] and len(out["pipeline"]["steps"]) == 2
      and out["pipeline"]["steps"][0]["args"].get("title") == "eggs"
      and out["pipeline"]["steps"][1]["depends_on"] == ["s1"], out)
out = pl.compose_pipeline("every day at 9 list meetings", ctl.tools)
check("a schedule phrase is separated from the steps",
      out["pipeline"]["schedule"] == {"every": "day", "at": "09:00"}
      and out["pipeline"]["steps"][0]["tool"] == "meetings", out)
out = pl.compose_pipeline("delete the shopping record", ctl.tools)
check("a delete with no target asks instead of guessing",
      not out["ok"] and any("deleted" in n for n in out["needs"]), out)


def ambiguous(request):
    return pl.compose_pipeline(request, [
        {"name": "alpha", "keywords": ["thing"], "actions": ["create"],
         "fields": {"title": "keyword"}},
        {"name": "beta", "keywords": ["thing"], "actions": ["create"],
         "fields": {"title": "keyword"}}])


out = ambiguous("add a thing")
check("a tie between tools is a question, not a guess",
      not out["ok"] and any("alpha" in n and "beta" in n for n in out["needs"]),
      out)

# --- preview / validation --------------------------------------------------
bad = {"name": "bad", "steps": [
    {"id": "s1", "tool": "shopping", "args": {"title": "x"},
     "depends_on": ["s9"]}]}
prev = pl.preview_pipeline(bad, ctl=ctl)
check("preview reports violations and a fix for each",
      not prev["ok"]
      and any("unknown dependency s9" in v for v in prev["violations"])
      and any(f["fix"] for f in prev["fixes"]), prev)
before = ctl._read("shopping")
pl.preview_pipeline({"name": "ok", "steps": [
    {"id": "s1", "tool": "shopping", "action": "create",
     "args": {"title": "not written"}}]}, ctl=ctl)
check("preview executes nothing", ctl._read("shopping") == before)
check("preview names the risk of a destructive step",
      pl.preview_pipeline({"name": "d", "steps": [
          {"id": "s1", "tool": "shopping", "action": "delete",
           "args": {"id": "g1"}}]}, ctl=ctl)["summary"]["needs_approval"])

# --- one-step creation, versioning, history --------------------------------
made = pl.create_pipeline(
    ctl, template="daily_query", params={"tool": "meetings", "at": "08:30"},
    name="Morning check")
check("creation sanitises the name and saves the file",
      made["ok"] and made["pipeline"]["name"] == "Morning-check"
      and os.path.isfile(made["path"])
      and "Morning-check" in pl.list_pipelines(ctl), made)
check("the saved file round-trips",
      pl.load_pipeline(ctl, "Morning-check")["schedule"]["at"] == "08:30")
loaded_before = pl.load_pipeline(ctl, "Morning-check")
updated = pl.update_pipeline(ctl, "Morning-check",
                             {"schedule": {"every": "day", "at": "07:00"}})
check("update bumps the version and keeps the old one in history",
      updated["pipeline"]["version"] == loaded_before["version"] + 1
      and len(pl.pipeline_history(ctl, "Morning-check")) >= 1,
      (updated, pl.pipeline_history(ctl, "Morning-check")))
copy = pl.duplicate_pipeline(ctl, "Morning-check", "evening-check")
check("duplicate is a fresh version 1 with its own name",
      copy["pipeline"]["name"] == "evening-check"
      and copy["pipeline"]["version"] == 1
      and pl.load_pipeline(ctl, "evening-check")["steps"]
      == pl.load_pipeline(ctl, "Morning-check")["steps"])
pl.create_pipeline(ctl, template="daily_query",
                   params={"tool": "meetings"}, name="concurrent")
errors = []


def bump(i):
    try:
        pl.update_pipeline(ctl, "concurrent",
                           {"schedule": {"every": "day",
                                         "at": "%02d:00" % i}})
    except Exception as exc:                 # pragma: no cover - failure path
        errors.append(exc)


threads = [threading.Thread(target=bump, args=(i,)) for i in range(6)]
for t in threads:
    t.start()
for t in threads:
    t.join()
check("concurrent updates lose no version",
      not errors and pl.load_pipeline(ctl, "concurrent")["version"] == 7,
      (errors, pl.load_pipeline(ctl, "concurrent").get("version")))
pl.delete_pipeline(ctl, "evening-check")
check("delete removes the file but keeps its history",
      "evening-check" not in pl.list_pipelines(ctl)
      and bool(pl.pipeline_history(ctl, "evening-check")))
dry = pl.create_pipeline(ctl, request="list meetings", name="dry", dry_run=True)
check("a dry run saves nothing",
      dry["ok"] and dry.get("dry_run") and "dry" not in pl.list_pipelines(ctl),
      dry)
invalid = pl.create_pipeline(
    ctl, steps=[{"id": "s1", "tool": "shopping", "action": "create",
                 "args": {}}], name="invalid")
check("an invalid pipeline is refused with a fix, and not saved",
      not invalid["ok"] and invalid["fixes"]
      and "invalid" not in pl.list_pipelines(ctl), invalid)

# --- names are paths -------------------------------------------------------
check("a traversal name is reduced to a file name",
      pl.pipeline_name("../../etc/passwd") == "etc-passwd",
      pl.pipeline_name("../../etc/passwd"))
try:
    pl.load_pipeline(ctl, "../secrets")
    traversal_refused = False
except ValueError as exc:
    traversal_refused = "invalid pipeline name" in str(exc)
check("loading a traversal name is refused", traversal_refused)

# --- schedule phrases ------------------------------------------------------
check("daily phrase", pl.parse_schedule("every day at 9")
      == {"every": "day", "at": "09:00"})
check("weekday phrase becomes cron",
      pl.parse_schedule("weekdays at 18:30") == {"cron": "30 18 * * 1-5"})
check("interval phrase", pl.parse_schedule("every 6 hours")
      == {"every": "interval_hours", "hours": 6})
check("a cron expression passes through",
      pl.parse_schedule("0 9 * * 1-5") == {"cron": "0 9 * * 1-5"})
check("an empty schedule is refused",
      pl.validate_schedule({}) == ["schedule needs cron or every"])

# --- substitution types and paths -----------------------------------------
props = {"properties": {"n": {"type": "integer"},
                        "when": {"type": "string"}}}
got = pl._substitute({"n": "${s1}", "when": "${s1}"}, {"s1": "6"}, props)
check("a whole-template value takes the declared type",
      got == {"n": 6, "when": "6"}, got)
check("mixed text stays text",
      pl._substitute("n=${s1}", {"s1": "6"}) == "n=6")
check("a dotted path reads nested results",
      pl._substitute({"id": "${s1.records.0.id}"},
                     {"s1": json.dumps({"records": [{"id": "r1"}]})})
      == {"id": "r1"})

# --- confirm gate ----------------------------------------------------------
gated = {"name": "gated", "version": 1, "steps": [
    {"id": "s1", "tool": "shopping", "action": "create",
     "args": {"title": "gated"}, "confirm": True}]}
before = [r.get("title") for r in ctl._read("shopping")]
first = pl.run_pipeline(ctl, gated)
check("an unapproved step stops before mutating",
      first["status"] == "awaiting_approval"
      and [r.get("title") for r in ctl._read("shopping")] == before, first)
second = pl.run_pipeline(ctl, gated, approved=True)
check("approval lets it run",
      second["status"] == "done"
      and "gated" in [r.get("title") for r in ctl._read("shopping")], second)

# --- malformed input -------------------------------------------------------
check("a non-object pipeline is a violation, not a crash",
      not pl.preview_pipeline("nope")["ok"])
check("steps that are not a list are a violation",
      not pl.preview_pipeline({"steps": "nope"})["ok"])
check("a condition on a non-dependency is reported",
      not pl.validate_pipeline({"steps": [
          {"id": "s1", "tool": "shopping"},
          {"id": "s2", "tool": "shopping", "condition": {
              "step": "s1", "result_ok": True}}]})["valid"])

print("\n%d fail(s)" % fails)
sys.exit(1 if fails else 0)
