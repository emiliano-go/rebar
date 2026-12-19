#!/usr/bin/env python3
"""Pipeline stress gates: schedules, names, malformed plans, concurrency.

Complements pipeline_test.py with the cases that used to crash, silently
never run, or lose data:

  * chaining a template step onto a caller-supplied step id;
  * "N/step" cron fields, a null weekday, DST gaps/overlaps, dom/dow OR;
  * five plain words being read as a cron expression;
  * a non-list depends_on or a non-object args in a persisted pipeline;
  * duplicate step ids at run time (the second step silently never ran);
  * history files of "a" being pruned/listed as "a.b"'s;
  * concurrent updates losing a version, and a failed atomic write leaving
    a temporary file or a truncated pipeline.

Hermetic: every controller gets its own temp data root.
"""
import datetime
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
import mcp_client as mc  # noqa: E402
from rebartools.tool_ctl import ToolCtl  # noqa: E402

UTC = datetime.timezone.utc


def new_ctl(name):
    return ToolCtl(user=name, data=tempfile.mkdtemp())


# --- template chaining follows the actual previous step id ---------------
chained = pl.normalize_pipeline({
    "name": "chain", "steps": [
        {"id": "fetch", "tool": "lookup"},
        {"id": "store", "tool": "lookup"}]})
check("a chained step depends on the previous step's real id",
      chained["steps"][1]["depends_on"] == ["fetch"]
      and pl.validate_pipeline(chained)["valid"], chained)
from_chain = pl.from_template("chain", {"steps": [
    {"id": "fetch", "tool": "lookup", "action": "query", "args": {}},
    {"id": "store", "tool": "lookup", "action": "create",
     "args": {"item": "${fetch.item}"}}]})
check("a chain template with custom ids is valid",
      from_chain["steps"][1]["depends_on"] == ["fetch"]
      and pl.validate_pipeline(from_chain)["valid"], from_chain)
created = pl.from_template("create_then_verify",
                           {"tool": "shopping", "values": {"item": "milk"}})
check("create_then_verify templates the created id",
      created["steps"][1]["args"] == {"id": "${s1.record.id}"}
      and created["steps"][1]["condition"] == {"step": "s1",
                                               "result_ok": True}, created)
try:
    pl.from_template("create_then_verify", {"tool": "shopping"})
    missing_param = None
except ValueError as exc:
    missing_param = exc
check("a template names its missing parameter", missing_param is not None
      and "values" in str(missing_param), missing_param)
try:
    pl.from_template("no-such-template")
    unknown_template = None
except ValueError as exc:
    unknown_template = exc
check("an unknown template is refused, not guessed",
      unknown_template is not None, unknown_template)
try:
    pl.from_template("daily_query", 5)
    bad_params = None
except ValueError as exc:
    bad_params = exc
check("non-object template params are refused, not a TypeError",
      bad_params is not None, bad_params)
daily = pl.from_template("daily_query", {"tool": "shopping"})
check("daily_query carries its schedule",
      daily["schedule"] == {"every": "day", "at": "09:00"}, daily)

# --- cron and schedule arithmetic ----------------------------------------
after = datetime.datetime(2026, 12, 14, 10, 0, tzinfo=UTC)
check("a stepped cron field expands to the field maximum",
      sorted(pl._cron_fields("5/15 * * * *")[0]) == [5, 20, 35, 50],
      sorted(pl._cron_fields("5/15 * * * *")[0]))
check("a stepped minute is honoured by next_run",
      pl.next_run({"cron": "5/15 * * * *"}, after)
      == datetime.datetime(2026, 12, 14, 10, 5, tzinfo=UTC))
check("dom and dow are OR-ed when both are restricted",
      pl.next_run({"cron": "0 9 1 * 1"},
                  datetime.datetime(2026, 12, 1, 10, 0, tzinfo=UTC))
      == datetime.datetime(2026, 12, 7, 9, 0, tzinfo=UTC)
      and pl.next_run({"cron": "0 9 1 * 1"},
                      datetime.datetime(2026, 12, 31, 10, 0, tzinfo=UTC))
      == datetime.datetime(2027, 1, 1, 9, 0, tzinfo=UTC))
check("a leap-day cron is reachable across four years",
      pl.next_run({"cron": "30 9 29 2 *"},
                  datetime.datetime(2028, 3, 1, tzinfo=UTC))
      == datetime.datetime(2032, 2, 29, 9, 30, tzinfo=UTC))
check("a null weekday means the default, not never due",
      pl.next_run({"every": "week", "weekday": None, "at": "09:00",
                   "timezone": "UTC"}, after)
      == datetime.datetime(2026, 12, 21, 9, 0, tzinfo=UTC))
check("five ordinary words are not a cron schedule",
      pl.parse_schedule("create a note hello world") is None
      and pl.parse_schedule("*/5 * * * *") == {"cron": "*/5 * * * *"})
check("a word that merely contains a unit is not a schedule",
      pl.parse_schedule("birthday") is None
      and pl.parse_schedule("your call") is None
      and pl.parse_schedule("sunday") is None)
check("weekly on a named day still parses",
      pl.parse_schedule("weekly on friday")
      == {"every": "week", "weekday": "friday", "at": "09:00"})
check("a malformed cron is refused by validation",
      bool(pl.validate_schedule({"cron": "61 * * * *"}))
      and pl.next_run({"cron": "61 * * * *"}, after) is None)
check("an unknown zone is None, not a crash",
      pl.next_run({"every": "day", "at": "09:00",
                   "timezone": "Not/AZone"}, after) is None)

# DST: 2027-03-14 02:30 does not exist in New York, and 2027-11-07 01:30
# happens twice. A daily task must skip the gap and fire once in the overlap.
def ny_next(after_dt):
    return pl.next_run({"every": "day", "at": "02:30",
                        "timezone": "America/New_York"}, after_dt)


gap = ny_next(datetime.datetime(2027, 3, 13, 12, 0, tzinfo=UTC))
check("a DST gap skips that day instead of crashing",
      gap == datetime.datetime(2027, 3, 15, 6, 30, tzinfo=UTC), gap)
overlap = pl.next_run(
    {"every": "day", "at": "01:30", "timezone": "America/New_York"},
    datetime.datetime(2027, 11, 6, 12, 0, tzinfo=UTC))
check("a DST overlap fires once, at the first occurrence",
      overlap == datetime.datetime(2027, 11, 7, 5, 30, tzinfo=UTC), overlap)
check("the overlapped hour does not fire again",
      pl.next_run({"every": "day", "at": "01:30",
                   "timezone": "America/New_York"}, overlap)
      == datetime.datetime(2027, 11, 8, 6, 30, tzinfo=UTC))

# --- malformed persisted plans are refused, never crash ------------------
malformed = [
    ("depends_on is not a list",
     {"name": "m", "steps": [{"id": "s1", "tool": "t", "depends_on": 5}]}),
    ("depends_on is not step ids",
     {"name": "m", "steps": [{"id": "s1", "tool": "t",
                             "depends_on": ["s1", 7]}]}),
    ("args is not an object",
     {"name": "m", "steps": [{"id": "s1", "tool": "t", "args": [1, 2]}]}),
    ("depends_on holds a non-hashable entry",
     {"name": "m", "steps": [
         {"id": "s1", "tool": "t", "args": {}},
         {"id": "s2", "tool": "t", "depends_on": [{"x": 1}],
          "condition": {"step": "s1", "result_ok": True}}]}),
    ("duplicate step ids",
     {"name": "m", "steps": [{"id": "s1", "tool": "t", "args": {}},
                             {"id": "s1", "tool": "t", "args": {}}]}),
]
for label, bad in malformed:
    try:
        verdict = pl.validate_pipeline(bad)
        validated = True
    except Exception as exc:  # noqa: BLE001 - a crash is the failure
        verdict, validated = repr(exc), False
    check("validate survives %s" % label,
          validated and not verdict["valid"], verdict)
    run = pl.run_pipeline(None, bad)
    check("run refuses %s" % label, run["status"] == "failed", run)

# --- a transient failure retries and then succeeds -----------------------
calls = []
real_execute = mc._host_execute


def _flaky(_ctl, _call):
    calls.append(1)
    if len(calls) == 1:
        return {"role": "tool", "isError": True, "content": "Error: transient"}
    return {"role": "tool", "content": "ok"}


mc._host_execute = _flaky
try:
    retried = pl.run_pipeline(new_ctl("pipe_retry"), {
        "name": "retry", "steps": [
            {"id": "s1", "tool": "text_echo", "args": {"text": "x"},
             "retries": 2}]})
finally:
    mc._host_execute = real_execute
check("a retry that succeeds is reported as done",
      retried["status"] == "done" and len(calls) == 2
      and retried["results"]["s1"] == "ok", (retried, calls))

# --- names cannot leave the pipelines directory --------------------------
ctl = new_ctl("pipe_names")
for bad in ("../x", "a/b", "a\\b", "..", ".", "x\x00y"):
    try:
        pl.load_pipeline(ctl, bad)
        refused = False
    except ValueError:
        refused = True
    except Exception:  # noqa: BLE001 - any other error is a crash
        refused = False
    check("load refuses the name %r" % bad, refused)
saved = pl.save_pipeline(ctl, {"name": "../evil",
                              "steps": [{"id": "s1", "tool": "t",
                                         "args": {}}]})
check("save neuters a traversal name into the pipelines directory",
      os.path.dirname(saved) == pl.pipelines_dir(ctl)
      and os.path.basename(saved) == "evil.yaml", saved)
check("names are sanitised, not truncated at the first separator",
      pl.pipeline_name("Daily digest!") == "Daily-digest"
      and pl.pipeline_name("../../etc/passwd") == "etc-passwd")

# --- history belongs to exactly one pipeline ------------------------------
ctl_h = new_ctl("pipe_history")
pl.save_pipeline(ctl_h, {"name": "a.b", "version": 1,
                        "steps": [{"id": "s1", "tool": "t", "args": {}}]})
pl.save_pipeline(ctl_h, {"name": "a.b", "version": 2,
                        "steps": [{"id": "s1", "tool": "t", "args": {}}]})
for i in range(25):
    pl.save_pipeline(ctl_h, {"name": "a", "version": i + 2,
                            "steps": [{"id": "s1", "tool": "t",
                                       "args": {}}]})
check("pruning one pipeline keeps a dotted sibling's history",
      len(pl.pipeline_history(ctl_h, "a.b")) == 1,
      pl.pipeline_history(ctl_h, "a.b"))
check("listing one pipeline does not show a dotted sibling's history",
      not any("a.b" in path for path in pl.pipeline_history(ctl_h, "a")))
check("history stays bounded", len(pl.pipeline_history(ctl_h, "a")) <= 20)

# --- concurrent updates do not lose a version ---------------------------
ctl_c = new_ctl("pipe_concurrent")
pl.save_pipeline(ctl_c, {"name": "conc", "version": 1,
                        "steps": [{"id": "s1", "tool": "t", "args": {}}]})


def bump():
    for _ in range(5):
        pl.update_pipeline(ctl_c, "conc",
                           {"steps": [{"id": "s1", "tool": "t",
                                       "args": {}}]})


threads = [threading.Thread(target=bump) for _ in range(4)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
final = pl.load_pipeline(ctl_c, "conc")
check("twenty concurrent updates produced twenty versions",
      final.get("version") == 21, final.get("version"))
check("no temporary pipeline file was left behind",
      not [n for n in os.listdir(pl.pipelines_dir(ctl_c))
           if n.startswith(".pipe-")],
      os.listdir(pl.pipelines_dir(ctl_c)))

# --- a failed atomic replace keeps the old pipeline and no temp ----------
ctl_a = new_ctl("pipe_atomic")
pl.save_pipeline(ctl_a, {"name": "atomic", "version": 1,
                        "steps": [{"id": "s1", "tool": "t", "args": {}}]})
before = pl.load_pipeline(ctl_a, "atomic")
real_replace = os.replace


def _disk_full(*_args, **_kwargs):
    raise OSError("disk full")


os.replace = _disk_full
try:
    try:
        pl.save_pipeline(ctl_a, {"name": "atomic", "version": 2,
                                "steps": [{"id": "s1", "tool": "t",
                                           "args": {"x": 1}}]})
        write_failed = False
    except OSError:
        write_failed = True
finally:
    os.replace = real_replace
check("a failed atomic write reports the error", write_failed)
check("a failed atomic write leaves the old pipeline intact",
      pl.load_pipeline(ctl_a, "atomic") == before)
check("a failed atomic write removes its temporary file",
      not [n for n in os.listdir(pl.pipelines_dir(ctl_a))
           if n.startswith(".pipe-")],
      os.listdir(pl.pipelines_dir(ctl_a)))

# --- one-step composition ------------------------------------------------
tools = {"shopping": {
    "name": "shopping", "actions": ["create", "query"],
    "fields": {"item": "keyword", "qty": "number"},
    "keywords": ["shopping", "buy"], "required": ["item"]}}
composed = pl.compose_pipeline("buy milk for shopping", tools)
check("composition builds a step with its argument",
      composed["ok"] and composed["pipeline"]["steps"][0]["tool"] == "shopping"
      and composed["pipeline"]["steps"][0]["action"] == "create"
      and composed["pipeline"]["steps"][0]["args"].get("item") == "milk",
      composed)
check("a composed pipeline previews clean",
      pl.preview_pipeline(composed["pipeline"],
                          specs=pl._registry_specs(tools))["ok"], composed)
scheduled = pl.compose_pipeline("buy milk for shopping every monday", tools)
check("a schedule phrase is lifted out of the request",
      scheduled["pipeline"]["schedule"] == {"every": "week",
                                           "weekday": "monday",
                                           "at": "09:00"},
      scheduled["pipeline"]["schedule"])
vague = pl.compose_pipeline("do something", tools)
check("a vague request asks instead of guessing",
      not vague["ok"] and vague["needs"], vague)

print("\n%d fail(s)" % fails)
sys.exit(1 if fails else 0)
