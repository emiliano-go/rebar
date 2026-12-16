#!/usr/bin/env python3
"""Hermetic tests for scripts/migrate_schedule_zones.py.

Builds a throwaway data root (pipelines/, proactive_state.json,
proactive_tasks.json), then proves:
  * dry-run reports changes and writes nothing
  * apply pins --zone utc on zone-less schedules only
  * already-zoned schedules (timezone or tz) are untouched
  * --zone server pins the server zone
  * a timestamped backup exists before each rewrite
  * a second apply is a no-op
"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
os.environ.setdefault("REBAR_TOTEM", "0")

import migrate_schedule_zones as m  # noqa: E402

fails = 0


def check(name, cond, extra=""):
    global fails
    print(("ok   " if cond else "FAIL ") + name
          + ("" if cond else " :: " + str(extra)[:200]))
    if not cond:
        fails += 1


def run(root, zone, apply):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = m.run(root, zone, apply)
    return code, out.getvalue()


def read_json(path):
    with open(path) as fh:
        return json.load(fh)


def read_yaml(path):
    import yaml
    with open(path) as fh:
        return yaml.safe_load(fh)


def snapshot(root):
    seen = {}
    for dirpath, _, names in os.walk(root):
        for name in names:
            path = os.path.join(dirpath, name)
            with open(path, "rb") as fh:
                seen[path] = fh.read()
    return seen


def make_root():
    root = tempfile.mkdtemp(prefix="schedule-migration-")
    os.makedirs(os.path.join(root, "pipelines"))
    import yaml
    with open(os.path.join(root, "pipelines", "demo.yaml"), "w") as fh:
        yaml.safe_dump({"name": "demo", "steps": [], "schedule": {
            "every": "day", "at": "09:00"}}, fh, sort_keys=False)
    with open(os.path.join(root, "pipelines", "fixed.yaml"), "w") as fh:
        yaml.safe_dump({"name": "fixed", "steps": [], "schedule": {
            "every": "day", "at": "09:00",
            "timezone": "America/New_York"}}, fh, sort_keys=False)
    with open(os.path.join(root, "proactive_state.json"), "w") as fh:
        json.dump({
            "p1": {"state": "scheduled", "schedule": {"cron": "0 9 * * *"}},
            "p2": {"state": "scheduled", "schedule": {
                "every": "day", "at": "07:00", "timezone": "UTC"}},
        }, fh)
    with open(os.path.join(root, "proactive_tasks.json"), "w") as fh:
        json.dump({"tasks": [{
            "id": "t1",
            "schedule": {"every": "week", "weekday": 3, "at": "10:30"},
            "triggers": [
                {"type": "time", "schedule": {"every": "day", "at": "08:00"}},
                {"type": "time", "schedule": {
                    "every": "day", "at": "07:00", "tz": "Europe/Madrid"}},
            ],
        }, {
            "id": "t2",
            "trigger": {"type": "time",
                        "schedule": {"cron": "30 6 * * *"}},
        }]}, fh)
    return root


try:
    # --- dry-run changes nothing -------------------------------------------
    root = make_root()
    before = snapshot(root)
    code, out = run(root, "utc", False)
    check("dry-run exits 0", code == 0, out)
    check("dry-run reports five zone-less schedules",
          "would change: 5 schedule(s)" in out, out)
    check("dry-run reports three already zoned",
          "already zoned: 3 (untouched)" in out, out)
    check("dry-run writes nothing", snapshot(root) == before)
    check("dry-run leaves a hint to apply", "--apply" in out, out)

    # --- apply pins the old UTC meaning ------------------------------------
    code, out = run(root, "utc", True)
    check("apply exits 0", code == 0, out)
    check("apply reports five changes", "changed: 5 schedule(s)" in out, out)
    pipe = read_yaml(os.path.join(root, "pipelines", "demo.yaml"))
    check("pipeline schedule pinned to UTC",
          pipe["schedule"].get("timezone") == "UTC", pipe)
    fixed = read_yaml(os.path.join(root, "pipelines", "fixed.yaml"))
    check("zoned pipeline untouched",
          fixed["schedule"].get("timezone") == "America/New_York", fixed)
    state = read_json(os.path.join(root, "proactive_state.json"))
    check("state schedule pinned to UTC",
          state["p1"]["schedule"].get("timezone") == "UTC", state)
    check("zoned state untouched",
          state["p2"]["schedule"].get("timezone") == "UTC"
          and "tz" not in state["p2"]["schedule"], state)
    tasks = read_json(os.path.join(root, "proactive_tasks.json"))
    task = tasks["tasks"][0]
    check("task schedule pinned to UTC",
          task["schedule"].get("timezone") == "UTC", task)
    check("trigger schedule pinned to UTC",
          task["triggers"][0]["schedule"].get("timezone") == "UTC", task)
    check("tz-zoned trigger untouched",
          task["triggers"][1]["schedule"].get("tz") == "Europe/Madrid"
          and "timezone" not in task["triggers"][1]["schedule"], task)
    check("legacy singular trigger pinned to UTC",
          tasks["tasks"][1]["trigger"]["schedule"].get("timezone") == "UTC",
          tasks)
    backups = [p for p in snapshot(root) if ".bak-" in os.path.basename(p)]
    check("one timestamped backup per changed file", len(backups) == 3,
          backups)
    check("backups carry a UTC timestamp",
          all(m.SKIP_MARK in os.path.basename(p)
              and os.path.basename(p).split(m.SKIP_MARK)[1][:8].isdigit()
              for p in backups), backups)

    # --- idempotent -------------------------------------------------------
    code, out = run(root, "utc", True)
    check("second apply exits 0", code == 0, out)
    check("second apply changes nothing",
          "changed: 0 schedule(s)" in out, out)
    check("second apply writes no new backup",
          len([p for p in snapshot(root)
               if ".bak-" in os.path.basename(p)]) == 3)

    # --- server zone ------------------------------------------------------
    root2 = tempfile.mkdtemp(prefix="schedule-migration-server-")
    with open(os.path.join(root2, "proactive_state.json"), "w") as fh:
        json.dump({"p": {"schedule": {"every": "day", "at": "09:00"}}}, fh)
    old = os.environ.get("REBAR_TZ")
    os.environ["REBAR_TZ"] = "America/Montevideo"
    try:
        code, out = run(root2, "server", True)
    finally:
        if old is None:
            os.environ.pop("REBAR_TZ", None)
        else:
            os.environ["REBAR_TZ"] = old
    state2 = read_json(os.path.join(root2, "proactive_state.json"))
    check("server zone pins REBAR_TZ",
          code == 0 and state2["p"]["schedule"].get("timezone")
          == "America/Montevideo", (code, out, state2))

    # --- empty schedule is not a schedule ---------------------------------
    root3 = tempfile.mkdtemp(prefix="schedule-migration-empty-")
    with open(os.path.join(root3, "proactive_state.json"), "w") as fh:
        json.dump({"p": {"schedule": {}}}, fh)
    code, out = run(root3, "utc", True)
    check("empty schedule is left alone",
          code == 0 and "changed: 0 schedule(s)" in out
          and read_json(os.path.join(root3, "proactive_state.json"))
          ["p"]["schedule"] == {}, out)

    for path in (root, root2, root3):
        shutil.rmtree(path, ignore_errors=True)
finally:
    pass

print("%d failure(s)" % fails)
sys.exit(1 if fails else 0)
