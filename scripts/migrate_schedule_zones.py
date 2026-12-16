#!/usr/bin/env python3
"""Pin an explicit IANA zone on zone-less schedule objects in a data root.

Zone-less schedules used to mean UTC. They now mean the server zone
(pipeline.schedule_zone falls back to pipeline.local_zone_name()), so an
existing schedule whose wall time was written under the old rule would
silently move. This one-off migration rewrites every zone-less schedule to
carry the zone it meant before:

    --zone utc     the previous behaviour (default)
    --zone server  the zone the server now resolves, i.e. keep the new reading

Already-zoned schedules (a non-empty "timezone" or "tz") are never touched,
and a second run changes nothing. Dry-run is the default; --apply writes,
after copying each file to a timestamped backup.

The files read are the stores a data root actually keeps schedules in:
  proactive_state.json    per-pattern {schedule: ...}
  proactive_tasks.json    task.schedule and trigger.schedule
  pipelines/*.yaml|json   pipeline.schedule
The root may be one workspace or a tree of them (users/<id>/...).
"""
import argparse
import datetime
import json
import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tool_system"))

import pipeline as pl  # noqa: E402

STATE_NAME = "proactive_state.json"
TASKS_NAME = "proactive_tasks.json"
PIPELINES_DIR = "pipelines"
YAML_SUFFIXES = (".yaml", ".yml", ".json")
SKIP_MARK = ".bak-"


# --- discovery ---------------------------------------------------------------

def _is_store(path):
    """True for a file this migration knows how to read schedules from."""
    name = path.name
    if name in (STATE_NAME, TASKS_NAME):
        return True
    return path.parent.name == PIPELINES_DIR and name.endswith(YAML_SUFFIXES)


def discover(root):
    """Every schedule store under root, sorted, backups excluded."""
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for name in sorted(filenames):
            if SKIP_MARK in name:
                continue
            path = Path(dirpath) / name
            if _is_store(path):
                found.append(path)
    return found


# --- reading and locating schedules -----------------------------------------

def load(path):
    """Parsed document for a store file, or raise ValueError."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json" or path.name in (STATE_NAME, TASKS_NAME):
        return json.loads(text)
    try:
        import yaml
        data = yaml.safe_load(text)
    except ImportError:
        data = json.loads(text)
    return data if data is not None else {}


def dump(path, data):
    """Serialise a store in the same family it was read in."""
    if path.suffix == ".json" or path.name in (STATE_NAME, TASKS_NAME):
        return json.dumps(data, indent=1) + "\n"
    try:
        import yaml
        return yaml.safe_dump(data, sort_keys=False, default_flow_style=False)
    except ImportError:
        return json.dumps(data, indent=1) + "\n"


def _slots(doc):
    """(location, schedule) pairs at the schedule slots of a document."""
    out = []
    if not isinstance(doc, dict):
        return out
    if isinstance(doc.get("schedule"), dict):
        out.append(("schedule", doc["schedule"]))
        return out  # a pipeline document
    for key, value in doc.items():
        if not isinstance(value, dict):
            continue
        if isinstance(value.get("schedule"), dict):
            out.append(("%s.schedule" % key, value["schedule"]))
    tasks = doc.get("tasks")
    if isinstance(tasks, list):
        for i, task in enumerate(tasks):
            if not isinstance(task, dict):
                continue
            if isinstance(task.get("schedule"), dict):
                out.append(("tasks[%d].schedule" % i, task["schedule"]))
            triggers = task.get("triggers")
            if isinstance(triggers, list):
                for j, trigger in enumerate(triggers):
                    if isinstance(trigger, dict) and \
                            isinstance(trigger.get("schedule"), dict):
                        out.append(("tasks[%d].triggers[%d].schedule" % (i, j),
                                    trigger["schedule"]))
            trigger = task.get("trigger")
            if isinstance(trigger, dict) and \
                    isinstance(trigger.get("schedule"), dict):
                out.append(("tasks[%d].trigger.schedule" % i,
                            trigger["schedule"]))
    return out


def _zoned(schedule):
    """The schedule's explicit zone name, or None when it has none."""
    for key in ("timezone", "tz"):
        value = schedule.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def migrate_doc(doc, zone):
    """Rewrite zone-less schedules in place; return [(location, old, new)]."""
    changes = []
    for location, schedule in _slots(doc):
        if _zoned(schedule) or not schedule:
            continue
        before = dict(schedule)
        normalized = pl.normalize_schedule(schedule, default_zone=zone)
        schedule.clear()
        schedule.update(normalized)
        changes.append((location, before, dict(schedule)))
    return changes


# --- writing ----------------------------------------------------------------

def backup(path, stamp):
    """Copy path beside itself with a timestamp; return the backup path."""
    target = path.with_name("%s%s%s" % (path.name, SKIP_MARK, stamp))
    n = 1
    while target.exists():
        target = path.with_name("%s%s%s-%d" % (path.name, SKIP_MARK, stamp, n))
        n += 1
    shutil.copy2(path, target)
    return target


def write_atomic(path, text):
    """Replace path with text through a temp file in the same directory."""
    tmp = path.with_name(".%s.tmp" % path.name)
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


# --- cli --------------------------------------------------------------------

def _zone(choice):
    return "UTC" if choice == "utc" else pl.local_zone_name()


def run(root, zone_choice, apply):
    zone = _zone(zone_choice)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y%m%dT%H%M%SZ")
    mode = "apply" if apply else "dry-run"
    print("mode: %s" % mode)
    print("zone: %s (--zone %s)" % (zone, zone_choice))
    print("root: %s" % root)
    total = zoned = 0
    errors = 0
    for path in discover(root):
        try:
            doc = load(path)
        except Exception as exc:  # noqa: BLE001 - report and keep going
            print("ERROR %s: %s" % (path, exc), file=sys.stderr)
            errors += 1
            continue
        zoned += sum(1 for _, sched in _slots(doc) if _zoned(sched))
        changes = migrate_doc(doc, zone)
        if not changes:
            continue
        total += len(changes)
        for location, before, after in changes:
            print("  %s: %s -> timezone %s"
                  % (path, location, after.get("timezone")))
            print("    before: %s" % json.dumps(before, sort_keys=True))
        if apply:
            saved = backup(path, stamp)
            write_atomic(path, dump(path, doc))
            print("  backup: %s" % saved)
        else:
            print("  would write %s (use --apply)" % path)
    verb = "changed" if apply else "would change"
    print("%s: %d schedule(s); already zoned: %d (untouched)"
          % (verb, total, zoned))
    return 1 if errors else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=".",
                        help="data root (one workspace or a tree of them)")
    parser.add_argument("--zone", choices=("utc", "server"), default="utc",
                        help="zone to pin: utc keeps the old meaning (default)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", default=True,
                       help="report only (default)")
    group.add_argument("--apply", action="store_true",
                       help="back up each changed file, then rewrite it")
    args = parser.parse_args(argv)
    root = Path(args.root).expanduser().resolve()
    if not root.is_dir():
        parser.error("--root is not a directory: %s" % root)
    return run(root, args.zone, args.apply)


if __name__ == "__main__":
    sys.exit(main())
