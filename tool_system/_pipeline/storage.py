"""Pipeline persistence, locking, history and editor operations."""
from core_py.loud import fell_back as _fell_back
import datetime

import html

import json

import os

import re

import tempfile

from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from .build import pipelines_dir
from .execute import HISTORY_DIR, HISTORY_KEEP, _pipeline_path, _pipelines_lock, pipeline_name

def _write_atomic(path, text):
    parent = os.path.dirname(path)
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".pipe-", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise

def _dump_pipeline(pipeline):
    try:
        import yaml
        return yaml.dump(pipeline, sort_keys=False)
    except ImportError:
        return json.dumps(pipeline, indent=1)

def _history_dir(ctl):
    return os.path.join(pipelines_dir(ctl), HISTORY_DIR)

_HISTORY_STAMP = re.compile(r"\.v[^.]*\.\d{8}T\d{12}\.yaml$")

def _history_matches(filename, name):
    """True when `filename` is a history entry of exactly `name`.

    Pipeline names may contain dots, so a plain prefix test makes "a" own
    "a.b"'s history: pruning "a" deleted "a.b"'s saved versions, and
    listing "a" showed them. The version stamp is fixed at the end, so the
    suffix must start exactly where the name ends.
    """
    if not filename.startswith(name + "."):
        return False
    stamp = _HISTORY_STAMP.search(filename)
    return stamp is not None and stamp.start() == len(name)

def _backup_pipeline(ctl, name, path):
    """Keep the previous version before an overwrite or a delete."""
    if not os.path.exists(path):
        return None
    version = "v?"
    try:
        with open(path) as fh:
            old = fh.read()
        try:
            import yaml
            parsed = yaml.safe_load(old)
        except ImportError:
            parsed = json.loads(old)
        if isinstance(parsed, dict) and parsed.get("version") is not None:
            version = "v%s" % parsed["version"]
    except FileNotFoundError:      # nothing there yet
        pass
    except Exception:
        _fell_back()
        pass
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y%m%dT%H%M%S%f")
    target = os.path.join(_history_dir(ctl),
                          "%s.%s.%s.yaml" % (name, version, stamp))
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(path, "rb") as src, open(target, "wb") as dst:
        dst.write(src.read())
    _prune_history(ctl, name)
    return target

def _prune_history(ctl, name):
    d = _history_dir(ctl)
    try:
        mine = sorted(f for f in os.listdir(d)
                      if _history_matches(f, name))
    except OSError:
        return
    for old in mine[:-HISTORY_KEEP]:
        try:
            os.unlink(os.path.join(d, old))
        except OSError:
            pass

def save_pipeline(ctl, pipeline, name=None):
    """Write one pipeline atomically, keeping the version it replaces."""
    if not isinstance(pipeline, dict):
        raise ValueError("pipeline must be an object")
    name = pipeline_name(name or pipeline.get("name") or "pipeline")
    pipeline = dict(pipeline)
    pipeline["name"] = name
    with _pipelines_lock(ctl):
        path = _pipeline_path(ctl, name)
        _backup_pipeline(ctl, name, path)
        _write_atomic(path, _dump_pipeline(pipeline))
    return path

def load_pipeline(ctl, name):
    path = _pipeline_path(ctl, name, strict=True)
    if not os.path.exists(path):
        raise FileNotFoundError("pipeline %r not found" % (name,))
    with open(path) as fh:
        text = fh.read()
    try:
        import yaml
        data = yaml.safe_load(text)
    except ImportError:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("pipeline file %r is not an object" % (name,))
    return data

def list_pipelines(ctl):
    d = pipelines_dir(ctl)
    if not os.path.isdir(d):
        return []
    return sorted(f[:-5] for f in os.listdir(d)
                  if f.endswith(".yaml") and os.path.isfile(os.path.join(d, f)))

def pipeline_history(ctl, name):
    """Saved versions of one pipeline, newest last (a delete keeps them)."""
    d = _history_dir(ctl)
    name = pipeline_name(name, strict=True)
    try:
        return sorted(os.path.join(d, f) for f in os.listdir(d)
                      if _history_matches(f, name))
    except OSError:
        return []

def delete_pipeline(ctl, name, hard=False):
    """Remove a pipeline file; by default its history is kept."""
    with _pipelines_lock(ctl):
        path = _pipeline_path(ctl, name, strict=True)
        if not os.path.exists(path):
            return False
        if hard:
            os.unlink(path)
            for old in pipeline_history(ctl, name):
                try:
                    os.unlink(old)
                except OSError:
                    pass
        else:
            _backup_pipeline(ctl, pipeline_name(name, strict=True), path)
            os.unlink(path)
    return True

def duplicate_pipeline(ctl, name, new_name=None):
    """Copy one pipeline under a new name, as a fresh version 1."""
    with _pipelines_lock(ctl):
        pipe = load_pipeline(ctl, name)
        target = pipeline_name(new_name or ("%s-copy" % pipeline_name(name)))
        if os.path.exists(_pipeline_path(ctl, target)):
            raise ValueError("pipeline %r already exists" % target)
        copy = json.loads(json.dumps(pipe, default=str))
        copy["name"] = target
        copy["version"] = 1
        path = save_pipeline(ctl, copy, target)
    return {"name": target, "pipeline": copy, "path": path}

def update_pipeline(ctl, name, changes, bump=True):
    """Merge top-level changes into a pipeline and save the new version."""
    with _pipelines_lock(ctl):
        pipe = load_pipeline(ctl, name)
        if not isinstance(changes, dict):
            raise ValueError("changes must be an object")
        pipe.update(changes)
        if bump:
            try:
                pipe["version"] = int(pipe.get("version") or 1) + 1
            except (TypeError, ValueError):
                pipe["version"] = 1
        path = save_pipeline(ctl, pipe, name)
    return {"pipeline": pipe, "path": path}

def set_pipeline_schedule(ctl, name, schedule):
    """Validate and attach a schedule (None clears it)."""
    schedule = normalize_schedule(schedule) if schedule is not None else None
    problems = validate_schedule(schedule)
    if problems:
        raise ValueError("; ".join(problems))
    return update_pipeline(ctl, name, {"schedule": schedule})

def add_step(pipeline, step, index=None):
    steps = pipeline.setdefault("steps", [])
    step = dict(step)
    if not step.get("id"):
        n = len(steps) + 1
        existing = {s.get("id") for s in steps}
        while "s%d" % n in existing:
            n += 1
        step["id"] = "s%d" % n
    if index is None:
        steps.append(step)
    else:
        steps.insert(index, step)
    return pipeline

def remove_step(pipeline, step_id):
    pipeline["steps"] = [s for s in pipeline.get("steps") or []
                         if s.get("id") != step_id]
    for s in pipeline["steps"]:
        if step_id in (s.get("depends_on") or []):
            s["depends_on"] = [d for d in s["depends_on"] if d != step_id]
    return pipeline

def move_step(pipeline, step_id, new_index):
    steps = pipeline.get("steps") or []
    for i, s in enumerate(steps):
        if s.get("id") == step_id:
            step = steps.pop(i)
            steps.insert(max(0, min(new_index, len(steps))), step)
            break
    return pipeline

def update_step(pipeline, step_id, **fields):
    for s in pipeline.get("steps") or []:
        if s.get("id") == step_id:
            s.update(fields)
            break
    return pipeline

def render_editor_html(pipeline):
    """Static editor surface: ordered step rows with tool/args.

    A host GUI wires the move/remove/update controls to the editor
    operations above; this rendering is the model-independent view.
    """
    rows = []
    for i, s in enumerate(pipeline.get("steps") or [], 1):
        args = html.escape(json.dumps(s.get("args") or {}, default=str))
        rows.append(
            '<li data-step-id="%s"><span class="pos">%d</span> '
            '<span class="tool">%s</span> <span class="action">%s</span>'
            '<code>%s</code></li>'
            % (html.escape(str(s.get("id"))), i,
               html.escape(str(s.get("tool"))),
               html.escape(str(s.get("action") or "")), args))
    return ('<ol class="pipeline" data-name="%s">%s</ol>'
            % (html.escape(str(pipeline.get("name") or "")), "".join(rows)))

def _parse_field(expr, lo, hi):
    """One cron field as the set of values it names.

    Raises ValueError on anything malformed: a persisted pipeline can carry
    any string, and a caller must be able to tell "no values" from "cannot
    parse" so it can abstain instead of crashing the tick.
    """
    out = set()
    wildcard = "*" in str(expr).split(",")
    for part in str(expr).split(","):
        part = part.strip()
        if not part:
            continue
        step = 1
        stepped = False
        if "/" in part:
            part, step_s = part.split("/", 1)
            stepped = True
            try:
                step = int(step_s)
            except (TypeError, ValueError):
                raise ValueError("bad cron step %r" % step_s)
            if step < 1:
                raise ValueError("bad cron step %r" % step_s)
        try:
            if part == "*":
                start, end = lo, hi
            elif "-" in part:
                a, b = part.split("-", 1)
                start, end = int(a), int(b)
            else:
                start = end = int(part)
                if stepped:
                    # cron's "N/step" means N, N+step, ... through the
                    # field's maximum; treating it as the single value N
                    # made "5/15" in minutes fire only at minute 5.
                    end = hi
        except (TypeError, ValueError):
            raise ValueError("bad cron field %r" % expr)
        # Clamp before building the range: "1-999999999" is malformed input,
        # not a reason to allocate a billion-element set.
        if end < lo or start > hi:
            continue
        out.update(range(max(start, lo), min(end, hi) + 1, step))
    # cron gives the day-of-month and day-of-week fields special semantics that
    # need to know whether a field was "*"-anchored ("*/2" is restricted)
    return _CronSet(out, wildcard)

class _CronSet(set):
    """A cron field's values, plus whether it used a bare "*" wildcard."""

    def __init__(self, values, wildcard):
        super().__init__(values)
        self.wildcard = wildcard

def _cron_fields(expr):
    """The five parsed field sets, or None when the expression is malformed."""
    fields = str(expr or "").split()
    if len(fields) != 5:
        return None
    try:
        parsed = (_parse_field(fields[0], 0, 59),
                  _parse_field(fields[1], 0, 23),
                  _parse_field(fields[2], 1, 31),
                  _parse_field(fields[3], 1, 12),
                  _parse_field(fields[4], 0, 7))
    except (TypeError, ValueError):
        return None
    if any(not p for p in parsed):
        return None
    return parsed

def _valid_zone(name):
    try:
        ZoneInfo(str(name))
        return True
    except (ZoneInfoNotFoundError, TypeError, ValueError):
        return False

def local_zone_name():
    """The owner's IANA zone: REBAR_TZ, TZ, then the server's local zone."""
    for name in (os.environ.get("REBAR_TZ"), os.environ.get("TZ")):
        if name and _valid_zone(name):
            return name
    try:
        with open("/etc/timezone") as fh:
            name = fh.read().strip()
        if name and _valid_zone(name):
            return name
    except OSError:
        pass
    try:
        link = os.path.realpath("/etc/localtime")
        marker = "/zoneinfo/"
        if marker in link:
            name = link.split(marker, 1)[1]
            if _valid_zone(name):
                return name
    except OSError:
        pass
    tz = datetime.datetime.now().astimezone().tzinfo
    key = getattr(tz, "key", None)
    return key if key and _valid_zone(key) else "UTC"

def schedule_zone(schedule):
    """The schedule's ZoneInfo, or None when its zone name is unknown."""
    name = (schedule or {}).get("timezone") or (schedule or {}).get("tz") \
        or local_zone_name()
    try:
        return ZoneInfo(str(name))
    except (ZoneInfoNotFoundError, TypeError, ValueError):
        return None

def normalize_schedule(schedule, default_zone=None):
    """Persist the resolved IANA zone on a schedule, keeping its wall time."""
    if not isinstance(schedule, dict):
        return schedule
    out = dict(schedule)
    name = out.get("timezone") or out.get("tz") or default_zone \
        or local_zone_name()
    out.pop("tz", None)
    out["timezone"] = str(name)
    return out

def _resolve_local(naive, zone):
    """UTC instant for a wall time, or None when a DST gap skipped it.

    A DST overlap is ambiguous. fold=0 is the first occurrence, and returning
    only that occurrence makes an overlapped schedule fire once, not twice.
    """
    aware = naive.replace(tzinfo=zone, fold=0)
    roundtrip = aware.astimezone(datetime.timezone.utc).astimezone(zone)
    if roundtrip.replace(tzinfo=None) != naive:
        return None
    return aware.astimezone(datetime.timezone.utc)

def _next_wall(after, zone, hh, mm, weekday=None):
    """Next matching wall time in `zone`, strictly after `after`."""
    day = after.astimezone(zone).date()
    step = 1
    if weekday is not None:
        day += datetime.timedelta(days=(weekday - day.weekday()) % 7)
        step = 7
    for _ in range(370 // step + 1):
        naive = datetime.datetime.combine(day, datetime.time(hh, mm))
        cand = _resolve_local(naive, zone)
        if cand is not None and cand > after:
            return cand
        day += datetime.timedelta(days=step)
    return None

def validate_schedule(schedule):
    """Problems with a schedule object; an empty list means it is usable."""
    if schedule is None:
        return []
    if not isinstance(schedule, dict):
        return ["schedule must be an object"]
    problems = []
    if not schedule:
        # An empty object was accepted and then never due: a task that looks
        # scheduled and silently never runs.
        return ["schedule needs cron or every"]
    if schedule.get("cron") is not None:
        if _cron_fields(schedule["cron"]) is None:
            problems.append("cron %r is malformed" % (schedule["cron"],))
    every = schedule.get("every")
    if every is not None and every not in ("day", "week", "interval_hours"):
        problems.append("unknown schedule %r" % (every,))
    if every is None and schedule.get("cron") is None:
        problems.append("schedule needs cron or every")
    if every == "week" and schedule.get("weekday") is not None:
        weekday = schedule.get("weekday")
        names = ("monday", "tuesday", "wednesday", "thursday", "friday",
                 "saturday", "sunday")
        if isinstance(weekday, str):
            ok = weekday.lower() in names
        elif isinstance(weekday, bool):
            ok = False
        else:
            try:
                ok = 0 <= int(weekday) <= 6
            except (TypeError, ValueError):
                ok = False
        if not ok:
            problems.append("weekday must be 0-6 or a day name")
    if every == "interval_hours":
        try:
            if float(schedule.get("hours") or 24) <= 0:
                problems.append("hours must be positive")
        except (TypeError, ValueError):
            problems.append("hours must be a number")
    at = schedule.get("at")
    if at is not None:
        try:
            hh, mm = (int(x) for x in str(at).split(":")[:2])
            if not (0 <= hh <= 23 and 0 <= mm <= 59):
                problems.append("at %r is not a time" % (at,))
        except (TypeError, ValueError):
            problems.append("at %r is not a time" % (at,))
    zone_name = schedule.get("timezone") or schedule.get("tz")
    if zone_name is not None and not _valid_zone(zone_name):
        problems.append("unknown timezone %r" % (zone_name,))
    return problems
