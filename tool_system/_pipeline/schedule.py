"""Cron arithmetic, due checks, templates and tool/field matching."""
from core_py.loud import fell_back as _fell_back
import datetime

import json

import re
from .execute import pipeline_name
from .storage import _CronSet, _cron_fields, _next_wall, _resolve_local, schedule_zone

def _cron_next(expr, after, zone):
    parsed = _cron_fields(expr)
    if parsed is None or not isinstance(after, datetime.datetime):
        return None
    minutes = sorted(parsed[0])
    hours = sorted(parsed[1])
    doms = parsed[2]
    months = parsed[3]
    dows = parsed[4]  # 0 and 7 both Sunday
    dows = _CronSet({0 if d == 7 else d for d in dows}, dows.wildcard)
    day = after.astimezone(zone).date()
    # Four calendar years covers a leap day (Feb 29 is reachable only every
    # four years), so an accepted expression is not silently never-due.
    for _offset in range(1461):
        py_wd = (day.weekday() + 1) % 7  # cron dow: Sunday=0
        dom_ok = day.day in doms
        dow_ok = py_wd in dows
        # cron rule: if both dom and dow are restricted, either may match
        dom_restricted = not doms.wildcard
        dow_restricted = not dows.wildcard
        # cron: when both are restricted they are OR-ed, not AND-ed
        day_ok = (dom_ok or dow_ok) if (dom_restricted and dow_restricted) \
            else (dom_ok if dom_restricted else dow_ok if dow_restricted else True)
        if day_ok and day.month in months:
            for h in hours:
                for mi in minutes:
                    cand = _resolve_local(
                        datetime.datetime(day.year, day.month, day.day, h, mi),
                        zone)
                    if cand is not None and cand > after:
                        return cand
        day = day + datetime.timedelta(days=1)
    return None

def next_run(schedule, after):
    """Next run datetime strictly after `after` (aware), or None."""
    if not schedule or not isinstance(schedule, dict):
        return None
    if not isinstance(after, datetime.datetime):
        return None
    if after.tzinfo is None:
        after = after.replace(tzinfo=datetime.timezone.utc)
    zone = schedule_zone(schedule)
    if zone is None:
        return None
    if schedule.get("cron"):
        return _cron_next(str(schedule["cron"]), after, zone)
    every = schedule.get("every")
    at = schedule.get("at") or "00:00"
    try:
        hh, mm = (int(x) for x in str(at).split(":")[:2])
    except Exception:
        _fell_back()
        hh, mm = 0, 0
    if every == "day":
        return _next_wall(after, zone, hh, mm)
    if every == "week":
        wd = schedule.get("weekday")
        if wd is None:
            # validate_schedule accepts an absent or null weekday, so a null
            # one has to mean the default (Monday) rather than "never due".
            wd = 0
        if isinstance(wd, str):
            names = ["monday", "tuesday", "wednesday", "thursday",
                     "friday", "saturday", "sunday"]
            wd = names.index(wd.lower()) if wd.lower() in names else 0
        try:
            wd = int(wd)
        except (TypeError, ValueError):
            return None
        return _next_wall(after, zone, hh, mm, wd)
    if every == "interval_hours":
        try:
            hours = float(schedule.get("hours") or 24)
        except (TypeError, ValueError):
            return None
        if hours <= 0:
            return None
        return after + datetime.timedelta(hours=hours)
    return None

def is_due(pipeline, last_run_iso, now=None):
    """True when the pipeline's schedule is due at `now`."""
    if not isinstance(pipeline, dict):
        return False
    # A person can pause a saved pipeline without losing its schedule; the
    # tick and every other due check then say no until it is resumed.
    if pipeline.get("paused"):
        return False
    sched = pipeline.get("schedule")
    if not sched or not isinstance(sched, dict):
        return False
    now = now or datetime.datetime.now(datetime.timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=datetime.timezone.utc)
    if last_run_iso:
        try:
            last = datetime.datetime.fromisoformat(last_run_iso)
        except (TypeError, ValueError):
            # A corrupt timestamp must not make every schedule due at once.
            return False
        if last.tzinfo is None:
            last = last.replace(tzinfo=datetime.timezone.utc)
    else:
        return True
    try:
        nr = next_run(sched, last)
    except Exception:
        _fell_back()
        return False
    return nr is not None and nr <= now

def suggest_pipelines(entries, min_count=3):
    """Frequent consecutive (tool, action) sequences in the journal."""
    seq = [(e.get("tool"), e.get("action")) for e in entries if e.get("tool")]
    found = []
    for n in (3, 2):
        counts = {}
        for i in range(len(seq) - n + 1):
            key = tuple(seq[i:i + n])
            counts[key] = counts.get(key, 0) + 1
        for key, count in sorted(counts.items(), key=lambda kv: -kv[1]):
            if count >= min_count:
                found.append({
                    "name": "suggested_%d" % (len(found) + 1),
                    "steps": [{"tool": t, "action": a} for t, a in key],
                    "count": count})
    return found[:10]

PIPELINE_TEMPLATES = {
    "chain": {
        "description": "Explicit steps, chained in the order given.",
        "params": {
            "steps": {"description": "step objects (tool, action, args)",
                      "required": True},
            "schedule": {"description": "optional schedule object",
                         "default": None},
        },
        "steps": "{steps}",
        "schedule": "{schedule}",
    },
    "create_then_verify": {
        "description": "Create one record, then read it back by a field.",
        "params": {
            "tool": {"description": "record tool name", "required": True},
            "values": {"description": "fields to create", "required": True},
            "verify_by": {"description": "field to read back",
                          "default": "id"},
        },
        "steps": [
            {"id": "s1", "tool": "{tool}", "action": "create",
             "args": "{values}"},
            {"id": "s2", "tool": "{tool}", "action": "query",
             "args": {"{verify_by}": "${s1.record.{verify_by}}"},
             "depends_on": ["s1"],
             "condition": {"step": "s1", "result_ok": True}},
        ],
    },
    "daily_query": {
        "description": "Ask one tool every day and keep the answer.",
        "params": {
            "tool": {"description": "record tool name", "required": True},
            "filters": {"description": "query fields",
                        "default": {}},
            "at": {"description": "local time HH:MM", "default": "09:00"},
        },
        "steps": [
            {"id": "s1", "tool": "{tool}", "action": "query",
             "args": "{filters}"},
        ],
        "schedule": {"every": "day", "at": "{at}"},
    },
}

def templates():
    """The reusable recipes, for a client that has to show them."""
    return [{"name": name,
             "description": t.get("description") or "",
             "params": t.get("params") or {}}
            for name, t in sorted(PIPELINE_TEMPLATES.items())]

def _render_template_value(value, params, where="value"):
    """Substitute ``{name}`` parameters through a template value.

    An exact placeholder keeps the parameter's type (a step list stays a list);
    inside a longer string every value is stringified.
    """
    if isinstance(value, str):
        exact = re.fullmatch(r"\{([A-Za-z_]\w*)\}", value)
        if exact:
            key = exact.group(1)
            if key in params:
                return params[key]
            raise ValueError("%s needs parameter %r" % (where, key))

        def repl(m):
            key = m.group(1)
            if key not in params:
                raise ValueError("%s needs parameter %r" % (where, key))
            got = params[key]
            return got if isinstance(got, str) else json.dumps(got)

        return re.sub(r"\{([A-Za-z_]\w*)\}", repl, value)
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            key = _render_template_value(k, params, where) \
                if isinstance(k, str) else k
            out[key] = _render_template_value(v, params, where)
        return out
    if isinstance(value, list):
        return [_render_template_value(v, params, where) for v in value]
    return value

def from_template(name, params=None, pipeline_name_=None):
    """Build a pipeline from one of the reusable templates.

    Missing parameters fall back to their declared default; a template that
    still needs one raises ValueError naming it, rather than producing a
    pipeline with a literal "{tool}" step.
    """
    tpl = PIPELINE_TEMPLATES.get(str(name))
    if tpl is None:
        raise ValueError("unknown template %r (have: %s)"
                         % (name, ", ".join(sorted(PIPELINE_TEMPLATES))))
    if params is not None and not isinstance(params, dict):
        raise ValueError("template params must be an object")
    given = dict(params or {})
    for key, spec in (tpl.get("params") or {}).items():
        if key not in given and "default" in spec:
            given[key] = spec["default"]
    rendered = _render_template_value(tpl.get("steps"), given,
                                      "template %r" % name)
    if isinstance(rendered, dict):
        rendered = [rendered]
    if not isinstance(rendered, list):
        raise ValueError("template %r did not produce a step list" % name)
    out = {"name": pipeline_name(pipeline_name_ or name),
           "version": 1, "steps": rendered, "schedule": None}
    if tpl.get("schedule") is not None:
        out["schedule"] = _render_template_value(
            tpl["schedule"], given, "template %r" % name)
    return normalize_pipeline(out)

# Checked in order, and the first verb hit wins: a specific verb such as
# "remove" must decide the action before a generic one like "set" can.
_ACTION_WORDS = (
    ("delete", ("delete", "remove", "drop", "discard", "forget")),
    ("edit", ("edit", "update", "change", "rename", "modify", "set")),
    ("query", ("query", "find", "search", "list", "show", "look up",
               "lookup", "get", "read", "check", "fetch")),
    ("create", ("create", "add", "record", "save", "log", "store",
                "capture", "note", "insert", "track", "buy", "purchase",
                "order")),
)

_CLAUSE_SPLIT = re.compile(
    r"\s*(?:;|->|→|\n|\bthen\b|\bafter that\b|\band then\b|\bnext\b"
    r"|\bfollowed by\b)\s*", re.I)

_QUOTED = re.compile(r"[\"'`]([^\"'`]+)[\"'`]")

_KV = re.compile(r"\b([A-Za-z_][\w -]*?)\s*(?:=|:)\s*"
                 r"(\"[^\"]*\"|'[^']*'|[^\s,;]+)")

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")

_MONEY = re.compile(r"(?:[$€£]\s*)?-?\d[\d,]*(?:\.\d+)?")

_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")

_STOP = frozenset((
    "a", "an", "the", "to", "for", "with", "of", "and", "or", "my", "me",
    "please", "it", "that", "this", "same", "again", "new", "into", "on",
    "in", "from", "by", "using", "use", "all", "any", "some"))

def _tool_entries(tools):
    if isinstance(tools, dict):
        out = []
        for name, spec in tools.items():
            if isinstance(spec, dict):
                entry = dict(spec)
                entry.setdefault("name", name)
                out.append(entry)
        return out
    return [t for t in (tools or []) if isinstance(t, dict) and t.get("name")]

def _match_action(clause):
    low = clause.lower()
    for action, words in _ACTION_WORDS:
        for word in words:
            if re.search(r"\b%s\b" % re.escape(word), low):
                return action, word
    return None, None

def _tool_score(clause, tool):
    """How strongly a clause names one tool: name over keyword over field."""
    low = clause.lower()
    words = set(re.findall(r"[a-z0-9_]+", low))
    score = 0
    name = str(tool.get("name") or "").lower()
    if name and (name in words or re.search(r"\b%s\b" % re.escape(name), low)):
        score += 6
    for kw in tool.get("keywords") or []:
        if str(kw).lower() in words:
            score += 3
    for group in (tool.get("nouns") or {}).values():
        if isinstance(group, list):
            score += sum(1 for n in group if str(n).lower() in words)
    for field in (tool.get("fields") or {}):
        if str(field).lower() in words:
            score += 1
    return score

def _match_tool(clause, tools):
    scored = sorted(((_tool_score(clause, t), str(t.get("name")), t)
                     for t in tools), key=lambda x: (-x[0], x[1]))
    if not scored or scored[0][0] <= 0:
        return None, []
    best = scored[0][0]
    tied = [t for score, _n, t in scored if score == best]
    return tied[0], tied

_FIELD_ALIASES = {
    "title": ("title", "name", "subject", "item", "what", "about", "thing",
              "label", "summary"),
    "contact": ("contact", "person", "who", "email", "for"),
    "amount": ("amount", "value", "price", "cost", "total", "money", "sum"),
    "date": ("date", "when", "due", "deadline", "day"),
    "id": ("id", "record", "record_id", "target"),
}

def _norm_key(key):
    return re.sub(r"\s+", "_", str(key or "").strip().lower()).rstrip("s")

def _field_for_key(key, fields):
    want = _norm_key(key)
    for field in fields or {}:
        if _norm_key(field) == want:
            return field
    for field, aliases in _FIELD_ALIASES.items():
        if field in (fields or {}) and want in aliases:
            return field
    return None

def _field_category(fields, field):
    return str((fields or {}).get(field) or "").lower()

def _typed_value(value, category):
    text = str(value).strip()
    cat = str(category or "").lower()
    if any(w in cat for w in ("money", "amount", "price", "number", "count")):
        m = _MONEY.search(text.replace(",", ""))
        if m:
            try:
                num = float(m.group(0).replace("$", "").replace("€", "")
                            .replace("£", ""))
                return int(num) if num.is_integer() else num
            except ValueError:
                pass
    if "bool" in cat:
        return text.lower() in ("1", "true", "yes", "on")
    return text

def _unquote(text):
    text = str(text).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'`":
        return text[1:-1]
    return text

def _best_field_for_value(value, fields, used):
    """The unused field a bare value most likely belongs to, by its shape."""
    free = [f for f in (fields or {}) if f not in used and f != "id"]
    if not free:
        return None
    text = str(value)
    cats = {f: _field_category(fields, f) for f in free}

    def prefer(markers):
        for field in free:
            if any(m in cats[field] for m in markers):
                return field
        return None

    if "@" in text:
        hit = prefer(("person", "contact", "email"))
        if hit:
            return hit
    if _DATE.fullmatch(text):
        hit = prefer(("date", "day"))
        if hit:
            return hit
    m = _MONEY.fullmatch(text)
    if m and any(ch.isdigit() for ch in text):
        hit = prefer(("money", "amount", "price", "number"))
        if hit:
            return hit
    for field in free:
        if any(w in cats[field] for w in ("keyword", "title", "subject",
                                         "name", "text")):
            return field
    return free[0]

def _phrase_regex(pattern):
    """Compile a phrase with ``{slot}`` placeholders into named regex groups."""
    parts = re.split(r"\{([A-Za-z_]\w*)\}", str(pattern))
    out = ""
    for i, part in enumerate(parts):
        if i % 2 == 0:
            out += re.escape(part)
        elif not "".join(parts[i + 1:]):
            # a trailing slot has nothing to stop at, so a lazy match would
            # capture one character ("buy milk" -> title "m")
            out += r"(?P<%s>.+)" % part
        else:
            out += r"(?P<%s>.+?)" % part
    return out

def normalize_pipeline(pipeline, chain=True):
    """Fill the safe defaults a hand-written pipeline usually omits."""
    if not isinstance(pipeline, dict):
        return pipeline
    out = dict(pipeline)
    out["name"] = pipeline_name(out.get("name") or "pipeline")
    try:
        out["version"] = max(1, int(out.get("version") or 1))
    except (TypeError, ValueError):
        out["version"] = 1
    out.setdefault("schedule", None)
    raw = out.get("steps")
    if isinstance(raw, list):
        steps = []
        for i, step in enumerate(raw):
            if not isinstance(step, dict):
                steps.append(step)
                continue
            s = dict(step)
            s.setdefault("id", "s%d" % (i + 1))
            s.setdefault("args", {})
            if chain and "depends_on" not in s and i > 0:
                # Chain onto the previous step's actual id. After a reorder
                # or a caller-supplied id, "s<i>" may not exist, and a
                # dangling dependency makes the whole pipeline invalid.
                prev = steps[-1] if steps else None
                prev_id = prev.get("id") if isinstance(prev, dict) else None
                if prev_id:
                    s["depends_on"] = [prev_id]
            steps.append(s)
        out["steps"] = steps
    return out
