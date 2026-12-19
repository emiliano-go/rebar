"""Argument extraction, natural-language composition and suggestions."""
import re
from .build import _template_refs
from .execute import pipeline_name
from .schedule import _CLAUSE_SPLIT, _DATE, _EMAIL, _KV, _QUOTED, _STOP, _best_field_for_value, _cron_fields, _field_category, _field_for_key, _match_action, _match_tool, _phrase_regex, _tool_entries, _tool_score, _typed_value, _unquote

def _match_phrasing(clause, tool):
    """Args from the tool's declared phrasing, if one matches the clause."""
    fields = tool.get("fields") or {}
    for entry in tool.get("phrasing") or []:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            continue
        pattern, slots = entry
        try:
            m = re.search(_phrase_regex(pattern), clause, re.I)
        except re.error:
            continue
        if not m:
            continue
        args = {}
        for key, value in (m.groupdict() or {}).items():
            field = _field_for_key(key, fields) or key
            args[field] = _typed_value(value, _field_category(fields, field))
        for field, sub in (slots or {}).items():
            if field in args or not isinstance(sub, str):
                continue
            try:
                sm = re.search(_phrase_regex(sub), clause, re.I)
            except re.error:
                continue
            if sm:
                got = next((v for v in (sm.groupdict() or {}).values() if v),
                           None)
                if got is not None:
                    args[field] = _typed_value(
                        got, _field_category(fields, field))
        return args
    return None

def _extract_args(clause, tool, action):
    """Fields from one clause, most explicit evidence first.

    Key/value pairs win, then quoted values, emails and dates, then the
    typed money/number and prepositional phrases; the verb fallback runs only
    for a create that found nothing else.
    """
    fields = tool.get("fields") or {}
    phrased = _match_phrasing(clause, tool)
    if phrased is not None:
        return phrased
    args = {}
    seen = set()
    for m in _KV.finditer(clause):
        field = _field_for_key(m.group(1), fields)
        value = _unquote(m.group(2))
        if field and field not in args:
            args[field] = _typed_value(value, _field_category(fields, field))
            seen.add(value)
    for m in _QUOTED.finditer(clause):
        value = m.group(1)
        if value in seen:
            continue
        field = _best_field_for_value(value, fields, args)
        if field:
            args[field] = _typed_value(value, _field_category(fields, field))
            seen.add(value)
    for m in _EMAIL.finditer(clause):
        value = m.group(0)
        if value in seen:
            continue
        field = _best_field_for_value(value, fields, args)
        if field:
            args[field] = value
            seen.add(value)
    for m in _DATE.finditer(clause):
        value = m.group(0)
        if value in seen:
            continue
        field = next((f for f in fields
                      if "date" in _field_category(fields, f)), None)
        if field:
            args[field] = value
            seen.add(value)
    money_field = next((f for f in fields
                        if any(w in _field_category(fields, f)
                               for w in ("money", "amount", "price"))), None)
    number_field = next((f for f in fields
                         if any(w in _field_category(fields, f)
                                for w in ("number", "count", "qty"))), None)
    # A date or a clock time is full of digits; reading 2026 as an amount is
    # worse than leaving the amount empty.
    numeric_text = _DATE.sub(" ", clause)
    numeric_text = re.sub(r"\b\d{1,2}:\d{2}\b", " ", numeric_text)
    if money_field and money_field not in args:
        m = re.search(r"[$€£]?\s*\d[\d,]*(?:\.\d+)?", numeric_text)
        if m and any(ch.isdigit() for ch in m.group(0)):
            args[money_field] = _typed_value(
                m.group(0), _field_category(fields, money_field))
    elif number_field and number_field not in args:
        m = re.search(r"\b\d[\d,]*(?:\.\d+)?\b", numeric_text)
        if m:
            args[number_field] = _typed_value(
                m.group(0), _field_category(fields, number_field))
    person_field = next((f for f in fields
                         if any(w in _field_category(fields, f)
                                for w in ("person", "contact"))), None)
    title_field = _field_for_key("title", fields) \
        or next((f for f in fields if f != "id"), None)
    for m in re.finditer(
            r"\b(with|for|from|by|about)\s+"
            r"([A-Za-z][\w'-]*(?:\s+[A-Za-z][\w'-]*){0,2})", clause):
        prep, value = m.group(1).lower(), m.group(2).strip()
        words = [w for w in value.split()
                 if w.lower() not in _STOP
                 and w.lower() != str(tool.get("name") or "").lower()
                 and w.lower() not in {str(k).lower()
                                       for k in tool.get("keywords") or []}]
        value = " ".join(words[:2]).strip(" .")
        if not value:
            continue
        if prep == "with" and person_field and person_field not in args:
            args[person_field] = value
        elif title_field and title_field not in args:
            args[title_field] = _typed_value(
                value, _field_category(fields, title_field))
    titled = re.search(r"\b(?:called|named|titled)\s+([^,;]+)", clause, re.I)
    if titled and not any(f in args for f in ("title", "name", "subject")):
        field = _field_for_key("title", fields)
        if field:
            args[field] = _typed_value(titled.group(1).strip(),
                                      _field_category(fields, field))
    if action == "create" and not args:
        m = re.search(
            r"\b(?:create|add|record|save|log|store|capture|note|insert|"
            r"track|buy|purchase|order)\s+(?:(?:a|an|the)\s+)?(.+?)"
            r"(?:\s+(?:to|into|in|for|with)\s+.*)?$", clause, re.I)
        if m:
            value = m.group(1).strip(" .")
            title = _field_for_key("title", fields) \
                or next(iter(fields or {}), None)
            if value and title:
                args[title] = _typed_value(
                    value, _field_category(fields, title))
    if action == "query":
        return args
    return args

def _slug_request(text, fallback="pipeline"):
    words = [w for w in re.findall(r"[A-Za-z0-9]+", str(text or "").lower())
             if w not in _STOP]
    return pipeline_name("-".join(words[:6]) or fallback)

def _time_of_day(text):
    m = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", text or "", re.I)
    if not m:
        return "09:00"
    hour = int(m.group(1))
    minute = int(m.group(2) or 0)
    ampm = (m.group(3) or "").lower()
    if ampm == "pm" and hour < 12:
        hour += 12
    if ampm == "am" and hour == 12:
        hour = 0
    hour = max(0, min(23, hour))
    minute = max(0, min(59, minute))
    return "%02d:%02d" % (hour, minute)

def parse_schedule(text):
    """A schedule object from a phrase ("every day at 9", "weekdays", cron).

    Returns None when the phrase names no recurrence: guessing a schedule from
    "sometimes" would create a task that silently never runs.
    """
    low = str(text or "").strip().lower()
    if not low:
        return None
    if len(low.split()) == 5 and _cron_fields(low) is not None:
        # Five words are only a cron expression when every field parses:
        # "create a note hello world" is a request, not a schedule.
        return {"cron": low}
    at = _time_of_day(low)
    m = re.search(r"every\s+(\d+)\s*hours?", low)
    if m:
        return {"every": "interval_hours", "hours": int(m.group(1))}
    # Whole words only: "your call" is not hourly and "birthday" is not daily.
    if re.search(r"\b(?:hourly|hours?)\b", low):
        return {"every": "interval_hours", "hours": 1}
    days = ("monday", "tuesday", "wednesday", "thursday", "friday",
            "saturday", "sunday")
    if "weekday" in low:
        hh, mm = (int(x) for x in at.split(":"))
        return {"cron": "%d %d * * 1-5" % (mm, hh)}
    named = next((d for d in days if d in low), None)
    if named and (re.search(r"\b(?:weekly|weeks?)\b", low) or "every" in low):
        return {"every": "week", "weekday": named, "at": at}
    if re.search(r"\b(?:weekly|weeks?)\b", low):
        return {"every": "week", "weekday": 0, "at": at}
    if re.search(r"\bdays?\b|\bdaily\b", low):
        return {"every": "day", "at": at}
    return None

_SCHEDULE_PHRASE = re.compile(
    r"\b(?:every\s+(?:\d+\s+hours?|day|week|weekday|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
    r"(?:\s+at\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?)?"
    r"|daily(?:\s+at\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?)?"
    r"|weekly(?:\s+on\s+\w+)?"
    r"|hourly)\b", re.I)

def _extract_schedule(text):
    """Split a schedule phrase out of a request.

    @returns ``(schedule, remaining text, warning)``; the schedule is None
    when no recurrence phrase was found.
    """
    m = _SCHEDULE_PHRASE.search(text or "")
    if not m:
        return None, text, None
    sched = parse_schedule(m.group(0))
    if sched is None:
        return None, text, "could not read the schedule %r" % m.group(0)
    if "cron" not in sched and "at" not in sched:
        # "daily shopping check at 08:00": the time can follow the words that
        # name the task, not the recurrence word itself
        tm = re.search(r"\bat\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)", text,
                       re.I)
        if tm:
            sched["at"] = _time_of_day(tm.group(1))
    return sched, (text[:m.start()] + text[m.end():]), None

def _compose_step(clause, tools, index, fallback_tool=None, prev_step=None):
    """(step, needs, warnings) for one clause of a request."""
    clause = clause.strip(" .")
    if not clause:
        return None, [], []
    action, action_word = _match_action(clause)
    tool, tied = _match_tool(clause, tools)
    if tool is None and fallback_tool is not None:
        # a request usually names its tool once: "buy eggs then list shopping"
        tool = fallback_tool
        tied = []
    if tool is None and prev_step is not None:
        tool = next((t for t in tools
                     if t.get("name") == prev_step.get("tool")), None)
        tied = []
    needs = []
    warnings = []
    if tool is None:
        if action is None:
            return None, [], []
        needs.append("Which tool should handle %r?" % clause)
        return None, needs, warnings
    if len(tied) > 1:
        needs.append("Which tool did you mean for %r: %s?"
                     % (clause, ", ".join(t.get("name") for t in tied)))
    actions = [str(a) for a in (tool.get("actions") or [])]
    if action is None:
        action = "create" if "create" in actions else (
            "query" if "query" in actions else (actions[0] if actions else None))
    if action not in actions and actions:
        warnings.append("%s does not declare action %r (has: %s)"
                        % (tool.get("name"), action, ", ".join(actions)))
    args = _extract_args(clause, tool, action)
    step = {"id": "s%d" % index, "tool": tool.get("name"),
            "action": action, "args": args, "depends_on": []}
    if index > 1:
        prev = "s%d" % (index - 1)
        step["depends_on"] = [prev]
        if action in ("edit", "delete") and not (
                args.get("id") or args.get("record_id")):
            # the target is what the previous step produced; a field path
            # keeps it a live value instead of a frozen copy
            step["args"]["id"] = "${%s.record.id}" % prev
        if re.search(r"\b(it|that|same|again)\b", clause, re.I) and not args:
            step["args"] = {"id": "${%s.record.id}" % prev} \
                if action in ("edit", "delete") else {}
    elif action in ("edit", "delete") and not (
            args.get("id") or args.get("record_id")):
        needs.append("Which record should be %s?"
                     % ("deleted" if action == "delete" else "edited"))
    refs = _template_refs(step["args"])
    for ref in refs:
        sid = ref.split(".", 1)[0]
        if sid not in (step["depends_on"] or []):
            step["depends_on"].append(sid)
    if action == "create":
        for field in tool.get("required") or []:
            if field not in step["args"]:
                needs.append("What is the %s for %s?"
                             % (field, tool.get("name")))
    return step, needs, warnings

def compose_pipeline(request, tools, name=None, schedule=None):
    """Build a pipeline from a plain-language request and the tool registry.

    General by construction: the registry's own names, keywords, fields and
    phrasing decide what a clause means. A clause that names no tool (or ties
    between two) comes back as a question in `needs` instead of a guessed
    step, and the request is still parsed so a person can see the rest.
    """
    text = str(request or "").strip()
    entries = _tool_entries(tools)
    parsed_schedule, text, sched_warning = _extract_schedule(text)
    if schedule is None:
        schedule = parsed_schedule
    warnings = [sched_warning] if sched_warning else []
    clauses = [c for c in _CLAUSE_SPLIT.split(text) if c and c.strip()]
    steps, needs = [], []
    mentioned = [t for t in entries if _tool_score(text, t) > 0]
    fallback = mentioned[0] if len(mentioned) == 1 else None
    for clause in clauses:
        step, want, warn = _compose_step(
            clause, entries, len(steps) + 1, fallback_tool=fallback,
            prev_step=steps[-1] if steps else None)
        warnings.extend(warn)
        needs.extend(want)
        if step is not None:
            steps.append(step)
    pipeline = {"name": pipeline_name(name or _slug_request(text)),
                "version": 1, "steps": steps,
                "schedule": schedule}
    ok = bool(steps) and not needs
    if not clauses:
        needs.append("What should the pipeline do?")
    elif not steps and not needs:
        needs.append("I could not find a tool or action in %r" % text)
    return {"ok": ok, "pipeline": pipeline, "needs": needs,
            "warnings": warnings}

def suggest_fixes(violations):
    """Turn each validation violation into one actionable suggestion."""
    out = []
    for raw in violations or []:
        v = str(raw)
        fix = None
        m = re.search(r"unknown dependency (\S+)", v)
        if m:
            dep = m.group(1)
            fix = ("Add a step with id %r, or remove it from depends_on."
                   % dep)
        elif "template references unknown step" in v:
            fix = "Point the template at an existing step id, or add that step."
        elif "without a declared dependency" in v:
            m = re.search(r"references (\S+) without", v)
            fix = ("Add %s to this step's depends_on so the value is ready."
                   % (m.group(1) if m else "the step"))
        elif "dependency cycle" in v:
            fix = "Remove one depends_on edge that closes the loop."
        elif "duplicate step ids" in v:
            fix = "Give each step a distinct id."
        elif re.search(r"missing required arg (\S+)", v):
            m = re.search(r"missing required arg (\S+)", v)
            fix = ("Provide args.%s, for example as a literal or ${step}."
                   % m.group(1))
        elif re.search(r"expected (integer|number|boolean|array|object|string)", v):
            m = re.search(r"(\S+)\.(\S+): expected (\w+)", v)
            if m:
                fix = ("Pass %s.%s as a %s (a template result may still be "
                       "text unless the schema coerces it)."
                       % (m.group(1), m.group(2), m.group(3)))
        elif "not in enum" in v:
            fix = "Use one of the values the tool's schema allows."
        elif "not permitted" in v:
            fix = ("Ask an administrator to allow that tool, or use a tool "
                   "this caller may run.")
        elif "retries must be" in v:
            fix = "Use a whole number of retries from 0 to 3."
        elif "malformed condition" in v:
            fix = ("Use {\"step\": \"s1\", \"result_ok\": true} or "
                   "{\"step\": \"s1\", \"contains\": \"text\"}.")
        elif "condition step" in v and "not a dependency" in v:
            fix = "Add the condition's step to depends_on."
        elif "missing tool" in v or "has no tool" in v:
            fix = "Give the step a tool name."
        elif "pipeline has no steps" in v:
            fix = "Add at least one step."
        elif "cron" in v and "malformed" in v:
            fix = "Use five cron fields, e.g. \"0 9 * * 1-5\"."
        elif "weekday" in v:
            fix = "Use 0-6 or a day name (monday..sunday)."
        elif "timezone" in v:
            fix = "Use an IANA zone such as Europe/Madrid or UTC."
        elif "on_failure" in v:
            fix = "Use one step object or a non-empty list, each with a tool."
        out.append({"violation": v, "fix": fix or
                    "Fix this before saving; preview will not run a broken step."})
    return out

def _registry_specs(tools):
    """Validation specs derived from registry tool definitions."""
    type_of = {"keyword": "string", "person": "string", "date": "string",
               "money": "number", "number": "number", "count": "integer",
               "bool": "boolean", "boolean": "boolean"}
    specs = {}
    for name, spec in (tools or {}).items():
        if not isinstance(spec, dict):
            continue
        fields = spec.get("fields") or {}
        props = {}
        for field, category in fields.items():
            props[field] = {"type": type_of.get(str(category).lower(), "string")}
        props.setdefault("id", {"type": "string"})
        specs[name] = {"parameters": {
            "type": "object", "properties": props,
            "required": list(spec.get("required") or [])}}
    return specs
