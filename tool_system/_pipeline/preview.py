"""Preview and creation entry points."""
from core_py.loud import fell_back as _fell_back
import datetime

import step_guard as sg
from .build import _step_list, _template_refs, _topo_order, validate_pipeline
from .execute import pipeline_name
from .storage import normalize_schedule, save_pipeline, validate_schedule
from .schedule import from_template, next_run, normalize_pipeline
from .compose import _registry_specs, compose_pipeline, suggest_fixes

def preview_pipeline(pipeline, specs=None, permitted=None, ctl=None):
    """Everything known about a pipeline without running it.

    Validation, suggested fixes, execution order and per-step risk in one
    object: a person can approve a pipeline from this, and a dry run in the
    CLI/API/MCP returns exactly it.
    """
    violations = []
    if not isinstance(pipeline, dict):
        violations.append("pipeline must be an object")
        pipeline = {}
    verdict = validate_pipeline(pipeline, specs=specs, permitted=permitted)
    violations.extend(verdict["violations"])
    schedule = pipeline.get("schedule")
    if schedule is not None:
        violations.extend(validate_schedule(schedule))
    steps, _bad = _step_list(pipeline)
    order = _topo_order(steps) or []
    rows = []
    for step in order:
        sid = step.get("id")
        row = {"id": sid, "tool": step.get("tool"),
               "action": step.get("action"),
               "depends_on": list(step.get("depends_on") or []),
               "args": step.get("args") or {},
               "templates": sorted(set(_template_refs(
                   step.get("args") or {}))),
               "condition": step.get("condition"),
               "retries": step.get("retries", 0),
               "on_failure": bool(step.get("on_failure")),
               "confirm": bool(step.get("confirm"))}
        if ctl is not None:
            row["mutation"] = sg.is_mutation(ctl, step)
            tool = step.get("tool")
            # a step naming a list/object as its tool is invalid, and using
            # it as a dict key raised TypeError out of the HTTP route
            tool = tool if isinstance(tool, str) else None
            tools = getattr(ctl, "tools", None)
            tspec = tools.get(tool) if isinstance(tools, dict) else None
            row["record_step"] = bool(
                isinstance(tspec, dict)
                and step.get("action") in (tspec.get("actions") or []))
            row["requires_harness"] = not row["record_step"] \
                and not sg._host_routed(ctl, tool)
        rows.append(row)
    destructive = [r["id"] for r in rows
                   if str(r.get("action")) in ("delete", "edit")]
    summary = {"steps": len(steps),
               "mutations": sum(1 for r in rows if r.get("mutation")),
               "destructive": destructive,
               "needs_approval": bool(destructive
                                      or any(r.get("confirm") for r in rows)),
               "scheduled": bool(schedule),
               "retrying": [r["id"] for r in rows if r.get("retries")],
               "compensating": [r["id"] for r in rows if r.get("on_failure")]}
    out = {"ok": not violations, "violations": violations,
           "fixes": suggest_fixes(violations), "steps": rows,
           "order": [r["id"] for r in rows], "summary": summary}
    if schedule:
        try:
            nxt = next_run(normalize_schedule(schedule),
                          datetime.datetime.now(datetime.timezone.utc))
            out["next_run"] = nxt.isoformat(timespec="seconds") if nxt else None
        except Exception as exc:
            _fell_back()
            out["next_run"] = None
            out["schedule_error"] = str(exc)
    return out

def create_pipeline(ctl, request=None, steps=None, template=None,
                    params=None, name=None, schedule=None, save=True,
                    dry_run=False, specs=None, permitted=None, tools=None):
    """Create a pipeline end to end, from one of three descriptions.

    Exactly one source is used, in this order: explicit `steps`, a
    `template` plus `params`, or a natural-language `request`. The result is
    normalised, validated and previewed; nothing is saved when it is invalid
    or `dry_run`, so a caller always gets the reason and a suggested fix.
    """
    try:
        if steps is not None:
            if not isinstance(steps, list):
                raise ValueError("steps must be a list")
            pipeline = {"name": name or "pipeline", "version": 1,
                        "steps": steps, "schedule": schedule}
        elif template is not None:
            pipeline = from_template(template, params, name)
            if schedule is not None:
                pipeline["schedule"] = schedule
        elif request is not None:
            tool_source = tools if tools is not None else getattr(
                ctl, "tools", {}) if ctl is not None else {}
            composed = compose_pipeline(request, tool_source, name=name,
                                        schedule=schedule)
            pipeline = composed["pipeline"]
            if not composed["ok"]:
                return {"ok": False, "error": "the request is not specific "
                        "enough yet", "pipeline": pipeline,
                        "needs": composed["needs"],
                        "warnings": composed["warnings"],
                        "violations": [], "fixes": []}
        else:
            raise ValueError("give steps, a template, or a request")
    except ValueError as exc:
        return {"ok": False, "error": str(exc), "pipeline": None,
                "violations": [str(exc)], "fixes": []}
    pipeline = normalize_pipeline(pipeline)
    if name:
        pipeline["name"] = pipeline_name(name)
    if ctl is not None:
        if specs is None:
            specs = _registry_specs(getattr(ctl, "tools", {}) or {})
        try:
            host_specs = getattr(
                __import__("mcp_client")._host_for(ctl), "specs", None)
            if isinstance(host_specs, dict):
                specs = dict(specs or {})
                for tool, spec in host_specs.items():
                    specs.setdefault(tool, spec)
        except Exception:
            _fell_back()
            pass
    preview = preview_pipeline(pipeline, specs=specs,
                               permitted=permitted, ctl=ctl)
    if not preview["ok"]:
        return {"ok": False, "error": "pipeline is not valid",
                "pipeline": pipeline, "violations": preview["violations"],
                "fixes": preview["fixes"], "preview": preview}
    if dry_run or not save or ctl is None:
        return {"ok": True, "dry_run": True, "pipeline": pipeline,
                "preview": preview}
    path = save_pipeline(ctl, pipeline)
    return {"ok": True, "pipeline": pipeline, "path": path,
            "preview": preview}
