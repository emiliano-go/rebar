#!/usr/bin/env python3
"""Pipeline tests (roadmap Phase 5): recorder hook, build with data
dependencies, validation, editor ops, host/harness execution,
scheduling, and pattern suggestions. Hermetic."""
import datetime
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
os.environ.setdefault("REBAR_TOTEM", "0")
# Schedules without a timezone default to the server zone; pin it so these
# gates are hermetic, and name a zone explicitly in the zone-aware gates.
os.environ["REBAR_TZ"] = "UTC"

fails = 0


def check(name, cond, extra=""):
    global fails
    print(("ok   " if cond else "FAIL ") + name
          + ("" if cond else " :: " + str(extra)[:200]))
    if not cond:
        fails += 1


import mcp_client as mc  # noqa: E402
import mcp_host  # noqa: E402
import pipeline as pl  # noqa: E402
from core_py.hooks import TurnContext  # noqa: E402
from rebartools.tool_ctl import ToolCtl  # noqa: E402

ctl = ToolCtl(user="pipetest", data=tempfile.mkdtemp())

# --- recorder hook ---
ctl._settings_load = lambda: {"rebar_record": True}
hook = pl.record_hook(ctl)
ctx = TurnContext(text="add milk", tool="shopping", action="create",
                  result={"status": "done", "args": {"item": "milk"},
                          "value": "added milk"})
hook.on_turn_end(ctx)
entries = pl.load_journal(ctl)
check("recorder journals executed turn",
      len(entries) == 1 and entries[0]["tool"] == "shopping"
      and entries[0]["args"] == {"item": "milk"}, entries)
ctl._settings_load = lambda: {}
hook.on_turn_end(ctx)
check("recorder off by default settings",
      len(pl.load_journal(ctl)) == 1, pl.load_journal(ctl))

# --- build with data dependencies ---
pipe = pl.build_pipeline([
    {"tool": "lookup", "action": "search", "args": {"q": "code"},
     "result": "result code: ZX42"},
    {"tool": "fetch", "action": "get", "args": {"code": "ZX42"},
     "result": "done"},
], name="demo")
check("build templates previous-result args",
      pipe["steps"][1]["args"]["code"] == "${s1}"
      and pipe["steps"][1]["depends_on"] == ["s1"], pipe)

# --- validation ---
cycle = {"name": "c", "steps": [
    {"id": "s1", "tool": "a", "args": {}, "depends_on": ["s2"]},
    {"id": "s2", "tool": "b", "args": {}, "depends_on": ["s1"]}]}
v = pl.validate_pipeline(cycle)
check("validate catches dependency cycle", not v["valid"]
      and any("cycle" in x for x in v["violations"]), v)
missing = {"name": "m", "steps": [
    {"id": "s1", "tool": "a", "args": {}, "depends_on": ["s9"]}]}
v = pl.validate_pipeline(missing)
check("missing dependency is not reported as a cycle", not v["valid"]
      and any("unknown dependency s9" in x for x in v["violations"])
      and not any("cycle" in x for x in v["violations"]), v)
r = pl.run_pipeline(None, missing)
check("run names the missing dependency", r["status"] == "failed"
      and r["reason"] == "unknown dependency s9", r)
r = pl.run_pipeline(None, cycle)
check("run still names a real cycle", r["status"] == "failed"
      and r["reason"] == "dependency cycle", r)
v = pl.validate_pipeline(pipe, specs={
    "fetch": {"parameters": {"properties": {"code": {"type": "string"}},
                             "required": ["code"]}}})
check("validate passes a sound pipeline", v["valid"], v)
v = pl.validate_pipeline(pipe, permitted={"lookup"})
check("validate enforces permissions",
      any("not permitted" in x for x in v["violations"]), v)
bad = {"name": "bad", "steps": [
    {"id": "s1", "tool": "a", "args": {}, "depends_on": [], "retries": 99},
    {"id": "s2", "tool": "b", "args": {}, "depends_on": ["s9"],
     "condition": {"step": "s1", "reslt_ok": True}}]}
v = pl.validate_pipeline(bad)
check("validate catches unbounded retries",
      any("retries" in x for x in v["violations"]), v)
check("validate catches malformed condition",
      any("malformed condition" in x for x in v["violations"]), v)
bad2 = {"name": "bad2", "steps": [
    {"id": "s1", "tool": "a", "args": {}, "depends_on": []},
    {"id": "s2", "tool": "b", "args": {"x": "${s1}"}, "depends_on": []}]}
v = pl.validate_pipeline(bad2)
check("validate catches template without declared dependency",
      any("without a declared dependency" in x for x in v["violations"]), v)

# --- editor ops ---
p2 = pl.build_pipeline([], name="ed")
pl.add_step(p2, {"tool": "a", "action": "x", "args": {"k": 1, "depends_on": []}})
pl.add_step(p2, {"tool": "b", "action": "y", "args": {}})
pl.move_step(p2, "s2", 0)
check("editor move reorders", p2["steps"][0]["id"] == "s2", p2)
pl.update_step(p2, "s2", args={"k": 2})
check("editor update edits fields", p2["steps"][0]["args"] == {"k": 2}, p2)
pl.remove_step(p2, "s1")
check("editor remove drops step and deps",
      [s["id"] for s in p2["steps"]] == ["s2"], p2)
check("editor html renders steps",
      "data-step-id=" in pl.render_editor_html(p2)
      and "b" in pl.render_editor_html(p2))

# --- scheduling ---
after = datetime.datetime(2026, 12, 13, 10, 0,
                          tzinfo=datetime.timezone.utc)
nr = pl.next_run({"every": "day", "at": "09:00"}, after)
check("daily next_run rolls to tomorrow 09:00",
      nr is not None and nr.day == 14 and nr.hour == 9, nr)
nr = pl.next_run({"cron": "0 9 * * 1"}, after)
check("cron weekly Monday 09:00",
      nr is not None and nr.weekday() == 0 and nr.hour == 9, nr)
nr = pl.next_run({"every": "interval_hours", "hours": 6}, after)
check("interval next_run", nr is not None and nr.hour == 16, nr)
nr = pl.next_run({"every": "day", "at": "09:00",
                  "timezone": "America/Montevideo"}, after)
check("daily wall time uses the schedule zone",
      nr == datetime.datetime(2026, 12, 13, 12, 0,
                              tzinfo=datetime.timezone.utc), nr)
nr = pl.next_run({"cron": "0 9 * * *",
                  "timezone": "America/Montevideo"}, after)
check("cron wall time uses the schedule zone",
      nr == datetime.datetime(2026, 12, 13, 12, 0,
                              tzinfo=datetime.timezone.utc), nr)
gap = pl.next_run({"every": "day", "at": "02:30",
                   "timezone": "America/New_York"},
                  datetime.datetime(2026, 3, 7, 12, 0,
                                    tzinfo=datetime.timezone.utc))
check("DST gap skips the nonexistent wall time",
      gap == datetime.datetime(2026, 3, 9, 6, 30,
                               tzinfo=datetime.timezone.utc), gap)
first = pl.next_run({"every": "day", "at": "01:30",
                     "timezone": "America/New_York"},
                    datetime.datetime(2026, 11, 1, 5, 0,
                                      tzinfo=datetime.timezone.utc))
second = pl.next_run({"every": "day", "at": "01:30",
                      "timezone": "America/New_York"}, first)
check("DST overlap fires the first occurrence only",
      first == datetime.datetime(2026, 11, 1, 5, 30,
                                 tzinfo=datetime.timezone.utc)
      and second == datetime.datetime(2026, 11, 2, 6, 30,
                                      tzinfo=datetime.timezone.utc),
      (first, second))
overlap = {"every": "day", "at": "01:30", "timezone": "America/New_York"}
check("is_due does not repeat a DST overlap",
      not pl.is_due({"schedule": overlap}, "2026-11-01T05:30:00+00:00",
                    datetime.datetime(2026, 11, 1, 6, 30,
                                      tzinfo=datetime.timezone.utc)))
sched = {"every": "day", "at": "09:00", "timezone": "America/Montevideo"}
check("is_due compares the zoned occurrence in UTC",
      not pl.is_due({"schedule": sched}, "2026-12-13T12:00:00+00:00",
                    datetime.datetime(2026, 12, 14, 11, 59,
                                      tzinfo=datetime.timezone.utc))
      and pl.is_due({"schedule": sched}, "2026-12-13T12:00:00+00:00",
                    datetime.datetime(2026, 12, 14, 12, 0,
                                      tzinfo=datetime.timezone.utc)))
check("validate rejects an unknown timezone",
      pl.validate_schedule({"every": "day", "at": "09:00",
                            "timezone": "Mars/Olympus"}) != [])
normal = pl.normalize_schedule({"every": "day", "at": "09:00"})
check("normalize persists the default zone",
      normal.get("timezone") == "UTC", normal)
normal = pl.normalize_schedule({"every": "day", "at": "09:00",
                               "tz": "America/Montevideo"})
check("normalize resolves the tz alias",
      normal.get("timezone") == "America/Montevideo"
      and "tz" not in normal, normal)

# --- suggestions ---
seq = []
for _ in range(3):
    seq.append({"tool": "lookup", "action": "search", "status": "done"})
    seq.append({"tool": "fetch", "action": "get", "status": "done"})
sug = pl.suggest_pipelines(seq, min_count=3)
check("suggest finds repeated sequence",
      any(s["count"] >= 3 and s["steps"][0]["tool"] == "lookup"
          for s in sug), sug[:2])

# --- execution via host fixture ---
FIXTURE = r'''
import json, sys
TOOLS = [
  {"name": "add_numbers", "description": "Add two numbers",
   "inputSchema": {"type": "object", "properties": {
       "a": {"type": "integer"}, "b": {"type": "integer"}},
       "required": ["a", "b"]}},
  {"name": "text_echo", "description": "Echo text back",
   "inputSchema": {"type": "object", "properties": {
       "text": {"type": "string"}}, "required": ["text"]}},
]
for line in sys.stdin:
    try: msg = json.loads(line)
    except Exception: continue
    method, mid = msg.get("method"), msg.get("id")
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {
            "protocolVersion": "2025-03-26", "capabilities": {}}}
    elif method == "notifications/initialized":
        continue
    elif method == "tools/list":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}}
    elif method == "tools/call":
        p = msg.get("params") or {}
        name, args = p.get("name"), p.get("arguments") or {}
        if name == "add_numbers":
            total = int(args.get("a", 0)) + int(args.get("b", 0))
            resp = {"jsonrpc": "2.0", "id": mid, "result": {
                "content": [{"type": "text", "text": str(total)}],
                "structuredContent": {"sum": total}}}
        elif name == "text_echo":
            resp = {"jsonrpc": "2.0", "id": mid, "result": {
                "content": [{"type": "text", "text": str(args.get("text", ""))}]}}
        else:
            resp = {"jsonrpc": "2.0", "id": mid,
                    "error": {"code": -32601, "message": "unknown"}}
    else:
        continue
    sys.stdout.write(json.dumps(resp) + "\n"); sys.stdout.flush()
'''
_tmp = tempfile.mkdtemp()
_fx = os.path.join(_tmp, "fixture.py")
with open(_fx, "w") as fh:
    fh.write(FIXTURE)
host = mcp_host.Host([{"name": "fix", "command": [sys.executable, _fx]}],
                     pins_path=os.path.join(_tmp, "pins.json"))
host.connect_all()
ctl._mcp_host = host
try:
    pipe = {"name": "calc", "version": 1, "schedule": None, "steps": [
        {"id": "s1", "tool": "text_echo", "args": {"text": "6"},
         "depends_on": []},
        {"id": "s2", "tool": "add_numbers", "args": {"a": "${s1}", "b": 4},
         "depends_on": ["s1"]}]}
    r = pl.run_pipeline(ctl, pipe)
    check("host pipeline runs with substitution",
          r["status"] == "done" and "10" in r["results"]["s2"], r)
    # awaiting_harness pause + resume
    pipe2 = {"name": "ext", "version": 1, "schedule": None, "steps": [
        {"id": "s1", "tool": "external_tool", "args": {"x": "1"},
         "depends_on": []},
        {"id": "s2", "tool": "text_echo", "args": {"text": "${s1}"},
         "depends_on": ["s1"]}]}
    specs = {"external_tool": {"parameters": {
        "type": "object", "properties": {"x": {"type": "string"}},
        "required": ["x"]}}}
    r = pl.run_pipeline(ctl, pipe2, specs=specs)
    check("harness step pauses with pending call",
          r["status"] == "awaiting_harness" and r["pending"] == "s1", r)
    r = pl.run_pipeline(ctl, pipe2, specs=specs, results={"s1": "done text"})
    check("resume completes after harness result",
          r["status"] == "done" and r["results"]["s2"] == "done text", r)
    # malformed condition fails closed (step skipped, never executed)
    pipe_cond = {"name": "cond", "version": 1, "steps": [
        {"id": "s1", "tool": "text_echo", "args": {"text": "6"},
         "depends_on": []},
        {"id": "s2", "tool": "text_echo", "args": {"text": "nope"},
         "depends_on": ["s1"],
         "condition": {"step": "s1", "reslt_ok": True}}]}
    r = pl.run_pipeline(ctl, pipe_cond)
    check("malformed condition skips step (fail closed)",
          r["status"] == "done" and r["skipped"] == ["s2"]
          and r["results"].get("s2") == "", r)
    # unresolved template fails before execution
    pipe_t = {"name": "tpl", "version": 1, "steps": [
        {"id": "s1", "tool": "text_echo", "args": {"text": "${s9}"},
         "depends_on": []}]}
    r = pl.run_pipeline(ctl, pipe_t)
    check("unresolved template fails before execution",
          r["status"] == "failed" and r.get("failed_step") == "s1"
          and "unresolved" in r.get("reason", ""), r)
    # identical retry failure breaks instead of replaying retries
    _calls = [0]
    _orig_exec = mc._host_execute

    def _boom(_ctl, _call):
        _calls[0] += 1
        return {"role": "tool", "content": "Error: boom", "isError": True}

    mc._host_execute = _boom
    try:
        pipe_r = {"name": "retry", "version": 1, "steps": [
            {"id": "s1", "tool": "text_echo", "args": {"text": "x"},
             "depends_on": [], "retries": 3}]}
        r = pl.run_pipeline(ctl, pipe_r)
    finally:
        mc._host_execute = _orig_exec
    check("identical retry failure stops after one retry",
          r["status"] == "failed" and _calls[0] == 2
          and r.get("attempts") == 2 and "boom" in r.get("error", ""), (r, _calls))
    # a record-tool retry has no harness owner; it must retry through the
    # local bridge and still report the failure (it used to report "done")
    orig_record = pl._execute_record_step
    _rec = [0]

    def _denied(_ctl, _step, _args):
        _rec[0] += 1
        return {"role": "tool", "isError": True,
                "content": "Error: denied"}

    pl._execute_record_step = _denied
    try:
        pipe_rec = {"name": "rec", "version": 1, "steps": [
            {"id": "s1", "tool": "lookup", "action": "query", "args": {},
             "depends_on": [], "retries": 1}]}
        r = pl.run_pipeline(ctl, pipe_rec)
    finally:
        pl._execute_record_step = orig_record
    check("record-tool retry keeps the failure",
          r["status"] == "failed" and _rec[0] == 2
          and "denied" in r.get("error", ""), (r, _rec))
    pipe_none = {"name": "nt", "version": 1, "steps": [
        {"id": "s1", "args": {}, "depends_on": []}]}
    r = pl.run_pipeline(ctl, pipe_none)
    check("step without a tool fails with a sentence",
          r["status"] == "failed" and "no tool" in r.get("reason", ""), r)
    r = pl.run_pipeline(ctl, {"name": "empty", "version": 1, "steps": []})
    check("empty pipeline is not a success",
          r["status"] == "failed" and "no steps" in r.get("reason", ""), r)
    # cron: dom and dow are OR-ed when both are restricted, and leap day is
    # reachable inside the search window
    start = datetime.datetime(2026, 12, 13, 10, 0,
                              tzinfo=datetime.timezone.utc)
    nxt = pl.next_run({"cron": "0 9 13 * 1"}, start)
    check("cron dom/dow restricted fields are OR-ed",
          nxt is not None and nxt == datetime.datetime(
              2026, 12, 14, 9, 0, tzinfo=datetime.timezone.utc), nxt)
    nxt = pl.next_run({"cron": "0 9 */2 * 1"}, start)
    check("cron step wildcard is still restricted",
          nxt is not None and nxt.weekday() == 0
          or (nxt is not None and (nxt.day % 2 == 0)), nxt)
    nxt = pl.next_run({"cron": "0 0 29 2 *"},
                      datetime.datetime(2026, 3, 1, tzinfo=datetime.timezone.utc))
    check("cron leap day is reachable",
          nxt is not None and (nxt.month, nxt.day) == (2, 29), nxt)
    # save / load roundtrip
    path = pl.save_pipeline(ctl, pipe, "calc")
    check("save/load roundtrip",
          pl.load_pipeline(ctl, "calc")["steps"][1]["args"]["b"] == 4, path)
    # journal write / malformed line errors log to stderr instead of silent pass
    import io
    import json
    buf_err = io.StringIO()
    orig_stderr = sys.stderr
    try:
        sys.stderr = buf_err
        bad_ctl = type("BadCtl", (), {"data": "/nonexistent_rebar_dir_xyz/sub"})()
        pl.record_entry(bad_ctl, {"tool": "t"})
    finally:
        sys.stderr = orig_stderr
    check("record_entry logs write failure to stderr",
          "rebar pipeline journal write failed:" in buf_err.getvalue(),
          buf_err.getvalue())
    buf_err2 = io.StringIO()
    jpath = pl.journal_path(ctl)
    with open(jpath, "a") as fh:
        fh.write("{not valid json\n")
    try:
        sys.stderr = buf_err2
        pl.load_journal(ctl)
    finally:
        sys.stderr = orig_stderr
    check("load_journal logs malformed JSONL line to stderr",
          "rebar pipeline journal malformed line:" in buf_err2.getvalue(),
          buf_err2.getvalue())
    # validate_pipeline rejects malformed on_failure specs
    v_bad_type = pl.validate_pipeline({"steps": [
        {"id": "s1", "tool": "text_echo", "args": {}, "depends_on": [],
         "on_failure": "not-a-dict"}]})
    check("validate rejects non-dict/list on_failure",
          not v_bad_type["valid"] and any("on_failure" in v for v in v_bad_type["violations"]),
          v_bad_type)
    v_no_tool = pl.validate_pipeline({"steps": [
        {"id": "s1", "tool": "text_echo", "args": {}, "depends_on": [],
         "on_failure": {"args": {"x": 1}}}]})
    check("validate rejects on_failure without tool",
          not v_no_tool["valid"] and any("tool" in v for v in v_no_tool["violations"]),
          v_no_tool)
    v_bad_args = pl.validate_pipeline({"steps": [
        {"id": "s1", "tool": "text_echo", "args": {}, "depends_on": [],
         "on_failure": {"tool": "text_echo", "args": "bad"}}]})
    check("validate rejects on_failure with non-dict args",
          not v_bad_args["valid"] and any("args" in v for v in v_bad_args["violations"]),
          v_bad_args)
    v_bad_ref = pl.validate_pipeline({"steps": [
        {"id": "s1", "tool": "text_echo", "args": {}, "depends_on": [],
         "on_failure": {"tool": "text_echo", "args": {"text": "${unknown_step}"}}}]})
    check("validate rejects on_failure with unknown template ref",
          not v_bad_ref["valid"] and any("unknown step" in v for v in v_bad_ref["violations"]),
          v_bad_ref)
    v_ok_comp = pl.validate_pipeline({"steps": [
        {"id": "s1", "tool": "text_echo", "args": {"text": "ok"}, "depends_on": []},
        {"id": "s2", "tool": "text_echo", "args": {"text": "${s1}"}, "depends_on": ["s1"],
         "on_failure": {"tool": "text_echo", "args": {"text": "rollback ${s1}: ${error}"}}}]})
    check("validate accepts valid on_failure with step and error refs",
          v_ok_comp["valid"], v_ok_comp)
    # on_failure runs when a step fails, receives substituted args, populates compensation
    _comp_seen = []
    _orig_exec2 = mc._host_execute

    def _fail_s2(_ctl, _call):
        fn = _call["function"]["name"]
        if fn == "failing_tool":
            return {"role": "tool", "content": "Error: disk full", "isError": True}
        if fn == "rollback_tool":
            _comp_seen.append(json.loads(_call["function"]["arguments"]))
            return {"role": "tool", "content": "rolled back", "isError": False}
        return _orig_exec2(_ctl, _call)

    mc._host_execute = _fail_s2
    try:
        pipe_comp = {"name": "comp_fail", "version": 1, "steps": [
            {"id": "s1", "tool": "text_echo", "args": {"text": "res_42"},
             "depends_on": []},
            {"id": "s2", "tool": "failing_tool", "args": {"x": "${s1}"},
             "depends_on": ["s1"],
             "on_failure": {
                 "tool": "rollback_tool",
                 "args": {"target": "${s1}", "reason": "${error}"}}}]}
        r_comp = pl.run_pipeline(ctl, pipe_comp)
    finally:
        mc._host_execute = _orig_exec2
    check("on_failure runs on step failure with substituted args",
          r_comp["status"] == "failed"
          and r_comp.get("failed_step") == "s2"
          and "disk full" in r_comp.get("error", "")
          and len(r_comp.get("compensation") or []) == 1
          and r_comp["compensation"][0]["status"] == "done"
          and r_comp["compensation"][0]["result"] == "rolled back"
          and len(_comp_seen) == 1
          and _comp_seen[0]["target"] == "res_42"
          and "disk full" in _comp_seen[0]["reason"],
          (r_comp, _comp_seen))
    # on_failure does NOT run when step succeeds
    mc._host_execute = _fail_s2
    try:
        pipe_ok_comp = {"name": "comp_ok", "version": 1, "steps": [
            {"id": "s1", "tool": "text_echo", "args": {"text": "hello"},
             "depends_on": [],
             "on_failure": {"tool": "rollback_tool", "args": {"target": "x"}}}]}
        _comp_seen.clear()
        r_ok = pl.run_pipeline(ctl, pipe_ok_comp)
    finally:
        mc._host_execute = _orig_exec2
    check("on_failure does NOT run when step succeeds",
          r_ok["status"] == "done"
          and "compensation" not in r_ok
          and len(_comp_seen) == 0,
          (r_ok, _comp_seen))
    # on_failure with unresolved template records failed without executing tool
    def _fail_and_raise(_ctl, _call):
        fn = _call["function"]["name"]
        if fn == "failing_tool":
            return {"role": "tool", "content": "Error: boom", "isError": True}
        if fn == "crash_comp":
            raise RuntimeError("comp exploded")
        if fn == "rollback_tool":
            _comp_seen.append(json.loads(_call["function"]["arguments"]))
            return {"role": "tool", "content": "second comp ok", "isError": False}
        return _orig_exec2(_ctl, _call)

    mc._host_execute = _fail_and_raise
    try:
        _comp_seen.clear()
        pipe_comp_edge = {"name": "comp_edge", "version": 1, "steps": [
            {"id": "s1", "tool": "failing_tool", "args": {}, "depends_on": [],
             "on_failure": [
                 {"tool": "rollback_tool", "args": {"x": "${missing_step}"}},
                 {"tool": "crash_comp", "args": {"x": "1"}},
                 {"tool": "rollback_tool", "args": {"x": "${error}"}}]}]}
        r_edge = pl.run_pipeline(ctl, pipe_comp_edge)
    finally:
        mc._host_execute = _orig_exec2
    comps = r_edge.get("compensation") or []
    check("on_failure unresolved template skips execution and records failure",
          r_edge["status"] == "failed"
          and r_edge.get("failed_step") == "s1"
          and len(comps) == 3
          and comps[0]["status"] == "failed"
          and "unresolved template" in comps[0].get("error", ""),
          r_edge)
    check("on_failure exception is caught without masking failure or aborting rest",
          len(comps) == 3
          and comps[1]["status"] == "failed"
          and "comp exploded" in comps[1].get("error", "")
          and comps[2]["status"] == "done"
          and comps[2]["result"] == "second comp ok"
          and len(_comp_seen) == 1,
          (r_edge, _comp_seen))
finally:
    host.close()

print("\n%d fail(s)" % fails)
sys.exit(1 if fails else 0)
