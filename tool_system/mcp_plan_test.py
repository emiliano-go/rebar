"""mcp_plan gates: decomposition caps, ambiguity abstention, advance,
retry-by-rebind (never verbatim replay), repeat detection, turn budget.
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

FAILS = []


def gate(name, ok, detail=None):
    print("  %-62s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


import mcp_plan as mp  # noqa: E402
from rebartools.tool_ctl import ToolCtl  # noqa: E402


def fn(name, desc, props, required=()):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "required": list(required),
                       "properties": props}}}


TOOLS = [
    fn("create_event", "Add an event to the calendar.",
       {"summary": {"type": "string", "description": "event summary"}}, ["summary"]),
    fn("filesystem_read_file", "Read a file from disk and return its text.",
       {"path": {"type": "string", "description": "path to the file"}}, ["path"]),
    fn("get_time", "Return the current time and date.", {}, ()),
]
ALLOW_ALL = ["*"]


def fresh():
    ctl = ToolCtl(user="plan-test", data=tempfile.mkdtemp(prefix="plan_"))
    return ctl


# decompose
parts = mp.decompose("read the file /etc/hostname. then add an event to the calendar with summary lunch")
gate("decompose splits on sentence boundaries", len(parts) == 2, parts)
many = mp.decompose(". ".join("step %d" % i for i in range(20)))
gate("decompose caps at MAX_STEPS with merged tail", len(many) == mp.MAX_STEPS, len(many))
gate("decompose of empty text is empty", mp.decompose("") == [])

ctl = fresh()
# two-step happy path: read file, then create event
r = mp.start_plan(ctl, parts, TOOLS)
gate("start_plan proposes step 1", bool(r and r.get("tool_calls")), r)
gate("plan state recorded with pending step 2",
     ctl._mcp_plan["steps"][1]["status"] == "pending", ctl._mcp_plan["steps"])
ps = ctl._mcp_plan.get("state")
gate("a hierarchical plan state is attached to the flat plan",
     ps is not None and len(ps.nodes) == 3 and ps.node(ps.root).children,
     ps.summary() if ps is not None else None)
gate("the first step is the active node",
     ps.nodes[ps.order[1]].status == "active",
     [(n, ps.nodes[n].status) for n in ps.order])
ok_result = {"content": [{"type": "text", "text": "file body"}]}
r2 = mp.plan_advance(ctl, ok_result, TOOLS, [], allow=ALLOW_ALL)
gate("advance proposes step 2 after success", bool(r2.get("tool_calls")), r2)
gate("a checked step is a verified fact in the plan state",
     ps.nodes[ps.order[1]].status == "done" and ps.facts,
     (ps.nodes[ps.order[1]].status, ps.pollution()))
r3 = mp.plan_advance(ctl, ok_result, TOOLS, [], allow=ALLOW_ALL)
gate("plan completes and clears state",
     "Plan complete" in r3.get("content", "") and not hasattr(ctl, "_mcp_plan"), r3)
gate("clearing a plan ends its task-scoped memory",
     ps.ended_tasks and not ps.abstractions, ps.pollution())
gate("completion wording does not overclaim verification",
     "verified" not in r3.get("trace", ""), r3.get("trace"))

# failure: identical re-bind must stop, not replay the same call
ctl = fresh()
mp.start_plan(ctl, ["read the file /etc/hostname", "add an event to the calendar with summary lunch"], TOOLS)
ps = ctl._mcp_plan.get("state")
err = {"isError": True, "content": [{"type": "text", "text": "Error: no such file"}]}
r = mp.plan_advance(ctl, err, TOOLS, [], allow=ALLOW_ALL)
gate("failed step with identical re-bind stops the plan",
     r.get("tool_calls") is None and "stopped" in r.get("content", ""), r)
gate("plan state cleared after deterministic failure",
     not hasattr(ctl, "_mcp_plan"))
gate("a failed step gets a credited failure and a typed reflection",
     any(n.failure_kind and n.reflect for n in ps.nodes.values()),
     [(n.id, n.failure_kind, len(n.reflect)) for n in ps.nodes.values()])

# the plan-state layer can be switched off for an A/B
os.environ["REBAR_MCP_PLAN_STATE"] = "0"
ctl = fresh()
mp.start_plan(ctl, parts, TOOLS)
gate("REBAR_MCP_PLAN_STATE=0 leaves the flat plan alone",
     ctl._mcp_plan.get("state") is None, ctl._mcp_plan.keys())
os.environ.pop("REBAR_MCP_PLAN_STATE")

# ambiguity abstention: two tools identical on every axis tie exactly
tie_tools = [
    fn("alfa_expense", "Log an expense amount.",
       {"amount": {"type": "number", "description": "amount spent"}}, ["amount"]),
    fn("beta_expense", "Log an expense amount.",
       {"amount": {"type": "number", "description": "amount spent"}}, ["amount"]),
]
r = mp.start_plan(fresh(), ["add an expense of 25", "add an expense of 30"], tie_tools)
gate("ambiguous step abstains (no plan started)", r is None, r)

# turn budget
ctl = fresh()
mp.start_plan(ctl, ["read the file /etc/hostname", "add an event to the calendar with summary lunch"], TOOLS)
ctl._mcp_plan["turns"] = mp.MAX_TURNS
r = mp.plan_advance(ctl, ok_result, TOOLS, [], allow=ALLOW_ALL)
gate("turn budget stops the plan", "timed out" in r.get("content", ""), r)

# parallel batches: independent read clauses ride together
pclauses = mp.decompose_parallel(
    "read the file /etc/hostname and read the file /etc/os-release")
gate("parallel decompose splits two independent clauses",
     len(pclauses) == 2, pclauses)
gate("parallel decompose refuses sequencing words",
     mp.decompose_parallel(
         "read the file /etc/hostname then read the file /etc/os-release")
     == [], "then must stay sequential")

ctl = fresh()
r = mp.start_parallel(ctl, pclauses, TOOLS)
pcalls = (r or {}).get("tool_calls") or []
gate("parallel start proposes both calls in one batch",
     len(pcalls) == 2 and len({c["id"] for c in pcalls}) == 2, r)
gate("parallel plan records both calls as proposed",
     len(ctl._mcp_plan["steps"]) == 2
     and all(s["status"] == "proposed" for s in ctl._mcp_plan["steps"]),
     ctl._mcp_plan)
r = mp.plan_advance(ctl, [
    {"tool_call_id": pcalls[1]["id"], "content": "os-release body"},
    {"tool_call_id": pcalls[0]["id"], "content": "hostname body"},
], TOOLS, [], allow=ALLOW_ALL)
gate("parallel results correlate by call id and keep step order",
     "Plan complete" in (r or {}).get("content", "")
     and r["content"].index("hostname body") < r["content"].index(
         "os-release body")
     and not hasattr(ctl, "_mcp_plan"), r)

# partial batch: one result is not enough to finish the plan
ctl = fresh()
r = mp.start_parallel(ctl, pclauses, TOOLS)
pcalls = r["tool_calls"]
r = mp.plan_advance(ctl, [
    {"tool_call_id": pcalls[0]["id"], "content": "hostname body"},
], TOOLS, [], allow=ALLOW_ALL)
gate("partial batch keeps the remaining call proposed",
     hasattr(ctl, "_mcp_plan")
     and ctl._mcp_plan["steps"][1]["status"] == "proposed"
     and "Partial batch" in ((r or {}).get("trace") or ""), r)
r = mp.plan_advance(ctl, [
    {"tool_call_id": pcalls[1]["id"], "content": "os-release body"},
], TOOLS, [], allow=ALLOW_ALL)
gate("second partial result completes the batch",
     "Plan complete" in (r or {}).get("content", "")
     and "os-release body" in (r or {}).get("content", ""), r)

# writes stay single unless the operator opts in
ctl = fresh()
wclauses = [
    # Phrased so each clause binds a distinct summary: "with summary party"
    # bound both clauses to the same call, and the batch gate refuses a
    # repeated call for a reason that has nothing to do with writes.
    "add an event called party to the calendar",
    "add an event called lunch to the calendar",
]
gate("write clauses are not batched by default",
     mp.start_parallel(ctl, wclauses, TOOLS) is None, "write escaped gate")
os.environ["REBAR_MCP_PARALLEL_WRITES"] = "1"
try:
    r = mp.start_parallel(ctl, wclauses, TOOLS)
    gate("write clauses batch only with explicit opt-in",
         len((r or {}).get("tool_calls") or []) == 2, r)
finally:
    os.environ.pop("REBAR_MCP_PARALLEL_WRITES", None)

# explicit negative results: an answer to a search, a failure to a direct read
def checked(step_text, result):
    return mp._check_result({"text": step_text,
                             "expect": mp._expectation(step_text)}, result)

gate("a search that explicitly finds nothing is a legitimate answer",
     checked("search the notes for the archived item", "no matches")[0])
gate("a query that explicitly has no rows is a legitimate answer",
     checked("query the table for customer names", "no results")[0])
gate("a measure query that returns no number is still refuted",
     not checked("query the table for revenue", "no results")[0])
gate("a direct read that reports not-found is still a failure",
     not checked("read the file /var/data/secret", "not found")[0])
gate("a blank result is a failure even for a search",
     not checked("search the notes for the budget", "")[0])
gate("an explicit no-match does not satisfy a count step",
     not checked("count the open tickets for support", "no matches")[0])
# the batching switch: on by default, an explicit 0 opts out
_saved = os.environ.pop("REBAR_MCP_PARALLEL", None)
try:
    gate("parallel batching is on when the variable is unset",
         mp.parallel_enabled() is True, "unset read as off")
    os.environ["REBAR_MCP_PARALLEL"] = "0"
    gate("parallel batching opts out with an explicit 0",
         mp.parallel_enabled() is False, "0 read as on")
finally:
    if _saved is None:
        os.environ.pop("REBAR_MCP_PARALLEL", None)
    else:
        os.environ["REBAR_MCP_PARALLEL"] = _saved

print("FAILURES: %d" % len(FAILS) if FAILS else "MCP-PLAN-OK")
sys.exit(1 if FAILS else 0)
