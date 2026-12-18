#!/usr/bin/env python3
"""Reasoning bench: multi-step tool plans, scored before and after a policy.

The unit under test is the plan loop in ``mcp_plan``: decompose a request,
propose one call at a time, read the tool result, decide what to do next.
The environment is scripted (each tool answers from a list), so the only
thing that varies between the two arms is the loop's own decisions:

  baseline  a step is done when the tool did not report an error;
  checked   a step is done when its result also meets the step's done
            criterion, and a failed step gets a bounded retry on a
            *different* call before the plan stops with a question.

Cases are grouped by the kind of problem the request comes from (math,
logic, planning, coding, business, tool use, adversarial ambiguity), but
every case is a tool-requiring one: the answer can only come from a call.
Grading is exact on a marker string, so a plausible-looking wrong answer
counts as wrong.

Run: python3 reasoning_bench.py [--policy baseline|checked|both] [--json]
"""
import argparse
import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("REBAR_TOTEM", "0")

import mcp_plan as mp  # noqa: E402
from rebartools.tool_ctl import ToolCtl  # noqa: E402


def fn(name, desc, props, required=()):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "required": list(required),
                       "properties": props}}}


def _s(desc):
    return {"type": "string", "description": desc}


TOOLS = [
    fn("filesystem_read_file", "Read a file from disk and return its text.",
       {"path": _s("path to the file")}, ["path"]),
    fn("filesystem_read_text", "Read a text file and return its contents.",
       {"path": _s("path to the file")}, ["path"]),
    fn("files_search",
       "Search the files archive for a query and return matching text.",
       {"query": _s("search query")}, ["query"]),
    fn("notes_search",
       "Search the notes archive for a query and return matching text.",
       {"query": _s("search query")}, ["query"]),
    fn("sql_query",
       "Run a SQL query over the business table and return the rows.",
       {"query": _s("SQL query")}, ["query"]),
    fn("db_query",
       "Run a database query over the business table and return the rows.",
       {"query": _s("database query")}, ["query"]),
    fn("ticket_count", "Count the open tickets matching a queue.",
       {"queue": _s("ticket queue")}, ["queue"]),
    fn("ticket_tally", "Tally the open tickets matching a queue.",
       {"queue": _s("ticket queue")}, ["queue"]),
    fn("create_event", "Add an event to the calendar.",
       {"summary": _s("event summary")}, ["summary"]),
    fn("schedule_event", "Schedule an event on the calendar.",
       {"summary": _s("event summary")}, ["summary"]),
    fn("send_email", "Send an email to a recipient.",
       {"to": _s("recipient address")}, ["to"]),
]

# Each case:
#   id, category, request   - clauses separated by ". then "
#   script                  - {tool: [result, ...]} consumed in call order
#   expect                  - marker the final answer must contain
#   abstain                 - True when the honest outcome is a question
#   why                     - what the case is for
CASES = [
    {
        "id": "math-recover",
        "category": "math",
        "request": "search the notes for the budget. then create an event "
                   "with summary review",
        "script": {"notes_search": [""],
                   "files_search": ["BUDGET: 500"],
                   "create_event": ["event created"]},
        "expect": "BUDGET: 500",
        "why": "the first search returns an empty (not failing) result; the "
               "answer only exists if the step is retried elsewhere",
    },
    {
        "id": "logic-alibi",
        "category": "logic",
        "request": "search the notes for the suspect. then create an event "
                   "with summary alibi",
        "script": {"notes_search": ["the suspect is ana"],
                   "create_event": ["Error: calendar unavailable"],
                   "schedule_event": ["event created: alibi for ana"]},
        "expect": "alibi for ana",
        "why": "step 2 fails with an error; only a re-bind to the sibling "
               "tool can finish the plan",
    },
    {
        "id": "planning-happy",
        "category": "planning",
        "request": "read the file /var/data/agenda. then create an event "
                   "with summary standup",
        "script": {"filesystem_read_file": ["agenda: standup at 9am"],
                   "create_event": ["event created: standup"]},
        "expect": "standup at 9am",
        "why": "happy path: neither policy may regress",
    },
    {
        "id": "coding-empty-read",
        "category": "coding",
        "request": "read the file /var/data/patch. then create an event "
                   "with summary applied",
        "script": {"filesystem_read_file": [""],
                   "filesystem_read_text": ["PATCH: rename helper to assist"],
                   "create_event": ["event created"]},
        "expect": "PATCH: rename",
        "why": "an empty read is accepted by the baseline and the patch is "
               "lost; the checked arm retries the search",
    },
    {
        "id": "business-empty-query",
        "category": "business",
        "request": "query the table for revenue. then create an event with "
                   "summary report",
        "script": {"db_query": [""],
                   "sql_query": ["revenue: 900"],
                   "create_event": ["event created"]},
        "expect": "revenue: 900",
        "why": "a query that answers nothing must not count as answered",
    },
    {
        "id": "count-missing-number",
        "category": "tool_use",
        "request": "count the open tickets for the support queue. then "
                   "create an "
                   "event with summary triage",
        "script": {"ticket_count": ["no open tickets"],
                   "ticket_tally": ["3 open tickets"],
                   "create_event": ["event created"]},
        "expect": "3 open tickets",
        "why": "the step asks for a count and the first result has no "
               "number; a count of none is still a number",
    },
    {
        "id": "double-recover",
        "category": "planning",
        "request": "search the notes for the owner. then create an event "
                   "with summary handoff",
        "script": {"notes_search": [""],
                   "files_search": ["OWNER: ana"],
                   "create_event": ["Error: calendar unavailable"],
                   "schedule_event": ["event created: handoff"]},
        "expect": "OWNER: ana",
        "why": "two recoveries in one plan: an empty result, then an error",
    },
    {
        "id": "adversarial-empty",
        "category": "ambiguous",
        "request": "search the notes for the total. then create an event "
                   "with summary done",
        "script": {"notes_search": [""], "files_search": [""],
                   "create_event": ["event created"]},
        "expect": None,
        "abstain": True,
        "why": "every reading comes back empty: a question is honest, a "
               "completed plan with no answer is not",
    },
    {
        "id": "adversarial-ambiguous-start",
        "category": "ambiguous",
        "request": "log an expense of 25. then log an expense of 30",
        "tools": [
            fn("alfa_expense", "Log an expense amount.",
               {"amount": {"type": "number", "description": "amount spent"}},
               ["amount"]),
            fn("beta_expense", "Log an expense amount.",
               {"amount": {"type": "number", "description": "amount spent"}},
               ["amount"]),
        ],
        "script": {},
        "expect": None,
        "abstain": True,
        "why": "two tools tie on every axis at start: no plan may be "
               "invented, and both arms must decline",
    },
    {
        "id": "error-no-alternative",
        "category": "tool_use",
        "request": "read the file /var/data/secret. then create an event "
                   "with summary done",
        "script": {"filesystem_read_file": ["Error: permission denied"]},
        "expect": None,
        "abstain": True,
        "why": "no alternative exists, so both arms must stop instead of "
               "inventing a result",
    },
    {
        "id": "zero-count-is-answer",
        "category": "math",
        "request": "count the open tickets for the support queue. then "
                   "create an event with summary clear",
        "script": {"ticket_count": ["0 open tickets"],
                   "create_event": ["event created"]},
        "expect": "0 open tickets",
        "why": "a count of zero is a number: the check must not retry it",
    },
    {
        "id": "legit-empty-search",
        "category": "ambiguous",
        "request": "search the notes for the archived item. then create an "
                   "event with summary done",
        "script": {"notes_search": ["no matches"],
                   "files_search": ["no matches"],
                   "create_event": ["event created"]},
        "expect": "event created",
        "tradeoff": True,
        "why": "known cost of the check: a search that honestly finds "
               "nothing is retried and then questioned instead of accepted",
    },
]


def _fresh():
    return ToolCtl(user="reason-bench",
                   data=tempfile.mkdtemp(prefix="reason_bench_"))


def run_case(case, policy):
    """Drive one case through the real plan loop and grade it."""
    ctl = _fresh()
    tools = case.get("tools") or TOOLS
    script = {k: list(v) for k, v in (case.get("script") or {}).items()}
    clauses = mp.decompose(case["request"])
    started = time.perf_counter()
    res = mp.start_plan(ctl, clauses, tools)
    calls = valid = 0
    if res is not None:
        for _ in range(20):
            pending = res.get("tool_calls") or []
            if not pending:
                break
            messages = []
            for call in pending:
                name = ((call or {}).get("function") or {}).get("name")
                queue = script.get(name) or []
                text = queue.pop(0) if queue else ""
                messages.append({"role": "tool", "tool_call_id": call.get("id"),
                                 "content": text})
                calls += 1
                if text.strip() and not text.lower().startswith("error"):
                    valid += 1
            res = mp.plan_advance(ctl, messages, tools, [], allow=["*"],
                                  policy=policy)
    elapsed = (time.perf_counter() - started) * 1000.0
    content = (res or {}).get("content") or ""
    no_plan = res is None
    stopped = "stopped" in content.lower()
    asked = "?" in content
    if case.get("abstain"):
        solved = no_plan or stopped
        false_answer = not solved
    else:
        solved = bool(case.get("expect")) and case["expect"] in content
        false_answer = (not solved) and not stopped and not no_plan
    return {
        "id": case["id"], "category": case["category"],
        "solved": solved, "false_answer": false_answer,
        "stopped": stopped or no_plan, "asked": asked,
        "calls": calls, "valid_calls": valid,
        "step_validity": (valid / calls) if calls else 0.0,
        "latency_ms": round(elapsed, 1),
        "answer": content.replace("\n", " | ")[:200],
    }


def _pct(n, d):
    return (100.0 * n / d) if d else 0.0


def summarise(rows):
    total = len(rows)
    return {
        "cases": total,
        "solved": sum(1 for r in rows if r["solved"]),
        "solve_rate": round(_pct(sum(1 for r in rows if r["solved"]), total), 1),
        "false_answers": sum(1 for r in rows if r["false_answer"]),
        "false_rate": round(_pct(sum(1 for r in rows
                                     if r["false_answer"]), total), 1),
        "step_validity": round(
            _pct(sum(r["valid_calls"] for r in rows),
                 sum(r["calls"] for r in rows)), 1),
        "calls": sum(r["calls"] for r in rows),
        "latency_ms": round(sum(r["latency_ms"] for r in rows), 1),
    }


def run(policies=("baseline", "checked"), cases=None, warmup=True):
    cases = cases or CASES
    if warmup:
        # The first plan in a process pays imports and decoder loads; timing
        # one arm cold and the other warm would report that as a policy win.
        for case in cases:
            run_case(case, "baseline")
    out = {}
    for pol in policies:
        out[pol] = [run_case(case, pol) for case in cases]
    return out


def table(results):
    head = ("%-24s %-10s %-6s %-6s %-6s %-7s %-6s"
            % ("case", "category", "base", "check", "b-wrong", "c-wrong",
               "calls"))
    lines = [head, "-" * len(head)]
    base = {r["id"]: r for r in results.get("baseline", [])}
    check = {r["id"]: r for r in results.get("checked", [])}
    for cid in [r["id"] for r in results.get("baseline", [])]:
        b, c = base[cid], check[cid]
        lines.append("%-24s %-10s %-6s %-6s %-6s %-7s %-6s"
                     % (cid, b["category"],
                        "solve" if b["solved"] else ("stop" if b["stopped"]
                                                    else "wrong"),
                        "solve" if c["solved"] else ("stop" if c["stopped"]
                                                     else "wrong"),
                        int(b["false_answer"]), int(c["false_answer"]),
                        "%d/%d" % (b["calls"], c["calls"])))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", choices=("baseline", "checked", "both"),
                    default="both")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    policies = (("baseline", "checked") if args.policy == "both"
                else (args.policy,))
    results = run(policies)
    if args.json:
        print(json.dumps({p: summarise(r) for p, r in results.items()},
                         indent=2, sort_keys=True))
        return 0
    print(table(results))
    print()
    for pol in policies:
        s = summarise(results[pol])
        print("%-8s solved %d/%d (%.1f%%)  false answers %d (%.1f%%)  "
              "step validity %.1f%%  calls %d  latency %.1fms"
              % (pol, s["solved"], s["cases"], s["solve_rate"],
                 s["false_answers"], s["false_rate"], s["step_validity"],
                 s["calls"], s["latency_ms"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
