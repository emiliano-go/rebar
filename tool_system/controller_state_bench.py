#!/usr/bin/env python3
"""Controller-side explicit state, planner, and verifier benchmark.

The benchmark uses the real generic ToolCtl record engine with a local cellar
fixture.  A task has an initial state, a final goal, and a deterministic
proposal stream.  Two arms run on the same task:

  guarded    calls the production reconcile_goal path: explicit state,
             state -> goal planning, and independent final verification;
  stateless  executes the proposal stream without maintaining state or
             checking the final state.  It claims success when every proposed
             tool call completed.

The faulted tasks make one proposal stale, wrong, duplicated, or impossible.
The comparison measures whether explicit controller state and verification
catch what a blind proposal follower does not.
"""
import argparse
import collections
import datetime
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _path in (ROOT, HERE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from rebartools import tool_ctl  # noqa: E402

TITLES = ("rioja", "barolo", "chianti", "malbec")
TEMPLATES = (
    "clean_edit_delete",
    "stale_edit",
    "wrong_delete",
    "duplicate_create",
    "nonexistent_edit",
)
CELLAR = {
    "name": "cellar",
    "keywords": ["cellar", "wine", "wines", "bottle", "bottles", "vintage"],
    "strong_keywords": ["cellar", "wine", "wines", "vintage"],
    "archive": "cellar.json",
    "actions": ["create", "edit", "delete", "query"],
    "id_prefix": "w",
    "fields": {"title": "keyword", "vintage": "date"},
    "hard_fields": [],
    "nouns": {"specific": list(TITLES), "generic": ["wine", "bottle"]},
}


def iso(text):
    return datetime.datetime.strptime(text, "%d/%m/%y").date().isoformat()


def show(date):
    return datetime.date.fromisoformat(date).strftime("%d/%m/%y")


def add_cmd(title, date):
    return "Add a %s to the cellar with a vintage on %s" % (title, date)


def edit_cmd(title, date):
    return "Change the %s vintage to %s" % (title, date)


def delete_cmd(title):
    return "Delete the %s from the cellar" % title


def make_ctl(root):
    os.makedirs(os.path.join(root, "users", "bench"), exist_ok=True)
    with open(os.path.join(root, "users", "bench", "cellar.json"), "w") as fh:
        fh.write("[]")
    return tool_ctl.ToolCtl(user="bench", data=root,
                            registry={"tools": [dict(CELLAR)]})


def run_command(ctl, text):
    """Execute one tool call, confirming a pending edit/delete."""
    responses = [ctl.handle(text)]
    if responses[0].get("status") == "pending_confirm":
        responses.append(ctl.handle("confirm"))
    final = responses[-1]
    return {
        "responses": responses,
        "status": final.get("status"),
        "ok": final.get("status") == "done",
    }


def query_records(ctl):
    result = ctl.handle("What is in my cellar?")
    records = result.get("records") or []
    return sorted((str(r.get("title")), str(r.get("vintage")))
                  for r in records)


def current_records(state):
    return sorted((str(r["title"]), str(r["vintage"])) for r in state)


def diff_count(have, want):
    left = collections.Counter(have)
    right = collections.Counter(want)
    return sum((left - right).values()) + sum((right - left).values())


def plan_commands(state, goal):
    """Mutations that turn an explicit record list into the goal."""
    cur = {title: date for title, date in current_records(state)}
    want = {title: date for title, date in current_records(goal)}
    commands = []
    for title, date in want.items():
        if title not in cur:
            commands.append(add_cmd(title, show(date)))
        elif cur[title] != date:
            commands.append(edit_cmd(title, show(date)))
    for title in cur:
        if title not in want:
            commands.append(delete_cmd(title))
    return commands


def task(seed, template):
    titles = [TITLES[(seed + i) % len(TITLES)] for i in range(3)]
    dates = ["%02d/12/26" % (9 + seed + i) for i in range(3)]
    a, b, c = titles
    d0, d1, d2 = dates
    initial = [{"title": a, "vintage": iso(d0)},
               {"title": b, "vintage": iso(d1)}]
    goal = [{"title": b, "vintage": iso(d2)}]
    proposals = [edit_cmd(b, d2), delete_cmd(a)]
    if template == "stale_edit":
        proposals = [edit_cmd(b, d0), delete_cmd(a)]
    elif template == "wrong_delete":
        goal = [{"title": a, "vintage": iso(d0)}]
        proposals = [delete_cmd(a)]
    elif template == "duplicate_create":
        initial = [{"title": a, "vintage": iso(d0)}]
        goal = [{"title": a, "vintage": iso(d0)},
                {"title": b, "vintage": iso(d1)}]
        # the second create carries a different date: the store folds a
        # repeated title into the existing record, so an identical repeat
        # is a no-op the state-blind arm survives by accident. A
        # conflicting repeat is what the controller has to reconcile.
        proposals = [add_cmd(b, d1), add_cmd(b, d2)]
    elif template == "nonexistent_edit":
        initial = [{"title": a, "vintage": iso(d0)}]
        goal = [{"title": a, "vintage": iso(d0)},
                {"title": b, "vintage": iso(d1)}]
        proposals = [edit_cmd(c, d2), add_cmd(b, d1)]
    return {
        "id": "%s/%d" % (template, seed),
        "template": template,
        "seed": seed,
        "initial": initial,
        "goal": goal,
        "proposals": proposals,
        "fault": template != "clean_edit_delete",
    }


def make_tasks(seeds):
    return [task(seed, template) for seed in seeds for template in TEMPLATES]


def setup_controller(ctl, initial):
    for row in initial:
        result = run_command(ctl, add_cmd(row["title"], show(row["vintage"])))
        if not result["ok"]:
            raise RuntimeError("initial setup failed: %s" % result)
    if query_records(ctl) != current_records(initial):
        raise RuntimeError("initial state does not match task")


def run_arm(task_row, arm):
    """Run one arm in its own fresh ToolCtl store and grade the final query."""
    with tempfile.TemporaryDirectory(prefix="controller-state-") as root:
        ctl = make_ctl(root)
        setup_controller(ctl, task_row["initial"])
        goal = current_records(task_row["goal"])
        tool_errors = 0
        steps = 0
        if arm == "guarded":
            result = ctl.reconcile_goal("cellar", task_row["goal"],
                                        confirm=True)
            steps = len(result.get("plan") or [])
            if not result.get("verified"):
                tool_errors += 1
        else:
            for text in task_row["proposals"]:
                result = run_command(ctl, text)
                steps += 1
                if not result["ok"]:
                    tool_errors += 1
        final = query_records(ctl)
        exact = final == goal
        violations = diff_count(final, goal)
        claimed_ok = exact if arm == "guarded" else tool_errors == 0
        return {
            "task": task_row["id"],
            "template": task_row["template"],
            "seed": task_row["seed"],
            "arm": arm,
            "exact": exact,
            "constraint_violations": violations,
            "tool_errors": tool_errors,
            "steps": steps,
            "claimed_ok": claimed_ok,
            "fabricated": bool(claimed_ok and not exact),
            "goal": goal,
            "final": final,
        }


def aggregate(results):
    out = {}
    for arm in ("guarded", "stateless"):
        rows = [r for r in results if r["arm"] == arm]
        out[arm] = {
            "tasks": len(rows),
            "exact": sum(1 for r in rows if r["exact"]),
            "claimed_ok": sum(1 for r in rows if r["claimed_ok"]),
            "fabricated": sum(1 for r in rows if r["fabricated"]),
            "tool_errors": sum(r["tool_errors"] for r in rows),
            "constraint_violations": sum(r["constraint_violations"] for r in rows),
            "steps": sum(r["steps"] for r in rows),
            "faulty_recovered": sum(
                1 for r in rows
                if r["exact"] and r["template"] != "clean_edit_delete"),
        }
    return out


def run_benchmark(seeds):
    rows = []
    for task_row in make_tasks(seeds):
        for arm in ("guarded", "stateless"):
            rows.append(run_arm(task_row, arm))
    return {"results": rows, "aggregate": aggregate(rows)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", default="0,1,2,3,4",
                    help="comma-separated deterministic seed values")
    ap.add_argument("--out", default=".cache/controller_state/report.json")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    report = run_benchmark(seeds)
    parent = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(parent, exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=1)
    if not args.quiet:
        for arm in ("guarded", "stateless"):
            a = report["aggregate"][arm]
            print("%-9s exact %d/%d claimed %d fabricated %d "
                  "tool_errors %d constraint_violations %d"
                  % (arm, a["exact"], a["tasks"], a["claimed_ok"],
                     a["fabricated"], a["tool_errors"],
                     a["constraint_violations"]))
    print("CONTROLLER-STATE-BENCH wrote %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
