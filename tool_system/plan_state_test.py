#!/usr/bin/env python3
"""Gates for the hierarchical editable plan state.

Synthetic only: capabilities, checks and values are invented here, so the
test pins the state machine's own rules - capability alignment, the
decomposition gate, revision audit, verified-failure replanning, reflection,
credit before memory, task-scoped abstractions, the working set and the
stopping decision - without an organ, a model or benchmark data.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "organ", "consumer"))

from organ.consumer import plan_state as PS  # noqa: E402

fails = 0


def gate(name, cond, detail=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:240]))
    if not cond:
        fails += 1


def _raise(fn):
    try:
        fn()
        return False
    except ValueError:
        return True


def index():
    return PS.CapabilityIndex([
        PS.Capability("search", group="archive", provides=["records"],
                      ops=["lookup"]),
        PS.Capability("read_date", group="archive", provides=["date"],
                      requires=["records"], ops=["lookup"]),
        PS.Capability("interval", group="calc", provides=["day_count"],
                      requires=["date", "date"], ops=["interval"]),
        PS.Capability("count", group="calc", provides=["count"],
                      requires=["records"], ops=["count"]),
        PS.Capability("write_note", group="notes", provides=["note"],
                      ops=["write"]),
        PS.Capability("namer", group="notes", provides=["name"],
                      ops=["count"]),
    ])


def fresh(**kw):
    caps = index()
    opts = {"max_depth": 3, "max_breadth": 4, "max_reflections": 2}
    opts.update(kw)
    st = PS.PlanState(owner="alice", capabilities=caps,
                      root_goal="answer the question",
                      checks={"positive": lambda v, n: isinstance(v, (int, float))
                              and v > 0,
                              "named": lambda v, n: bool(str(v or "").strip())},
                      **opts)
    return st


# ------------------------------------------------------ capability index
caps = index()
groups = caps.groups()
gate("capabilities group into a hierarchy",
     groups.get("archive") == ["read_date", "search"]
     and groups.get("calc") == ["count", "interval"], groups)
gate("a declared op resolves to its capabilities",
     [c.name for _s, c in caps.resolve(op="interval")] == ["interval"],
     caps.resolve(op="interval"))
gate("an undeclared op resolves to nothing",
     caps.resolve(op="teleport") == [])
gate("resolve filters to the offered tools",
     [c.name for _s, c in caps.resolve(op="lookup", offered=["search"])]
     == ["search"], "offered")
gate("one capability satisfying every effect is found",
     (caps.can_satisfy(["records"]) or PS.Capability("")).name == "search")
gate("two effects need two capabilities",
     caps.can_satisfy(["records", "day_count"]) is None)
gate("effect providers are ranked by name",
     [c.name for c in caps.providers("date")] == ["read_date"])

# ------------------------------------------------------------- tree shape
st = fresh()
root = st.root
gate("root exists and is pending", st.node(root) is not None
     and st.node(root).status == "pending", root)
n1 = st.add_node("search the archive for the records", op="lookup",
                 parent=root, postconditions=["records"])
gate("owner is injected from the capability index",
     st.node(n1).owner == "search", st.node(n1).owner)
n2 = st.add_node("find the dog date", op="lookup", parent=root,
                 args={"query": "$" + n1}, postconditions=["records"])
gate("a $ argument becomes a dependency",
     st.node(n2).depends_on == [n1], st.node(n2).depends_on)
n3 = st.add_node("one more level", parent=n2, postconditions=["records"])
n4 = st.add_node("last allowed level", parent=n3, postconditions=["records"])
try:
    st.add_node("too deep", parent=n4, postconditions=["records"])
    depth_ok = False
except ValueError:
    depth_ok = True
gate("depth cap is enforced", depth_ok)
for i in range(2):
    st.add_node("extra child %d" % i, parent=root)
try:
    st.add_node("too broad", parent=root)
    breadth_ok = False
except ValueError:
    breadth_ok = True
gate("breadth cap is enforced", breadth_ok)
gate("a $ dependency on an unknown node is refused",
     _raise(lambda: st.add_node("bad", parent=root, args={"a": "$nope"})))

# an unavailable capability blocks the node by name instead of running it
st = fresh()
nb = st.add_node("print a page", op="print", parent=st.root,
                 postconditions=["paper"])
gate("a node with no available capability is blocked and names it",
     st.node(nb).status == "blocked" and "paper" in (st.node(nb).reason or ""),
     st.node(nb).reason)

# --------------------------------------------------------- decomposition
st = fresh()
r = st.root
kid = st.add_node("how many days between the two events", op="interval",
                  parent=r, postconditions=["day_count"])
gate("the decomposition gate refuses a single-capability split",
     st.decompose(kid, [{"id": "a", "goal": "x", "postconditions": ["day_count"]}])
     == [] and "single capability" in (st.node(kid).reason or ""),
     st.node(kid).reason)
multi = st.add_node("both a count and a note", parent=r,
                    postconditions=["count", "note"])
kids = st.decompose(multi, [
    {"id": "c", "goal": "count them", "op": "count", "postconditions": ["count"]},
    {"id": "w", "goal": "write it down", "op": "write", "postconditions": ["note"],
     "depends_on": ["c"]}])
gate("a multi-effect node decomposes along capabilities",
     len(kids) == 2 and st.node(kids[0]).owner == "count"
     and st.node(kids[1]).owner == "write_note", kids)
gate("sibling spec ids become node dependencies",
     st.node(kids[1]).depends_on == [kids[0]], st.node(kids[1]).depends_on)
gate("decomposition makes the parent active",
     st.node(multi).status == "active")
missing = st.add_node("needs a scanner", parent=r, postconditions=["scan"])
mk = st.decompose(missing, [{"id": "s", "goal": "scan it",
                            "postconditions": ["scan"]}])
gate("a child without an available owner is created blocked",
     len(mk) == 1 and st.node(mk[0]).status == "blocked",
     st.node(mk[0]).status if mk else None)

# auto decomposition from the index alone
st = fresh()
auto = st.add_node("records then a count", parent=st.root,
                   postconditions=["records", "count"])
ak = st.auto_decompose(auto)
gate("auto decomposition creates one child per effect", len(ak) == 2, ak)
gate("auto decomposition makes required effects dependencies",
     st.node(ak[0]).depends_on == [ak[1]] or st.node(ak[1]).depends_on == [ak[0]],
     [(k, st.node(k).depends_on) for k in ak])

# -------------------------------------------------------------- observe
st = fresh()
x = st.add_node("a positive number", parent=st.root,
                postconditions=["count"], check="positive",
                owner="count")
gate("a pending node cannot be observed as ready without activation",
     st.activate(x))
gate("an incomplete result keeps the node active",
     st.observe(x, "found", 5, complete=False) == "active"
     and st.node(x).status == "active")
gate("a complete result passing its check is done",
     st.observe(x, "found", 5, evidence=["ev1"]) == "done"
     and st.node(x).value == 5 and st.node(x).evidence == ["ev1"])
gate("a complete result failing its check is failed",
     (lambda: (st.add_node("y", parent=st.root, check="positive",
                           postconditions=["count"], owner="count"),
               st.activate(st.order[-1]),
               st.observe(st.order[-1], "found", -1)))()[-1] == "failed")
gate("a missing result is a plan failure",
     (lambda: (st.add_node("z", parent=st.root, postconditions=["count"],
                           owner="count"),
               st.activate(st.order[-1]),
               st.observe(st.order[-1], "missing")))()[-1] == "failed")
gate("an error result is an environment failure",
     (lambda: (st.add_node("e", parent=st.root, postconditions=["count"],
                           owner="count"),
               st.activate(st.order[-1]),
               st.observe(st.order[-1], "error")))()[-1] == "failed"
     and st.node(st.order[-1]).failure_kind == "environment")

# AND propagation
st = fresh()
p = st.add_node("parent", parent=st.root, postconditions=["count", "note"],
                owner="count")
c1 = st.add_node("child a", parent=p, postconditions=["count"], owner="count")
c2 = st.add_node("child b", parent=p, postconditions=["note"],
                 owner="write_note")
st.activate(c1)
st.observe(c1, "found", 1)
gate("a parent waits for every child",
     st.node(p).status != "done", st.node(p).status)
st.activate(c2)
st.observe(c2, "found", 2)
gate("a parent completes under AND semantics", st.node(p).status == "done",
     st.node(p).status)

# --------------------------------------------------------------- revise
st = fresh()
v = st.add_node("a named value", parent=st.root, postconditions=["name"],
                owner="namer", check="named")
st.activate(v)
st.observe(v, "found", "first")
gate("revision supersedes the old value",
     st.revise(v, "second", "later evidence", ["ev2"])
     and st.node(v).value == "second"
     and st.node(v).revisions[0]["value"] == "first"
     and st.node(v).revision == 1, st.node(v).revisions)
gate("a revision failing the check is refused",
     not st.revise(v, "", "empty"))
ws = st.working_set(v)
gate("the working set never shows a superseded value",
     "first" not in str(ws.get("dependencies"))
     and ws["active"]["revision"] == 1, ws)

# ----------------------------------------------------------- replan
st = fresh(budget={"limit": 10})
r = st.root
dep = st.add_node("dep", parent=r, postconditions=["records"], owner="search")
st.activate(dep)
st.observe(dep, "found", ["row"], complete=True)
bad = st.add_node("bad", parent=r, postconditions=["date"], owner="read_date",
                  depends_on=[dep])
st.activate(bad)
st.observe(bad, "missing")
try:
    st.replan(dep, "no failure")          # dep is done: not a verified failure
    gate("replan refuses a node that did not fail", False)
except ValueError:
    gate("replan refuses a node that did not fail", True)
new = st.replan(bad, "no date found", repairs={"args": {"query": "wider"}},
                offered=["search", "read_date"])
gate("replan supersedes the failed node and links the replacement",
     st.node(bad).status == "superseded"
     and st.node(new).replanned_from == bad
     and st.node(new).args == {"query": "wider"}, (bad, new))
gate("a done descendant stays a verified fact after replan",
     st.node(dep).status == "done")
st.budget["spent"] = st.budget["limit"]
blocked = st.add_node("blocked one", parent=r, postconditions=["date"],
                      owner="read_date")
st.activate(blocked)
st.observe(blocked, "missing")
gate("replan is refused when the budget is spent",
     st.replan(blocked, "again") is None, st.budget)

# ---------------------------------------------------------- reflection
st = fresh(budget={"limit": 3}, max_reflections=1)
n = st.add_node("will fail", parent=st.root, postconditions=["count"],
                owner="count")
gate("reflection without a verified failure is refused",
     st.reflect(n, "hunch") is None)
st.activate(n)
st.observe(n, "missing")
rec = st.reflect(n, "the query was too narrow", ["widen the query"])
gate("reflection records a typed decision",
     rec is not None and rec["error_kind"] == "plan"
     and rec["admissible_repairs"] == ["widen the query"], rec)
gate("a reflected node needs a change before continuing",
     not st.can_continue(n))
st.observe(n, "found", 1)
gate("a plan change releases the reflected node", st.can_continue(n))
gate("reflections are capped", st.reflect(n, "again") is None)

# ------------------------------------------------------ memory and credit
st = fresh()
ok = st.add_node("verified", parent=st.root, postconditions=["count"],
                 owner="count")
st.activate(ok)
st.observe(ok, "found", 7)
gate("a verified postcondition may write a durable fact",
     st.credit(ok) == "execution"
     and st.remember_fact("cat_price", 7, ["ev"], st.node(ok))
     and "cat_price" in st.facts)
bad = st.add_node("unverified", parent=st.root, postconditions=["count"],
                  owner="count")
st.activate(bad)
st.observe(bad, "missing")
gate("an unverified node may not write a fact",
     not st.remember_fact("guess", 3, [], st.node(bad))
     and st.stats["refused"] == 1)
gate("a failure with an unmet dependency is credited to the plan",
     st.credit(bad) == "plan", st.node(bad).failure_kind)
st.remember_abstraction("rule", "always widen the query", ["ev"])
gate("an abstraction is stored for the current task",
     st.pollution()["abstractions"] == 1)
n_expired = st.end_task()
gate("ending the task expires abstractions and keeps facts",
     n_expired == 1 and not st.abstractions and "cat_price" in st.facts,
     st.pollution())
gate("recall is by exact key, not similarity",
     st.recall(entity="cat_price")[0]["value"] == 7
     and st.recall(entity="dog_price") == [])

# ------------------------------------------------- working set and diff
st = fresh()
a = st.add_node("a", parent=st.root, postconditions=["count"], owner="count")
b = st.add_node("b", parent=st.root, postconditions=["count"], owner="count",
                depends_on=[a])
st.activate(a)
st.observe(a, "found", 11)
st.activate(b)
ws = st.working_set(b, last_k=1)
gate("the working set carries only the active node and its dependency values",
     ws["active"]["id"] == b and ws["dependencies"][0]["value"] == 11
     and len(ws["observations"]) <= 1, ws)
mark = st.rev
st.observe(b, "found", 12)
changes = st.diff(mark)
gate("diff reports only the changes after the stamp",
     changes and all(c["rev"] > mark for c in changes)
     and any(c["field"] == "value" for c in changes), changes)
gate("the rendered working set is typed lines, not prose",
     st.render(b).splitlines()[0].startswith("PLAN "), st.render(b))

# ----------------------------------------------------------- stop rules
st = fresh()
s = st.add_node("only", parent=st.root, postconditions=["count"],
                owner="count")
gate("a plan with a ready node continues",
     st.stop()["action"] == "continue", st.stop())
st.activate(s)
st.observe(s, "found", 3)
gate("a verified root stops as done", st.stop()["action"] == "done",
     st.stop())
st = fresh(budget={"limit": 1, "spent": 1})
st.add_node("pending", parent=st.root, postconditions=["count"],
            owner="count")
gate("a spent budget stops as exhausted", st.stop()["action"] == "exhausted",
     st.stop())
st = fresh()
f = st.add_node("never runs", parent=st.root, postconditions=["count"],
                owner="count")
st.activate(f)
st.observe(f, "missing")
gate("a failure with nothing ready asks to replan",
     st.stop()["action"] == "replan", st.stop())

# --------------------------------------------------------- serialization
st = fresh()
q = st.add_node("keep me", parent=st.root, postconditions=["count"],
                owner="count", check="positive")
st.activate(q)
st.observe(q, "found", 4)
st.remember_fact("k", 4, ["ev"], st.node(q))
st.remember_abstraction("r", "rule", ["ev"])
round_trip = PS.PlanState.from_dict(st.to_dict(), checks=st.checks)
gate("a state round trips with nodes, facts and abstractions",
     len(round_trip.nodes) == len(st.nodes)
     and round_trip.facts == st.facts
     and round_trip.abstractions == st.abstractions
     and round_trip.rev == st.rev, round_trip.summary())
try:
    PS.PlanState.from_dict({"schema": 99, "nodes": []})
    future = False
except ValueError:
    future = True
gate("a newer schema is a named error", future)
try:
    PS.PlanState.from_dict("nonsense")
    garbage = False
except ValueError:
    garbage = True
gate("garbage is a named error", garbage)

# ------------------------------------- consumer integration and repair
from organ.consumer import consumer_plan as P  # noqa: E402
from organ.consumer import consumer_plan_exec as PE  # noqa: E402

CAT = ("### a.md (text) [session: 2024-03-10]\n"
       "## User (2024-03-10 09:00)\nI adopted the cat on 2024-02-01.")
DOG = ("### b.md (text) [session: 2024-04-10]\n"
       "## User (2024-04-10 09:00)\nI adopted the dog on 2024-03-01.")


def retro(query, k):
    """The archive only answers the relaxed query for the cat."""
    q = query.lower()
    if "cat" in q and "adoption" not in q:
        return [(CAT, "a.md")]
    if "dog" in q:
        return [(DOG, "b.md")]
    return []


plan = [P.make_step("g1", "lookup", {"query": "cat adoption", "want": "date"}),
        P.make_step("g2", "lookup", {"query": "dog adoption", "want": "date"}),
        P.make_step("g3", "interval", {"a": "$g1", "b": "$g2", "unit": "day"},
                    ["g1", "g2"])]
os.environ["REBAR_PLAN_STATE"] = "1"
ex = PE.execute_plan(plan, retro, qdate=(2026, 12, 18))
gate("a missing lookup is repaired by relaxing its query",
     ex["steps"]["g1"]["status"] == "found", ex["steps"]["g1"])
gate("the repair is recorded as a reflection in the plan state",
     (ex.get("plan_state") or {}).get("reflections", 0) >= 1,
     ex.get("plan_state"))
gate("the repaired plan still verifies",
     PE.verify_plan({"plan": plan, "frame": {}}, ex)["ok"],
     PE.verify_plan({"plan": plan, "frame": {}}, ex)["reasons"])
os.environ["REBAR_PLAN_STATE"] = "0"
ex0 = PE.execute_plan(plan, retro, qdate=(2026, 12, 18))
os.environ.pop("REBAR_PLAN_STATE")
gate("with the organ off the same plan does not recover",
     ex0["steps"]["g1"]["status"] != "found" and ex0.get("plan_state") is None,
     ex0["steps"]["g1"])

# the repair proposer is driven by the failure kind, not by the benchmark
st = PE._State(lambda q, k: [("x", "f")] * k, (2026, 1, 1))
_turns_, complete, _fail = PE._retrieve_turns(st, "q", {"want": "any"})
gate("a retrieval that fills its k is incomplete", complete is False)
rep = PE._propose_repair({"op": "lookup"}, {"query": "q"},
                         {"status": "found", "complete": False}, st)
gate("an incomplete retrieval proposes a wider k",
     rep is not None and rep["args"]["_k"] == 20, rep)
rep2 = PE._propose_repair({"op": "lookup"}, {"query": "a b c"},
                         {"status": "missing", "complete": True}, st)
gate("an empty retrieval proposes a shorter query",
     rep2 is not None and rep2["args"]["query"] == "b c", rep2)
gate("a budget failure proposes nothing",
     PE._propose_repair({"op": "lookup"}, {"query": "q"},
                        {"status": "budget"}, st) is None)
gate("a non-lookup step proposes nothing",
     PE._propose_repair({"op": "count"}, {}, {"status": "missing"}, st) is None)

print("%d gate(s) failed" % fails)
sys.exit(1 if fails else 0)
