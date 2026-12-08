"""The tool registry as a contract, and the router honouring it.

Every tool must declare what it is: where its answers come from, whether its
topics are the user's or fixed, what counts as evidence for an answer, and
which actions it supports. Routing reads that declaration. It used to read a
hand-written noun list and a hardcoded tool name, which is why a topic the
person invented could be taught and read but never forgotten.

C1-C6 police the declarations. C7 is the reason they exist: a store tool other
than the one the old special case named must be reachable by its own titles.

Every probe prints a verdict line; exit 0 only if all pass.
"""

import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = "/tmp/rebar_suites/registry_contract_test"
shutil.rmtree(ROOT, ignore_errors=True)
DATA = os.path.join(ROOT, "users", "default")
os.makedirs(DATA, exist_ok=True)

import rebartools.tool_ctl as tool_ctl

fail = 0

LEVELS = {"store", "compute", "external"}
TOPICS = {"stored", "static"}
EVIDENCE = {"record", "computation", "source-url"}
WANT_EVIDENCE = {"store": "record", "compute": "computation",
                 "external": "source-url"}


def seed():
    if os.path.exists(DATA):
        shutil.rmtree(DATA)
    os.makedirs(DATA)
    reg = json.load(open(tool_ctl.BUNDLED))
    for t in reg["tools"]:
        with open(os.path.join(DATA, t["archive"]), "w") as fh:
            json.dump([], fh)


def verdict(label, desc, cond, detail=""):
    global fail
    tag = "PASS" if cond else "FAIL"
    if not cond:
        fail += 1
    print("%-4s %-46s %s %s" % (label, desc, tag, detail))


seed()
ctl = tool_ctl.ToolCtl(data=ROOT)
reg = json.load(open(os.path.join(os.path.dirname(tool_ctl.__file__),
                                 "tools_registry.json")))


def cap(name):
    return (reg["tools"][[t["name"] for t in reg["tools"]].index(name)]
            .get("capability") or {})


# --- C1 every tool declares a contract ------------------------------------
missing = [t["name"] for t in reg["tools"] if not t.get("capability")]
verdict("C1", "every tool declares a capability",
        not missing, ",".join(missing))

# --- C2 the level is one of the declared levels ---------------------------
bad = [t["name"] for t in reg["tools"]
       if cap(t["name"]).get("level") not in LEVELS]
verdict("C2", "level comes from the closed set", not bad, ",".join(bad))

# --- C3 topic provenance is declared and consistent with the level -------
bad = [t["name"] for t in reg["tools"]
       if cap(t["name"]).get("topics_from") not in TOPICS]
verdict("C3a", "topics_from comes from the closed set", not bad, ",".join(bad))
bad = [t["name"] for t in reg["tools"]
       if cap(t["name"]).get("level") == "store"
       and cap(t["name"]).get("topics_from") != "stored"]
verdict("C3b", "a store tool's topics are the user's own", not bad,
        ",".join(bad))

# --- C4 evidence is declared and follows the level -----------------------
bad = [t["name"] for t in reg["tools"]
       if cap(t["name"]).get("evidence") not in EVIDENCE]
verdict("C4a", "evidence comes from the closed set", not bad, ",".join(bad))
bad = [t["name"] for t in reg["tools"]
       if cap(t["name"]).get("evidence")
       != WANT_EVIDENCE.get(cap(t["name"]).get("level"))]
verdict("C4b", "evidence matches where the answer comes from", not bad,
        ",".join(bad))

# --- C5 the declared actions are the tool's actions, not a copy that drifts
bad = [t["name"] for t in reg["tools"]
       if list(cap(t["name"]).get("actions") or []) != list(t.get("actions")
                                                           or [])]
verdict("C5", "declared actions equal the tool's actions", not bad,
        ",".join(bad))

# --- C6 an archive tool cannot claim fixed topics ------------------------
# a record the tool holds is a topic, so claiming otherwise would make the
# tool's own data unreachable by name
bad = [t["name"] for t in reg["tools"]
       if t.get("archive") and cap(t["name"]).get("topics_from") == "static"]
verdict("C6", "no archive tool claims fixed topics", not bad, ",".join(bad))

# --- C7 the declaration is what routing uses -----------------------------
# books is a store tool that the old hardcoded branch never mentioned. Its
# own title must name it, for a delete as much as for a question.
with open(os.path.join(DATA, "books.json"), "w") as fh:
    json.dump([{"id": "b1", "title": "Dune", "status": "reading"}], fh)
ctl = tool_ctl.ToolCtl(data=ROOT)
got = ctl.route("forget my dune")
verdict("C7a", "another store tool answers its own title",
        got == "books", repr(got))
got = ctl.route("what is my dune")
verdict("C7b", "and for a question too", got == "books", repr(got))
got = ctl.route("forget my tax return")
verdict("C7c", "an unheld title still names nothing", got is None, repr(got))

print("\n%d unexpected" % fail)
sys.exit(1 if fail else 0)
