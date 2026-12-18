"""The unseen-tool family: does a tool nobody wrote code for actually work?

`tool_ctl` opens with the claim ADDING A TOOL = one registry entry + one archive
file, zero engine changes. This bench holds the claim to measurement instead of
trusting the comment: it defines a tool no module mentions ("cellar", bottles of
wine), points a controller at the bundled registry plus that entry, and scores
what answers and what refuses.

The control matters more than the score. The same sentences ask a controller
that has never heard of a cellar, and that run must not answer, because a tool
that "works" only because another tool happened to catch the sentence would
prove the registry is decorative.

Nothing here needs the network, the model, or a second machine.

Run: python3 unseen_tool_bench.py     ->  UNSEEN-TOOL-BENCH score k/n
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TOOLS = os.path.join(os.path.dirname(ROOT), "rebar-mcp")
for _p in (TOOLS, ROOT, os.path.join(ROOT, "model")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rebartools import tool_ctl  # noqa: E402
from core_py import sqlite_store  # noqa: E402

SCRATCH = "/tmp/rebar_bench/unseen_tool"
ROOTS = {}

ok = 0
tot = 0


def check(name, cond, note=""):
    """Score one claim: a bench that cannot fail is an advertisement."""
    global ok, tot
    tot += 1
    ok += int(bool(cond))
    print("%s %-42s %s" % ("PASS" if cond else "FAIL", name, str(note)[:100]))


def entries():
    with open(tool_ctl.BUNDLED) as fh:
        return json.load(fh)["tools"]


def cellar_entry():
    """What a person writes to add a tool: keywords, an archive, fields, nouns.

    Mirrors the shape a shipped entry uses, because the claim is that a *user*
    can add one, not that the author has a private format.
    """
    return {
        "name": "cellar",
        "keywords": ["cellar", "wine", "wines", "bottle", "bottles", "vintage"],
        "strong_keywords": ["cellar", "wine", "wines", "vintage"],
        "archive": "cellar.json",
        "actions": ["create", "edit", "delete", "query"],
        "id_prefix": "w",
        "fields": {"title": "keyword", "vintage": "date"},
        "hard_fields": [],
        "nouns": {"specific": ["rioja", "barolo", "chianti", "malbec"],
                  "generic": ["wine", "bottle"]},
        "capability": {"level": "store", "topics_from": "stored",
                       "evidence": "record",
                       "actions": ["create", "edit", "delete", "query"]},
    }


def controller(label, with_cellar):
    """A fresh store of its own, and a registry that either knows cellar or not.

    Each controller gets its own directory: a control that deletes the store the
    scored run is using measures nothing but the deletion.
    """
    root = os.path.join(SCRATCH, label)
    ROOTS[label] = root
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root, exist_ok=True)
    reg = {"tools": list(entries())}
    if with_cellar:
        reg["tools"].append(cellar_entry())
    ctl = tool_ctl.ToolCtl(user="bench", data=root, registry=reg)
    # SQLite is the archive backend: seeding empty JSON files beside it left
    # every tool reading as absent (and the user directory did not exist, so
    # the write crashed). An empty archive per registered tool is what a
    # first-use workspace holds.
    user_dir = os.path.join(root, "users", "bench")
    os.makedirs(user_dir, exist_ok=True)
    for t in reg["tools"]:
        sqlite_store.save_records(user_dir, t["name"], [])
    return ctl


def said(result):
    """The engine's own words, for a line that has to explain a refusal."""
    return "%s %s" % (result.get("status"), str(result.get("value"))[:60])


# --- 1. the entry is data the engine accepts -------------------------------
ctl = controller("seen", True)
check("an unseen entry loads", "cellar" in ctl.tools, sorted(ctl.tools)[-3:])
check("no engine change was needed",
      "cellar" in ctl.tools and "cellar" not in open(
          os.path.join(ROOT, "tool_system", "rebartools",
                       "tool_ctl.py")).read(),
      "tool_ctl.py does not contain the word")

# --- 1b. a wrong entry is refused, and the refusal names the fault --------
# The contract is only worth calling a contract if a bad entry fails loudly
# instead of half working. This is the shape that caught the first attempt at
# the cellar entry, kept as a claim so it cannot regress into silence.
wrong = cellar_entry()
wrong["fields"] = {"wine": "keyword"}
try:
    # The controller is validated when it is used: in-process that is the
    # constructor, over MCP the first call opens the session and the server's
    # refusal comes back as the call's error. Both are the same contract.
    tool_ctl.ToolCtl(user="bench", data=SCRATCH,
                     registry={"tools": entries() + [wrong]}
                     ).handle("hello")
    refused, why = False, "accepted a keyword field named wine"
except Exception as exc:
    refused, why = "wine" in str(exc), str(exc)[:80]
check("a malformed entry is refused", refused, why)

# --- 2. it routes on its own keywords -------------------------------------
r = ctl.handle("What is in my cellar?")
check("the unseen tool answers a query", r.get("tool") == "cellar", said(r))

# --- 3. a record can be created through it --------------------------------
created = ctl.handle("Add a rioja to the cellar with a vintage on 09/12/26")
check("a record is created", created.get("status") == "done", said(created))

rows = []
_loaded = sqlite_store.load_records(
    os.path.join(ROOTS["seen"], "users", "bench"), "cellar")
if _loaded:
    rows = _loaded[1]
check("the record is in the archive the entry named", len(rows) == 1,
      json.dumps(rows[:1])[:80])

# --- 4. and comes back out ------------------------------------------------
back = ctl.handle("What is in my cellar?")
rows_back = back.get("records") or []
check("the record answers a query",
      [r.get("title") for r in rows_back] == ["rioja"],
      [r.get("title") for r in rows_back])

# --- 4b. capabilities the new tool never implemented ----------------------
# Provenance and temporal validity belong to the store rather than to each tool,
# so an entry written by a person inherits them. That is the difference between a
# registry that grows and a plugin system where every tool re-earns its
# properties by hand.
ev = (back.get("evidence") or [{}])[0]
check("the unseen tool carries provenance", bool(ev.get("digest")),
      str(ev.get("digest"))[:16])
check("the unseen tool carries temporal validity", bool(ev.get("since")),
      str(ev.get("since"))[:19])

# --- 5. the control: the same words with no cellar ------------------------
blind = controller("blind", False)
nr = blind.handle("What is in my cellar?")
check("without the entry, nothing answers", nr.get("tool") != "cellar", said(nr))
nc = blind.handle("Add a rioja to the cellar with a vintage on 09/12/26")
check("without the entry, no record is invented",
      nc.get("status") != "done" or nc.get("tool") != "cellar", said(nc))

# --- 6. a tool is not a licence to invent ---------------------------------
other = ctl.handle("Is there a barolo in my cellar?")
# `ask` echoes the question back, so it is not a claim: the answer fields are.
_claim = {k: v for k, v in other.items() if k != "ask"}
check("a wine that was never stored is not claimed",
      "barolo" not in json.dumps(_claim).lower(), said(other))

print("\nUNSEEN-TOOL-BENCH score %d/%d" % (ok, tot))
sys.exit(0 if ok == tot else 1)
