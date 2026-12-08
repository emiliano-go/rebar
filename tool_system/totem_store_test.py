"""Where REBAR's memory lives, and that it belongs to nobody else.

Covers: the default is the owner data home rather than the coding agent's
engineering store, an explicit REBAR_TOTEM_PROJECT still wins, a fresh path
bootstraps its own store on the first write, and two stores never see each
other's items.

The live half needs the totem server; without it the suite says SKIP rather
than lying about the store.
"""
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import totem_client as tc  # noqa: E402

ok = True


def check(name, cond, note=""):
    global ok
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:120]))
    ok = ok and bool(cond)


# --- where the store points -------------------------------------------
SAVED = os.environ.pop("REBAR_TOTEM_PROJECT", None)
try:
    home = os.path.join(os.path.expanduser("~"), ".rebar", "memory")
    check("default is the owner data home", tc.default_project() == home,
          tc.default_project())
    check("default is not the coding agent store",
          "Documents/GitHub" not in tc.default_project(),
          tc.default_project())
    os.environ["REBAR_TOTEM_PROJECT"] = "/tmp/an-explicit-store"
    check("an explicit project wins",
          tc.default_project() == "/tmp/an-explicit-store")
    check("the client uses the same answer",
          tc.TotemClient(project=None).project == "/tmp/an-explicit-store")
finally:
    os.environ.pop("REBAR_TOTEM_PROJECT", None)
    if SAVED is not None:
        os.environ["REBAR_TOTEM_PROJECT"] = SAVED

# --- one store per owner, and no crossing ------------------------------
CMD = "totem-mcp"
if shutil.which(CMD) is None:
    print("SKIP live store checks: %s not on PATH" % CMD)
else:
    first = tempfile.mkdtemp(prefix="rebar_store_a_")
    second = tempfile.mkdtemp(prefix="rebar_store_b_")
    statement = "alpha remembers the harbour"
    tc.TotemClient(project=first).memory_create(
        mtype="observation", title="store probe", statement=statement,
        tags=["rebar", "probe"],
        metadata={"observation": statement, "rebar": True})
    check("a fresh path creates its own store",
          os.path.exists(os.path.join(first, ".totem", "totem.db")))
    own = tc.TotemClient(project=first).memory_search(
        query="harbour", tags=["rebar"], limit=5)
    check("the write is readable in its own store",
          [i.get("title") for i in own] == ["store probe"],
          [i.get("title") for i in own])
    cross = tc.TotemClient(project=second).memory_search(
        query="harbour", tags=["rebar"], limit=5)
    check("one store never sees the other's items", cross == [],
          [i.get("title") for i in cross])

print("store checks:", "ok" if ok else "failed")
sys.exit(0 if ok else 1)
