"""Starting the memory store does not write into the caller's world.

The store's server installs agent documentation on its first write: an AGENTS.md
in the directory it was started in, and a skill file under the home it sees. It
had both, because a child process inherits them. So opening REBAR's memory while
standing in a project edited that project, and on a machine whose home cannot be
written the same step failed the write outright, which is how this surfaced.

The gates below open a store from a throwaway directory and check both sides: the
item is really stored, and nothing appeared around the caller. The user-level
store the server also opens is derived from home, so it is checked too: if
containment moved that one, REBAR's memory would silently fork into a second
empty database.

Run with the sibling tools repo on the path:

    PYTHONPATH=/home/eclipse/Documents/GitHub/rebar-mcp python3 totem_containment_test.py
"""
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

STORE = tempfile.mkdtemp(prefix="contain_store_")
CALLER = tempfile.mkdtemp(prefix="contain_caller_")
os.environ["REBAR_DATA_ROOT"] = tempfile.mkdtemp(prefix="contain_data_")
os.environ["REBAR_TOTEM"] = "1"
os.environ["REBAR_TOTEM_PROJECT"] = STORE

import totem_client  # noqa: E402

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:300]))
    if not cond:
        fails += 1


client = totem_client.TotemClient(project=STORE)

before = set(os.listdir(CALLER))
os.chdir(CALLER)
made = client.memory_create(
    mtype="observation", title="containment probe",
    statement="the store was opened from a throwaway directory",
    tags=["rebar", "memory:factual", "topic:probe"],
    metadata={"observation": "the store was opened from a throwaway"
                             " directory"})
after = set(os.listdir(CALLER))
os.chdir(HERE)

gate("the write reached the store", bool(made.get("id")), made)
gate("the caller's directory gained nothing", after - before == set(),
     sorted(after - before))
gate("no project store was opened beside the caller",
     not os.path.exists(os.path.join(CALLER, ".totem")))
gate("and no AGENTS.md was planted there",
     not os.path.exists(os.path.join(CALLER, "AGENTS.md")))

env = client._child_env()
real_home = os.path.expanduser("~")
gate("the store's process runs under its own home",
     env["HOME"] != real_home and os.path.isdir(env["HOME"]), env["HOME"])
gate("that home is inside REBAR's data root, not a temporary leak",
     env["HOME"].startswith(os.environ["REBAR_DATA_ROOT"]), env["HOME"])

user_db = os.path.join(real_home, ".local", "share", "totem", "totem.db")
parent = os.path.dirname(user_db)
if os.access(parent, os.W_OK) or os.access(user_db, os.W_OK):
    gate("the server's own user store stays where it was",
         env.get("TOTEM_USER_DB") == user_db, env.get("TOTEM_USER_DB"))
else:
    gate("an unwritable user store is left to follow the private home",
         "TOTEM_USER_DB" not in env, env.get("TOTEM_USER_DB"))

found = client.memory_search("containment", tags=["rebar"], limit=5)
gate("the item is readable back from the store",
     any(i.get("title") == "containment probe" for i in found),
     [i.get("title") for i in found])
gate("the store directory is the one that was named",
     os.path.isdir(os.path.join(STORE, ".totem")), STORE)

client.close()
for path in (STORE, CALLER, os.environ["REBAR_DATA_ROOT"]):
    shutil.rmtree(path, ignore_errors=True)

print("")
print("TOTEM-CONTAINMENT-%s" % ("OK" if fails == 0 else "FAILED"))
print("FAILS:", fails)
sys.exit(1 if fails else 0)
