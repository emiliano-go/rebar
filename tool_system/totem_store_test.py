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


# --- a cut reply is not an empty store ---------------------------------
# The store caps its own output, and a search asking for more than the cap
# comes back as an envelope saying the text was cut. That envelope used to be
# handed back as "nothing found": asking for a hundred rows answered nothing
# while fifty answered with a hundred and eighty. An empty store and a question
# that was never answered looked exactly alike, which is the quietest wrong
# answer this client can give.


class CutStore(tc.TotemClient):
    """A store that cuts any reply larger than CAP, like the real one."""

    CAP = 3

    def __init__(self, *a, **k):
        tc.TotemClient.__init__(self, *a, **k)
        self.asks = []

    def _call(self, tool, args):
        self.asks.append(args.get("limit"))
        want = args.get("limit") or 10
        if want > self.CAP:
            return {"truncated": True, "bytes": 9000, "limit": 4096,
                    "preview": "[{\"id\": \"first\", \"title\": \"row"}
        return [{"id": "m%d" % i, "title": "row %d" % i} for i in range(want)]


cut = CutStore(project="/tmp/rebar-cut-store")
cut_items = cut.memory_search("anything", limit=100)
check("a cut reply is asked for again, smaller",
      cut.asks[0] == 100 and cut.asks[-1] <= CutStore.CAP, cut.asks)
check("the smaller reply is the answer, not an empty store",
      len(cut_items) == CutStore.CAP, len(cut_items))


class AlwaysCut(CutStore):
    def _call(self, tool, args):
        self.asks.append(args.get("limit"))
        return {"truncated": True, "bytes": 1, "limit": 1, "preview": "["}


try:
    AlwaysCut(project="/tmp/rebar-cut-store").memory_search("anything", limit=100)
    kept_cut = False
except tc.TotemError:
    kept_cut = True
check("a reply that stays cut is an error, not an empty store", kept_cut)


class UnknownShape(tc.TotemClient):
    def _call(self, tool, args):
        return {"unexpected": "shape"}


try:
    UnknownShape(project="/tmp/rebar-cut-store").memory_search("anything")
    read_unknown = True
except tc.TotemError:
    read_unknown = False
check("a reply that is not a result set raises", not read_unknown)


class NotCut(CutStore):
    def _call(self, tool, args):
        self.asks.append(args.get("limit"))
        return []


check("a genuine empty reply is still empty",
      NotCut(project="/tmp/rebar-cut-store").memory_search("anything") == [])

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
