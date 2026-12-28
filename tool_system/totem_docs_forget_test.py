"""Forgetting the document archive forgets what the archive wrote into memory.

The claim under test is narrow and was false before it was tested: dropping the
document index and the manifest left every section written at ingest answering
questions, so "forget my documents" reported success over contents it had kept.

The sections are seeded through the client rather than through ingestion, because
ingestion needs numpy and sklearn and this suite has to run on a bare interpreter.
The seed copies the shape `_documentary_memory` writes: the same tags, the same
metadata keys, the same author field. What is under test is the sweep, not the
writer, and the writer already has its own suite.

Two things are checked beyond the obvious: another owner's sections survive a
forget that was not about them, and a store that is not switched on reports that
rather than reporting zero, because "nothing to forget" and "not remembering at
all" are different answers.
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "rebar-mcp")))

ROOT = tempfile.mkdtemp(prefix="rebar_docsforget_")
DATA = tempfile.mkdtemp(prefix="rebar_docsforget_data_")
os.environ["REBAR_TOTEM"] = "1"
os.environ["REBAR_TOTEM_PROJECT"] = ROOT

import rebartools.tool_ctl as tool_ctl  # noqa: E402
from totem_client import TotemClient  # noqa: E402

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:220]))
    if not cond:
        fails += 1


client = TotemClient(project=ROOT)
ctl = tool_ctl.ToolCtl(user="probe", data=DATA)


def section(name, where, owner="probe"):
    """One section, written the way the documentary mirror writes it."""
    return client.memory_create(
        "observation",
        "rebar document: %s, %s" % (name, where),
        "%s section %s: a paragraph the owner ingested." % (name, where),
        ["rebar", "memory:documentary", "doc:" + name, "md"],
        metadata={"rebar": True, "rebar_user": owner,
                  "kind": "documentary", "file": name, "section": where,
                  "observation": "a section of a document the owner ingested"},
        asserted_by="runtime")


def documentary(owner="probe"):
    hits = client.memory_search(query="", limit=100,
                                tags=["rebar", "memory:documentary"],
                                require_all_tags=True) or []
    return [h for h in hits
            if (h.get("metadata") or {}).get("rebar_user") == owner]


section("notes.md", "Budget")
section("notes.md", "Hiring")
section("plan.md", "Timeline")
section("theirs.md", "Elsewhere", owner="someone-else")
client.memory_create("observation", "rebar fact: wifi (user:probe)",
                     "probe: the wifi is net5",
                     ["rebar", "memory:factual", "fact", "topic:wifi"],
                     metadata={"rebar": True, "rebar_user": "probe",
                               "topic": "wifi",
                               "observation":
                               "user-stated personal fact, taught via the "
                               "REBAR facts tool"},
                     asserted_by="user")

before = documentary()
gate("the sections are in the store before the forget", len(before) == 3,
     [h.get("title") for h in before])

result = ctl._docs_forget()
gate("the forget finishes", result.get("status") == "done", result.get("reason"))
gate("it says how much memory it removed",
     (result.get("memory") or {}).get("forgotten") == 3, result.get("memory"))
gate("the count is the number that was actually there",
     (result.get("memory") or {}).get("forgotten") == len(before))
gate("no section of this owner is left to answer questions",
     documentary() == [], [h.get("title") for h in documentary()])
gate("another owner's sections are untouched",
     len(documentary("someone-else")) == 1)
gate("a fact that is not a document section survives",
     any(h.get("title") == "rebar fact: wifi (user:probe)"
         for h in (client.memory_search(query="", limit=100,
                                        tags=["rebar", "memory:factual"],
                                        require_all_tags=True) or [])))
gate("the archive index is dropped too", ctl.docs is None)
gate("the manifest is gone", not os.path.exists(ctl._docs_manifest_path()))

again = ctl._docs_forget()
gate("forgetting nothing is still a finished forget", again.get("status") == "done")
gate("forgetting nothing reports nothing removed",
     (again.get("memory") or {}).get("forgotten") == 0, again.get("memory"))

# A restart drops the manifest while the memory an earlier ingest wrote stays.
# Reaching the action by asking for it is the difference between a memory that is
# forgettable and one that is only forgettable if the archive happens to be
# loaded, which is why the instruction is tested and not only the function.
section("later.md", "Decisions")
section("later.md", "Risks")
gate("sections written after the first forget are in the store",
     len(documentary()) == 2, [h.get("title") for h in documentary()])
asked = ctl.handle("forget my documents")
gate("asking to forget is routed to the forget rather than abstained",
     asked.get("status") == "done" and asked.get("action") == "forget", asked)
gate("the answer says how much memory went",
     (asked.get("memory") or {}).get("forgotten") == 2, asked.get("memory"))
gate("and those sections are gone without the archive being loaded",
     documentary() == [], [h.get("title") for h in documentary()])

# One document, not the archive. The review asks that a single file be
# forgettable; an archive-wide forget is the blunt version of that, and the
# manifest records folders, so the exclusion has to outlive the process.
section("notes.md", "Budget again")
section("notes.md", "Hiring again")
section("plan.md", "Timeline again")
gate("two documents are held again", len(documentary()) == 3,
     [h.get("title") for h in documentary()])
one = ctl.handle("forget notes.md")
gate("naming a file forgets that file, not the archive",
     one.get("status") == "done" and one.get("document") == "notes.md", one)
gate("only that file's sections leave memory",
     (one.get("memory") or {}).get("forgotten") == 2, one.get("memory"))
gate("the other document is still there",
     [h.get("metadata", {}).get("file") for h in documentary()] == ["plan.md"],
     [h.get("metadata", {}).get("file") for h in documentary()])
gate("the exclusion is written down, so a restart does not read it back",
     "notes.md" in (ctl._docs_excluded() or set()), ctl._docs_excluded())
gate("the index is dropped so the next search rebuilds without that file",
     ctl.docs is None)
whole = ctl._docs_forget()
gate("a whole-archive forget after a single one still finishes",
     whole.get("status") == "done", whole)
gate("and it takes the remaining document's memory with it",
     (whole.get("memory") or {}).get("forgotten") == 1, whole.get("memory"))
excluded = ctl._docs_excluded()
gate("clearing everything clears the exclusions too",
     not excluded, excluded)

# The mirror switch is an engine attribute, and the proxy's strict surface
# does not carry it (nor could a monkeypatch cross the wire). Test support
# composes the same engine in-process so the switch can be turned off for one
# call: what is under test is the answer when there is no store, not the proxy.
from rebar_mcp_server import testing as engine_testing  # noqa: E402

local = engine_testing.engine_ctl(user="probe", data=DATA)
with engine_testing.patched(local, "_totem", lambda: None):
    off = local._docs_forget()
gate("with the mirror off it says so rather than claiming nothing was there",
     (off.get("memory") or {}).get("reason") == "off", off.get("memory"))

# The reply is the only part of this the owner reads, so what it says about the
# memory is part of the action rather than a detail of the implementation.
import rebar_api  # noqa: E402  (the answer, as the owner sees it)


def said(memory):
    return rebar_api.render({"status": "done", "tool": "docs",
                             "action": "forget", "memory": memory})


two = said({"forgotten": 2})
gate("the reply says how much memory went with the archive",
     "2 remembered sections" in two, two)
gate("one section is not called sections",
     "1 remembered section went" in said({"forgotten": 1}))
gate("an archive with nothing remembered says that rather than trailing off",
     "Nothing had been remembered" in said({"forgotten": 0}),
     said({"forgotten": 0}))
switched_off = said({"forgotten": 0, "reason": "off"})
gate("a mirror that is switched off is not reported as an empty memory",
     "switched off" in switched_off, switched_off)


def said_one(document, memory):
    return rebar_api.render({"status": "done", "tool": "docs",
                             "action": "forget", "document": document,
                             "memory": memory})


named = said_one("notes.md", {"forgotten": 2})
gate("the reply names the document that went",
     "forgotten notes.md" in named, named)
gate("and says how much of it had been remembered",
     "2 remembered sections" in named, named)
named_off = said_one("notes.md", {"forgotten": 0, "reason": "off"})
gate("a switched-off mirror on one document also says so",
     "forgotten notes.md" in named_off and "switched off" in named_off,
     named_off)

print("DOCS-FORGET-%s" % ("OK" if fails == 0 else "FAILED"))
print("FAILS:", fails)
sys.exit(1 if fails else 0)
