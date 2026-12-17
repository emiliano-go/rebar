"""Cited-material memory suite.

Goal: a follow-up ("more in depth", "simpler", "an example") can elaborate
on the answer before it, because the engine kept the material it answered
from instead of only the last ask.

Design facts this suite pins down:
- `cited_material.record` keeps, per user and turn, a bounded snapshot:
  passages actually quoted (archive: file + section + text; web: title +
  url + snippet), the citations shown, and the query that produced them.
- The store is .rebar/cited_material.json, beside the session store, so a
  snapshot survives a process restart.
- MAX_TURNS bounds each user's turns (oldest dropped first), and the
  per-field caps bound one entry (a long passage is clipped, marked
  `truncated`, never paraphrased).
- A docs answer records its passage; a web answer records its hits.
- Nothing is recorded when the turn abstained, and a record list that was
  not an answer is never stored.
- `cited_material(user, turns_back=1)` returns the previous answer's
  material in a stable shape, and None for a fresh user or an old turn.

Docs answers need the archive organ, so this suite runs with the venv
python and REBAR_ORGAN_RS_BIN set (or the organ built in this checkout):
  REBAR_ORGAN_RS_BIN=/path/to/rebar-organ .venv/bin/python \
      tool_system/cited_material_test.py

Exit 0 = every cited-material behaviour holds.
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"
ROOT = tempfile.mkdtemp(prefix="rebar_cited_")
os.environ["REBAR_DATA_ROOT"] = ROOT
os.environ["REBAR_TOOL_DATA"] = ROOT
os.environ["REBAR_ORGAN_RS_ARCHIVE"] = os.path.join(ROOT, "organ")
_ORGAN = os.environ.get("REBAR_ORGAN_RS_BIN") or os.path.join(
    os.path.dirname(HERE), "organ-rs", "target", "release", "rebar-organ")
if os.path.exists(_ORGAN):
    os.environ["REBAR_ORGAN_RS_BIN"] = _ORGAN

import cited_material as cm  # noqa: E402
import session_context as sc  # noqa: E402

fails = [0]


def gate(name, ok, note=""):
    print(("PASS " if ok else "FAIL ") + name
          + ("" if ok else " :: " + str(note)[:300]))
    if not ok:
        fails[0] += 1


# C0. the store sits beside the session store (same .rebar directory)
gate("store sits beside the session store",
     os.path.dirname(os.path.abspath(cm.STORE))
     == os.path.dirname(os.path.abspath(sc.STORE)),
     (cm.STORE, sc.STORE))

# point the durable store and the session store at this scratch root
cm.STORE = os.path.join(ROOT, "cited_material.json")
sc.STORE = os.path.join(ROOT, "session_context.json")

import rebartools.tool_ctl as tool_ctl  # noqa: E402
import web_fetch  # noqa: E402

# C1. a fresh user has nothing, and a bad argument is not a turn
gate("fresh user returns None", cm.cited_material("nobody", 1) is None)
gate("turns_back=0 returns None", cm.cited_material("nobody", 0) is None)

ctl = tool_ctl.ToolCtl(user="cite", data=ROOT)

# C2. a docs answer records the passage it quoted
CORPUS = os.path.join(ROOT, "corpus")
os.makedirs(CORPUS)
with open(os.path.join(CORPUS, "handbook.txt"), "w") as f:
    f.write("# Rebar Handbook\n\n"
            "Rebar is a deterministic local recall engine. It answers from\n"
            "records and from an ingested document archive, and every answer\n"
            "cites its source.\n\n"
            "## Mascot\n\nThe mascot of the project is a falcon. The falcon\n"
            "was chosen because it is fast and precise. It appears on the\n"
            "project banner.\n\n"
            "## Storage\n\nRecords live in JSON archives under the user's\n"
            "data root.\n")
ing = ctl._docs_ingest(CORPUS)
gate("corpus ingests", ing.get("status") == "done", ing)
out = ctl.handle("what is the mascot of the project")
gate("mascot question answers from the archive",
     out.get("status") == "done" and out.get("tool") == "docs", out)
docs_turn = cm.cited_material("cite", 1)
docs_passage = (docs_turn or {}).get("passages") or [{}]
gate("docs answer records its passage",
     bool(docs_turn) and docs_turn.get("tool") == "docs"
     and docs_turn.get("query") == "what is the mascot of the project"
     and docs_passage[0].get("kind") == "archive"
     and docs_passage[0].get("file") == "handbook.txt"
     and docs_passage[0].get("section") == "Mascot"
     and "falcon" in (docs_passage[0].get("text") or "").lower(),
     docs_turn)
gate("docs answer records the citation it showed",
     "handbook.txt > Mascot" in ((docs_turn or {}).get("citations") or []),
     (docs_turn or {}).get("citations"))

# C3. a web answer records the hits it showed
HITS = [{"title": "Falcon - Wikipedia",
         "snippet": "A falcon is a bird of prey in the family Falconidae.",
         "url": "https://en.wikipedia.org/wiki/Falcon"}]


def fake_condense(q):
    return ("answer", "A falcon is a bird of prey [1].", HITS[0]["url"], HITS)


web_fetch.condense = fake_condense
out = ctl.handle("search the web for what is a falcon")
gate("web question answers from the web",
     out.get("status") == "done" and out.get("tool") == "web", out)
web_turn = cm.cited_material("cite", 1)
web_passage = (web_turn or {}).get("passages") or [{}]
gate("web answer records its hits",
     bool(web_turn) and web_turn.get("tool") == "web"
     and web_passage[0].get("kind") == "web"
     and web_passage[0].get("url") == HITS[0]["url"]
     and web_passage[0].get("title") == HITS[0]["title"]
     and web_passage[0].get("snippet") == HITS[0]["snippet"],
     web_turn)
gate("web answer records the source line it showed",
     any(HITS[0]["url"] in c for c in
         ((web_turn or {}).get("citations") or [])),
     (web_turn or {}).get("citations"))

# C4. the read API serves the previous turn, and older ones by count
gate("turns_back=1 is the previous answer",
     (cm.cited_material("cite", 1) or {}).get("tool") == "web")
gate("turns_back=2 is the answer before it",
     (cm.cited_material("cite", 2) or {}).get("tool") == "docs")
gate("turns_back beyond the stored turns is None",
     cm.cited_material("cite", 3) is None)

# C5. the snapshot survives a process restart
code = (
    "import sys, json\n"
    "sys.path.insert(0, %r)\n"
    "import cited_material as cm\n"
    "cm.STORE = %r\n"
    "print(json.dumps([cm.cited_material('cite', 1),\n"
    "                  cm.cited_material('cite', 2)]))\n"
    % (HERE, cm.STORE))
proc = subprocess.run([sys.executable, "-c", code],
                      capture_output=True, text=True)
try:
    restarted = json.loads(proc.stdout or "[]")
except ValueError:
    restarted = []
gate("snapshot survives a restart",
     proc.returncode == 0 and len(restarted) == 2
     and restarted[0]["tool"] == "web" and restarted[1]["tool"] == "docs"
     and restarted[1]["passages"][0]["file"] == "handbook.txt",
     (proc.returncode, proc.stdout[-300:], proc.stderr[-300:]))

# C6. nothing is recorded when the turn abstained
before = cm.cited_material("cite", 1)
out = ctl.handle("qwx zzz plugh")
gate("nonsense turn abstains", out.get("status") != "done", out)
gate("abstained turn records nothing",
     cm.cited_material("cite", 1) == before,
     (before, cm.cited_material("cite", 1)))

# C7. the bound drops the oldest turn
for i in range(cm.MAX_TURNS + 1):
    cm.record("bound", "q%d" % i, "docs",
              [{"kind": "archive", "file": "f%d.txt" % i, "section": "",
                "text": "passage %d" % i}], ["f%d.txt" % i])
gate("bound keeps exactly MAX_TURNS turns",
     cm.cited_material("bound", cm.MAX_TURNS) is not None
     and cm.cited_material("bound", cm.MAX_TURNS + 1) is None,
     cm.MAX_TURNS)
gate("bound drops the oldest first",
     (cm.cited_material("bound", cm.MAX_TURNS) or {}).get("query") == "q1"
     and (cm.cited_material("bound", 1) or {}).get("query")
     == "q%d" % cm.MAX_TURNS,
     (cm.cited_material("bound", cm.MAX_TURNS) or {}).get("query"))
with open(cm.STORE) as f:
    raw = json.load(f)
gate("store file holds the bound, not the history",
     len(raw.get("bound") or []) == cm.MAX_TURNS,
     len(raw.get("bound") or []))

# C8. one entry is capped, and a cut says so instead of paraphrasing
cm.record("caps", "q", "docs",
          [{"kind": "archive", "file": "f.txt", "section": "s",
            "text": "x" * (cm.MAX_PASSAGE_CHARS * 4)}], ["f.txt"])
capped = (cm.cited_material("caps", 1) or {}).get("passages") or [{}]
gate("a long passage is clipped to the cap",
     len(capped[0].get("text") or "") == cm.MAX_PASSAGE_CHARS
     and capped[0].get("truncated") is True,
     (len(capped[0].get("text") or ""), capped[0].get("truncated")))

# C9. a record list that was not an answer is never stored
gate("empty material is not recorded",
     cm.record("empty", "q", "docs", [], []) is None
     and cm.cited_material("empty", 1) is None)

print("\n%d fail(s)" % fails[0])
sys.exit(1 if fails[0] else 0)
