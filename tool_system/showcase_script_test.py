#!/usr/bin/env python3
"""Showcase script suite: the documented fixture, the documented prompts.

The showcase script (rebar-showcase-prompts.md) is a live demo: it promises
specific answers for specific prompts.  Its baseline records used to be
whatever a person had accumulated in the demo store, so the promises drifted
away from the data and nothing could rebuild it.  This suite is the check
that the script and the engine still agree:

  1. seed the documented baseline with rebar-mcp's tools/showcase_fixture.py
     into a THROWAWAY data root (never a real workspace);
  2. run the script's prompts in order, chapter by chapter, one session per
     chapter as the script says, against that root;
  3. gate every answer the script promises: record counts, expense totals
     and currency, meetings, contacts, documents, web, Python docs,
     calculator and code.

A gate the current engine does not meet but the script still promises is
reported as KNOWN DRIFT: it is printed with its prompt number and does not
fail the suite, because the point of the report is to show the gap rather
than hide it.  Everything else must pass.

Run: python3 tool_system/showcase_script_test.py
Exit 0 = every non-drift gate passes.

Env:
  REBAR_SHOWCASE_DOC     the script whose expected values are checked
                         (default /home/eclipse/Documents/showcase/
                         rebar-showcase-prompts.md; absent = skip that part)
  SHOWCASE_PYTHON_DOCS   the Python documentation folder
                         (default /home/eclipse/Documents/showcase/python-docs)
  REBAR_ORGAN_RS_BIN     the rebar-organ binary for the document chapters
                         (default <repo>/organ-rs/target/release/rebar-organ)
  REBAR_MCP_HOME         the rebar-mcp checkout holding tools/showcase_fixture.py
                         (default the sibling ../rebar-mcp)
"""
import os
import re
import shutil
import sys
import tempfile
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
SIBLING = os.environ.get("REBAR_MCP_HOME") or os.path.join(
    os.path.dirname(ROOT), "rebar-mcp")
sys.path.insert(0, SIBLING)

os.environ["REBAR_TOTEM"] = "0"           # hermetic: no memory writes
TMP = tempfile.mkdtemp(prefix="rebar-showcase-script-",
                      dir=os.environ.get("TMPDIR") or "/var/tmp")
DATA = os.path.join(TMP, "data")
WS = os.path.join(TMP, "workspace")
os.makedirs(WS)
os.environ["REBAR_TOOL_DATA"] = DATA      # NEVER the real tool_data
# the document chapters ingest into the Rust organ archive; unset it defaults
# to ~/.local/share/rebar/organ, so a run would pollute the live archive and
# the NEXT run would answer record turns from those leftover documents
os.environ["REBAR_ORGAN_RS_ARCHIVE"] = os.path.join(TMP, "organ")

try:
    from tools import showcase_fixture
except ImportError as _e:                 # the sibling carries the fixture
    print("SKIP showcase script suite: no tools/showcase_fixture.py in %s "
          "(%s)" % (SIBLING, _e))
    shutil.rmtree(TMP, ignore_errors=True)
    sys.exit(0)

import rebartools.tool_ctl as tool_ctl  # noqa: E402
import rebar_api  # noqa: E402
import web_fetch  # noqa: E402

DOC = os.environ.get("REBAR_SHOWCASE_DOC") or (
    "/home/eclipse/Documents/showcase/rebar-showcase-prompts.md")
PY_DOCS = os.environ.get("SHOWCASE_PYTHON_DOCS") or (
    "/home/eclipse/Documents/showcase/python-docs")
ORGAN = os.environ.get("REBAR_ORGAN_RS_BIN") or os.path.join(
    ROOT, "organ-rs", "target", "release", "rebar-organ")

# The phrases the script states for the values this suite gates.  Keeping them
# together means a changed answer has to change the script in the same commit,
# or this list is where the disagreement is named.
DOC_PHRASES = [
    "USD 412.00",                          # baseline expense total
    "USD 41.20",                           # baseline average
    "You have 2 tea on your shopping list.",
    "You have 1 litre of milk on your shopping list.",
    "The total is **USD 84.00** across 4 matching records",
    "The total is **USD 55.00** across 2 matching records",
    "The total is **USD 430.00** across 11 matching records",
    "**Average: USD 39.09** across 11 matching records",
    "**Difference: USD 29.00**",
]

PASS = FAIL = KNOWN = SKIP = 0
GROUPS = []


def group(name):
    GROUPS.append(name)
    print("\n== %s" % name, flush=True)


def gate(name, ok, detail="", known=False):
    """One documented promise.  known=True reports a gap, it does not fail."""
    global PASS, FAIL, KNOWN
    detail = str(detail or "")[:300].replace("\n", " / ")
    if ok:
        PASS += 1
        print("PASS  %s  %s" % (name, detail), flush=True)
    elif known:
        KNOWN += 1
        print("DRIFT %s  %s" % (name, detail), flush=True)
    else:
        FAIL += 1
        print("FAIL  %s  %s" % (name, detail), flush=True)


def skip(name, why):
    global SKIP
    SKIP += 1
    print("SKIP  %s  %s" % (name, why), flush=True)


def session():
    """A new showcase session for a chapter, over the same seeded root."""
    return tool_ctl.ToolCtl(user="default", data=DATA)


def ask(ctl, text):
    r = ctl.handle(text)
    return r, rebar_api.render(r)


def rows(r):
    return r.get("records") or []


def count(r):
    return r.get("count") if r.get("count") is not None else len(rows(r))


# ---------------------------------------------------------------- fixture
group("fixture")
showcase_fixture.seed(DATA)
problems = showcase_fixture.check(DATA)
gate("the seeded root is the documented baseline", not problems,
     " | ".join(problems[:5]))
have = showcase_fixture.stored(DATA)
exp = have.get("expenses") or []
gate("expenses: 10 rows totalling 412 in USD",
     len(exp) == 10
     and abs(sum(float(r["amount"]) for r in exp) - 412) < 1e-9
     and {r.get("currency") for r in exp} == {"USD"},
     "%d rows, %g" % (len(exp), sum(float(r["amount"]) for r in exp)))
gate("meetings: 12 rows, distinct descriptive titles",
     len(have.get("meetings") or []) == 12
     and len({r.get("title") for r in have.get("meetings") or []}) == 12
     and all(r.get("title") for r in have.get("meetings") or []),
     [r.get("title") for r in (have.get("meetings") or [])[:3]])
gate("contacts: ana once, city Montevideo",
     have.get("contacts") == [{"id": "c1", "title": "ana",
                              "city": "Montevideo"}],
     have.get("contacts"))

# The script's setup boxes A and B, written exactly as the script shows them.
NOTES = os.path.join(WS, "showcase-notes.txt")
with open(NOTES, "w", encoding="utf-8") as fh:
    fh.write("# Showcase notes\n"
             "## Mascot\n"
             "The mascot of the project is a falcon.\n"
             "## Harbour release train\n"
             "The harbour release train leaves at 06:40 on Tuesdays.\n"
             "## Workshop costs\n"
             "The workshop cost 30 dollars. The venue cost 12 dollars.\n")
SAMPLE = os.path.join(WS, "sample.py")
with open(SAMPLE, "w", encoding="utf-8") as fh:
    fh.write("import os\n"
             "\n"
             "\n"
             "def greet(names=[]):\n"
             '    print("hello", names)\n'
             "    return os.getcwd()\n")

# ------------------------------------------------------------- chapter 1
group("chapter 1: managing records")
ctl = session()
r, txt = ask(ctl, "add 2 tea to my shopping list")
rec = r.get("record") or {}
gate("P1 add tea: shopping create with qty 2",
     r.get("tool") == "shopping" and r.get("status") == "done"
     and r.get("action") == "create" and rec.get("item") == "tea"
     and float(rec.get("qty") or 0) == 2,
     (r.get("tool"), r.get("status"), rec))

r, txt = ask(ctl, "how many tea do i have")
gate("P2 on-hand tea: 'You have 2 tea on your shopping list.'",
     "You have 2 tea on your shopping list." in txt, txt)

r, txt = ask(ctl, "what is on my shopping list")
gate("P3 shopping list: 10 baseline rows plus tea",
     r.get("tool") == "shopping" and count(r) == 11
     and all(w in txt for w in ("Milk", "Juice", "Eggs", "Miel", "Bread",
                               "Flour", "Bananas", "Cookies", "Rice",
                               "Coffee", "Tea")),
     "%s rows" % count(r))

r, txt = ask(ctl, "how many milk do i have")
gate("P4 on-hand milk: 'You have 1 litre of milk on your shopping list.'",
     "You have 1 litre of milk on your shopping list." in txt, txt)

r, txt = ask(ctl, "i spent 18 dollars on taxi")
rec = r.get("record") or {}
gate("P5 taxi expense: create, amount 18",
     r.get("tool") == "expenses" and r.get("status") == "done"
     and r.get("action") == "create"
     and float(rec.get("amount") or 0) == 18,
     (r.get("tool"), r.get("status"), rec))

r, txt = ask(ctl, "Add a contact for Pablo with a birthday on Friday")
rec = r.get("record") or {}
gate("P6 Pablo contact: contacts create",
     r.get("tool") == "contacts" and r.get("status") == "done"
     and r.get("action") == "create"
     and str(rec.get("title", "")).lower() == "pablo", rec)

r, txt = ask(ctl, "list my contacts")
gate("P7 contacts list: ana (Montevideo) plus Pablo",
     r.get("tool") == "contacts" and count(r) == 2
     and {str(x.get("title", "")).lower() for x in rows(r)} == {"ana", "pablo"}
     and any(x.get("city") == "Montevideo" for x in rows(r)),
     rows(r))

r, txt = ask(ctl, "schedule a meeting with Nina on friday at 3pm")
rec = r.get("record") or {}
gate("P8 Nina meeting: create, who Nina, time 15:00",
     r.get("tool") == "meetings" and r.get("status") == "done"
     and r.get("action") == "create" and rec.get("who") == "Nina"
     and rec.get("time") == "15:00", rec)

r, txt = ask(ctl, "what meetings do i have")
titles = [x.get("title") for x in rows(r)]
gate("P9 meetings list: 12 baseline rows plus Nina, all titled",
     r.get("tool") == "meetings" and count(r) == 13
     and all(titles) and len(set(titles)) >= 12, "%s rows" % count(r))

r, txt = ask(ctl, "what invoices do i have")
inv = rows(r)[0] if rows(r) else {}
gate("P10 invoice: acme 400 USD due Dec 31, 2026",
     r.get("tool") == "invoices" and inv.get("title") == "acme"
     and float(inv.get("amount") or 0) == 400
     and inv.get("currency") == "USD" and inv.get("due") == "2026-12-31"
     and "Dec 31, 2026" in txt, inv)

r, txt = ask(ctl, "what is my motto")
gate("P11 motto fact: 'Your motto is Ship It.'",
     r.get("tool") == "facts"
     and re.search(r"Your motto is:?\s+Ship It\.", txt), txt)

r, txt = ask(ctl, "what subscriptions do i have")
sub = rows(r)[0] if rows(r) else {}
gate("P12 subscription: netflix 12 EUR, renewal Jan 5, 2027",
     r.get("tool") == "subscriptions"
     and str(sub.get("title", "")).lower() == "netflix"
     and float(sub.get("amount") or 0) == 12
     and sub.get("currency") == "EUR"
     and "Jan 5, 2027" in txt, sub)

r, txt = ask(ctl, "what trips do i have")
trip = {str(x.get("title", "")).lower(): x for x in rows(r)}
gate("P13 trips: paris, tokyo (stored city Tokyo), rome",
     r.get("tool") == "travel" and count(r) == 3
     and {"paris", "tokyo", "rome"} <= set(trip)
     and (trip.get("tokyo") or {}).get("city") == "Tokyo"
     and all(w in txt for w in ("Paris", "Tokyo", "Rome")), rows(r))

r, txt = ask(ctl, "list all issues")
iss = {str(x.get("title", "")).lower(): x for x in rows(r)}
gate("P14 issues: 3 todo rows with assignee and due date",
     r.get("tool") == "issues" and count(r) == 3
     and (iss.get("login redirect bug") or {}).get("assignee") == "Ana"
     and (iss.get("q1 demo deck") or {}).get("assignee") == "Pablo"
     and (iss.get("ssl certificate") or {}).get("done") is True,
     rows(r))
r, txt = ask(ctl, "list my issues")
gate("P14b my issues only lists issues assigned to me",
     r.get("tool") == "issues" and all(
         str(x.get("assignee", "")).lower() == "default"
         for x in rows(r)), rows(r))

# ------------------------------------------------------------- chapter 2
group("chapter 2: retrieval from files")
ctl = session()
if not os.path.isfile(ORGAN):
    skip("P15-P18 document retrieval",
         "no rebar-organ binary at %s" % ORGAN)
else:
    os.environ["REBAR_ORGAN_RS_BIN"] = ORGAN
    ing = ctl._docs_ingest(WS)
    gate("P15 the scratch folder loads", ing.get("status") == "done"
         and int(ing.get("files") or 0) >= 2, ing)
    r, txt = ask(ctl, "what is the mascot of the project")
    gate("P16 mascot quotes the note and cites it",
         "The mascot of the project is a falcon" in txt
         and "showcase-notes.txt" in txt, txt)
    r, txt = ask(ctl, "what time does the harbour release train leave")
    gate("P17 harbour train: 06:40 on Tuesdays",
         "06:40" in txt and "Tuesdays" in txt, txt)
    r, txt = ask(ctl, "how much did the workshop and venue cost in total")
    gate("P18 workshop + venue: total 42 from 30 and 12",
         "42" in txt and "30" in txt and "12" in txt, txt)
r, txt = ask(ctl, "what is a quokka")
gate("P19 quokka refuses instead of inventing a definition",
     r.get("status") == "abstain"
     and r.get("reason") in ("no_tool", "no_record")
     and "quokka" in txt.lower(),
     (r.get("status"), r.get("reason"), txt))

# ------------------------------------------------------------- chapter 3
group("chapter 3: plans and named refusals")
ctl = session()
r, txt = ask(ctl, "add honey to my shopping list and schedule a meeting "
                  "with Mia on tuesday at 9am")
gate("P20 two intents: honey saved and Mia meeting saved",
     r.get("status") == "done" and "honey" in txt.lower()
     and "mia" in txt.lower(), txt)
gate("P20 both records exist",
     any(x.get("item") == "honey" for x in
         (showcase_fixture.stored(DATA).get("shopping") or []))
     and any(x.get("who") == "Mia" for x in
             (showcase_fixture.stored(DATA).get("meetings") or [])),
     "stored")

r, txt = ask(ctl, "add oats and tea to my shopping list")
gate("P21 same-tool conjunction stays one create",
     r.get("action") == "create" and r.get("tool") == "shopping"
     and ("Saved 2 items" in txt or "2 items saved" in txt)
     and "Oats" in txt and "Tea" in txt, txt)

_meetings_before = len(showcase_fixture.stored(DATA).get("meetings") or [])
r, txt = ask(ctl, "remove honey from my shopping list and schedule a "
                  "meeting with Leo on monday at 10am")
gate("P22 delete inside a plan pauses at the gate",
     r.get("status") == "pending_confirm" and "honey" in txt.lower()
     and "confirm" in txt.lower(), (r.get("status"), txt))
gate("P22 the honey is still on the list while pending",
     any(x.get("item") == "honey" for x in
         (showcase_fixture.stored(DATA).get("shopping") or [])), "stored")
# the fixture already holds Leo meetings, so "no Leo meeting exists" is
# always false; the promise is that THIS turn wrote nothing while the delete
# waited, which only a before/after count can tell
gate("P22 nothing is written before confirm",
     len(showcase_fixture.stored(DATA).get("meetings") or [])
     == _meetings_before,
     "%d -> %d meetings" % (
         _meetings_before,
         len(showcase_fixture.stored(DATA).get("meetings") or [])))

r, txt = ask(ctl, "confirm")
stored = showcase_fixture.stored(DATA)
gate("P23 confirm runs both plan steps",
     r.get("status") == "done"
     and not any(x.get("item") == "honey" for x in stored.get("shopping") or [])
     and any(x.get("who") == "Leo" for x in stored.get("meetings") or []),
     (r.get("status"), txt))

r, txt = ask(ctl, "how much did i spend on coffee compared to lunch")
gate("P24 comparison keeps each side apart",
     "coffee: USD 84.00 across 4 records" in txt
     and "lunch: USD 55.00 across 2 records" in txt
     and "**Difference: USD 29.00**" in txt
     and "139" not in txt, txt)

r, txt = ask(ctl, "olive coil")
gate("P25 nonsense words refuse as no_tool and ask for a rephrase",
     r.get("status") == "abstain" and r.get("reason") == "no_tool"
     and "olive coil" in txt.lower()
     and ("Rephrase" in txt or "Name the record you mean" in txt), txt)

r, txt = ask(ctl, "how much did i spend on shoes")
gate("P26 missing expense subject: abstain nonexistent via expenses",
     r.get("status") == "abstain" and r.get("tool") == "expenses"
     and r.get("reason") == "nonexistent", (r.get("tool"), r.get("reason")))

r, txt = ask(ctl, "log an expense for taxi")
gate("P27 missing amount: abstain no_value, nothing written",
     r.get("status") == "abstain" and r.get("reason") == "no_value", txt)

r, txt = ask(ctl, "schedule a meeting with Nina on friday")
gate("P28 missing time: abstain no_value, nothing written",
     r.get("status") == "abstain" and r.get("reason") == "no_value", txt)

r, txt = ask(ctl, "add to my shopping list")
gate("P29 missing subject: abstain no_subject",
     r.get("status") == "abstain" and r.get("reason") == "no_subject",
     (r.get("status"), r.get("reason")))

r, txt = ask(ctl, "what metings do i have")
gate("P30 one slip in 'meetings' still lists meetings",
     r.get("tool") == "meetings" and r.get("status") == "done"
     and count(r) >= 13, "%s rows" % count(r))

# ------------------------------------------------------------- chapter 4
group("chapter 4: math over records")
ctl = session()
r, txt = ask(ctl, "how much did i spend on coffee")
gate("P31 coffee: USD 84.00 across 4",
     re.search(r"(?:The total is|That comes to) \*\*USD 84\.00\*\* "
               r"across 4 matching records", txt), txt)

r, txt = ask(ctl, "how much did i spend on lunch")
gate("P32 lunch: USD 55.00 across 2",
     re.search(r"(?:The total is|(?:All of that )?comes to) "
               r"\*\*USD 55\.00\*\* (?:across|over) 2 matching records",
               txt), txt)

r, txt = ask(ctl, "how much did i spend in total")
gate("P33 total: USD 430.00 across 11 after P5's taxi",
     "The total is **USD 430.00** across 11 matching records" in txt
     and float(r.get("sum") or 0) == 430, txt)

r, txt = ask(ctl, "what meetings do i have")
gate("P34 meetings: 15 rows after P8, P20 and P22",
     r.get("tool") == "meetings" and count(r) == 15,
     "%s rows" % count(r))

r, txt = ask(ctl, "what is my average expense")
gate("P35 average: USD 39.09 across 11 (total USD 430.00)",
     re.search(r"(?:\*\*Average: USD 39\.09\*\* across 11 matching records"
               r"|On average, \*\*USD 39\.09\*\* over 11 matching records)",
               txt)
     and ("total USD 430.00" in txt or "USD 430.00 total" in txt), txt)

r, txt = ask(ctl, "what is 17 plus 26")
gate("P36 calculator: 17 + 26 = 43", "17 + 26 = 43" in txt, txt)
r, txt = ask(ctl, "2^10")
gate("P36 calculator power form: 2 ** 10 = 1024",
     "2 ** 10 = 1024" in txt, txt)

# ------------------------------------------------------------- chapter 5
group("chapter 5: code and honest boundaries")
ctl = session()
r, txt = ask(ctl, "review %s" % SAMPLE)
fs = r.get("findings") or []
gate("P37 review names line 4's mutable default",
     r.get("tool") == "review" and r.get("status") == "done"
     and any(f.get("line") == 4 and f.get("code") == "mutable-default"
             and "greet" in (f.get("message") or "") for f in fs), fs)
# Which lint engines the external server could run is a fact about the
# machine (ruff is installed here, absent there), not about the review. The
# promise is the header, the finding, and the unavailable engines named as
# engines a reader knows - never their internal *_findings names.
_na = re.search(r"Not run \(unavailable\): ([^.\n]+)\.", txt)
_na_names = ({w.strip() for w in _na.group(1).split(",")} if _na else set())
_na_expected = {re.sub(r"_findings?$", "", e).replace("_", "-")
                for e in (r.get("engines_na") or [])}
_na_ok = (_na_names == _na_expected if _na_expected else _na is None)
gate("P37 review renders the header and the not-run engines",
     ("Reviewed %s" % SAMPLE) in txt
     and "greet has a mutable default argument" in txt
     and _na_ok
     and "pyflakes_findings" not in txt,
     (txt, r.get("engines_na")))
r, txt = ask(ctl, "explain this python code: def add(a, b): return a + b")
gate("P38 explain quotes and explains the snippet line by line",
     "def add(a, b)" in txt and "line by line" in txt
     and "defines a function" in txt, txt)
r, txt = ask(ctl, "what is a mutable default argument in python")
gate("P39 concept question abstains on the rebar route",
     r.get("status") == "abstain" and r.get("reason") == "no_tool", txt)

# ------------------------------------------------------------- chapter 7
group("chapter 7: session continuity")
ctl = session()
r, txt = ask(ctl, "schedule a meeting with Nina on friday at 2pm")
rec = r.get("record") or {}
gate("P46 Nina meeting 14:00 lands and is the subject",
     r.get("status") == "done" and rec.get("who") == "Nina"
     and rec.get("time") == "14:00", rec)
r, txt = ask(ctl, "move it to Monday at 9am")
chg = r.get("changes") or {}
gate("P47 'move it' edits the meeting just created",
     r.get("status") == "pending_confirm" and r.get("action") == "edit"
     and chg.get("date") and chg.get("time") == "09:00", (r.get("status"),
                                                         chg))
r, txt = ask(ctl, "confirm")
gate("P48 confirm applies the move",
     r.get("status") == "done" and r.get("action") == "edit", txt)
r, txt = ask(ctl, "add honey to my shopping list")
gate("P49 honey re-added", r.get("status") == "done"
     and r.get("action") == "create", txt)
r, txt = ask(ctl, "mark it as bought")
chg = r.get("changes") or {}
gate("P50 'mark it' edits honey, bought true",
     r.get("status") == "pending_confirm" and chg.get("bought") is True,
     (r.get("status"), chg))
r, txt = ask(ctl, "confirm")
gate("P51 confirm marks honey bought",
     r.get("status") == "done"
     and any(x.get("item") == "honey" and x.get("bought") is True
             for x in (showcase_fixture.stored(DATA).get("shopping") or [])),
     txt)
r, txt = ask(ctl, "i spent 25 dollars on lunch")
gate("P52 lunch 25 created", r.get("status") == "done"
     and r.get("action") == "create", txt)
r, txt = ask(ctl, "change it to 30 dollars")
chg = r.get("changes") or {}
gate("P53 'change it' edits the lunch just created",
     r.get("status") == "pending_confirm"
     and float(chg.get("amount") or 0) == 30,
     (r.get("status"), chg))
r, txt = ask(ctl, "confirm")
gate("P54 confirm applies the amount", r.get("status") == "done", txt)
r, txt = ask(ctl, "remove the honey")
gate("P55 'remove the honey' waits at the gate",
     r.get("status") == "pending_confirm" and r.get("action") == "delete",
     (r.get("status"), r.get("reason"), txt))
r, txt = ask(ctl, "what is on my shopping list")
gate("P56 the intervening question is answered normally",
     r.get("tool") == "shopping" and r.get("status") == "done", txt)
gate("P56 the dropped pending change is reported",
     isinstance(r.get("dropped"), dict), r.get("dropped"))
r, txt = ask(ctl, "confirm")
gate("P57 confirm with nothing pending abstains nothing_pending",
     r.get("status") == "abstain" and r.get("reason") == "nothing_pending",
     (r.get("status"), r.get("reason")))

# ------------------------------------------------------------ chapter 10
group("chapter 10: Python questions from the docs")
if not os.path.isdir(PY_DOCS):
    skip("P70-P73 Python docs", "no folder at %s" % PY_DOCS)
elif not os.path.isfile(ORGAN):
    skip("P70-P73 Python docs", "no rebar-organ binary at %s" % ORGAN)
else:
    os.environ["REBAR_ORGAN_RS_BIN"] = ORGAN
    ctl = session()
    ing = ctl._docs_ingest(PY_DOCS)
    gate("P70 python-docs ingest: done with 20 files",
         ing.get("status") == "done" and int(ing.get("files") or 0) == 20, ing)
    r, txt = ask(ctl, "what is a mutable default argument in python")
    gate("P71 mutable default cites mutable-default-arguments.md",
         r.get("tool") == "docs" and r.get("status") == "done"
         and "mutable-default-arguments.md" in str(r.get("source") or ""),
         (r.get("tool"), r.get("source")))
    r, txt = ask(ctl, "how do i parse json")
    gate("P72 json question cites json.md",
         r.get("tool") == "docs" and r.get("status") == "done"
         and "json.md" in str(r.get("source") or ""), r.get("source"))
    r, txt = ask(ctl, "what does the dataclasses module do")
    gate("P73 dataclasses question cites dataclasses.md",
         r.get("tool") == "docs" and r.get("status") == "done"
         and "dataclasses.md" in str(r.get("source") or ""), r.get("source"))

# ------------------------------------------------------------------- web
group("web")


def searx_up():
    url = os.environ.get("REBAR_SEARX_URL") or "http://localhost:8888"
    try:
        with urllib.request.urlopen(
                "%s/search?%s" % (url.rstrip("/"),
                                  urllib.parse.urlencode({"q": "rebar",
                                                          "format": "json"})),
                timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


WHOLE = "who won the football world cup in 2022"


class _Resp:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, n=-1):
        return b'{"results": []}'


# Offline and deterministic: the explicit phrasing hands the WHOLE query to the
# search URL as a parameter, never spliced into a path ("...world cup" + "in
# 2022" used to be cut and fetched as a URL).
seen = {}


def _fake_open_url(req, timeout=None, allow_address=None):
    seen["url"] = req.full_url
    return _Resp()


# _fetch goes through net_guard.open_url (the one guarded path), so the
# patch has to land there or the real guard stays in place.
_orig_urlopen = web_fetch.net_guard.open_url
web_fetch.net_guard.open_url = _fake_open_url
try:
    web_fetch._fetch(WHOLE)
finally:
    web_fetch.net_guard.open_url = _orig_urlopen
qs = urllib.parse.parse_qs(urllib.parse.urlsplit(seen.get("url") or "").query)
gate("the explicit web query is URL-encoded whole",
     qs.get("q") == [WHOLE], seen.get("url"))

if searx_up():
    ctl = session()
    r, txt = ask(ctl, "search the web for %s" % WHOLE)
    gate("P44/P63 the web prompt is owned by the web tool",
         r.get("tool") == "web", (r.get("tool"), r.get("status")))
    if r.get("status") == "done":
        gate("P44/P63 the lookup keeps the whole query and cites sources",
             r.get("query") == WHOLE and bool(r.get("sources")),
             (r.get("query"), r.get("sources")))
        gate("P44/P63 the answer has a numbered Sources list",
             "**Sources**" in txt and re.search(r"\n1\. ", txt), txt)
    else:
        skip("P44/P63 live web answer",
             "the proxy answered but returned no usable results: %s"
             % str(txt)[:120])
else:
    skip("P44/P62/P63 web lookup", "no SearXNG answering at REBAR_SEARX_URL")
ctl = session()
r, txt = ask(ctl, "where do I live")
gate("P67 a personal question never goes to the web",
     r.get("tool") != "web" and r.get("status") == "abstain"
     and r.get("reason") == "no_record", (r.get("tool"), r.get("reason")))

# ------------------------------------------------------ the script agrees
group("the script agrees with these gates")
if os.path.isfile(DOC):
    with open(DOC, encoding="utf-8") as fh:
        doc_text = fh.read()
    for phrase in DOC_PHRASES:
        gate("script states %r" % phrase, phrase in doc_text,
             "" if phrase in doc_text else "not found in %s" % DOC)
else:
    skip("script expected values", "no script at %s" % DOC)

# ---------------------------------------------------------------- summary
print("\nshowcase script suite: %d passed, %d known drift, %d failed, "
      "%d skipped" % (PASS, KNOWN, FAIL, SKIP))
if FAIL:
    print("scratch kept for inspection: %s" % TMP)
else:
    shutil.rmtree(TMP, ignore_errors=True)
sys.exit(1 if FAIL else 0)
