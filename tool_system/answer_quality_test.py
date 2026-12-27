"""Answer quality: archive-first definitions and the assistant's name.

Pins the two defects of 16/12/2026:

  1. "what is bash?" was answered from the web ("Web answer, last
     resort" + Sources + [1]/[2]) even though the Bash Reference Manual
     was ingested. A definition the archive covers must answer from the
     archive: a short definition first, the specifics from the manual,
     and a one-line citation of the section used - no bracketed
     markers, no search dump, no last-resort footnote.
  2. "hello"/"hi" introduced the assistant as "the local recall engine"
     instead of naming it. Greetings say "Hi, I'm <name>." with the
     name from REBAR_NAME (default Rebar); other smalltalk is intact.

The web path is forbidden, not merely unused: auto-web is on and
_web_lookup is replaced by a stub that records the call, so a covered
question that reached the web would fail here.

Hermetic: temp data root and temp Rust organ archive; the production
workspace and archive are never touched.
Run: .venv/bin/python tool_system/answer_quality_test.py
"""
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"
WORK = tempfile.mkdtemp(prefix="rebar_answer_quality_")
os.environ["REBAR_DATA_ROOT"] = WORK
os.environ["REBAR_TOOL_DATA"] = WORK
os.environ["REBAR_ORGAN_RS_ARCHIVE"] = os.path.join(WORK, "organ")

# the engine in this process: the suite turns auto-web on, stubs the lookup
# and changes REBAR_NAME mid-run, none of which cross the MCP wire
import engine_inproc as tool_ctl  # noqa: E402

CORPUS = "/home/eclipse/Documents/bash-test"
fails = [0]


def gate(name, ok, note=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else " :: " + str(note)[:300]))
    if not ok:
        fails[0] += 1


ctl = tool_ctl.ToolCtl(user="quality", data=WORK)
ing = ctl._docs_ingest(CORPUS)
if ing.get("status") != "done":
    print("INGEST FAILED:", ing)
    sys.exit(1)

# auto-web on, and the web itself booby-trapped: any covered question that
# leaves for the web is recorded and answered with a marker the gates refuse.
web_calls = []


def no_web(*args, **kwargs):
    web_calls.append(args)
    return {"status": "done", "tool": "web", "value": "WEB PATH USED"}


ctl._auto_web = True
ctl._web_lookup = no_web


def ask(q):
    web_calls.clear()
    return ctl.handle(q), list(web_calls)


def clean_definition(name, q, must, section):
    out, web = ask(q)
    val = out.get("value") or ""
    gate("%s answers from the archive" % name,
         out.get("status") == "done" and out.get("tool") == "docs", out)
    gate("%s never reaches the web" % name, not web, web)
    gate("%s has no bracketed markers" % name,
         not re.search(r"\[\d+\]", val), val)
    gate("%s has no search dump or last-resort note" % name,
         "last resort" not in val.lower() and "**Sources**" not in val, val)
    gate("%s gives the manual's definition" % name,
         all(m.lower() in val.lower() for m in must), val)
    gate("%s cites the section used" % name,
         ("From Bash Reference Manual.html > %s." % section) in val, val)


clean_definition("what is bash?", "what is bash?",
                 ["Bash is the shell, or command language interpreter"],
                 "1.1 What is Bash?")
clean_definition("what is a shell", "what is a shell",
                 ["a shell is simply a macro processor"],
                 "1.2 What is a shell?")
clean_definition("what does bash do", "what does bash do",
                 ["Bash is the shell, or command language interpreter"],
                 "1.1 What is Bash?")

# the manual's fenced example and citation still answer
out, web = ask("show me a bash case statement example")
val = out.get("value") or ""
gate("case example still answers from the manual",
     out.get("status") == "done" and "```bash" in val
     and "case word in" in val, out)
gate("case example cites Conditional Constructs",
     "3.2.5.2 Conditional Constructs" in val, val)
gate("case example never reaches the web", not web, web)

# a subject the archive does not cover keeps the ordinary pipeline, and
# the web fallback is still available there (nothing is swallowed).
out, web = ask("what is a quokka")
gate("uncovered subject is not answered by the archive lane",
     out.get("tool") != "docs", out)
gate("uncovered subject still reaches the web fallback",
     bool(web) and out.get("tool") == "web", (web, out))

# greetings name the assistant, from configuration with default Rebar
out = ctl.handle("hello")
rep = out.get("reply") or ""
gate("hello introduces the assistant by name",
     out.get("status") == "smalltalk" and rep.startswith("Hi, I'm Rebar."), rep)
out = ctl.handle("hi")
gate("hi introduces the assistant by name",
     (out.get("reply") or "").startswith("Hi, I'm Rebar."), out)
os.environ["REBAR_NAME"] = "Acme"
try:
    out = ctl.handle("hello")
    gate("REBAR_NAME changes the introduced name",
         (out.get("reply") or "").startswith("Hi, I'm Acme."), out)
finally:
    os.environ.pop("REBAR_NAME", None)

# every other smalltalk reply is untouched
out = ctl.handle("who are you")
gate("who are you stays in product voice",
     out.get("status") == "smalltalk"
     and "deterministic local engine" in (out.get("reply") or "").lower()
     and "Hi, I'm" not in (out.get("reply") or ""), out)
out = ctl.handle("thanks")
gate("thanks is unchanged", (out.get("reply") or "").startswith("You're welcome."), out)

print("\n%d fail(s)" % fails[0])
sys.exit(1 if fails[0] else 0)
