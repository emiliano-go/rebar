#!/usr/bin/env python3
"""Showcase code suite: review, code explanation, Python concepts, plan steps.

Pins the failures seen in the 17/12/26 showcase, each with the answer a
person should have got:

  1. `review <file>` renders a reviewed header, the finding, and a "not run"
     line that names the missing engine in words (`pyflakes`, not
     `pyflakes_findings`) - never a bare "Presented <path>".
  2. `explain this python code: ...` explains the snippet line by line, and
     an already-fenced snippet is not fenced a second time.
  3. a Python concept question with no archive refuses honestly; once
     /home/eclipse/Documents/showcase/python-docs is ingested it answers
     FROM those documents with a citation, and a concept they do not cover
     still refuses. There is no hardcoded concept bank: the same path
     answers an arbitrary concept the documents define.
  4. code-generation steps in a plan (`show a Python example of ...`,
     `put the code in a fenced block ...`) complete instead of being
     repaired as unmatched record-tool operations.
  5. a plain inline-code explanation never reaches the harness tools (the
     30 s `wait_agent` hang), while a real harness request still does.

Hermetic: its own REBAR_DATA_DIR under TMPDIR, REBAR_TOTEM=0, and a
sample.py written by the suite itself. Document-archive gates are skipped
(not failed) when the rust organ binary is not available.

Run: .venv/bin/python tool_system/showcase_code_test.py
Exit 0 = all gates pass.
"""
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"          # hermetic: no totem writes here
TMP = tempfile.mkdtemp(prefix="rebar-showcase-code-",
                      dir=os.environ.get("TMPDIR") or "/var/tmp")
os.environ["REBAR_DATA_ROOT"] = TMP      # NEVER the real tool_data

import rebar_api  # noqa: E402
import rebartools.tool_ctl as tool_ctl  # noqa: E402

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:200]))
    if not cond:
        fails += 1


def ask(ctl, text):
    return rebar_api.render(ctl.handle(text))


ctl = tool_ctl.ToolCtl(user="showcase-code", data=TMP)

# ---------------------------------------------------------------- fixtures
SAMPLE = os.path.join(TMP, "sample.py")
with open(SAMPLE, "w", encoding="utf-8") as fh:
    fh.write("import os\n"
             "\n"
             "\n"
             "def greet(names=[]):\n"
             "    print(\"hello\", names)\n"
             "    return os.getcwd()\n")

# ------------------------------------------------- 1. review
r = ctl.handle("review %s" % SAMPLE)
gate("review reaches the review tool",
     r.get("tool") == "review" and r.get("status") == "done",
     "%s/%s" % (r.get("tool"), r.get("status")))
fs = r.get("findings") or []
gate("review names the deliberate mutable default",
     any(f.get("line") == 4 and f.get("code") == "mutable-default"
         and "greet" in f.get("message", "") for f in fs), fs)
text = rebar_api.render(r)
gate("review renders a reviewed header", "Reviewed %s" % SAMPLE in text,
     text)
gate("review renders the finding", "greet has a mutable default argument"
     in text, text)
gate("review never renders a bare presentation", "Presented" not in text,
     text)

# the engine label is a word a reader knows, and the count agrees with itself
SYNTH = {"status": "done", "tool": "review", "action": "review",
         "file": "/x/sample.py", "lines": 6, "ext": ".py", "mode": "lint",
         "findings": [{"engine": "structure", "file": "sample.py",
                       "line": 4, "code": "mutable-default",
                       "message": "greet has a mutable default argument"}],
         "total_findings": 1, "counts": {"structure": 1},
         "engines_na": ["pyflakes_findings", "ruff_findings"], "clean": False}
synth = rebar_api.render(SYNTH)
gate("review names the missing engine in words",
     "Not run (unavailable): pyflakes, ruff." in synth, synth)
gate("review says one finding, not one findings",
     "1 finding." in synth, synth)

# The external rebar-code server writes its own Markdown head and names its
# unavailable engines as internal functions. The integrated renderer keeps
# that Markdown but must word it like a rebar review: the path after
# "Reviewed", and the engine a reader knows.
EXT = {"status": "done", "tool": "review", "action": "review",
       "file": "/x/sample.py", "lines": 6, "ext": ".py", "mode": "lint",
       "findings": [{"engine": "structure", "file": "sample.py", "line": 4,
                     "code": "mutable-default",
                     "message": "greet has a mutable default argument"}],
       "total_findings": 1, "counts": {"structure": 1},
       "engines_na": ["pyflakes_findings"], "clean": False,
       "answer_source": "rebar-code",
       "markdown": ("`/x/sample.py`: 6 lines, lint mode, 1 finding.\n\n"
                    "| line | engine | code | message |\n"
                    "| --- | --- | --- | --- |\n"
                    "| 4 | structure | mutable-default | greet has a mutable "
                    "default argument |\n\n"
                    "Not available on this machine: `pyflakes_findings`.\n")}
ext = rebar_api.render(EXT)
gate("external review markdown keeps a reviewed header",
     "Reviewed /x/sample.py" in ext, ext)
gate("external review markdown keeps its own body",
     "| line | engine |" in ext, ext)
gate("external review names the missing engine in words",
     "Not run (unavailable): pyflakes." in ext, ext)

# ------------------------------------------------- 2. explain inline code
text = ask(ctl, "explain this python code: def add(a, b): return a + b")
gate("explain this python code answers", "def add(a, b)" in text, text)
gate("explain this python code explains, not just echoes",
     "line by line" in text and "defines a function" in text, text)
gate("explain this python code keeps the snippet whole",
     "code: def add" not in text, text)
text = ask(ctl, "explain this code:\n```python\ndef add(a, b):\n"
                "    return a + b\n```")
gate("a fenced snippet is not fenced twice", text.count("```python") == 1,
     text)

# ------------------------------- 3. Python concept: no bank, honest refusal
r = ctl.handle("what is a mutable default argument in python")
gate("a concept question with no archive abstains",
     r.get("status") == "abstain", r)
text = rebar_api.render(r)
gate("a concept question with no archive recites no bank",
     "shared object" not in text and "def greet(names=[])" not in text, text)

# A concept whose name is also a record keyword ("list" is shopping's) is
# still a knowledge question: the record tool found nothing, so it must not
# own the turn or answer it as a missing record.
r = ctl.handle("what is a list comprehension in python")
gate("a concept with a record-like noun does not reach a record tool",
     r.get("tool") != "shopping" and r.get("status") == "abstain", r)
gate("a concept with a record-like noun abstains in definition shape",
     "documents say" in (r.get("detail") or ""), r)

# ------------------------------- 4. Python concept: answers from the archive
_ORGAN = os.environ.get("REBAR_ORGAN_RS_BIN") or os.path.join(
    ROOT, "organ-rs", "target", "release", "rebar-organ")
if os.path.exists(_ORGAN):
    os.environ["REBAR_ORGAN_RS_BIN"] = _ORGAN
    PYTHON_DOCS = "/home/eclipse/Documents/showcase/python-docs"
    ing = ctl._docs_ingest(PYTHON_DOCS)
    gate("the Python documents ingest",
         ing.get("status") == "done" and ing.get("files", 0) > 0, ing)
    if ing.get("status") == "done":
        text = ask(ctl, "what is a mutable default argument in python")
        gate("a concept answers from the ingested document",
             "function parameter" in text, text)
        gate("a concept cites the document it came from",
             "mutable-default-arguments.md" in text, text)
        gate("a concept is not a fixed bank entry",
             "**Mutable default argument** (Python)" not in text, text)
        text = ask(ctl, "what is pathlib in python")
        gate("a concept outside the old five answers from its own doc",
             "pathlib.md" in text, text)
        r = ctl.handle("what is a zorblax in python")
        text = rebar_api.render(r)
        gate("an unknown concept refuses", r.get("status") == "abstain", r)
        gate("an unknown concept has no canned entry",
             "Zorblax" not in text and "shared object" not in text, text)
        import importlib.util
        try:
            _bank = importlib.util.find_spec("tools.py_notes")
        except ModuleNotFoundError:
            _bank = None    # no `tools` package here at all: even less a bank
        gate("the concept bank module is gone", _bank is None)
        text = ask(ctl, "show a Python example of a mutable default argument")
        gate("a code example is lifted from the archive",
             "```python" in text and "From " in text and ".md" in text,
             text)
        gate("a code example is not a fixed template",
             "Here's a Python example" not in text, text)
else:
    print("SKIP document gates: no rebar-organ binary "
          "(build organ-rs or set REBAR_ORGAN_RS_BIN)")

# ------------------------------------------------- 5. code steps in a plan
text = ask(ctl, "show a Python example of a mutable default argument")
gate("a code example answers with code", "```python" in text, text)
r = ctl.handle("schedule a meeting with Nina on friday at 2pm then show a "
               "Python example of a mutable default argument")
gate("a code step does not repair the plan",
     r.get("action") == "complete", r.get("question") or r.get("plan"))
gate("the code step's answer is not swallowed",
     "From " in rebar_api.render(r), rebar_api.render(r))
r = ctl.handle("Show a Python example of a mutable default argument. "
               "Put the code in a fenced block tagged python")
gate("a fenced-block follow-up step completes",
     r.get("action") == "complete"
     and all("- done" in s for s in r.get("plan") or []),
     r.get("question") or r.get("plan"))

# ------------------------------------------------- 6. harness tool shortlist
import api_mcp_turn as amt  # noqa: E402
import mcp_client as mc  # noqa: E402

_SAVED = (amt.MCP_TOOLS, mc.turn)
_WAIT_CALL = {"content": "", "tool_calls": [{
    "id": "c1", "type": "function",
    "function": {"name": "wait_agent", "arguments": "{}"}}],
    "trace": "Offered 15 harness tools; wait_agent won the shortlist and "
             "every argument came from your words."}
_called = []


class _FakeCtl:
    data = TMP

    def route(self, text):
        return None

    def _settings_load(self):
        return {}


def _fake_turn(controller, text, tools, messages, **kw):
    _called.append(text)
    return dict(_WAIT_CALL)


try:
    amt.MCP_TOOLS = True
    mc.turn = _fake_turn
    TOOLS = [{"type": "function", "function": {
        "name": "wait_agent",
        "description": "Wait for the next teammate change."}}]
    for prompt in ("explain this python code: def add(a, b): return a + b",
                   "explain this code:\n```python\nx = 1\n```",
                   "review %s" % SAMPLE):
        _called.clear()
        got = amt._mcp_turn(_FakeCtl(), prompt, TOOLS,
                            [{"role": "user", "content": prompt}])
        gate("no harness tool for %r" % prompt[:40],
             got is None and not _called, (got, _called))
    _called.clear()
    got = amt._mcp_turn(_FakeCtl(), "wait for my teammate to finish", TOOLS,
                        [{"role": "user", "content":
                          "wait for my teammate to finish"}])
    gate("a real harness request still reaches the harness",
         got is not None and bool(got.get("tool_calls")) and _called,
         (got, _called))
finally:
    amt.MCP_TOOLS, mc.turn = _SAVED

shutil.rmtree(TMP, ignore_errors=True)
print("%d gate(s) failed" % fails)
sys.exit(1 if fails else 0)
