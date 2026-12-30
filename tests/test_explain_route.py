"""The explanation lane's contract, and its wiring into the engine.

The lane is a last resort, so most of these gates are about what it must
NOT do: it may not claim an ordinary turn, may not answer over a policy
refusal, may not treat a person's records as an open-internet topic, and may
not produce an answer whose every line is not quoted from evidence. The
end-to-end gate runs the real in-process engine on a pasted trace and reads
the answer back, because the failure this wiring fixes was a trace being
claimed by the referent offer before any explainer saw it.
"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
TOOL_SYSTEM = os.path.join(ROOT, "tool_system")
if TOOL_SYSTEM not in sys.path:
    sys.path.insert(0, TOOL_SYSTEM)

from core_py import explain_route as R  # noqa: E402


class FakeCtl:
    """Only what the lane reads from a controller."""

    def __init__(self, root, personal=False):
        self._root = str(root)
        self._personal = personal

    def _archive_root(self):
        return self._root

    def _surface(self, name):
        return {"level": "local"}

    def _personal_ask(self, text):
        return self._personal


TRACE = (
    "what went wrong here?\n\n"
    "Traceback (most recent call last):\n"
    '  File "/srv/app/main.py", line 42, in <module>\n'
    "    total = add(items[0], items[1])\n"
    '  File "/srv/app/demo.py", line 16, in add\n'
    "    return a + b\n"
    "TypeError: unsupported operand type(s) for +: 'int' and 'str'\n")


def test_workspace_root_is_the_named_files_tree(tmp_path):
    code = tmp_path / "workspace" / "code"
    code.mkdir(parents=True)
    target = code / "demo.py"
    target.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    got = R.workspace_root("what does add do in %s" % target, archive_root="/nope")
    assert got == str(code)


def test_workspace_root_falls_back_to_the_archive(tmp_path):
    assert R.workspace_root("no path here", archive_root=str(tmp_path)) == str(tmp_path)


def test_a_real_trace_is_recognised():
    assert R.looks_like_error(TRACE)
    assert R.looks_like_error("Program received signal SIGSEGV, Segmentation fault.\n"
                              "#0  0x7f in widget_parse (buf=0x0) at parser.c:87")


def test_an_ordinary_turn_is_not_a_trace():
    assert not R.looks_like_error("schedule a meeting with Ana tomorrow")
    assert not R.looks_like_error("what is my meeting tomorrow")


def test_error_turn_answers_a_trace(tmp_path):
    out = R.error_turn(FakeCtl(tmp_path), TRACE)
    assert out is not None
    assert out["status"] == "done" and out["tool"] == "explain"
    assert out["action"] == "error"
    assert "TypeError" in out["value"]


def test_error_turn_leaves_ordinary_text_alone(tmp_path):
    assert R.error_turn(FakeCtl(tmp_path), "add milk to my shopping list") is None


def test_code_turn_answers_a_named_file(tmp_path):
    target = tmp_path / "demo.py"
    target.write_text('def add(a, b):\n    """Sum."""\n    return a + b\n',
                      encoding="utf-8")
    out = R.code_turn(FakeCtl(tmp_path), "what does add do in %s" % target)
    assert out is not None and out["action"] == "code"
    assert "def add(a, b):" in out["value"]


def test_code_turn_ignores_a_concept(tmp_path):
    assert R.code_turn(FakeCtl(tmp_path),
                       "explain what a race condition is") is None


def test_rescue_answers_a_dead_end_code_abstention(tmp_path):
    target = tmp_path / "demo.py"
    target.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    refused = {"status": "abstain", "reason": "no_tool"}
    out = R.rescue(FakeCtl(tmp_path), "explain %s" % target, refused)
    assert out is not refused and out["status"] == "done"
    assert out["tool"] == "explain"


def test_rescue_keeps_a_policy_refusal(tmp_path):
    refused = {"status": "abstain", "reason": "access_denied"}
    assert R.rescue(FakeCtl(tmp_path), "explain /etc/passwd", refused) is refused


def test_rescue_keeps_a_record_question(tmp_path):
    refused = {"status": "abstain", "reason": "no_tool"}
    assert R.rescue(FakeCtl(tmp_path), "what is my meeting tomorrow",
                    refused) is refused


def test_rescue_keeps_a_personal_abstention(tmp_path):
    target = tmp_path / "demo.py"
    target.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    refused = {"status": "abstain", "reason": "no_tool"}
    ctl = FakeCtl(tmp_path, personal=True)
    assert R.rescue(ctl, "explain %s" % target, refused) is refused


def test_rescue_keeps_a_real_answer(tmp_path):
    done = {"status": "done", "value": "already answered"}
    assert R.rescue(FakeCtl(tmp_path), "explain x", done) is done


def test_the_card_quotes_its_evidence(tmp_path):
    """Every rendered line of the card is a slice of a source or a locator."""
    target = tmp_path / "demo.py"
    target.write_text('def add(a, b):\n    """Sum."""\n    return a + b\n',
                      encoding="utf-8")
    out = R.code_turn(FakeCtl(tmp_path), "what does add do in %s" % target)
    card = out["value"]
    assert "def add(a, b):" in card
    assert "Sum." in card
    # nothing the file does not contain is stated as code
    assert "def multiply" not in card


def test_the_engine_answers_a_pasted_trace(tmp_path):
    """The real in-process engine: a trace reaches the explainer, not an offer.

    Run in a subprocess: importing the engine loads the tool modules, and a
    later ownership gate in this same process would see them and fail.
    """
    import json
    import subprocess
    script = (
        "import json, os, sys, tempfile\n"
        "sys.path.insert(0, os.path.join(os.getcwd(), 'tool_system'))\n"
        "from engine_inproc import ToolCtl\n"
        "ctl = ToolCtl(user='explain_test', data=tempfile.mkdtemp())\n"
        "out = ctl.turn(%r, session_id='explain-integration')\n"
        "print(json.dumps({'tool': out.get('tool'), 'status': out.get('status'),\n"
        "                  'value': (out.get('value') or '')[:400]}))\n"
        % TRACE)
    env = dict(os.environ)
    env.setdefault("REBAR_TOTEM", "0")
    proc = subprocess.run([sys.executable, "-c", script], cwd=ROOT,
                          capture_output=True, text=True, timeout=180, env=env)
    if "fastpath" in (proc.stderr or ""):
        pytest.skip("core-rs fastpath library not built here")
    assert proc.returncode == 0, proc.stderr[-800:]
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["tool"] == "explain", out
    assert out["status"] == "done", out
    assert "TypeError" in out["value"], out


class DocsCtl(FakeCtl):
    """A controller whose archive holds an ingested file (the docs lane)."""

    def __init__(self, root, docs_value):
        super().__init__(root)
        self._docs_value = docs_value

    def _docs_answer(self, text, **kwargs):
        return {"status": "done", "tool": "docs", "value": self._docs_value,
                "source": "graph.env"}


def test_rescue_does_not_quote_an_archive_file_for_a_missing_path(tmp_path):
    """A read of a missing file must never return another file's content.

    Regression: the docs-concept branch answered "read <missing path>" with
    the previously ingested graph.env, whose settings were then shown.
    """
    (tmp_path / "graph.env").write_text("REBAR_API_PORT=8831\n", encoding="utf-8")
    missing = tmp_path / "does_not_exist.txt"
    refused = {"status": "abstain", "reason": "nonexistent"}
    ctl = DocsCtl(tmp_path, "REBAR_API_PORT=8831")
    out = R.rescue(ctl, "read %s" % missing, refused)
    assert out is not refused and out["status"] == "done"
    assert "REBAR_API_PORT" not in out["value"]
    assert "not found" in out["value"].lower()
    assert str(missing) in out["value"]


def test_rescue_reports_a_missing_path_without_web_lookup(tmp_path, monkeypatch):
    from organ import explain_card, explain_web

    def no_web(*args, **kwargs):
        raise AssertionError("a missing local file must not reach the web lookup")

    monkeypatch.setattr(explain_card, "_web_rows", no_web)
    monkeypatch.setattr(explain_web, "_web_rows", no_web, raising=False)
    missing = tmp_path / "gone.cfg"
    refused = {"status": "abstain", "reason": "nonexistent"}
    out = R.rescue(FakeCtl(tmp_path), "explain %s" % missing, refused)
    assert out["status"] == "done" and "not found" in out["value"].lower()
