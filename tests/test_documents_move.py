import os

import pytest

import api_big_loop


class Ctl:
    def _strip_polite_wrapper(self, text):
        return text

    def __init__(self, answer):
        self.answer, self.asked = answer, []

    def documents_find(self, text, among=()):
        return {"files": [], "sure": False}

    def documents_answer(self, q, judged=(), kept=(), tables=()):
        self.asked.append(q)
        return {"answer": self.answer, "judged": [], "new": 0, "kept": [], "status": None, "why": None}


def move(ctl, text):
    req = {"messages": [{"role": "user", "content": text}]}
    moves = api_big_loop.moves(req, ctl, "u", None)
    names = [m.name for m in moves]
    assert "engine" not in names
    return moves[names.index("documents")].run(text, None)


def test_a_command_is_not_a_document_question():
    ctl = Ctl({"status": "done"})
    assert move(ctl, "ingest /tmp/docs") is None
    assert ctl.asked == []


def test_no_grounded_answer_passes_on():
    assert move(Ctl(None), "How heavy is the Blue Heron?") is None


def test_a_grounded_answer_is_the_observation():
    got = move(Ctl({"tool": "docs", "action": "query", "status": "done", "value": "It displaces 4,200 tonnes.",
                    "source": "heron.txt"}), "How heavy is the Blue Heron?")
    assert got.status == "done" and "4,200" in got.text


@pytest.mark.skipif(not os.environ.get("REBAR_MCP_HOME"), reason="set REBAR_MCP_HOME")
def test_the_real_engine_offers_the_method():
    """No documents loaded: the engine must answer the call, with nothing."""
    import tempfile

    from rebartools.tool_ctl import ToolCtl
    ctl = ToolCtl(user="docsmove", data=tempfile.mkdtemp(prefix="docs_"))
    assert ctl.documents_answer("How heavy is the Blue Heron?")["answer"] is None


@pytest.mark.skipif(not os.environ.get("REBAR_MCP_HOME"), reason="set REBAR_MCP_HOME")
def test_the_engines_jobs_run_as_lanes_over_the_real_engine():
    import tempfile

    from rebartools.tool_ctl import ToolCtl
    ctl = ToolCtl(user="lanes", data=tempfile.mkdtemp(prefix="lanes_"))
    for name in ("shell", "code", "claim", "evidence", "explain"):
        assert ctl.loop_lane(name, "tell me a story about a lighthouse") is None, name
    assert ctl.loop_lane("shell", "which python is on the PATH?")["status"] == "done"
