"""A refusal by the access policy ends the turn, however the engine words it; no organ has an off switch."""
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

import api_big_loop
from core_py.rebar_access import AccessDenied
from organ.graph import big_loop as B

ROOT = Path(__file__).resolve().parents[1]


def test_no_other_organ_is_asked_after_a_denial():
    asked = []
    denied = B.Obs("missing", "not allowed", data={"result": {"status": "abstain", "reason": "access_denied", "tool": "kites", "action": "delete"}})
    moves = [B.Move("records", lambda p, s: denied), B.Move("web", lambda p, s: asked.append(p) or B.Obs("done", "found one"))]
    with pytest.raises(AccessDenied) as caught:
        B.run("delete the kite", moves, check=lambda obs: api_big_loop._check(SimpleNamespace(), obs))
    assert not asked and (caught.value.tool, caught.value.action) == ("kites", "delete")


def test_no_organ_can_be_switched_off():
    files = [*(ROOT / "tool_system").glob("api_*.py"), *(ROOT / "tool_system/loop_moves").glob("*.py")]
    read = {n for p in files for n in re.findall(r'environ\.get\("(REBAR_(?:GRAPH|INPUT)_\w+)"', p.read_text())}
    assert read <= {"REBAR_GRAPH_TRACE_DIR", "REBAR_INPUT_SHADOW"}


def test_the_input_head_finds_the_tools_without_being_told_where():
    import api_input_shadow
    from core_py.paths import BUNDLED

    assert Path(BUNDLED).is_file() and Path(api_input_shadow.REGISTRY).is_file()


def test_a_request_that_is_declined_is_not_reported_as_done():
    from loop_moves import conversation

    move = conversation.moves(SimpleNamespace())["decline"]
    said = move.run("fly me to the moon", SimpleNamespace(sure=1.0))
    assert said.status == "done" and said.data["result"]["status"] == "abstain"
