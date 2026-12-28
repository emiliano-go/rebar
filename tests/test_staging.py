"""A turn's writes over the real engine: held, seen by the turn, dropped on rollback, written last."""
import os
import tempfile

import pytest

from core_py import staging

pytestmark = pytest.mark.skipif(not os.environ.get("REBAR_MCP_HOME"), reason="set REBAR_MCP_HOME")


def make():
    from rebartools.tool_ctl import ToolCtl
    return ToolCtl(user="stage", data=tempfile.mkdtemp(prefix="stage_"))


def fields(title):
    return {"title": title, "date": "2027-01-04", "time": "10:00"}


def titles(ctl):
    return [r["title"] for r in ctl._load("meetings")]


def test_writes_are_held_rolled_back_and_committed():
    from api_big_loop import StagedCtl, Txn
    ctl = make()
    staged = StagedCtl(ctl)
    with staging.staged() as local:
        txn = Txn(ctl, local)
        first = txn.savepoint()
        staged.do_create("meetings", fields("lunch"))
        assert titles(staged) == ["lunch"] and titles(ctl) == []          # only the turn sees it
        assert [(c[0], c[2], c[3]["title"]) for c in txn.changes(first)] == [("meetings", None, "lunch")]
        second = txn.savepoint()
        staged.do_create("meetings", fields("dinner"))
        txn.rollback(second)
        assert titles(staged) == ["lunch"]
        txn.commit()
    assert titles(ctl) == ["lunch"]


def test_a_write_from_elsewhere_stops_the_commit():
    from api_big_loop import StagedCtl, Txn
    ctl = make()
    with staging.staged() as local:
        txn = Txn(ctl, local)
        StagedCtl(ctl).do_create("meetings", fields("mine"))
        ctl.do_create("meetings", fields("theirs"))                       # not staged
        with pytest.raises(Exception, match="ChangedUnderneath"):
            txn.commit()
    assert titles(ctl) == ["theirs"]


def test_background_work_starts_only_when_the_turn_is_kept():
    from core_py import staging

    ran = []
    staging.on_commit("now", None, lambda: ran.append("now"))
    with staging.staged() as stage:
        staging.on_commit("kept", None, lambda: ran.append("kept"))
        point = stage.savepoint()
        staging.on_commit("undone", None, lambda: ran.append("undone"))
        stage.rollback(point)
        assert ran == ["now"]
        stage.commit_other()
    assert ran == ["now", "kept"]
