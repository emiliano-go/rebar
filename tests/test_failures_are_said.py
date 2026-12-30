"""Our own failures are said, never swallowed.

A broken job store, a lock file that cannot be opened, an unreadable learned-repairs file and a
broken registry each used to be answered with an empty or free result. Each test below builds the
failure with fakes and a temporary folder, and asserts the error reaches the caller.
"""
import json
import os
import sys
from types import SimpleNamespace

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "tool_system")):
    if p not in sys.path:
        sys.path.insert(0, p)

import proactive_jobs as pj  # noqa: E402
from _proactive import api  # noqa: E402
from _proactive import storage  # noqa: E402
import api_runtime  # noqa: E402
import api_views  # noqa: E402
from core_py import registry_api  # noqa: E402


class BrokenStore:
    """A job store whose every call fails the way a damaged database does."""

    def __init__(self, *_a, **_k):
        pass

    def _boom(self, *_a, **_k):
        raise pj.JobStoreError("job store is damaged")

    decide_subject = cancel = claim = complete = fail = enqueue = _boom
    ensure_approval = mark_applied = recover_expired = pending_apply = _boom
    claim_outbox = recover_outbox = outbox_done = outbox_fail = _boom


@pytest.fixture
def ctl(tmp_path):
    task = {"id": "t1", "name": "daily", "version": 1, "enabled": True,
            "requires_approval": False, "approved": False, "fingerprints": {}}
    path = os.path.join(str(tmp_path), storage.TASKS_NAME)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"tasks": [task]}, fh)
    return SimpleNamespace(data=str(tmp_path), user="default",
                           _settings_load=lambda: {})


@pytest.fixture
def broken_jobs(monkeypatch):
    engine = BrokenStore()
    monkeypatch.setattr(api, "_jobs", lambda _ctl: engine)
    return engine


def test_broken_job_store_on_approve_is_raised(ctl, broken_jobs):
    with pytest.raises(pj.JobStoreError):
        api.approve_task(ctl, "t1", True)


def test_broken_job_store_on_cancel_is_raised(ctl, broken_jobs):
    with pytest.raises(pj.JobStoreError):
        api.set_task_enabled(ctl, "t1", False)


def test_broken_job_store_on_claim_is_raised(ctl, monkeypatch):
    class Engine(BrokenStore):
        def enqueue(self, *_a, **_k):
            return {"job": {"id": "j1", "state": pj.PENDING}}

        def recover_expired(self, *_a, **_k):
            return None

        def pending_apply(self, *_a, **_k):
            return []

    monkeypatch.setattr(api, "_jobs", lambda _ctl: Engine())
    with pytest.raises(pj.JobStoreError):
        api.run_task_now(ctl, "t1")


def test_broken_job_store_on_completion_is_raised(ctl, monkeypatch):
    class Engine(BrokenStore):
        def enqueue(self, *_a, **_k):
            return {"job": {"id": "j1", "state": pj.PENDING}}

        def claim(self, *_a, **_k):
            return [{"id": "j1", "lease_token": "tok", "fence": 1}]

        def recover_expired(self, *_a, **_k):
            return None

        def pending_apply(self, *_a, **_k):
            return []

    monkeypatch.setattr(api, "_jobs", lambda _ctl: Engine())
    monkeypatch.setattr(api, "_safe_run_task_recipe",
                        lambda *a, **k: {"status": "done"})
    with pytest.raises(pj.JobStoreError):
        api.run_task_now(ctl, "t1")


def test_lock_file_that_cannot_be_opened_is_not_free(tmp_path):
    # a path that exists but cannot be opened for writing: the user is held, not free
    locked = tmp_path / "user.lock"
    locked.mkdir()
    assert api_runtime._lock_free(str(locked)) is False


def test_a_refusal_by_the_engine_is_raised(tmp_path):
    (tmp_path / "learned_repairs.json").write_text("{}")        # reading the file instead would hide it

    class Refusing:
        data = str(tmp_path)

        def learned_repairs(self):
            raise RuntimeError("tool server refused the call")

    with pytest.raises(RuntimeError):
        api_views._learned_repair_rows(Refusing())


def test_broken_registry_is_raised(tmp_path, monkeypatch):
    broken = tmp_path / "registry.json"
    broken.write_text("{not json")
    monkeypatch.setattr(registry_api._shared, "REG", str(broken))
    mixin = registry_api.RegistryApiMixin.__new__(registry_api.RegistryApiMixin)
    mixin._injected = False
    with pytest.raises(ValueError):
        mixin._reload_registry()


def test_a_turn_that_got_nowhere_is_not_done(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(os.environ["REBAR_MCP_HOME"])
    from rebar_mcp_server.engine_tool_ctl import ToolCtl
    import api_big_loop
    monkeypatch.setattr(api_big_loop, "_unsourced", lambda text, changes, move: "nothing accounts for it" if "milk" in text else "")
    reply = ToolCtl(user="u", data=str(tmp_path)).turn("add milk to my shopping list")
    assert reply["status"] == "failed", reply


def test_one_broken_task_fails_alone(tmp_path, monkeypatch):
    import datetime
    from core_py import loud
    from rebartools import tool_ctl
    import proactive as pa
    ctl = tool_ctl.ToolCtl(user="u", data=str(tmp_path))
    ctl._settings_save({"rebar_proactive_mode": "act"})
    bad, good = [pa.save_task(ctl, {"name": n, "recipe": {"kind": "brief"},
                                    "trigger": {"type": "time", "schedule": {"every": "day", "at": "09:00"}}}) for n in ("bad", "good")]
    noted = []
    monkeypatch.setattr(loud.observe, "record", lambda name, what, **_: noted.append(what["error"]))

    def run(_ctl, task, _now):
        if task["id"] == bad["id"]:
            raise RuntimeError("boom")
        return {"status": "done"}
    monkeypatch.setattr(pa, "_run_task_recipe", run)
    got = pa.tick(ctl, now=datetime.datetime(2026, 12, 14, 10, 0, tzinfo=datetime.timezone.utc))
    said = {a["id"]: a["status"] for a in got["actions"]}
    assert said == {bad["id"]: "failed", good["id"]: "done"} and "RuntimeError" in noted
