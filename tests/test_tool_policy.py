"""A policy crosses the MCP proxy as data; what cannot cross is refused.

The proxy in rebartools/tool_ctl.py talks to the rebar-mcp server over JSON.
A policy object is not JSON, so it either describes itself (to_spec) or the
server must be able to load it from the environment - silently dropping it
would run the turn open while the caller believes it is guarded.
"""
import os
import sys
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tool_system"))

from core_py import rebar_access  # noqa: E402


def _mcp_home():
    env = os.environ.get("REBAR_MCP_HOME")
    if env and os.path.isdir(env):
        return env
    sibling = os.path.join(os.path.dirname(ROOT), "rebar-mcp")
    return sibling if os.path.isdir(sibling) else None


pytestmark = pytest.mark.skipif(_mcp_home() is None,
                                reason="rebar-mcp not available "
                                       "(set REBAR_MCP_HOME)")


def _ctl(policy=None, **kw):
    os.environ.setdefault("REBAR_MCP_HOME", _mcp_home())
    os.environ["REBAR_TOTEM"] = "0"
    from rebartools.tool_ctl import ToolCtl
    return ToolCtl(user="alice", data=tempfile.mkdtemp(prefix="policy_",
                                                      dir="/var/tmp"),
                   policy=policy, **kw)


def test_spec_is_enforced_over_mcp():
    ctl = _ctl({"rules": {"alice": {"deny": ["shopping:create"]}}})
    r = ctl.handle("add milk to my shopping list")
    assert r.get("status") == "abstain" and r.get("reason") == "access_denied", r
    assert ctl.handle("what is on my shopping list").get("status") == "done"


def test_policy_object_crosses_via_to_spec():
    ctl = _ctl(rebar_access.RulePolicy(
        {"alice": {"deny": ["shopping:create"]}}))
    r = ctl.handle("add milk to my shopping list")
    assert r.get("status") == "abstain" and r.get("reason") == "access_denied", r


def test_opaque_policy_is_refused_not_dropped():
    with pytest.raises(ValueError, match="cannot cross the MCP wire"):
        _ctl(object())


def test_hook_callables_are_refused_without_env(monkeypatch):
    monkeypatch.delenv("REBAR_HOOKS", raising=False)
    with pytest.raises(ValueError, match="hook callables cannot cross"):
        _ctl(None, hooks=[object()])
