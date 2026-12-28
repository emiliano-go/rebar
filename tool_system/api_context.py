"""Shared lazy accessors for the API view modules.

`_api` resolves the serving module at call time, so a test that replaces
`rebar_api.ctl` is seen by every view module. The workspace helpers are the
ones api_views and api_memory both read through.
"""
from core_py.loud import fell_back as _fell_back
import os
import re

def _api():
    import rebar_api
    return rebar_api


def _ctl(user=None):
    return _api().ctl(user) if user is not None else _api().ctl()


def _served_root():
    """The root the tool server actually serves, as ToolCtl resolves it.

    REBAR_DATA_ROOT wins, then REBAR_TOOL_DATA (the tool server's own name for
    the same root), then the checkout's tool_data. Reading only the first made
    a deployment that configured the second get a policy rooted somewhere
    else than its workspaces.
    """
    for name in ("REBAR_DATA_ROOT", "REBAR_TOOL_DATA"):
        root = (os.environ.get(name) or "").strip()
        if root:
            return root
    try:
        from rebartools import tool_ctl as _tc
        return _tc.DATA
    except Exception:
        _fell_back()
        return None


def _workspace_root(controller):
    """The data root a controller works in, even through the MCP proxy.

    A proxied ToolCtl does not expose `root` on the strict surface (it is not
    an allowlisted attribute), so the ownership policy used to see None and
    conclude "one workspace" for a multi-user deployment. The deployment's
    own root is the same value the controller was built from.
    """
    root = getattr(controller, "root", None)
    if root:
        return root
    return _served_root()



def _workspace_settings_root(user):
    """Where one workspace's settings live, derived from the workspace id.

    A person's workspace keeps settings beside its records (None here). An
    organisation's shared workspace (``org-<id>``) points at ``orgs/<id>``, so
    every member and every process reads the same caps. The id is validated
    before it becomes a path component.
    """
    if not str(user).startswith("org-"):
        return None
    org = str(user)[4:]
    if not re.match(r"^[a-z0-9][a-z0-9-]{0,31}$", org):
        return None
    root = os.environ.get("REBAR_DATA_ROOT")
    if not root:
        try:
            from rebartools import tool_ctl as _tc
            root = _tc.DATA
        except Exception:
            _fell_back()
            return None
    return os.path.join(os.path.abspath(root), "orgs", org)


def _workspace_paths(root, user):
    """The paths one workspace's tools may touch (see tenant_store)."""
    from core_py import tenant_store
    return tenant_store.workspace_paths(root, user)


