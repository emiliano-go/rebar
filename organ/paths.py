"""Filesystem anchors the organ shares: checkout root, model files, registry.

The registry discovery deliberately mirrors `core_py/paths.py`, which the
rules layer uses for the same file. The layering gate forbids organ importing
core_py, so the two cannot share code; `tests/test_hardcode_parity.py` holds
them to the same answer instead.
"""
from core_py.loud import fell_back as _fell_back
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(REPO, "model")


def mcp_home():
    """The rebar-mcp checkout/package, or None when none is installed."""
    env = os.environ.get("REBAR_MCP_HOME")
    if env and os.path.isdir(env):
        return os.path.abspath(env)
    try:
        import importlib.util
        spec = importlib.util.find_spec("rebar_mcp_server")
    except Exception:
        _fell_back()
        spec = None
    if spec and spec.submodule_search_locations:
        pkg = list(spec.submodule_search_locations)[0]
        return os.path.dirname(os.path.abspath(pkg))
    sibling = os.path.join(os.path.dirname(REPO), "rebar-mcp")
    return sibling if os.path.isdir(sibling) else None


def registry_path():
    """The tool registry, with the same fallback chain as the rules layer."""
    home = mcp_home()
    if home:
        return os.path.join(home, "tools_registry.json")
    return os.path.join(REPO, "tool_system", "rebartools",
                        "tools_registry.json")
