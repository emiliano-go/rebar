"""Filesystem anchors the organ shares: checkout root, model files, registry.

Every organ module that needs the shipped arms or the tool registry reads
them from here, so moving a checkout or renaming a checkpoint is one edit.
Environment overrides stay in the modules that read them; this module only
names the defaults and the discovery order behind them.

The registry discovery deliberately mirrors `core_py/paths.py`, which the
rules layer uses for the same file. The layering gate forbids organ importing
core_py, so the two cannot share code; `tests/test_hardcode_parity.py` holds
them to the same answer instead.
"""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(REPO, "model")
MODELS_DIR = os.path.join(REPO, "models")

#: The arm every published default names. Resolution order for a live run is
#: still env, then a promoted pointer, then this (see organ/decoder.py).
SHIPPED_INTENT_CKPT = os.path.join(MODELS_DIR, "rebar-intent-v3d.pt")

#: Feature head trained by organ/semantic_autotrain.py.
SEMANTIC_HEAD = os.path.join(REPO, "organ", "semantic_head.npz")

#: Last-resort absolute fallbacks kept from the pre-checkout deployments.
#: Env and the promoted pointer still win over these (organ/decoder.py).
LEGACY_INTENT_CKPT = "/data/ornith-byte/rebar8_intent.pt"
LEGACY_LONG_CKPT = "/data/ornith-byte/xctx/s2r8k5/s2r8k5-w8192-step3500.pt"


def mcp_home():
    """The rebar-mcp checkout/package, or None when none is installed."""
    env = os.environ.get("REBAR_MCP_HOME")
    if env and os.path.isdir(env):
        return os.path.abspath(env)
    try:
        import importlib.util
        spec = importlib.util.find_spec("rebar_mcp_server")
    except Exception:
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
