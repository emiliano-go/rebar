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

from .vocab import SHIPPED_INTENT_CKPT

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(REPO, "model")
MODELS_DIR = os.path.dirname(SHIPPED_INTENT_CKPT)

#: Feature head trained by organ/semantic_autotrain.py.
SEMANTIC_HEAD = os.path.join(REPO, "organ", "semantic_head.npz")

#: Last-resort absolute fallbacks kept from the pre-checkout deployments.
#: Env and the promoted pointer still win over these (organ/decoder.py).
LEGACY_INTENT_CKPT = "/data/ornith-byte/rebar8_intent.pt"
LEGACY_LONG_CKPT = "/data/ornith-byte/xctx/s2r8k5/s2r8k5-w8192-step3500.pt"

#: Checkpoints that carry each trained attention window, in preference order.
#: The environment (REBAR_CKPT_<NAME>) and settings.json window_profiles win;
#: these are the local defaults so a fresh install still finds the trained arm
#: where it is kept. 128 has no entry because the organ resolves the shipped
#: arm itself.
ATTENTION_CKPTS = {
    2048: ("/data/ornith-byte/reason_arm8w2048.pt",
           "/data/ornith-byte/rebar8_v6_win2048.pt"),
}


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
