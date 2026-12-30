"""What the loop calls on the engine has to be reachable across the process boundary. A name that
is not is an AttributeError in a real turn and invisible to a test with an engine in-process."""
import ast
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "tool_system"
FILES = [*sorted((ROOT / "loop_moves").glob("*.py")), ROOT / "api_big_loop.py", *sorted(ROOT.glob("api_graph_*.py")),
         ROOT / "api_input_act.py"]
HOLDERS = {"ctl", "staged"}


def _is_engine(node):
    return (isinstance(node, ast.Name) and node.id in HOLDERS) or (isinstance(node, ast.Attribute) and node.attr == "ctl")


def _used():
    """name -> where, for every attribute read off the engine; and every hasattr/getattr on it."""
    out = {}
    for path in FILES:
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load) and _is_engine(node.value):
                out.setdefault(node.attr, "%s:%d" % (path.name, node.lineno))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "hasattr" \
                    and _is_engine(node.args[0]):
                raise AssertionError("%s:%d: hasattr is always false for a name the engine does not expose"
                                     % (path.name, node.lineno))
    return out


def test_everything_the_loop_calls_is_exposed():
    from rebartools import mcp_client, tool_ctl
    import sys
    sys.path.insert(0, os.environ["REBAR_MCP_HOME"])
    from rebar_mcp_server import server_tools
    env, _ = mcp_client.Client()._env()
    allowed = server_tools._ATTR_ALLOW | set(env["REBAR_MCP_ATTR_ALLOW"].split(","))
    cls = next(v for v in vars(tool_ctl).values() if isinstance(v, type) and "_call" in vars(v))
    kept_here = set(dir(cls))
    import api_big_loop
    staged = set(api_big_loop._STAGED)
    # set by the loop itself on the proxy, never read from the engine
    own = {n for n in _used() if n in ("_ref_steps", "_prev_turn", "_prev_turn_base", "_last_ask")}
    missing = {n: at for n, at in _used().items() if n not in allowed | kept_here | staged | own}
    assert not missing
