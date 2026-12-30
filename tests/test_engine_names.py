"""The engine is another process, which answers for the names on its lists only. A name the server asks
for and cannot get stops the turn, or a scheduled run, only when somebody reaches that line."""
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
#: run by hand on an engine in the same process
BENCHES = ("retrieval_battery.py", "retrieval_score.py")
#: asked only of a handle whose own class has it (api_memory)
GUARDED = {"_totem"}
ASKED = re.compile(r"\b(?:ctl|c|turn\.ctl|self\.ctl|controller)\.(_[a-z]\w*)")


def test_the_server_asks_only_for_names_it_can_get():
    engine = (Path(os.environ["REBAR_MCP_HOME"]) / "rebar_mcp_server" / "server_tools.py").read_text()
    allowed = engine[engine.index("_METHOD_ALLOW = "):engine.index("_CLASS_ALLOW")]
    client = "".join((ROOT / "tool_system" / f).read_text() for f in ("rebartools/mcp_client.py", "rebartools/tool_ctl.py"))
    loop = (ROOT / "tool_system/api_big_loop.py").read_text()
    known = set(re.findall(r'"(_\w+)"', allowed + client + re.search(r"_STAGED = .*?\n\n", loop, re.S).group()))
    files = [p for p in (ROOT / "tool_system").rglob("*.py") if not p.name.endswith("_test.py") and p.name not in BENCHES]
    text = {p: p.read_text() for p in files}
    known |= {n for t in text.values() for n in re.findall(r"\b(?:ctl|c)\.(_\w+)(?:, [\w.]+)* = ", t)}     # the server's own notes on the handle
    known |= GUARDED
    lost = {"%s asks %s" % (p.name, n) for p, t in text.items() for n in ASKED.findall(t) if n not in known}
    assert not lost
