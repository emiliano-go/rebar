"""Schema rendering for decoder format v2 (organ.render): byte-exact
compact specs, prompt assembly shapes (with/without facts/tools)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from organ.render import build_prompt, render_spec, render_specs  # noqa: E402
from organ.decoder import TOOL_PREFIX  # noqa: E402
from rebartools.mcp_client import mcp_home  # noqa: E402

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:140]))
    if not cond:
        fails += 1


REG = json.load(open(os.path.join(
    mcp_home(), "tools_registry.json")))
by_name = {t["name"]: t for t in REG["tools"]}

inv = render_spec(by_name["invoices"])
gate("invoices renders compact with anchors",
     inv == "@invoices(create,edit,delete,query;title:keyword,"
            "amount:money@amount,due:date@due,done:boolean,currency:value@currency)", inv)

meet = render_spec(by_name["meetings"])
gate("meetings renders phrasing anchors",
     "@meetings(create,edit,delete,query;title:keyword,who:person,"
     "date:date@on,time:time@at,location:place@in)" == meet, meet)

gate("every registry tool renders within budget",
     all(len(render_spec(t)) <= 220 for t in REG["tools"]),
     max((len(render_spec(t)), t["name"]) for t in REG["tools"]))

gate("render_specs joins one per line",
     render_specs([by_name["invoices"], by_name["orders"]]).count("\n") == 1)

bare = build_prompt("add milk to my shopping list")
gate("v1 shape: EOT + query + TOOL_PREFIX (no facts, no tools)",
     bare == [256] + list(b"add milk to my shopping list") + list(TOOL_PREFIX),
     bare[:5])

full = build_prompt("add milk", specs=[by_name["shopping"]],
                    facts="date: 2026-12-11 Thu; locale: en-US")
gate("v2 shape: facts line, then specs, then query",
     bytes(full[1:full.index(10)]).decode() ==
     "date: 2026-12-11 Thu; locale: en-US", bytes(full[1:40]))
gate("v2 shape ends with TOOL_PREFIX",
     full[-len(TOOL_PREFIX):] == list(TOOL_PREFIX), full[-6:])

print("RENDER-SPECS-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
