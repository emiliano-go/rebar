"""Spec-evidence gate for single-action tools."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.setdefault("REBAR_DECODER", "0")

from core_py.spec_evidence import call_grounded, evidence  # noqa: E402
from rebartools.tool_ctl import ToolCtl  # noqa: E402

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:160]))
    if not ok:
        fails += 1


spec = {
    "name": "widget_maker",
    "keywords": ["widget"],
    "strong_keywords": ["widget"],
    "verbs": {"create": ["make"]},
    "archive": "widget.json",
    "actions": ["create"],
    "fields": {"title": "keyword"},
    "id_prefix": "wd",
    "nouns": {"specific": ["widget"], "generic": []},
    "description": "Make a widget from a chosen label",
}

gate("a lone keyword is not call evidence",
     not call_grounded("widget", spec), evidence("widget", spec))
gate("name plus enough content terms is call evidence",
     call_grounded("make a chosen widget label", spec),
     evidence("make a chosen widget label", spec))
gate("verbs do not count as evidence",
     not call_grounded("calculate area", {
         "name": "area_tool", "description": "Calculate area",
         "verbs": {"create": ["calculate"]}, "fields": {"area": "number"},
         "actions": ["create"]}))
gate("a tool with no description keeps keyword permission",
     call_grounded("widget", {"name": "widget_tool", "description": ""}))

with tempfile.TemporaryDirectory() as tmp:
    weak = ToolCtl(user="gate", data=tmp, registry={"tools": [spec]})
    r = weak.handle("widget")
    gate("weak evidence does not create a record",
         r.get("status") == "abstain" and r.get("reason") == "no_action", r)

with tempfile.TemporaryDirectory() as tmp:
    strong = ToolCtl(user="gate", data=tmp, registry={"tools": [spec]})
    r = strong.handle("make a chosen widget label")
    gate("strong evidence executes the sole declared action",
         r.get("status") == "done" and r.get("action") == "create"
         and (r.get("record") or {}).get("title") == "widget", r)

print("SPEC-EVIDENCE-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
