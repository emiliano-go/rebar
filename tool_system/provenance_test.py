"""Opt-in Provenance tags on ToolCtl results."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.setdefault("REBAR_DECODER", "0")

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

old = os.environ.pop("REBAR_PROVENANCE", None)
try:
    with tempfile.TemporaryDirectory() as tmp:
        ctl = ToolCtl(user="prov", data=tmp, registry={"tools": [spec]})
        r = ctl.handle("make a chosen widget label")
        gate("provenance stays off by default", "provenance" not in r, r)

    os.environ["REBAR_PROVENANCE"] = "1"
    with tempfile.TemporaryDirectory() as tmp:
        ctl = ToolCtl(user="prov", data=tmp, registry={"tools": [spec]})
        r = ctl.handle("make a chosen widget label")
        prov = r.get("provenance") or {}
        gate("tagged result names the doorman and the declared action",
             prov.get("route") == "doorman"
             and prov.get("action") == "declared"
             and prov.get("fields") == "extractor"
             and prov.get("gate") == "none", prov)

    with tempfile.TemporaryDirectory() as tmp:
        ctl = ToolCtl(user="prov", data=tmp, registry={"tools": [spec]})
        r = ctl.handle("widget")
        prov = r.get("provenance") or {}
        gate("unaccepted weak evidence keeps the rules action source",
             r.get("status") == "abstain"
             and prov.get("route") == "doorman"
             and prov.get("action") == "rules", (r.get("status"), prov))
finally:
    if old is None:
        os.environ.pop("REBAR_PROVENANCE", None)
    else:
        os.environ["REBAR_PROVENANCE"] = old

print("PROVENANCE-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
