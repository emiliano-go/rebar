"""Description-aware routing for single-action tools with call authority."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.setdefault("REBAR_DECODER", "0")
os.environ.pop("REBAR_SPEC_ROUTE", None)
os.environ.pop("REBAR_SPEC_AUTHORITY", None)

from rebartools.tool_ctl import ToolCtl  # noqa: E402

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:180]))
    if not ok:
        fails += 1


def call_tool(name, keywords, description, fields, actions=("create",),
              verbs=None):
    return {
        "name": name,
        "keywords": list(keywords),
        "strong_keywords": list(keywords),
        "verbs": {"create": verbs or ["find"]},
        "archive": name + ".json",
        "actions": list(actions),
        "fields": dict(fields),
        "id_prefix": name[:2],
        "nouns": {"specific": [name.split("_")[0]], "generic": []},
        "description": description,
    }


OUTLOOK = call_tool(
    "weather_outlook", ["weather"],
    "forecast temperature and precipitation for a city",
    {"city": "value@city"})
SUMMARY = call_tool(
    "forecast_summary", ["forecast"],
    "short summary of a forecast report",
    {"title": "keyword"})
MEETINGS = call_tool(
    "meetings", ["meetings"],
    "manage meetings and calendar events",
    {"title": "keyword"},
    actions=("create", "edit", "delete", "query"), verbs=None)


def make_ctl(tmp, tools=(OUTLOOK, SUMMARY, MEETINGS)):
    return ToolCtl(user="rt", data=tmp, registry={"tools": list(tools)})


with tempfile.TemporaryDirectory() as tmp:
    ctl = make_ctl(tmp)
    route = ctl.route("forecast weather temperature and precipitation for a city")
    gate("BM25 spec evidence overrides a keyword route to a less relevant "
         "single-action tool",
         route == "weather_outlook", route)

with tempfile.TemporaryDirectory() as tmp:
    ctl = make_ctl(tmp)
    route = ctl.route("temperature and precipitation for the city")
    gate("a missing keyword route can be filled from description text",
         route == "weather_outlook", route)

with tempfile.TemporaryDirectory() as tmp:
    ctl = make_ctl(tmp)
    r = ctl.handle("temperature and precipitation for the city")
    gate("a description-only route still requires call grounding",
         r.get("status") == "abstain" and r.get("reason") == "no_action",
         r)

with tempfile.TemporaryDirectory() as tmp:
    ctl = make_ctl(tmp)
    route = ctl.route("meetings temperature precipitation city")
    gate("an undescribed/multi-action store route is not overridden",
         route == "meetings", route)

with tempfile.TemporaryDirectory() as tmp:
    ctl = make_ctl(tmp)
    route = ctl.route("meetings outlook temperature precipitation city")
    gate("a named described call tool beats an incidental store keyword",
         route == "weather_outlook", route)

print("SPEC-ROUTE-GATE-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
