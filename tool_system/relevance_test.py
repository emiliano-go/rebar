"""Calibrated relevance, schema-grounded action selection and canonical values."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.setdefault("REBAR_DECODER", "0")

from core_py import relevance as R  # noqa: E402

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:160]))
    if not ok:
        fails += 1


def tool(name, desc, fields=None, verbs=None, actions=None, **kw):
    spec = {"name": name, "description": desc,
            "fields": fields or {}, "keywords": [name.split("_")[0]],
            "strong_keywords": [name.split("_")[0]],
            "verbs": verbs or {"create": ["compute", "calculate"]},
            "actions": actions or ["create"],
            "archive": name + ".json", "id_prefix": name[:2],
            "nouns": {"specific": [], "generic": []}}
    spec.update(kw)
    return spec


# ---------------------------------------------------------------- stems
gate("plurals and verb forms share a stem",
     R.terms("probabilities") == R.terms("probability")
     and R.terms("discovered") == R.terms("discoverer"),
     (R.terms("probabilities"), R.terms("probability"),
      R.terms("discovered"), R.terms("discoverer")))
gate("stop words carry no evidence",
     R.terms("what is the value of it") == R.terms("value"),
     R.terms("what is the value of it"))

# ---------------------------------------------------------------- score
area = tool("circle_area", "Calculate the area of a circle from its radius",
            {"radius": "number@radius"})
weather = tool("weather_now", "Current temperature and humidity for a city",
               {"city": "value@city"})
idx = R.SpecIndex({area["name"]: area, weather["name"]: weather})

ok, p_area, _ = R.decide("calculate the area of a circle with radius 3", area, idx)
ok2, p_weather, _ = R.decide("calculate the area of a circle with radius 3",
                            weather, idx)
gate("a request about a tool scores it above an unrelated one",
     ok and p_area > p_weather, (round(p_area, 3), round(p_weather, 3)))
ok3, p_none, _ = R.decide("book a flight to Lisbon", weather, idx)
gate("an unrelated request is not accepted", not ok3, round(p_none, 3))
gate("probability is a probability", 0.0 <= p_area <= 1.0)

# IDF is a catalogue property: a term every tool shares is worth less than
# one only this tool declares.
common = tool("alpha_tool", "widget service", {"x": "value@x"})
rare = tool("beta_tool", "widget sequencer", {"y": "value@y"})
idx2 = R.SpecIndex({common["name"]: common, rare["name"]: rare})
gate("a shared term weighs less than a distinctive one",
     idx2.weight(R.terms("widget")[0]) < idx2.weight(R.terms("sequencer")[0]),
     (idx2.weight(R.terms("widget")[0]),
      idx2.weight(R.terms("sequencer")[0])))

# Question shape is a discount, not a veto: the same evidence asked as a
# question is less likely to be a call request than said as an imperative.
f_imp = R.features("compute circle area radius 3", area, idx)
f_que = R.features("what is the area of a circle radius 3?", area, idx)
gate("imperative outranks question with equal content",
     R.probability(f_imp) > R.probability(f_que),
     (round(R.probability(f_imp), 3), round(R.probability(f_que), 3)))

# ---------------------------------------------------------------- actions
multi = tool("library_ops", "Manage a library",
             {"title": "keyword", "author": "value@author"},
             verbs={"create": ["add", "borrow"], "query": ["find", "list"],
                    "delete": ["remove"]},
             actions=["create", "query", "delete"])
gate("create verb selects create", R.select_action("add dune", multi) == "create")
gate("query verb selects query", R.select_action("list my books", multi) == "query")
gate("delete verb selects delete",
     R.select_action("remove dune", multi) == "delete")
gate("a field alone selects nothing", R.select_action("author Herbert", multi) is None)
gate("an unrelated verb selects nothing",
     R.select_action("paint the wall", multi) is None)

# ---------------------------------------------------------------- canonical
gate("surface noise is folded",
     R.canonical_value("  'New   York ,NY.' ") == "New York, NY",
     R.canonical_value("  'New   York ,NY.' "))
gate("comparison keys ignore case and punctuation",
     R.canonical_key("New York, NY") == R.canonical_key("new york ny"))
gate("a number field parses its number",
     R.canonical_value("1,250", "number@count") == 1250,
     R.canonical_value("1,250", "number@count"))

# ---------------------------------------------------------------- multi-slot
# The engine reads an anchored field repeatedly when the spec declares it
# multi-valued, so a call that names the slot twice keeps both values.
try:
    import engine_inproc  # noqa: E402

    route = tool("route_plan", "Plan a route",
                 {"city": "value@city"}, multi_fields=["city"])
    with tempfile.TemporaryDirectory() as tmp:
        ctl = engine_inproc.ToolCtl(user="gate", data=tmp,
                                   registry={"tools": [route]})
        got = ctl.extract("go from city Boston to city New York", "route_plan")
    gate("a repeated anchored slot keeps every value",
         str(got.get("city") or "") == "Boston, New York", got.get("city"))
except Exception as exc:  # the engine checkout may not be present
    gate("multi-slot extraction", False, "engine unavailable: %r" % (exc,))

print("RELEVANCE-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
