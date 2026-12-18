"""Schema-guided container argument binding.

The record engine's field grammar is scalar. A tool that carries its
original JSON Schema can declare arrays, objects, tuples and `any`; the
shared Rust binder fills exactly those properties and the scalar pass
keeps every scalar. This suite pins the contract at both ends:

  * the bridge (container_props / bind_ir), and
  * the engine hook (ToolCtl.extract merges the container properties of a
    spec that carries `parameters`, and does nothing for a spec that does
    not).

Hermetic: temp data root, the engine opened in this process. Run:
.venv/bin/python tool_system/schema_bind_test.py
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.environ["REBAR_TOTEM"] = "0"
os.environ.setdefault("REBAR_DECODER", "0")
WORK = tempfile.mkdtemp(prefix="rebar_schema_bind_")
os.environ["REBAR_DATA_ROOT"] = WORK
os.environ["REBAR_TOOL_DATA"] = WORK

from core_py import schema_bind as SB  # noqa: E402

fails = [0]


def gate(name, ok, note=""):
    print(("PASS " if ok else "FAIL ") + name
          + ("" if ok else " :: " + str(note)[:300]))
    if not ok:
        fails[0] += 1


def props(*specs):
    return {"type": "object", "properties": dict(specs)}


gate("container_props selects array/object/dict/tuple/any only",
     SB.container_props({"parameters": props(
         ("city", {"type": "string"}),
         ("count", {"type": "integer"}),
         ("stops", {"type": "array", "items": {"type": "string"}}),
         ("meta", {"type": "object", "properties": {"x": {"type": "string"}}}),
         ("cond", {"type": "dict", "properties": {"k": {"type": "string"}}}),
         ("pair", {"type": "tuple", "items": {"type": "number"}}),
         ("data", {"type": "any"}))}) == ["stops", "meta", "cond", "pair", "data"])
gate("a $ref property is resolved before its type is read",
     SB.container_props({"parameters": {
         "type": "object",
         "properties": {"tags": {"$ref": "#/$defs/tags"}},
         "$defs": {"tags": {"type": "array", "items": {"type": "string"}}}}})
     == ["tags"])

if SB._lib() is None:
    print("SKIP engine hook: core-rs librebar_core.so is not built")
    print("SCHEMA-BIND-DONE fails=%d" % fails[0])
    sys.exit(0 if fails[0] == 0 else 1)

import engine_inproc as tool_ctl  # noqa: E402


def spec(fields, parameters):
    return {"name": "probe", "keywords": ["probe"],
            "strong_keywords": ["probe"],
            "verbs": {"create": ["plan", "compute", "paint", "measure",
                                 "average", "choose"]},
            "archive": "probe.json", "actions": ["create"],
            "fields": fields, "id_prefix": "pb",
            "nouns": {"specific": ["probe"], "generic": []},
            "description": "probe", "parameters": parameters}


def run(fields, parameters, text):
    with tempfile.TemporaryDirectory() as d:
        ctl = tool_ctl.ToolCtl(user="bind", data=d,
                              registry={"tools": [spec(fields, parameters)]})
        return ctl.extract(text, "probe")


out = run({"stops": "value@stops"},
          props(("stops", {"type": "array", "items": {"type": "string"}})),
          "plan a route with stops at Santa Barbara and Monterey")
gate("array of strings takes every 'and' item",
     isinstance(out.get("stops"), list)
     and any("Santa Barbara" in x for x in out["stops"])
     and any("Monterey" in x for x in out["stops"]), out)

out = run({"numbers": "value@numbers"},
          props(("numbers", {"type": "array", "items": {"type": "integer"}})),
          "average numbers 12, 15 and 18")
gate("array of integers takes every number in order",
     out.get("numbers") == [12, 15, 18], out)

out = run({"diet": "value@diet"},
          props(("diet", {"type": "array",
                          "items": {"type": "string",
                                    "enum": ["vegan", "kosher"]}})),
          "choose a vegan menu, kosher too")
gate("array items honour the item enum",
     out.get("diet") == ["vegan", "kosher"], out)

out = run({"area": "value@area"},
          props(("area", {"type": "dict",
                          "properties": {"width": {"type": "integer"},
                                         "height": {"type": "integer"}}})),
          "paint a wall with width of 20ft and height of 12ft")
gate("dict properties bind by name",
     isinstance(out.get("area"), dict)
     and out["area"].get("width") == 20 and out["area"].get("height") == 12,
     out)

out = run({"coord1": "value@coord1", "coord2": "value@coord2"},
          props(("coord1", {"type": "tuple", "items": {"type": "float"}}),
                ("coord2", {"type": "tuple", "items": {"type": "float"}})),
          "measure between (33.4484 N, 112.0740 W) and (34.0522 N, 118.2437 W)")
gate("tuple reads its own parenthesized group, hemisphere as sign",
     out.get("coord1") == [33.4484, -112.074]
     and out.get("coord2") == [34.0522, -118.2437], out)

out = run({"data": "value@data"}, props(("data", {"type": "any"})),
          "choose the data my_data")
gate("an `any` argument binds without invalidating the call",
     out.get("data") is not None, out)

out = run({"city": "value@city"},
          props(("city", {"type": "string"})), "plan a trip to Berlin")
gate("a spec without containers keeps the scalar path",
     out.get("city") == "Berlin", out)

print("SCHEMA-BIND-DONE fails=%d" % fails[0])
sys.exit(0 if fails[0] == 0 else 1)
