"""BFCL adapter gates: schema types map honestly, unsupported args are counted."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bfcl_run as B  # noqa: E402

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:160]))
    if not ok:
        fails += 1


fn = {
    "name": "probe_tool",
    "description": "probe",
    "parameters": {
        "type": "object",
        "properties": {
            "weight": {"type": "float"},
            "count": {"type": "integer"},
            "flag": {"type": "boolean"},
            "label": {"type": "string",
                      "description": "Label: 'red' or 'blue'."},
            "title": {"type": "string"},
            "tags": {"type": "array"},
            "options": {"type": "dict"},
            "point": {"type": "tuple"},
            "data": {"type": "any"},
        },
        "required": ["weight", "tags"],
    },
}
spec, arg_map, dropped = B.build_spec(
    fn, 0, {"probe"}, ["probe"], {"probe_tool"})

gate("float is a numeric anchored field",
     spec["fields"].get("weight") == "number@weight", spec["fields"])
gate("integer/boolean/string/title keep typed anchors",
     spec["fields"].get("count") == "number@count"
     and spec["fields"].get("flag") == "boolean@flag"
     and spec["fields"].get("label") == "value@label"
     and spec["fields"].get("title") == "keyword", spec["fields"])
gate("container/any args are recorded as dropped, not silently mapped",
     set(dropped) == {"tags", "options", "point", "data"}, dropped)
gate("dropped args are absent from the field map",
     not (set(dropped) & set(spec["fields"])), spec["fields"])
gate("supported args keep their arg_map entries",
     set(arg_map) == {"weight", "count", "flag", "label", "title"},
     arg_map)
gate("description is carried into the tool spec",
     spec.get("description") == "probe", spec.get("description"))
gate("parameter metadata is carried into field_meta",
     (spec.get("field_meta") or {}).get("label", {}).get("description")
     == "Label: 'red' or 'blue'.", spec.get("field_meta"))

inst_specs = B._instance_specs([fn])
gate("instance specs keep only the provided function",
     list(inst_specs) == ["probe_tool"]
     and inst_specs["probe_tool"][0].get("description") == "probe",
     list(inst_specs))

gold = {"id_0": [{"probe_tool": {"weight": [12.5], "tags": [""]}}]}
rec = {"status": "done", "tool": "probe_tool", "action": "create",
       "record": {"weight": 12.5}}
ok, unt, _miss = B._grade_call(
    "probe_tool", "id_0", "probe", rec, arg_map, dropped, gold)
gate("official grading accepts the numeric hit and omitted optional arg",
     ok and unt == 0, (ok, unt))
gold_req = {"id_1": [{"probe_tool": {"tags": ["x"]}}]}
ok, unt, _miss = B._grade_call(
    "probe_tool", "id_1", "probe", {"record": {}}, arg_map, dropped,
    gold_req)
gate("official grading counts a required dropped arg",
     not ok and unt == 1, (ok, unt))

print("BFCL-RUN-TEST-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
