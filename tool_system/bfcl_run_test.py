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
            "label": {"type": "string"},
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

print("BFCL-RUN-TEST-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
