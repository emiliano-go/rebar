#!/usr/bin/env python3
"""Unit checks for the call-only schema surface flag and routing gate."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tool_system"),
                os.path.join(ROOT, "core_py"), os.path.join(ROOT, "model")]
os.environ["REBAR_TOTEM"] = "0"

import bfcl_run as R  # noqa: E402
from core_py.handle_core import HandleCoreMixin  # noqa: E402
from core_py.extraction_parts.engine import EngineMixin  # noqa: E402

fails = 0


def check(cond, why):
    global fails
    if cond:
        print("PASS", why)
    else:
        fails += 1
        print("FAIL", why)


fn = {"name": "demo.tool", "description": "demo",
      "parameters": {"type": "dict", "properties": {"x": {"type": "string"}},
                     "required": ["x"]}}
spec, _arg_map, _dropped = R.build_spec(fn, 0, set(), ["demo", "tool"])
check(spec.get("call_only") is True,
      "a schema-defined function spec is marked call_only")
check(spec.get("multi_call") is True,
      "the function call spec stays multi_call")


class _Tools(object):
    tools = {"a": {"call_only": True}, "b": {"call_only": True}}


class _Mixed(object):
    tools = {"a": {"call_only": True}, "b": {"call_only": False}}


check(HandleCoreMixin._declared_call_only(_Tools()) is True,
      "an all-call_only registry is a call surface")
check(HandleCoreMixin._declared_call_only(_Mixed()) is False,
      "a mixed registry keeps the assistant lanes")

# -- exact value hygiene ----------------------------------------------------
class _EngineProbe:
    _EXPLICIT_RX = None


probe = _EngineProbe()
call_spec = {"name": "demo", "description": "Does a demo.",
             "verbs": {"create": ["do"]},
             "fields": {"controller": "value@controller",
                        "parent": "value@parent"},
             "field_meta": {}}
out = {"controller": "mapController", "_nouns": {}}
EngineMixin._explicit_token_fill(
    probe, call_spec,
    "controller `mapController` and UI element `mapArea`", out)
check(out.get("parent") == "mapArea",
      "an exact token fills an argument the anchor could not reach")
typed = {"fields": {"limit": "value@limit", "flag": "value@flag",
                    "count": "number@count"},
         "parameters": {"properties": {
             "limit": {"type": "integer"},
             "flag": {"type": "boolean"},
             "count": {"type": "integer"}}}}
vals = {"limit": "'50'", "flag": "true", "count": "7"}
EngineMixin._tidy_values(probe, typed, vals)
check(vals["limit"] == 50 and vals["flag"] is True
      and vals["count"] == 7, "declared scalar types are restored")

print("BFCL-CALL-SURFACE-TEST-OK" if not fails else "FAILURES=%d" % fails)
sys.exit(1 if fails else 0)
