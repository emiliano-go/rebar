"""Negative validation suite for the tool contract.

Every case mutates a valid registry entry into a broken one and asserts
that validate_tool() rejects it with an error naming the violated rule.
A validator that accepts a broken entry is a contract hole.
"""

import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rebartools.tool_ctl as tool_ctl

ROOT = "/tmp/rebar_suites/test_registry_contract"  # isolated: suites never touch production workspaces
import shutil
shutil.rmtree(ROOT, ignore_errors=True)
DATA = os.path.join(ROOT, "users", "default")
os.makedirs(DATA, exist_ok=True)

fail = 0


def base_entry():
    with open(tool_ctl.BUNDLED) as fh:
        reg = json.load(fh)
    for t in reg["tools"]:
        if t["name"] == "contacts":
            return copy.deepcopy(t)
    raise SystemExit("contacts entry not found")


# 1. the live registry itself must validate and load
ctl = tool_ctl.ToolCtl(data=ROOT)
print("live registry loads: %d tools (%s)" % (len(ctl.tools),
                                              ", ".join(sorted(ctl.tools))))

CASES = [
    ("unknown field type",
     lambda t: t["fields"].update({"birthday": "dat"}),
     "unknown type"),
    ("item/title must be keyword-typed",
     lambda t: t["fields"].update({"title": "date"}),
     "must have type 'keyword'"),
    ("keyword field misnamed",
     lambda t: t["fields"].update({"handle": "keyword"}),
     "'item' or 'title'"),
    ("two keyword fields",
     lambda t: t["fields"].update({"item": "keyword"}),
     "at most one keyword"),
    ("two date fields",
     lambda t: t["fields"].update({"anniversary": "date"}),
     "at most one date"),
    ("missing archive file",
     lambda t: t.update({"archive": "nope.json"}),
     "archive file"),
    ("empty keywords",
     lambda t: t.update({"keywords": []}),
     "keywords must be a non-empty"),
    ("uppercase keyword",
     lambda t: t.update({"keywords": ["Contact"]}),
     "lowercase"),
    ("invalid action",
     lambda t: t.update({"actions": ["create", "explode"]}),
     "not one of"),
    ("hard field not declared",
     lambda t: t.update({"hard_fields": ["shoe_size"]}),
     "hard field"),
    ("missing required key",
     lambda t: t.pop("id_prefix"),
     "missing key 'id_prefix'"),
    ("non-string id_prefix",
     lambda t: t.update({"id_prefix": 7}),
     "id_prefix must be a non-empty string"),
    ("nouns object missing",
     lambda t: t.pop("nouns"),
     "nouns must be an object"),
    ("nouns.generic missing",
     lambda t: t["nouns"].pop("generic"),
     "nouns.generic missing"),
    ("strong keyword not in keywords",
     lambda t: t.update({"strong_keywords": ["notakeyword"]}),
     "strong keyword"),
]

for note, mut, want in CASES:
    t = base_entry()
    mut(t)
    errs = tool_ctl.validate_tool(t, DATA)
    if any(want in e for e in errs):
        print("PASS  %-38s -> rejected: %s" % (note, errs[0]))
    else:
        fail += 1
        print("FAIL  %-38s -> %s" % (note, errs or "ACCEPTED INVALID ENTRY"))

# duplicate tool names must refuse to load the whole registry
with open(tool_ctl.BUNDLED) as fh:
    reg = json.load(fh)
reg["tools"].append(base_entry())  # second 'contacts'
tmp = os.path.join(HERE, "_tmp_registry.json")
with open(tmp, "w") as fh:
    json.dump(reg, fh)
# ToolCtl reads the path through core_py.shared at construction time;
# `tool_ctl.REG` is only a compatibility view (module __getattr__), so
# assigning it does not redirect the engine.
orig_reg = tool_ctl._shared.REG
tool_ctl._shared.REG = tmp
try:
    tool_ctl.ToolCtl(data=ROOT)
    fail += 1
    print("FAIL  %-38s -> registry with duplicate names loaded"
          % "duplicate tool name")
except ValueError as e:
    if "__duplicate_names__" in str(e):
        print("PASS  %-38s -> registry refused: duplicate names" % "duplicate tool name")
    else:
        fail += 1
        print("FAIL  duplicate tool name -> wrong error: %s" % e)
finally:
    tool_ctl._shared.REG = orig_reg
    os.remove(tmp)

print("contract validation: %d cases, %d failed" % (len(CASES) + 1, fail))
sys.exit(1 if fail else 0)
