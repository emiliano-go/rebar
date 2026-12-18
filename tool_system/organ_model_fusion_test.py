"""Organ-model fusion: the switch, the two joint rules, and the default-off contract.

The fusion mechanisms are experiments (organ/fusion.py). What must hold before
any number is read: unset/off parses to no modes, `all` names every mode, an
unknown word never turns something on, and the two joint rules answer the cases
they were written for - a repaired value that duplicates another slot is
refused, a repair that adds new evidence is not, and the organ's template
ranking only speaks for a tool the turn named.

Run: python3 organ_model_fusion_test.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ["REBAR_TOTEM"] = "0"

from organ import fusion  # noqa: E402

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %-46s %s" % ("PASS" if cond else "FAIL", name, str(note)[:110]))
    if not cond:
        fails += 1


# -- the switch: default off, all names every mode, unknown is inert ----------
for raw, want in ((None, set()), ("", set()), ("0", set()), ("off", set()),
                  ("route", {"route"}), ("route,veto", {"route", "veto"}),
                  ("score;veto", {"score", "veto"}),
                  ("all", set(fusion.MODES)), ("bogus", set())):
    if raw is None:
        os.environ.pop("REBAR_ORGAN_MODEL_FUSION", None)
    else:
        os.environ["REBAR_ORGAN_MODEL_FUSION"] = raw
    gate("switch %r" % (raw,), fusion.modes() == frozenset(want),
         sorted(fusion.modes()))

# -- veto: a repair that duplicates another slot is not new evidence ---------
T = ["remember that my {c} is {v}"]
gate("duplicate repair is refused",
     fusion.duplicate_after_repair("remember that my wifi is net5",
                                   "remember that my wifi is wifi", T))
gate("repair with new bytes is kept",
     not fusion.duplicate_after_repair("remember that my wifi is net5",
                                      "remember that my wifi is net5-home", T))
gate("unchanged slots never trip the veto",
     not fusion.duplicate_after_repair("remember that my a is a",
                                      "remember that my a is a", T))

# -- route: only for a named tool, and it ranks the useful action first ------
SPECS = [{
    "name": "shopping", "actions": ["add", "query"], "fields": {},
    "phrasing": [["add {item} to my shopping list", {"item": "{v}"}],
                 ["what is on my shopping list", {}]],
}]
TMPLS = ["add {a} to my shopping list", "what is on my shopping list"]
os.environ["REBAR_ORGAN_MODEL_FUSION"] = "route"
ranked = fusion.route_templates("add flour to my shopping list", TMPLS,
                                SPECS, {"tool": "shopping"})
gate("route stays inside the named tool", ranked and set(ranked) <= set(TMPLS),
     ranked)
gate("route ranks the add template first",
     bool(ranked) and ranked[0] == "add {a} to my shopping list", ranked)
gate("route without a named tool returns None",
     fusion.route_templates("hello", TMPLS, SPECS, {}) is None)

# -- the default path is untouched -------------------------------------------
from organ.contract import allowed_templates  # noqa: E402
os.environ.pop("REBAR_ORGAN_MODEL_FUSION", None)
base = allowed_templates("add flour to my shopping list",
                         {"tool": "shopping", "action": "add"}, TMPLS, SPECS)
gate("unset switch keeps the family gate",
     base == ["add {a} to my shopping list"], base)

print("ORGAN-MODEL-FUSION-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
