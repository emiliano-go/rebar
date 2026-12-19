"""Organ-model fusion: the switch, the joint rules, and the default contract.

The fusion mechanisms are experiments (organ/fusion.py). What must hold before
any number is read: the shipped default is exactly the mode that won held-out
evaluation, `off` is an explicit opt-out, `all` names every mode, an unknown
word never turns something on, and the joint rules answer the cases they were
written for - a repaired value that would duplicate another slot is not picked
when a distinct span exists, the template's own words are never manufactured
into a value, a source that really repeats a word still has the budget for it,
and the organ's template ranking only speaks for a tool the turn named.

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


# -- the switch: shipped default, opt-out, all, unknown inert ----------------
for raw, want in ((None, set(fusion.DEFAULT_MODES)), ("", set(fusion.DEFAULT_MODES)),
                  ("0", set()), ("off", set()), ("none", set()),
                  ("route", {"route"}), ("route,veto", {"route", "veto"}),
                  ("score;veto", {"score", "veto"}),
                  ("all", set(fusion.MODES)),
                  ("default", set(fusion.DEFAULT_MODES)),
                  ("all,-consistency", set(fusion.MODES) - {"consistency"}),
                  ("bogus", set())):
    if raw is None:
        os.environ.pop("REBAR_ORGAN_MODEL_FUSION", None)
    else:
        os.environ["REBAR_ORGAN_MODEL_FUSION"] = raw
    gate("switch %r" % (raw,), fusion.modes() == frozenset(want),
         sorted(fusion.modes()))

# -- the default is on and can be turned off ---------------------------------
os.environ.pop("REBAR_ORGAN_MODEL_FUSION", None)
gate("spans is on by default", fusion.on("spans"))
os.environ["REBAR_ORGAN_MODEL_FUSION"] = "off"
gate("off is an explicit opt-out", not fusion.on("spans"))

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

# -- spans: the selector may not spend one source word twice ----------------
from organ.contract import check_slots  # noqa: E402
from organ.hybrid import repair  # noqa: E402
from organ import spanselect as _spanselect  # noqa: E402

os.environ["REBAR_ORGAN_MODEL_FUSION"] = "spans"
if not _spanselect.available():
    # The kernel is a missing artifact, not broken code: report a skip the
    # runner can count as one (the same rule fusion_holdout_test follows)
    # instead of a RuntimeError from inside the first repair.
    print("SKIP organ-model fusion spans: word span candidates require "
          "core-rs (rb_candidates)")
    sys.exit(0)
new, fixes = repair("remember that my wifi", "remember that my wifi is net5", T)
gate("spans never re-picks a word another slot kept",
     "wifi is wifi" not in new and all(
         w not in ("remember", "that", "my", "is")
         for _o, n in fixes for w in n.split()), (new, fixes))
new, _fixes = repair("schedule a meeting on 2026-12-15 at 3pm",
                     "schedule a meeting with 12 on 2026-12-15 at 3pm",
                     ["schedule a meeting with {p} on {d} at {t}"])
gate("spans leaves a date whole rather than its tail",
     "2026-12-15" in new, new)

# -- budget: a source word may be claimed by two slots only if it repeats ---
os.environ["REBAR_ORGAN_MODEL_FUSION"] = "budget"
gate("shared word with one occurrence is refused",
     check_slots("remember that my wifi",
                 "remember that my wifi is wifi", T[0])[0] is False)
gate("shared word the source repeats is allowed",
     check_slots("meet me at the gym by the gym",
                 "remember that my gym is gym", T[0])[0] is True)
os.environ["REBAR_ORGAN_MODEL_FUSION"] = "off"
gate("off restores the old per-slot rule",
     check_slots("remember that my wifi",
                 "remember that my wifi is wifi", T[0])[0] is True)

# -- the family gate is untouched by the default ----------------------------
from organ.contract import allowed_templates  # noqa: E402
os.environ.pop("REBAR_ORGAN_MODEL_FUSION", None)
base = allowed_templates("add flour to my shopping list",
                         {"tool": "shopping", "action": "add"}, TMPLS, SPECS)
gate("default keeps the family gate",
     base == ["add {a} to my shopping list"], base)

print("ORGAN-MODEL-FUSION-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
