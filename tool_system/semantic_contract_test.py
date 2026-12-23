#!/usr/bin/env python3
"""Regression tests for the deterministic semantic proposal contract.

Run with:
    .venv/bin/python tool_system/semantic_contract_test.py
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

WORK = tempfile.mkdtemp(prefix="rebar_semantic_contract_")
os.environ["REBAR_DATA_ROOT"] = WORK
os.environ["REBAR_ORGAN_RS_ARCHIVE"] = os.path.join(WORK, "organ")
os.environ["REBAR_TOTEM"] = "0"
os.environ["REBAR_DECODER"] = "1"
os.environ["REBAR_DECODER_MIN_CONFIDENCE"] = "0.98"

checks = 0
fails = 0


def check(name, cond, extra=""):
    global checks, fails
    checks += 1
    print(("ok   " if cond else "FAIL ") + name
          + ("" if cond else " :: " + str(extra)[:300]))
    if not cond:
        fails += 1


from organ import contract  # noqa: E402
from organ.hybrid import templates_from_specs  # noqa: E402

from rebartools.mcp_client import mcp_home

with open(os.path.join(mcp_home(), "tools_registry.json")) as _fh:
    SPECS = json.load(_fh)["tools"]
# The canonical shapes this suite reasons about, stated here: the byte-level
# arm that used to ship the battery is gone.
TEMPLATES = [
    "add {item} to my shopping list",
    "mark {a} as bought",
    "how much did i spend",
    "how much did i spend on {b}",
    "remind me to {task} at {time}",
    "what is my {thing} password",
    "i spent {n} dollars on {b}",
    "i spent {amount} on {item}",
    "log my {m} dose at {t}",
]
ALL_TEMPLATES = TEMPLATES + templates_from_specs(SPECS)

# --- family gate: the four reported mismatches never get a compatible family
for text in ("remind me to call mom at 5pm",
             "what is my wifi password"):
    check("no compatible family for %r" % text,
          contract.allowed_templates(text, {}, TEMPLATES, SPECS) is None)

_money_allowed = contract.allowed_templates(
    "how much did i spend in total", {}, TEMPLATES, SPECS)
check("spending question is restricted to expense queries",
      bool(_money_allowed)
      and all(t in ("how much did i spend", "how much did i spend on {b}")
              for t in _money_allowed), _money_allowed)

_zebra_allowed = contract.allowed_templates(
    "add zebra to my shopping list", {}, TEMPLATES, SPECS)
# The registry owns the exact slot letter, so the claim is the family, not a
# spelling: every template offered for a shopping add is an add over the
# shopping list and nothing from another tool.
check("shopping add is restricted to shopping add templates",
      bool(_zebra_allowed)
      and all(t.startswith("add ") and "shopping list" in t
              for t in _zebra_allowed), _zebra_allowed)

# --- wrong raw proposals are rejected even when the caller supplies a family
check("wrong reminder proposal is rejected",
      contract.verify_proposal("remind me to call mom at 5pm",
                               "log my omeprazole dose at 5:45pm", [])["ok"]
      is False)
check("wifi password request has no proposal route",
      contract.verify_proposal("what is my wifi password",
                               "what meds did i take", [])["ok"] is False)
check("spending request rejects fact-remember proposal",
      contract.verify_proposal(
          "how much did i spend in total",
          "remember that my doctor is Dr. House",
          _money_allowed)["ok"] is False)
check("shopping add rejects reading-list proposal",
      contract.verify_proposal(
          "add zebra to my shopping list",
          "add beowulf to my reading list", _zebra_allowed)["ok"] is False)
check("shopping add rejects invented item",
      contract.verify_proposal(
          "add zebra to my shopping list",
          "add beowulf to my shopping list", _zebra_allowed)["ok"] is False)
check("time change is rejected",
      contract.verify_proposal(
          "log my omeprazole dose at 5:45pm",
          "log my omeprazole dose at 5pm",
          ["log my {m} dose at {t}"])["ok"] is False)

_exp_allowed = contract.allowed_templates(
    "i spent 25 dollars on lunc", {"tool": "expenses"},
    ALL_TEMPLATES, SPECS)
check("expense typo keeps its record family with dynamic templates",
      any(t == "i spent {n} dollars on {b}" for t in (_exp_allowed or []))
      and "i spent {amount} on {item}" in (_exp_allowed or []),
      _exp_allowed)
check("specificity resolves duplicate expense shapes",
      contract.verify_proposal(
          "i spent 25 dollars on lunc",
          "i spent 25 dollars on lunch", _exp_allowed)["ok"] is True)

# --- typo repair still passes when it is grounded in the source
_milk_allowed = contract.allowed_templates(
    "mark mlik as bought", {}, TEMPLATES, SPECS)
check("typo family resolves to shopping mark_bought",
      _milk_allowed == ["mark {a} as bought"], _milk_allowed)
check("typo repair of a grounded value passes the contract",
      contract.verify_proposal(
          "mark mlik as bought", "mark milk as bought",
          _milk_allowed)["ok"] is True)
check("same typo proposal is rejected as an invention for another source",
      contract.verify_proposal(
          "mark zzz as bought", "mark milk as bought",
          _milk_allowed)["ok"] is False)

# --- end-to-end through ToolCtl: gates adopt typos and reject mismatches
import rebartools.tool_ctl as tool_ctl  # noqa: E402

shutil.copy(tool_ctl.BUNDLED, os.path.join(WORK, "registry.json"))
os.environ["REBAR_REGISTRY_FILE"] = os.path.join(WORK, "registry.json")
ctl = tool_ctl.ToolCtl(user="contract", data=WORK)
for seed in ("add milk to my shopping list",
             "add bread to my shopping list",
             "add juice to my shopping list"):
    ctl.handle(seed)

# The typo-repair adoption path was the byte-level intent decoder, which is
# retired: an ambiguous near-name now asks which record is meant instead of
# being silently repaired. That question is the honest answer, so it is what
# this gates.
for text in ("mark mlik as bought",
             "mark breead as bought",
             "mark juicee as bought"):
    r = ctl.handle(text)
    check("ambiguous typo asks instead of guessing: %r" % text,
          r.get("status") == "abstain" and r.get("reason") == "ambiguous"
          and bool(r.get("question")), r)

r = ctl.handle("add zebra to my shopping list")
check("shopping add stays in shopping and never reading",
      r.get("tool") == "shopping"
      and "reading" not in str(r).lower()
      and "beowulf" not in str(r).lower(), r)

r = ctl.handle("how much did i spend in total")
check("spending question stays in expenses",
      r.get("tool") == "expenses" and r.get("status") == "done", r)

r = ctl.handle("what is my wifi password")
check("password question is not routed to meds",
      r.get("tool") != "meds" and r.get("status") != "done", r)

r = ctl.handle("remind me to call mom at 5pm")
check("reminder is not routed to meds",
      r.get("tool") != "meds" and r.get("status") != "done", r)

print("\n%d checks, %d failed" % (checks, fails))
sys.exit(1 if fails else 0)
