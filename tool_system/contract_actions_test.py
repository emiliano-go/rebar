#!/usr/bin/env python3
"""The command family of a registry template is read from its shape, not its nouns.

`organ.contract._template_action` decides which family a template can serve,
and the family gate refuses a repaired sentence when its template has no
family. The shopping add template was classified as a query because the noun
"list" in its literal tail matched the query cue, so the add family had no
registry template and every repaired add sentence was refused by the contract.
The cue is now anchored to the start of the template and slots are stripped
before matching.

These gates hold that classification to behaviour across the whole shipped
registry, not just shopping:

  a. every registry template that opens with an add verb is an add template
  b. a query template is a question: every template that opens with a query
     word is query, and nothing else is
  c. the shipped shopping add template survives the family gate for "add"
  d. end to end: a typo'd add sentence is repaired once, kept as a lesson, and
     answered the second time without asking the decoder
  e. the battery templates keep the tools and actions the contract declares
  f. no template carries an action its own tool does not declare

Gate d feeds the fallback the abstain the doorman produces for a shopping
sentence: the exact words "add mlik to my lst" route to no tool by themselves,
so the interesting path starts once the tool is known, which is the same entry
point songe_loop_test measures.

Run with:
    python3 tool_system/contract_actions_test.py
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

WORK = tempfile.mkdtemp(prefix="contract_actions_")
os.environ["REBAR_DATA_ROOT"] = WORK
os.environ["REBAR_TOTEM"] = "0"
os.environ["REBAR_DECODER"] = "1"

from organ import contract, decoder  # noqa: E402
from organ.hybrid import templates_from_specs  # noqa: E402

checks = 0
fails = 0


def gate(name, ok, note=""):
    global checks, fails
    checks += 1
    print("%s %s%s" % ("PASS" if ok else "FAIL", name,
                       ("  <- " + str(note)[:260]) if not ok and note else ""))
    if not ok:
        fails += 1


from rebartools.mcp_client import mcp_home

with open(os.path.join(mcp_home(), "tools_registry.json")) as _fh:
    SPECS = json.load(_fh)["tools"]
REGISTRY_TEMPLATES = templates_from_specs(SPECS)
ALL_TEMPLATES = decoder.battery_templates() + REGISTRY_TEMPLATES

ADD_LEADS = ("add", "put", "grab", "note", "toss", "pick")
QUERY_LEADS = ("what", "how much", "how many", "show", "list", "read",
               "which", "who", "when", "where")


def opens_with(template, leads):
    return template.strip().lower().startswith(leads)


# a. the add family: a template that opens with an add verb is an add template
add_templates = [t for t in REGISTRY_TEMPLATES if opens_with(t, ADD_LEADS)]
wrong = [(t, contract._template_action(t)) for t in add_templates
         if contract._template_action(t) != "add"]
gate("the registry ships add templates", bool(add_templates),
     len(add_templates))
gate("every registry template that opens with an add verb is add",
     not wrong, wrong)

# b. the query family: a query template is a question, and every question is
#    one. The second half is what the shopping noun "list" broke.
query_templates = [t for t in ALL_TEMPLATES if opens_with(t, QUERY_LEADS)]
not_query = [(t, contract._template_action(t)) for t in query_templates
             if contract._template_action(t) != "query"]
query_without_lead = [t for t in ALL_TEMPLATES
                      if contract._template_action(t) == "query"
                      and not opens_with(t, QUERY_LEADS)]
gate("the shipped templates include questions", bool(query_templates),
     len(query_templates))
gate("every template that opens with a query word is query",
     not not_query, not_query)
gate("nothing that is not a question is classified query",
     not query_without_lead, query_without_lead)

# c. the family gate offers the shipped shopping add template for an add
#    request. This is the bug's own sentence: before the fix the template was
#    a query, so the add family was empty and this list was None.
allowed = contract.allowed_templates(
    "add mlik to my shopping list",
    {"tool": "shopping", "action": "add"}, ALL_TEMPLATES, SPECS)
gate("the shipped shopping add template survives the family gate",
     allowed is not None and "add {item} to my shopping list" in allowed,
     allowed)

# d. end to end: one repair, one lesson, and the second turn costs no decoder
import intent_decoder  # noqa: E402
import rebartools.tool_ctl as tool_ctl  # noqa: E402

DECODED = []
ANSWER = {}


def fake_decode(text, max_new=200, constrain=None):
    DECODED.append(text)
    return ANSWER.get(text.lower().strip(), text)  # identity = no proposal


intent_decoder.decode = fake_decode
intent_decoder.available = lambda: True

CTL_ROOT = tempfile.mkdtemp(prefix="contract_actions_ctl_")
ctl = tool_ctl.ToolCtl(user="probe", data=CTL_ROOT)
TEXT = "add mlik to my lst"
ANSWER[TEXT] = "add milk to my shopping list"
ABSTAIN = {"status": "abstain", "reason": "no_action", "tool": "shopping"}

first = ctl._intent_fallback(TEXT, dict(ABSTAIN))
gate("the typo'd add sentence reaches a shopping answer",
     first.get("status") == "done" and first.get("tool") == "shopping",
     first)
gate("the decoder is asked exactly once for it", DECODED == [TEXT], DECODED)
gate("the accepted repair is kept as a lesson",
     ctl._learned_repair(TEXT) == "add milk to my shopping list",
     ctl.learned_repairs())

DECODED.clear()
second = ctl._intent_fallback(TEXT, dict(ABSTAIN))
gate("the same words answer again without the decoder", DECODED == [],
     DECODED)
gate("the second answer is the learned repair",
     second.get("proposed_by") == "learned repair"
     and second.get("tool") == "shopping", second)

# e. the battery templates keep the tools and actions the contract declares
battery = list(contract._BATTERY)
infos = {i.template: i for i in contract.template_infos(battery, SPECS)}
drift = [(t, contract._BATTERY[t], (infos[t].tool if t in infos else None,
                                   infos[t].action if t in infos else None))
         for t in battery
         if t not in infos
         or (infos[t].tool, infos[t].action) != contract._BATTERY[t]]
gate("every battery template is reported by template_infos",
     len(infos) == len(battery), (len(infos), len(battery)))
gate("battery templates keep their declared tool and action", not drift,
     drift)

# f. the registry-wide sweep: a template's family must be one its own tool
#    declares. The label-to-action mapping is the registry's own vocabulary.
IMPLIED_ACTION = {"add": "create", "record": "create", "log": "create",
                  "schedule": "create", "remember": "create",
                  "remove": "delete", "query": "query"}
disagreements = []
for spec in SPECS:
    declared = spec.get("actions") or []
    for template in templates_from_specs([spec]):
        action = contract._template_action(template)
        implied = IMPLIED_ACTION.get(action)
        if implied is not None and implied not in declared:
            disagreements.append(
                (spec["name"], template, action, implied, declared))
gate("no template carries an action its own tool does not declare",
     not disagreements, disagreements)

print("\n%d gate(s), %d failed" % (checks, fails))
# A repaired filing must reach its family. "i took my aspirin" is how meds are
# logged; before the cue recognised "took" it classified as no family at all
# and the contract refused the repaired sentence as "no matching template".
from organ.contract import _template_action as _act
for _t in ("i took my {title}", "i took my {title} at {time}"):
    gate("the meds template %r is a log filing" % _t, _act(_t) == "log", _act(_t))
gate("a meds question is still a query",
     _act("what meds did i take") == "query", _act("what meds did i take"))

print("CONTRACT-ACTIONS-OK" if not fails else "CONTRACT-ACTIONS-FAILED")
sys.exit(1 if fails else 0)
