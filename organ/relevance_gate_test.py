#!/usr/bin/env python3
"""Gates for the deterministic relevance gate.

Every gate is a property of the gate, not a benchmark number:

* a clear request names the tool it needs; an unrelated one names none,
* code to write and prose to read are not tool requests,
* an opposite operation (freezing vs boiling, logout vs login) is a conflict,
* a planned call is kept only when its required values are grounded,
* a proposal binds only values the request states or declared defaults,
* the same text and menu decide the same way regardless of menu order,
* an empty menu is an abstention, never a crash,
* nothing in the module reads a gold label, a checker state or a category.

Run:
  python3 organ/relevance_gate_test.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from organ import relevance_gate as G  # noqa: E402

fails = 0


def gate(name, cond, detail=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:200]))
    if not cond:
        fails += 1


def spec(name, description, required=(), props=None, **extra):
    body = {"name": name, "description": description,
            "parameters": {"type": "dict", "required": list(required),
                           "properties": props or {}}}
    body.update(extra)
    return body


HOTEL = spec(
    "book_hotel", "Books a hotel room in a city for a number of nights.",
    required=["city", "nights"],
    props={"city": {"type": "string", "description": "City of the hotel."},
           "nights": {"type": "integer", "description": "Nights to stay."},
           "breakfast": {"type": "boolean", "default": False,
                         "description": "Include breakfast."}})
WEATHER = spec(
    "get_current_weather", "Retrieves the current weather for a location.",
    required=["location"],
    props={"location": {"type": "string", "description": "City and state."},
           "unit": {"type": "string", "enum": ["celsius", "fahrenheit"],
                    "default": "fahrenheit"}})
EMAIL = spec(
    "send_email", "Sends an email message to a recipient.",
    required=["to", "body"],
    props={"to": {"type": "string", "description": "Recipient email."},
           "body": {"type": "string", "description": "Message body."}})
BOIL = spec(
    "calculate_boiling_point", "Calculates the boiling point of a substance.",
    required=["substance", "pressure"],
    props={"substance": {"type": "string", "description": "The substance."},
           "pressure": {"type": "number", "description": "Pressure in kPa."}})
LOGIN = spec(
    "user_authentication.login", "Logs a user in with a username and password.",
    required=["username", "password"],
    props={"username": {"type": "string", "description": "The user name."},
           "password": {"type": "string", "description": "The password."}})
MENU = {"book_hotel": HOTEL, "get_current_weather": WEATHER,
        "send_email": EMAIL, "calculate_boiling_point": BOIL,
        "user_authentication.login": LOGIN}

g = G.RelevanceGate(MENU)

# ------------------------------------------------------------- decisions
d = g.decide("Book me a hotel in Paris for three nights")
gate("a clear request calls its tool", d.should_call and d.tool == "book_hotel",
     d)

d = g.decide("Write python code that adds two numbers")
gate("code to write is not a tool request",
     not d.should_call and d.why == "no_action", d)

d = g.decide("Tell me a joke")
gate("an unrelated request names no tool", not d.should_call, d)

d = g.decide("What is the freezing point of water at 10 kPa?")
gate("an opposite operation is a conflict",
     not d.should_call and d.why == "action_not_allowed", d)

d = g.decide("Could you log me out?")
gate("logout against a login tool is a conflict",
     not d.should_call or d.tool != "user_authentication.login", d)

d = G.RelevanceGate({}).decide("Book me a hotel in Paris")
gate("an empty menu abstains instead of crashing",
     not d.should_call and d.why == "no_tool", d)

# ------------------------------------------------------------- veto
kept, verdicts = g.veto(
    "Book me a hotel in Paris for three nights",
    [{"book_hotel": {"city": "Paris", "nights": 3}}])
gate("a grounded, complete call is kept", len(kept) == 1 and not verdicts[0].why,
     verdicts)

kept, verdicts = g.veto("Book me a hotel in Paris",
                       [{"book_hotel": {"city": "Paris"}}])
gate("a call missing a required argument is dropped",
     not kept and verdicts[0].why == "missing_required", verdicts)

kept, verdicts = g.veto("Book me a hotel in Paris",
                       [{"book_hotel": {"city": "Berlin", "nights": 3}}])
gate("a required value the request never states is dropped",
     not kept and verdicts[0].why == "ungrounded_value", verdicts)

kept, verdicts = g.veto("What is the weather in Paris?",
                       [{"book_hotel": {"city": "Paris", "nights": 3}}])
gate("a call to a tool the gate did not choose is dropped",
     not kept and verdicts[0].why, verdicts)

kept, verdicts = g.veto("What is the weather in Paris?",
                       [{"nowhere_tool": {}}])
gate("an unknown tool is dropped", not kept and verdicts[0].why == "no_tool",
     verdicts)

# ------------------------------------------------------------- proposal
p = g.propose("Send an email to bob@example.com saying hello")
gate("a proposal binds the stated span", p and p.get("send_email", {}).get(
    "to") == "bob@example.com", p)
gate("a proposal never invents an unstated required value",
     p and "body" not in p.get("send_email", {}), p)

p = g.propose("Book me a hotel in Paris for three nights")
gate("a proposal uses a declared default",
     p and p.get("book_hotel", {}).get("breakfast") is False, p)
gate("a proposal binds a stated number",
     p and str(p.get("book_hotel", {}).get("nights")) == "3", p)

p = g.propose("Write python code that adds two numbers")
gate("no proposal for code", p is None, p)

# ------------------------------------------------------------- invariants
q = "Could you send an email to bob@example.com with the subject?"
d1 = G.RelevanceGate(MENU).decide(q)
d2 = G.RelevanceGate(dict(reversed(list(MENU.items())))).decide(q)
gate("menu order does not change the decision", d1 == d2, (d1, d2))
gate("the same input decides the same way twice", g.decide(q) == g.decide(q))

before = repr(MENU)
g.veto("Book me a hotel in Paris", [{"book_hotel": {"city": "Paris"}}])
g.propose("Book me a hotel in Paris")
gate("the gate does not mutate its specs", repr(MENU) == before)

tuple_menu = {"book_hotel": (HOTEL, {"city": "city"}, [])}
gate("the BFCL (spec, arg_map, dropped) form is accepted",
     G.RelevanceGate(tuple_menu).decide(
         "Book me a hotel in Paris").tool == "book_hotel")

# ------------------------------------------------------------- source audit
src = open(os.path.join(HERE, "relevance_gate.py"), encoding="utf-8").read()
gate("the module reads no benchmark record",
     not any(w in src for w in ("possible_answer", "inst[", "correct_count")))
gate("no entry point takes a category or a label",
     "category" not in G.RelevanceGate.__init__.__code__.co_varnames
     and "category" not in G.RelevanceGate.decide.__code__.co_varnames
     and "gold" not in G.RelevanceGate.decide.__code__.co_varnames)

print()
print("%d failed" % fails)
sys.exit(1 if fails else 0)
