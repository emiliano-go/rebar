#!/usr/bin/env python3
"""Gates for the value-completion organ.

Every gate is a property of the organ, not a benchmark number:

* a non-literal value is reconstructed from the request alone (dates, times,
  word numerals, currency, percent, polarity, enums, lists, objects, defaults),
* the output validates against the argument's own JSON Schema,
* the gate is deterministic and a learned weight table changes the score
  without changing the candidate set,
* ``complete_calls`` is zero-loss in shape: same calls, same names, no
  argument removed, and nothing changed when the gate refuses,
* the organ reads no gold label and no BFCL file.

Run:
  python3 organ/value_completion_test.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from organ import value_completion as V  # noqa: E402

fails = 0


def gate(name, cond, detail=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:160]))
    if not cond:
        fails += 1


def values(query, field, decl):
    return [c.value for c in V.generate_candidates(query, field, decl)]


# ------------------------------------------------------------ dates and times
date_decl = {"type": "string", "description": "The date, format yyyy-mm-dd."}
gate("month-first date",
     "2028-09-29" in values(
         "set the end date to the 29th of September, 2028", "end_date",
         date_decl))
gate("weekday + month-day-year",
     "2026-07-20" in values(
         "start date: Monday, July 20, 2026", "start_date", date_decl))
gate("ordinal day of a year",
     "2022-11-29" in values("set the before to the 333rd day of 2022",
                           "before", date_decl))
gate("relative date",
     "2029-07-20" in values(
         "set the due date to ten days after July 10, 2029", "due_date",
         date_decl))
gate("ISO date is preserved",
     "2028-09-29" in values("the date is 2028-09-29", "date", date_decl))
time_decl = {"type": "string", "description": "Time in 24-hour format HH:MM."}
gate("p.m. time is 24-hour",
     "21:00" in values("I'd like it at 9:00 p.m.", "start_time", time_decl))

# ------------------------------------------------------------------- numbers
num_decl = {"type": "integer", "description": "The number of visits."}
gate("word numeral", 441 in values(
    "the minimum visits is four hundred and forty-one", "minimum_visits",
    num_decl))
gate("word numeral with thousand", 1914 in values(
    "use one thousand nine hundred and fourteen for the year", "year",
    num_decl))
gate("magnitude", 1_200_000 in values(
    "the budget is $1.2M", "budget", {"type": "number"}))
gate("currency amount", 1200.5 in values(
    "it costs $1,200.50", "price", {"type": "number"}))
gate("percent keeps the figure and the fraction", {10, 0.1} <= set(
    values("a 10% increase", "increase", {"type": "number"})))
gate("unit conversion when the schema names the target",
     0.2 in values("convert 20 centimetres to metres", "length_m",
                   {"type": "number",
                    "description": "The length in metres."}))
gate("arithmetic sum", 95 in values(
    "the sum of 59 and 36 for the exercise time", "exercise_time",
    {"type": "number"}))
gate("average", 19 in values("set t to the average of 10, 18 and 29", "t",
                            {"type": "number"}))
gate("number range", [10, 12, 14, 16] in values(
    "use the numbers from ten to sixteen, counting up by two",
    "cash_flows", {"type": "array", "items": {"type": "float"}}))

# ------------------------------------------------------------------ booleans
bool_decl = {"type": "boolean", "description": "Whether to include it."}
gate("negated polarity",
     False in values("do not include the thresholds", "include",
                     bool_decl))
gate("leave-out phrase",
     False in values("leave out the transfer", "allow_transfer", bool_decl))
gate("imperative do is positive",
     True in values("please do show sequence", "show_sequence", bool_decl))
gate("field named in the request is true",
     True in values("the process is isothermal", "isothermal", bool_decl))

# ---------------------------------------------------------------------- enums
enum_decl = {"type": "string", "description": "The priority level.",
             "enum": ["low", "normal", "high"]}
gate("most severe is the top of the enum",
     "high" in values("the most severe level for the priority", "priority",
                      enum_decl))
gate("least severe is the bottom of the enum",
     "low" in values("the least severe level for the priority", "priority",
                     enum_decl))
gate("enum hint maps metric to celsius",
     "celsius" in values("the metric temperature scale", "unit",
                         {"type": "string", "enum": ["celsius",
                                                     "fahrenheit"]}))

# ---------------------------------------------------------- lists and objects
list_decl = {"type": "array", "items": {"type": "string"}}
gate("anchored list", ["gazpacho", "tacos", "ramen", "pancakes"] in values(
    "items: gazpacho, tacos, ramen and pancakes", "items", list_decl))
obj_decl = {"type": "object", "properties": {
    "name": {"type": "string"}, "is_private": {"type": "boolean"}},
    "required": ["name"]}
gate("anchored object", {"name": "my-repo", "is_private": True} in values(
    "name is my-repo and is private is true", "update_data", obj_decl))

# ------------------------------------------------------------------- defaults
default_decl = {"type": "string", "description": "The unit.",
                "default": "metric"}
gate("declared default is a candidate",
     "metric" in values("nothing about units here", "unit", default_decl))

# ------------------------------------------------------------- gating policy
gate("candidate values validate against the schema",
     all(V._valid_value(c.value, num_decl)
         for c in V.generate_candidates("ten visits", "visits", num_decl)))
gate("generation is deterministic",
     [c.key() for c in V.generate_candidates("ten visits", "visits",
                                            num_decl)] ==
     [c.key() for c in V.generate_candidates("ten visits", "visits",
                                            num_decl)])
learned = V.ValueGate({name: (1.0 if name == "heuristic" else 0.0)
                       for name in V.FEATURES})
prior = V.ValueGate()
cands = V.generate_candidates(
    "the sum of 59 and 36 for the exercise time", "exercise_time",
    {"type": "number"})
ctx = {"query": "the sum of 59 and 36 for the exercise time",
       "field": "exercise_time", "decl": {"type": "number"},
       "candidates": cands, "required": True, "current": None}
gate("a learned weight table changes the ranking",
     [c.key() for c in learned.rank(list(cands), ctx)] !=
     [c.key() for c in prior.rank(list(cands), ctx)])

specs = {"do_thing": {"name": "do_thing", "parameters": {
    "type": "dict", "properties": {
        "when": {"type": "string", "description": "date, yyyy-mm-dd"},
        "count": {"type": "integer"}},
    "required": ["when", "count"]}}}
call = [{"do_thing": {"when": "the 29th of September, 2028", "count": 3}}]
refusing = V.ValueGate({name: -50.0 for name in V.FEATURES},
                       add_threshold=0.99, replace_threshold=0.99)
out, report = V.complete_calls(
    "on the 29th of September, 2028 do it 3 times", call, specs, gate=refusing)
gate("a refusing gate changes nothing", out == call, report)
gate("the call count and names are preserved", len(out) == 1 and
     list(out[0]) == ["do_thing"])
out2, report2 = V.complete_calls(
    "on the 29th of September, 2028 do it 3 times", call, specs,
    gate=V.ValueGate())
gate("an accepting gate never removes an argument",
     set(out2[0]["do_thing"]) >= set(call[0]["do_thing"]), report2)
gate("an existing argument is not replaced without evidence",
     out2[0]["do_thing"]["count"] == call[0]["do_thing"]["count"] or
     V._value_key(out2[0]["do_thing"]["count"]) ==
     V._value_key(3), out2)

# ------------------------------------------------------------------- sources
gate("the organ stores no gold label or eval-answer field",
     not any(w in open(V.__file__, encoding="utf-8").read().lower()
             for w in ("ground_truth", "possible_answer")))

print()
print("value_completion_test: %d failure(s)" % fails)
sys.exit(1 if fails else 0)
