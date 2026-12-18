#!/usr/bin/env python3
"""A call is one argument set: several arguments, one record.

The failure this pins is the half-call: "a triangle with a base of 10 and
height of 5" used to be split on "and" into two records, one holding the
base and one the height, so neither was the call the sentence asked for.
The same split turned "a=1, b=-3, c=2" into three records that each carried
the first argument. A call-shaped tool (one with its own verbs) therefore
merges pieces that fill different fields, and only a field stated twice
with different values is more than one call.

Also pinned here, as held-out phrasings rather than the bench sentences
that found them:
  - "a=1" and "a: 1" and "a = 1" all bind the argument (a separator with
    no space after it is still a separator),
  - a written count ("two numbers") is not an argument,
  - a number carrying the unit its field's description names binds to
    that field, not to declaration order.

Run with the sibling checkout importable:
    PYTHONPATH=/path/to/rebar-mcp python3 call_args_test.py
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SIBLING = os.path.abspath(os.path.join(HERE, "..", "..", "rebar-mcp"))
if SIBLING not in sys.path:
    sys.path.insert(0, SIBLING)
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.setdefault("REBAR_DECODER", "0")

try:
    from rebar_mcp_server import testing as _testing
except Exception as exc:  # pragma: no cover - the sweep reports the skip
    print("call_args: cannot import the engine (%s)" % exc)
    print("CALL-ARGS-SKIP")
    sys.exit(0)

FAILS = []


def gate(name, cond, detail=""):
    print("  %-62s %s %s" % (name, "ok" if cond else "FAIL",
                             (str(detail)[:160] if not cond else "")))
    if not cond:
        FAILS.append(name)


def call_tool(name, fields, meta=None, nouns=(), keywords=()):
    return {
        "name": name,
        "keywords": [name] + list(keywords),
        "strong_keywords": [name],
        "verbs": {"create": ["find", "calculate", "solve", "compute"]},
        "archive": name + ".json",
        "actions": ["create"],
        "fields": fields,
        "id_prefix": "p",
        "nouns": {"specific": list(nouns), "generic": []},
        "field_meta": meta or {},
    }


def one(registry, text):
    ctl = _testing.engine_ctl(user="callargs",
                             data=tempfile.mkdtemp(prefix="call-args-"),
                             registry={"tools": registry})
    r = ctl.handle(text)
    recs = r.get("records") or ([r["record"]] if r.get("record") else [])
    return r, recs


QUAD = call_tool(
    "algebra_quadratic_roots",
    {"a": "number@a", "b": "number@b", "c": "number@c"},
    {"a": {"description": "the coefficient a"},
     "b": {"description": "the coefficient b"},
     "c": {"description": "the coefficient c"}},
    nouns=("quadratic", "roots"), keywords=("quadratic", "roots", "coefficients"))
TRI = call_tool(
    "calculate_triangle_area",
    {"base": "number@base", "height": "number@height"},
    {"base": {"description": "the base length"},
     "height": {"description": "the height"}},
    nouns=("triangle", "area"), keywords=("triangle", "area"))
KIN = call_tool(
    "kinematics_solve",
    {"distance": "number@distance", "time": "number@time"},
    {"distance": {"description": "distance travelled in kilometers"},
     "time": {"description": "elapsed time in seconds"}},
    nouns=("kinematics", "car"), keywords=("kinematics", "car", "travels"))
GCD = call_tool(
    "greatest_common_divisor",
    {"number1": "number@number1", "number2": "number@number2"},
    {"number1": {"description": "the first number"},
     "number2": {"description": "the second number"}},
    nouns=("divisor", "gcd"), keywords=("divisor", "gcd", "greatest"))

print("call_args: one call, several arguments")

# 1. Five ways to state the same argument, including no space after "=".
for text in ("Find the roots of a quadratic with a=1, b=-3, c=2.",
             "Find the roots of a quadratic with a = 1, b = -3, c = 2.",
             "Find the roots of a quadratic with a:1, b:-3, c:2.",
             "Solve the quadratic roots where a=1 b=-3 c=2"):
    r, recs = one([QUAD], text)
    ok = (len(recs) == 1 and recs[0].get("a") == 1
          and recs[0].get("b") == -3 and recs[0].get("c") == 2)
    gate("one record carries every argument (%s)" % text[:34], ok, recs)

# 2. "and" between two different arguments is one call, not two records.
for text in ("Find the area of a triangle with a base of 10 and height of 5.",
             "Calculate the area of a triangle, base 10, height 5"):
    r, recs = one([TRI], text)
    gate("base and height land on one record (%s)" % text[:30],
         len(recs) == 1 and recs[0].get("base") == 10
         and recs[0].get("height") == 5, recs)

# 3. A count word is not a value: "two numbers, say 36 and 48".
r, recs = one([GCD], "Find the GCD of two numbers, say 36 and 48.")
gate("a written count is not an argument",
     len(recs) == 1 and recs[0].get("number1") == 36
     and recs[0].get("number2") == 48, recs)

# 4. A number carrying a described unit binds to that field, whatever order
#    the fields are declared in (distance is declared first).
r, recs = one([KIN], "A car travels for 5 seconds and covers 10 kilometers.")
gate("unit words bind their own field",
     len(recs) == 1 and recs[0].get("time") == 5
     and recs[0].get("distance") == 10, recs)

if FAILS:
    print("CALL-ARGS-FAILED: %d gate(s)" % len(FAILS))
    sys.exit(1)
print("CALL-ARGS-OK")
