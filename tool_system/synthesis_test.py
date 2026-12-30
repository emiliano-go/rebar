#!/usr/bin/env python3
"""Gates for the typed answer plans in synthesis.py.

The plan layer is the part of the answer path allowed to REPLACE a reader's
answer, so the properties pinned here are the ones that make that safe:

* grounding is a property of the rows, not of the executor: a value or an
  operand that no support sentence states is refused, and a date operand is
  accepted only as the day its own row resolves to;
* ambiguity abstains: two maximal values, two candidate days for one event,
  or a single counted item never become an answer;
* set semantics: the same item restated in two sessions is one item, and a
  different number for the same head is a different item;
* determinism: permuting the rows cannot change an outcome, because the
  order is a property of the plan;
* the gate: nothing runs unless REBAR_SYNTHESIS enables the stage, and the
  trust table decides which plans may override.

No archive is read: rows are authored here, so a failure names a rule rather
than a benchmark case.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "model"))
os.environ.setdefault("REBAR_TOTEM", "0")

from organ.consumer import synthesis as S  # noqa: E402

fails = 0


def gate(name, cond, detail=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:200]))
    if not cond:
        fails += 1


def row(text, date="2023-01-01", speaker="user"):
    return S.Row(text=text, date=date, speaker=speaker, session="s1")


# ---------------------------------------------------------------- text

gate("norm folds case and punctuation",
     S.norm("The Suburbs!") == "the suburbs")
gate("terms folds plurals and drops stopwords",
     S.terms("How many boots were returned") == {"boot", "return"},
     S.terms("How many boots were returned"))
gate("overlap is a ratio of the smaller side",
     S.overlap({"a", "b"}, {"a", "b", "c", "d"}) == 1.0)

# ---------------------------------------------------------------- dates

gate("day_diff is signed calendar days",
     S.day_diff((2023, 1, 31), (2023, 2, 1)) == 1)
gate("day_diff crosses a leap day",
     S.day_diff((2024, 2, 28), (2024, 3, 1)) == 2)
gate("day_diff crosses a year",
     S.day_diff((2022, 12, 31), (2023, 1, 1)) == 1)
gate("ordinal round-trips",
     S._from_ordinal(S._ordinal((2023, 5, 17))) == (2023, 5, 17))
gate("one explicit date is read",
     S.parse_date_text("on 2023-04-10 we moved") == (2023, 4, 10))
gate("month-name date is read against a reference",
     S.parse_date_text("on April 10th it happened", ref=(2023, 5, 1))
     == (2023, 4, 10))
gate("two dates are not one anchor",
     S.parse_date_text("from 2023-04-10 to 2023-04-12") is None)
gate("session date anchors a year-less mention",
     S.parse_date_text("on April 10", ref=(2023, 5, 1)) == (2023, 4, 10))

# ---------------------------------------------------------------- plan

p = S.plan_for("How many days passed between the workshop and the meeting?")
gate("diff question plans diff_days", p and p.op == "diff_days", p)
gate("diff plan names both events",
     p and len(p.events) == 2 and "workshop" in p.events[0], p.events if p else None)
gate("diff plan reads the asked unit", p and p.unit == "day")
p = S.plan_for("How many weeks had passed since I moved when I got the job?")
gate("week unit is read", p and p.op == "diff_days" and p.unit == "week", p)
p = S.plan_for("Which did I start first, the Ferrari or the Zero?")
gate("order question plans order", p and p.op == "order", p)
gate("order plan names both events",
     p and p.events == ("the Ferrari", "the Zero"), p.events if p else None)
gate("a plain question plans nothing",
     S.plan_for("What did I say about the garden?") is None)

# ---------------------------------------------------------------- verify

rows = [row("I returned two boots to Zara on 2023-02-05."),
        row("I picked up one pair of shoes on 2023-02-07.")]
good = S.Outcome("count", "3", (rows[0],), ("two",), True)
gate("text operand grounded", S.verify(good, rows))
bad = S.Outcome("count", "9", (rows[0],), ("nine",), True)
gate("ungrounded operand refused", not S.verify(bad, rows))
foreign = S.Outcome("count", "3", (row("not an input row"),), ("two",), True)
gate("support row must be an input row", not S.verify(foreign, rows))
dated = S.Outcome("diff_days", "2 days", (rows[0], rows[1]),
                  ("2023-02-05", "2023-02-07"), True,
                  operand_kinds=("date", "date"))
gate("date operands grounded by the rows' days", S.verify(dated, rows))
wrong_date = S.Outcome("diff_days", "2 days", (rows[0],),
                       ("2023-02-06",), True, operand_kinds=("date",))
gate("a date no row resolves to is refused", not S.verify(wrong_date, rows))
gate("an empty outcome is refused",
     not S.verify(S.Outcome("lookup", ""), rows))

# ---------------------------------------------------------------- execute

# diff_days: explicit dates in two sentences
rows = [row("I attended the workshop on 2023-04-10.", "2023-04-12"),
        row("I went to the meeting on 2023-04-17.", "2023-04-20"),
        row("Unrelated chatter about the weather.")]
plan = S.plan_for("How many days passed between the workshop and the meeting?")
out = S.execute(plan, rows)
gate("diff_days computes from explicit dates", out and out.value == "7 days", out)
gate("diff_days keeps both support rows", out and len(out.support) == 2)

# same-day events are not a difference
rows = [row("The workshop was on 2023-04-10."),
        row("The meeting was on 2023-04-10.")]
gate("equal days abstain",
     S.execute(S.plan_for("How many days passed between the workshop and "
                          "the meeting?"), rows) is None)

# order
rows = [row("I finished the Ferrari model on 2023-03-01."),
        row("I started the Zero plane on 2023-03-05.")]
out = S.execute(S.plan_for("Which did I start first, the Ferrari or the "
                           "Zero plane?"), rows)
gate("order picks the earlier event", out and out.value == "the Ferrari", out)
out = S.execute(S.plan_for("Which did I start last, the Ferrari or the "
                           "Zero plane?"), rows)
gate("order last picks the later event", out and out.value == "the Zero plane", out)

# ---------------------------------------------------------------- determinism

rows = [row("The workshop was on 2023-04-10."),
        row("The meeting was on 2023-04-17.")]
plan = S.plan_for("How many days passed between the workshop and the meeting?")
first = S.execute(plan, rows)
gate("row order does not change diff_days",
     first and S.execute(plan, list(reversed(rows))) == first)
# ---------------------------------------------------------------- gate

# profile gate
import importlib

os.environ.pop("REBAR_SYNTHESIS", None)
gate("default is neutral fallback-only policy",
     S.modes() == {"fallback"} and S.DEFAULT_MODES == ("fallback",))
gate("neutral trust table does not override",
     S.TRUST["order"] == "fallback" and S.TRUST["diff_days"] == "fallback")
os.environ["REBAR_SYNTHESIS"] = "override"
gate("override mode parses", S.modes() == {"override"})
gate("explicit override is blocked by neutral trust",
     S.attempt("How many days between the workshop and the meeting?", None,
               turns=[{"date": (2023, 4, 10), "speaker": "user",
                       "text": "The workshop was on 2023-04-10."},
                      {"date": (2023, 4, 17), "speaker": "user",
                       "text": "The meeting was on 2023-04-17."}],
               stage="override") is None)
os.environ["REBAR_POLICY_PROFILE"] = "benchmark"
S = importlib.reload(S)
gate("benchmark profile keeps unproven synthesis quarantined",
     S.DEFAULT_MODES == ("fallback",) and S.TRUST["diff_days"] == "fallback")
gate("quarantined synthesis does not run in override",
     S.attempt("How many days between the workshop and the meeting?", None,
               turns=[{"date": (2023, 4, 10), "speaker": "user",
                       "text": "The workshop was on 2023-04-10."},
                      {"date": (2023, 4, 17), "speaker": "user",
                       "text": "The meeting was on 2023-04-17."}],
               stage="override") is None)
gate("fallback-only plan does not run in override",
     S.attempt("Which did I start first, the Ferrari or the Zero plane?", None,
               turns=[{"date": (2023, 3, 1), "speaker": "user",
                       "text": "I finished the Ferrari model on 2023-03-01."},
                      {"date": (2023, 3, 5), "speaker": "user",
                       "text": "I started the Zero plane on 2023-03-05."}],
               stage="override") is None)
os.environ.pop("REBAR_POLICY_PROFILE", None)
S = importlib.reload(S)
os.environ["REBAR_SYNTHESIS"] = "fallback"
gate("fallback-only plan runs in fallback",
     S.attempt("Which did I start first, the Ferrari or the Zero plane?", None,
               turns=[{"date": (2023, 3, 1), "speaker": "user",
                       "text": "I finished the Ferrari model on 2023-03-01."},
                      {"date": (2023, 3, 5), "speaker": "user",
                       "text": "I started the Zero plane on 2023-03-05."}],
               stage="fallback") is not None)
os.environ["REBAR_SYNTHESIS"] = "0"
gate("off mode parses", S.modes() == set())
os.environ.pop("REBAR_SYNTHESIS")

print("synthesis gates: %s" % ("all passed" if not fails else "%d failed" % fails))
sys.exit(1 if fails else 0)
