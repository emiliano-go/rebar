"""Cross-session aggregation: each case names the general mechanism it pins.

Synthetic archives only - a dated conversation in the turn-heading format
the ingest writes. The mechanisms are the ones a multi-session question
needs: counting and summing across sessions and turns, deduplicating a
restated event, current state versus history, numeric/count/money
aggregation, update/supersession, and a cross-session evidence join.

The second half is invariance: the same mechanisms must survive a uniform
date shift, an entity rename, session order reversal, and an added
irrelevant session. An answer that only works for one calendar, one name
or one document order is a lookup, not reading.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "organ", "consumer"))
sys.path.insert(0, os.path.join(ROOT, "model"))

import consumer_aggregate as A  # noqa: E402

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:160]))
    if not ok:
        fails += 1


def archive(sessions):
    """[(date, [(role, text)])] -> [(span text, filename)] like the ingest."""
    out = []
    for i, (date, turns) in enumerate(sessions):
        text = "### s%03d.md (text)\n# Session s%03d - %s\n\n" % (i, i, date)
        for n, (role, turn) in enumerate(turns):
            text += "## %02d %s (%s)\n\n%s\n\n" % (n, role, date, turn)
        out.append((text, "s%03d.md" % i))
    return out


def ask(question, sessions, base="2023-06-01"):
    os.environ["REBAR_BASE_DATE"] = base
    return A.aggregate_answer(question, A.parse_turns(archive(sessions)))


def shift(sessions, days):
    import datetime as dt
    out = []
    for date, turns in sessions:
        d = (dt.date(*[int(x) for x in date.split("/")]) + dt.timedelta(days=days))
        out.append((d.strftime("%Y/%m/%d"), turns))
    return out


# ---------------------------------------------------------------- mechanisms

BIKE = [
    ("2023/05/01", [("User", "I bought a bike helmet for $120."),
                    ("User", "The bike lights were $40.")]),
    ("2023/05/05", [("User", "I got new bike lights, which were $40."),
                    ("User", "The bike chain cost me $25.")]),
]
gate("a money total sums across sessions and restatements",
     ask("How much total money have I spent on bike expenses?", BIKE) == "$185",
     ask("How much total money have I spent on bike expenses?", BIKE))

WEDDINGS = [
    ("2023/04/01", [("User", "My cousin Rachel's wedding was in August.")]),
    ("2023/05/01", [("User", "My friend Jen's wedding was last weekend.")]),
    ("2023/05/20", [("User", "My cousin Rachel's wedding was beautiful.")]),
]
gate("distinct events count once across sessions",
     ask("How many weddings have I attended?", WEDDINGS) == "2",
     ask("How many weddings have I attended?", WEDDINGS))

TANKS = [
    ("2023/04/01", [("User", "I now have 2 tanks.")]),
    ("2023/05/01", [("User", "I now have 3 tanks, after setting one up for a friend.")]),
]
gate("a current-state question reads the latest statement",
     ask("How many tanks do I currently have?", TANKS) == "3",
     ask("How many tanks do I currently have?", TANKS))

HISTORY = [
    ("2023/04/01", [("User", "I had 2 tanks then.")]),
    ("2023/05/01", [("User", "I now have 3 tanks.")]),
]
gate("a past-state question is not silently answered with the latest",
     ask("How many tanks did I have at first?", HISTORY) != "3",
     ask("How many tanks did I have at first?", HISTORY))

GIFTS = [
    ("2023/05/01", [("User", "I spent $120 on a gift for my brother.")]),
    ("2023/05/09", [("User", "I spent $80 on a gift for my coworker.")]),
]
gate("a numeric total joins evidence from two sessions",
     ask("What is the total amount I spent on gifts for my brother and coworker?",
         GIFTS) == "$200",
     ask("What is the total amount I spent on gifts for my brother and coworker?",
         GIFTS))

MUGS = [
    ("2023/05/01", [("User", "I paid $12 for each coffee mug for my coworkers.")]),
]
gate("an each/per question reads a unit price, not a total",
     ask("How much did I spend on each coffee mug?", MUGS) == "$12",
     ask("How much did I spend on each coffee mug?", MUGS))

TRIPS = [
    ("2023/04/02", [("User", "I just got back from a 3-day camping trip to Big Sur.")]),
    ("2023/04/20", [("User", "Last month I did a 5-day camping trip in Yellowstone.")]),
    # the same trip told again is one trip, not ten days
    ("2023/05/02", [("User", "That 5-day camping trip in Yellowstone was amazing.")]),
]
gate("a duration total sums spans across sessions, restatements once",
     ask("How many days did I spend camping in total?", TRIPS) == "8 days",
     ask("How many days did I spend camping in total?", TRIPS))

BREAKS = [
    ("2023/02/01", [("User", "I took a week-long break from social media.")]),
    ("2023/03/01", [("User", "I got back from a 10-day break from social media.")]),
]
gate("a week-long span is seven days in a day total",
     ask("How many days did I take social media breaks in total?", BREAKS)
     == "17 days",
     ask("How many days did I take social media breaks in total?", BREAKS))
gate("an elapsed 'ago' question is not summed into a total",
     ask("How many months ago did I book the hotel?", TRIPS) is None,
     ask("How many months ago did I book the hotel?", TRIPS))

# ---------------------------------------------------------------- invariance

def invariant(name, question, sessions, expected, transform):
    got = ask(question, transform(sessions))
    gate(name, got == expected, got)


invariant("a money total survives a +40 day date shift",
          "How much total money have I spent on bike expenses?", BIKE, "$185",
          lambda s: shift(s, 40))
invariant("a money total survives session order reversal",
          "How much total money have I spent on bike expenses?", BIKE, "$185",
          lambda s: list(reversed(s)))
invariant("a money total survives an irrelevant added session",
          "How much total money have I spent on bike expenses?", BIKE, "$185",
          lambda s: s + [("2023/05/20", [("User", "The bike shop was closed on Sunday."),
                                         ("Assistant", "That is inconvenient.")])])


def rename(sessions):
    return [(d, [(r, t.replace("Rachel", "Monica").replace("Jen", "Priya"))
                 for r, t in turns]) for d, turns in sessions]


invariant("an event count survives an entity rename",
          "How many weddings have I attended?", WEDDINGS, "2", rename)
invariant("an event count survives session order reversal",
          "How many weddings have I attended?", WEDDINGS, "2",
          lambda s: list(reversed(s)))
invariant("a current-state count survives a +55 day date shift",
          "How many tanks do I currently have?", TANKS, "3",
          lambda s: shift(s, 55))
invariant("a duration total survives a +40 day date shift",
          "How many days did I spend camping in total?", TRIPS, "8 days",
          lambda s: shift(s, 40))


def perturb(sessions):
    return sessions + [("2023/05/25", [
        ("User", "The tank museum was interesting, but I did not buy anything."),
        ("Assistant", "Museums are a good place to learn.")])]


invariant("a current-state count ignores an unrelated session",
          "How many tanks do I currently have?", TANKS, "3", perturb)

print("QA-AGGREGATE-%s (%d failed)" % ("OK" if not fails else "BROKEN", fails))
sys.exit(1 if fails else 0)
