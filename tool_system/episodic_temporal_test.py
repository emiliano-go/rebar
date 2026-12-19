"""Temporal mechanisms of the episodic path, with invariance checks.

The archive's clock is text: "mid-February" said in a March session, "two
weeks ago" in a question, "last Saturday" in a remark. These checks pin the
calendar reader and the ordering/duration machinery that consumes it on
small synthetic transcripts - no benchmark row, no answer lookup - and
then re-run each scenario under a transformation that must NOT change the
answer:

  * date shift      every session and question date moves by the same
                    offset (relative expressions move with them),
  * rename          the entities change name, the structure does not,
  * order reversal  the sessions are retrieved in the opposite order,
  * paraphrase      the question is rewritten with synonyms.

An invariance failure is the interesting one: it means the mechanism is
keyed to a surface detail instead of to the relation it claims to read.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from organ.consumer import consumer_calendar as C       # noqa: E402
from organ.consumer import consumer_episodic as E       # noqa: E402

fail = 0


def check(name, got, want):
    global fail
    if got != want:
        fail += 1
        print("FAIL %-52s got %r want %r" % (name, got, want))
    else:
        print("ok   %-52s %r" % (name, got))


def turn(speaker, date, text, rank=0, file=None):
    return {"rank": rank, "file": file or ("s%03d.md" % rank),
            "session": "s%d" % rank, "speaker": speaker,
            "date": E._date_key(date), "date_text": date, "text": text}


def shift_turns(turns, days):
    out = []
    for t in turns:
        d = C.add_days(t["date"], days)
        out.append(dict(t, date=d,
                        date_text="%04d/%02d/%02d (shifted)" % d))
    return out


# ---- calendar reading ----------------------------------------------------

ref = (2023, 3, 10)
check("mid-February is a range around the 15th",
      [(m["date"], m["precision"]) for m in C.mentions("in mid-February", ref)],
      [((2023, 2, 15), "range")])
check("explicit month day", C.first_date("washed it on February 27th", ref),
      (2023, 2, 27))
check("day before month", C.first_date("the 3rd of June", ref), (2022, 6, 3))
check("two weeks ago", C.first_date("I mentioned it two weeks ago", ref),
      (2023, 2, 24))
check("last Saturday is the most recent one",
      C.first_date("last Saturday we had dinner", ref), (2023, 3, 4))
check("a weekday beside a date is a qualifier, not a second day",
      [m["text"] for m in C.mentions("Monday, February 27th", ref)],
      ["February 27th"])
check("a month alone is past-first", C.first_date("I moved here in June", ref),
      (2022, 6, 15))
check("an interval reads forward",
      [m["date"] for m in C.mentions("between March and May", ref)],
      [(2023, 3, 15), (2023, 5, 15)])
check("a clock time with meridiem", C.clock_times("I wake at 6:45 AM"),
      [(6, 45)])
check("a 24h clock time", C.clock_times("around 22:50 we stopped"),
      [(22, 50)])

# a conversation writes "3/1", not "2023/03/01": the month comes first and a
# missing year is read from the reference, past-first like every other date
check("short numeric date", C.first_date("I saw the house on 3/1", ref),
      (2023, 3, 1))
check("short numeric date rolls back when future",
      C.first_date("since I started on 2/15", ref), (2023, 2, 15))
check("short numeric date with a two-digit year",
      C.first_date("signed on 2/15/22", ref), (2022, 2, 15))
check("an impossible month is not a date",
      C.first_date("we are open 24/7", ref), None)

# ---- event dating: a stated date beats an inherited one -----------------
# The session says when the topic was discussed; only the sentence can say
# when the event happened. A better lexical match must not hide that.
DATED = [
    turn("user", "2023/03/02 (Thu) 10:00",
         "Congratulations on finally finding the house you love!", rank=0),
    turn("user", "2023/03/02 (Thu) 10:05",
         "I saw a house I really love on 3/1.", rank=1),
]
_ment = E._mentioned(DATED, "find a house I loved", (), (2023, 3, 2), "user")
check("a stated date outranks an inherited session date",
      E._pick_date(_ment, mode="best"), (2023, 3, 1))

# months clamp instead of overflowing (31 Jan -> 28 Feb)
check("month shift clamps the day", C.add_months((2023, 3, 31), -1),
      (2023, 2, 28))

# a malformed stamped date is an unknown shift, never a crash: a real repo
# ingest died on a document whose date read as the 30th of February
check("invalid reference date shifts to nothing",
      C.add_days((2026, 2, 30), 1), None)
check("no reference date shifts to nothing", C.add_days(None, 1), None)
check("an invalid reference yields no day mention",
      C.mentions("I will do it tomorrow", (2026, 2, 30)), [])

# a day count is calendar days: it does not lose an hour to DST
check("days across the US DST change",
      C.day_diff((2023, 3, 10), (2023, 3, 14)), 4)
check("days across the EU DST change",
      C.day_diff((2023, 3, 24), (2023, 3, 28)), 4)

check("a span is read in calendar units",
      C.human_span((2018, 6, 1), (2023, 3, 1)), "4 years and 9 months")
check("Easter is computed, not tabled", C._holiday("Easter", (2024, 1, 1)),
      (2024, 3, 31))
check("Ash Wednesday follows Easter",
      C._holiday("Ash Wednesday", (2024, 1, 1)), (2024, 2, 14))


# ---- ordering two named things ------------------------------------------

BIKE = [
    turn("user", "2023/03/10 (Fri) 22:50",
         "By the way, I've been having issues with my bike - in mid-February "
         "I had to take it in for repairs."),
    turn("user", "2023/03/10 (Fri) 08:11",
         "I just washed my current car, a Corolla, on Monday, February 27th, "
         "after a long month of not doing so.", rank=1),
]
Q_ORDER = ("Which vehicle did I take care of first in February, "
           "the bike or the car?")


def order_answer(q, turns):
    terms = E._qterms(q)
    return E._temporal_choice(q, turns, terms, (2023, 3, 10))


check("the in-text date outranks the session date",
      order_answer(Q_ORDER, BIKE), "bike")

renamed = []
for t in BIKE:
    text = (t["text"].replace("bike", "kayak").replace("Corolla", "Tacoma")
            .replace("car", "truck"))
    renamed.append(dict(t, text=text))
check("renaming both entities keeps the answer",
      order_answer(Q_ORDER.replace("bike", "kayak").replace("car", "truck"),
                   renamed), "kayak")

check("reversing retrieval order keeps the answer",
      order_answer(Q_ORDER, list(reversed(BIKE))), "bike")

check("paraphrasing the question keeps the answer",
      order_answer("Between the bike and the car, which did I deal with "
                   "earlier in February?", BIKE), "bike")

REL = [
    turn("user", "2023/03/01 (Wed) 10:00",
         "Last week I finally fixed the fence in the back garden."),
    turn("user", "2023/03/01 (Wed) 11:00",
         "Yesterday I trimmed the goats' hooves.", rank=1),
]
Q_REL = "Which task did I complete first, fixing the fence or trimming the goats' hooves?"
check("relative dates order two events",
      order_answer(Q_REL, REL), "fixing the fence")
check("a date shift keeps the order",
      order_answer(Q_REL, shift_turns(REL, 60)), "fixing the fence")


# ---- durations ----------------------------------------------------------

DUR = [
    turn("user", "2023/03/10 (Fri) 09:00",
         "I went to the Sunday mass at St. Mary's Church on February 5th."),
    turn("user", "2023/03/10 (Fri) 09:05",
         "The Ash Wednesday service at the cathedral was on February 22nd.",
         rank=1),
]
qd = (2023, 3, 10)
check("days between two dated events",
      E._duration_answer("How many days had passed between the Sunday mass "
                         "at St. Mary's Church and the Ash Wednesday service "
                         "at the cathedral?", DUR, E._qterms(
                             "How many days had passed between the Sunday "
                             "mass at St. Mary's Church and the Ash "
                             "Wednesday service at the cathedral?"), qd),
      "17 days")
check("a date shift keeps the span",
      E._duration_answer("How many days had passed between the Sunday mass "
                         "at St. Mary's Church and the Ash Wednesday service "
                         "at the cathedral?", shift_turns(DUR, 60),
                         E._qterms("Sunday mass St. Mary's Church Ash "
                                   "Wednesday service cathedral"), qd),
      "17 days")
check("elapsed since an event reads the question date",
      E._duration_answer("How many days ago did I go to the Sunday mass?",
                         DUR, E._qterms("go Sunday mass"), qd), "33 days ago")


# ---- relative windows ---------------------------------------------------

check("two weeks ago is a window around qdate - 14",
      E._target_window("What did I buy two weeks ago?", qd)[:2],
      ((2023, 2, 24), (2023, 2, 24)))
check("last Saturday resolves against the question date",
      E._target_window("Who did I meet last Saturday?", qd)[0], (2023, 3, 4))
check("a weekday plus an offset snaps to the weekday",
      E._target_window("What did I do on the Wednesday two months ago?", qd)[0],
      (2023, 1, 11))
check("a habit question names no single day",
      E._target_window("What time do I wake up on Tuesdays and Thursdays?", qd),
      None)
check("a turn inside the window is kept",
      E._in_window(turn("user", "2023/02/24 (Fri) 10:00", "x"),
                   (2023, 2, 24), (2023, 2, 24)), True)
check("a turn outside it is not",
      E._in_window(turn("user", "2023/03/09 (Thu) 10:00", "x"),
                   (2023, 2, 24), (2023, 2, 24)), False)


# ---- stated durations date the start, not the mention --------------------

check("a stated duration is read with an adverb",
      E._stated_start("I've been bird watching for about three months now",
                      (2023, 5, 25)), (2023, 2, 25))
check("a stated unit is remembered",
      E._stated_unit("I've been taking lessons for four weeks"), "week")
check("a duration is said in the asked unit",
      E._dur_text(28, "How many weeks passed?"), "4 weeks")


# ---- assistant lists and enumerations -----------------------------------

LIST = [
    turn("assistant", "2023/05/21 (Sun) 10:00",
         "Here are some dessert spots:\n"
         "1. The Sugar Factory - A sweet shop at Icon Park with giant milkshakes.\n"
         "2. Wondermade - A marshmallow shop in Sanford.\n"
         "3. Gideon's Bakehouse - A bakery at Disney Springs.\n", file="s000.md"),
]
Q_LIST = ("I'm revisiting Orlando - remind me of that dessert shop with the "
          "giant milkshakes?")
check("the described item of a list is picked",
      E._list_item_answer(Q_LIST, LIST, E._qterms(Q_LIST), "assistant"),
      "Sugar Factory")
renamed_list = [dict(LIST[0], text=LIST[0]["text"].replace(
    "Sugar Factory", "Sweet Palace").replace("Wondermade", "Marsh Haven"))]
check("renaming the items keeps the pick",
      E._list_item_answer(Q_LIST.replace("Orlando", "Florida"), renamed_list,
                          E._qterms(Q_LIST), "assistant"),
      "Sweet Palace")
check("a time-word ordinal is not a list position",
      E._ordinal_pick("What did we talk about last time?", LIST,
                      E._qterms("talk about last time")), None)

check("an asked-for enumeration is kept whole",
      E._enumeration("The refining processes include: distillation, cracking "
                     "(FCC), alkylation, and hydrotreating.",
                     "what kind of processes were used?"),
      "distillation, cracking (FCC), alkylation, and hydrotreating")


# ---- preference composition --------------------------------------------

PREF = [
    turn("user", "2023/03/01 (Wed) 10:00",
         "I edit my videos in Adobe Premiere Pro and I love its advanced "
         "settings."),
    turn("user", "2023/03/02 (Thu) 10:00",
         "I usually shoot with a Sony body, my favorite for wildlife.",
         rank=1),
]
summary = E._preference_summary(PREF, E._qterms(
    "resources to learn more about video editing"))
check("a preference summary is composed from the person's words",
      summary is not None
      and summary.startswith("The user would prefer responses that build on:")
      and "Adobe Premiere Pro" in summary, True)

print("EPISODIC-TEMPORAL-%s" % ("OK" if not fail else "FAILED"))
sys.exit(1 if fail else 0)
