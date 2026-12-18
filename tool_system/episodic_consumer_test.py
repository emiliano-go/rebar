"""Unit battery for the episodic consumer path (organ/consumer/consumer_episodic).

The archive is a conversation, so the evidence is a turn: these checks are
about the general machinery - turn metadata from headings, speaker targeting,
question-shape detection, list ordinals, residual extraction, money
aggregation, retrieval-query rewriting - on small synthetic transcripts.
No benchmark row is used here and no answer is looked up.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from organ.consumer import consumer_episodic as E          # noqa: E402
from organ.consumer.ingest import session_markdown          # noqa: E402
from organ.consumer.consumer_text import retrieval_query    # noqa: E402

fail = 0


def check(name, got, want):
    global fail
    if got != want:
        fail += 1
        print("FAIL %-46s got %r want %r" % (name, got, want))
    else:
        print("ok   %-46s %r" % (name, got))


def turn(speaker, date, text, rank=0):
    return {"rank": rank, "file": "s000.md", "session": "s0",
            "speaker": speaker, "date": E._date_key(date),
            "date_text": date, "text": text}


# ---- ingestion: a turn per section, metadata in the heading ---------------
md = session_markdown("answer_1", "2023/02/15 (Wed) 03:35",
                      [{"role": "user", "content": "I have two cats."},
                       {"role": "assistant", "content": "Nice!"}])
check("session_markdown: session title", b"# Session answer_1 - 2023/02/15" in md, True)
check("session_markdown: user heading", b"## 00 User (2023/02/15" in md, True)
check("session_markdown: assistant heading", b"## 01 Assistant (2023/02/15" in md, True)
check("session_markdown: content kept", b"I have two cats." in md, True)
check("session_markdown: archive bytes", isinstance(md, bytes) and
      md.decode("latin-1").encode("latin-1") == md, True)

# ---- turn records: the date itself contains parentheses -------------------
spans = [("### s000.md (text)\n## 00 User (2023/05/20 (Sat) 01:03)\n\nI like tea.",
          "s000.md")]
turns = E._turns(spans)
check("_turns: one turn", len(turns), 1)
check("_turns: speaker", turns[0]["speaker"], "user")
check("_turns: date", turns[0]["date"], (2023, 5, 20))
check("_turns: body", turns[0]["text"], "I like tea.")

# ---- whose turns the question is about ------------------------------------
check("speaker: first person", E._speaker_target("What did I buy for my sister?"), "user")
check("speaker: recall", E._speaker_target("Can you remind me what you recommended?"),
      "assistant")
check("speaker: neutral", E._speaker_target("What happened at the festival?"), None)

# ---- question shape -------------------------------------------------------
check("qtype: where beats a $ amount",
      E._qtype("Where did I redeem a $5 coupon?"), "where")
check("qtype: days between is a duration",
      E._qtype("How many days had passed between the mass and the service?"), "duration")
check("qtype: how many is a count",
      E._qtype("How many plants did I acquire?"), "count")
check("qtype: which first is a choice",
      E._qtype("Which did I finish first, the book or the show?"), "choice")
check("qtype: advice is a preference",
      E._qtype("Can you recommend a resource for video editing?"), "preference")

# ---- alternatives and date comparison ------------------------------------
check("_alternatives: quoted pair",
      E._alternatives("Which did I attend first, the 'Alpha workshop' or the 'Beta webinar'?"),
      ["Alpha workshop", "Beta webinar"])
check("_alternatives: the X or the Y",
      E._alternatives("Which vehicle did I take care of first, the bike or the car?"),
      ["bike", "car"])
_turns_cmp = [turn("user", "2023/02/10 (Fri) 10:00", "I fixed the bike yesterday."),
              turn("user", "2023/02/20 (Mon) 10:00", "The car got new tires.")]
check("_temporal_choice: first in February",
      E._temporal_choice("Which vehicle did I take care of first in February, "
                         "the bike or the car?", _turns_cmp), "bike")

# ---- enumerated lists -----------------------------------------------------
_list_turn = turn("assistant", "2023/03/01 (Wed) 09:00",
                  "1. Alpha: first option.\n2. Beta: second option.\n"
                  "3. Gamma: third option.")
check("_ordinal_pick: third item",
      E._ordinal_pick("What was the third option?", [_list_turn],
                      E._qterms("What was the third option?")), "Gamma")
check("_ordinal_pick: last item",
      E._ordinal_pick("What was the last option?", [_list_turn],
                      E._qterms("What was the last option?")), "Gamma")

# ---- extraction: general shapes ------------------------------------------
_terms_degree = E._qterms("What degree did I graduate with?")
check("_residual: degree",
      E._residual("I graduated with a degree in Business Administration, "
                  "which has definitely helped me", _terms_degree),
      "Business Administration")
check("_extract: where",
      E._extract("By the way, I got it from a sports store downtown.",
                 "Where did I buy my racket?", "where",
                 E._qterms("Where did I buy my racket?")),
      "sports store downtown")
check("_extract: duration qualifier",
      E._extract("My daily commute takes 45 minutes each way.",
                 "How long is my commute?", "duration",
                 E._qterms("How long is my commute?")),
      "45 minutes each way")
check("_extract: colour phrase",
      E._extract("I repainted my bedroom walls a lighter shade of gray - it "
                 "made the room brighter.",
                 "What color did I repaint my bedroom walls?", "what",
                 E._qterms("What color did I repaint my bedroom walls?")),
      "a lighter shade of gray")

# ---- cross-session money aggregation -------------------------------------
_money_turns = [
    turn("user", "2023/01/05 (Thu) 10:00", "I got new bike lights for $40."),
    turn("user", "2023/01/20 (Fri) 10:00", "My bike helmet was $120."),
    turn("user", "2023/02/02 (Thu) 10:00", "The bike chain cost me $25."),
    turn("user", "2023/02/03 (Fri) 10:00", "The bike lights were $40, again."),
    turn("user", "2023/02/04 (Sat) 10:00", "I also paid $999 for a laptop."),
]
check("_sum_money: distinct topic purchases",
      E._sum_money(_money_turns, E._qterms("How much money did I spend on bike expenses?")),
      "$185")

# ---- retrieval query rewrite ---------------------------------------------
check("retrieval_query: frame removed",
      "remind" not in retrieval_query(
          "Can you remind me of the name of the hostel you recommended?"),
      True)
check("retrieval_query: subject kept",
      "hostel" in retrieval_query(
          "Can you remind me of the name of the hostel you recommended?"),
      True)
check("retrieval_query: empty rewrite falls back",
      retrieval_query("please") != "", True)

# ---- expected answer type -------------------------------------------------
# The question names the kind of value it expects; extraction reads that kind
# first so a topically close value of the wrong kind cannot win.
check("_want: money", E._want("How much did the helmet cost?"), "money")
check("_want: date", E._want("What day did I go to the store?"), "date")
check("_want: count", E._want("How many bikes do I own?"), "count")
check("_want: place", E._want("Where did I put my keys?"), "place")
check("_want: person", E._want("Who recommended the hostel?"), "person")
check("_want: phone", E._want("What's the phone number of the board?"), "phone")
check("_fits: a name is not money", E._fits("Wells Fargo", "money"), False)
check("_fits: an amount is money", E._fits("$400,000", "money"), True)
check("_fits: a count", E._fits("4", "count"), True)
check("_fits: a date", E._fits("February 27th", "date"), True)
check("_fits: a duration", E._fits("45 minutes", "duration"), True)

# ---- dates written inside a turn ------------------------------------------
# The event date in the prose outranks the conversation date for ordering.
check("_mention_date: mid-month",
      E._mention_date("repair in mid-February", (2023, 3, 10)), (2023, 2, 15))
check("_mention_date: month day",
      E._mention_date("washed it on Monday, February 27th", (2023, 3, 10)),
      (2023, 2, 27))
check("_mention_date: weeks ago",
      E._mention_date("started three weeks ago", (2023, 3, 10)),
      (2023, 2, 17))
check("_mention_date: past month is last year",
      E._mention_date("back in December", (2023, 3, 10)), (2022, 12, 15))

_turns_mention = [
    turn("user", "2023/03/10 (Fri) 10:00",
         "I had the bike repaired in mid-February."),
    turn("user", "2023/03/10 (Fri) 10:05",
         "I washed the car on February 27th."),
]
check("_temporal_choice: event dates, first",
      E._temporal_choice("Which did I take care of first, the bike or the car?",
                         _turns_mention), "bike")
check("_temporal_choice: event dates, last",
      E._temporal_choice("Which did I take care of last, the bike or the car?",
                         _turns_mention), "car")

# ---- not every "last" is a list ordinal -----------------------------------
check("_ordinal_pick: 'last time' is not a list",
      E._ordinal_pick("Can you remind me of the hostel you recommended last time?",
                      [_list_turn],
                      E._qterms("Can you remind me of the hostel you "
                                "recommended last time?")), None)

# ---- plausibility: chrome and question echo -------------------------------
check("_plausible: markdown header",
      E._plausible("**Device capacities**", "what",
                   "Which device did I get first?",
                   E._qterms("Which device did I get first?")), False)
check("_plausible: question echo",
      E._plausible("February", "choice",
                   "Which did I do first in February?",
                   E._qterms("Which did I do first in February?")), False)
check("_plausible: a number",
      E._plausible("4", "count", "How many bikes?",
                   E._qterms("How many bikes?")), True)

# ---- attribute focus ------------------------------------------------------
check("_read_place: proper venue",
      E._read_place("I take yoga classes at Serenity Yoga.",
                    E._qterms("Where do I take yoga classes?")),
      "Serenity Yoga")
check("_read_place: prepositional location",
      E._read_place("I keep my old sneakers under my bed.",
                    E._qterms("Where do I keep my sneakers?")),
      "under my bed")
check("_read_org: company at a work preposition",
      E._read_org("I work at TechCorp now.",
                  E._qterms("What company do I work at?")), "TechCorp")
check("_focus_value: brand",
      E._focus_value("My favorite running shoes are Nike.",
                     "What brand are my favorite running shoes?",
                     E._qterms("What brand are my favorite running shoes?")),
      "Nike")

# ---- extraction exactness -------------------------------------------------
check("_trim: stops at the next sentence",
      E._trim("Roscioli. It has a cozy room"), "Roscioli")
check("_extract: frequency keeps its rate",
      E._extract("I go to yoga three times a week.",
                 "How often do I go to yoga?", "count",
                 E._qterms("How often do I go to yoga?")),
      "three times a week")
check("_extract: amount, not the bank beside it",
      E._extract("I was pre-approved for $400,000 from Wells Fargo.",
                 "What amount was I pre-approved for from Wells Fargo?",
                 "money",
                 E._qterms("What amount was I pre-approved for from Wells "
                           "Fargo?")),
      "$400,000")

# ---- turn metadata survives a window that lost its heading ----------------
_spans_window = [("### s000.md (text) [session: 2023/05/20 (Sat) 01:03]\n"
                  "You're right, here are some options.\n\n1. Alpha\n2. Beta",
                  "s000.md")]
_t_window = E._turns(_spans_window)
check("_turns: session date from span header", _t_window[0]["date"],
      (2023, 5, 20))
check("_turns: assistant voice recovered", _t_window[0]["speaker"],
      "assistant")
_spans_user = [("### s001.md (text) [session: 2023/06/01 (Thu) 10:00]\n"
                "I bought a new bike last week.", "s001.md")]
check("_turns: first-person voice", E._turns(_spans_user)[0]["speaker"], "user")

print("\nEPISODIC-CONSUMER %s (%d failed)"
      % ("PASS" if fail == 0 else "FAIL", fail))
sys.exit(1 if fail else 0)
