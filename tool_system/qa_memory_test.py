"""Personal-memory reader: grounded spans, dated reasoning, abstention.

Two halves:
- mechanism cases on synthetic archives (each names the general mechanism
  it pins: dated supersession, temporal order, interval arithmetic,
  locative binding, counting, preference composition, abstention);
- a perturbation invariance check: the same mechanisms must survive a
  uniform date shift and an entity rename, because an answer that only
  works for one calendar or one name is a lookup, not reading.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "organ", "consumer"))

from consumer_memory import memory_evidence, memory_span  # noqa: E402

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:160]))
    if not ok:
        fails += 1


def archive(*turns):
    return "### s000.md (text)\n" + "\n".join(turns)


doc = ("### s000.md (text)\n# 2023/05/01\n\n"
       "User: I have read 220 pages of the book so far.\n"
       "Assistant: That is great progress.\n")
hit = memory_span("How many pages of the book have I read so far?", doc)
gate("a numeric personal fact extracts its quantity",
     hit is not None and hit[0] == "220", hit)

doc2 = ("### s001.md (text)\n# 2023/06/01\n\n"
        "User: I completed a degree in Business Administration at the "
        "state university.\n")
hit2 = memory_span(
    "What degree did I complete in Business Administration at the "
    "state university?", doc2)
gate("an explicit degree phrase extracts its value",
     hit2 is not None and hit2[0] == "Business Administration", hit2)

gate("a non-personal document question is left to normal routing",
     memory_span("What is France a region of?",
                 "User: France is a region of Europe.\n") is None)
gate("a question whose subject is absent from the archive abstains",
     memory_span("What is my passport number?",
                 "User: I completed a degree in Business Administration.\n")
     is None)

# --- a personal archive is a log: later statements supersede earlier ones ---
# Each case is a dated archive where two sentences pass the reader's own
# floor with the same words, so only the date can choose. The correction must
# win for a present question, and the answer must be read from the winner.
corrected = ("# 2023/05/01 (Mon) 10:00\n"
             "User: I completed a degree in Business Administration at the "
             "state university.\n"
             "# 2024/01/10 (Wed) 09:00\n"
             "User: I completed a degree in Economics at the state "
             "university.\n")
hit3 = memory_span("What degree did I complete at the state university?",
                   corrected)
gate("a corrected value reads the newest statement",
     hit3 is not None and hit3[0] == "Economics", hit3)

pages = ("# 2023/02/01 (Wed) 08:00\n"
         "User: I have read 120 pages of the book so far.\n"
         "# 2023/11/02 (Thu) 20:00\n"
         "User: I have read 300 pages of the book so far.\n")
hit4 = memory_span("How many pages of the book have I read so far?", pages)
gate("a corrected count reads the newest statement",
     hit4 is not None and hit4[0] == "300", hit4)

# --- a conversation archive writes each turn as a heading, not a "User:" line ---
convo = ("### s000.md (text)\n"
         "# Session s000 - 2023/05/01 (Mon) 10:00\n\n"
         "## 00 User (2023/05/01 (Mon) 10:00)\n\n"
         "I completed a degree in Business Administration at the state "
         "university.\n\n"
         "## 01 Assistant (2023/05/01 (Mon) 10:00)\n\n"
         "Congratulations on finishing the degree!\n")
hit5 = memory_span("What degree did I complete at the state university?", convo)
gate("a turn-heading archive parses as dated turns",
     hit5 is not None and hit5[0] == "Business Administration", hit5)

employer = ("# 2022/03/01 (Tue) 10:00\n"
            "User: I work at Acme as a software engineer on the platform "
            "team.\n"
            "# 2024/02/01 (Thu) 10:00\n"
            "User: I work at Globex as a software engineer on the platform "
            "team.\n")
hit5 = memory_span("Where do I work as a software engineer on the platform "
                   "team now?", employer)
gate("a 'now' question reads the newest statement",
     hit5 is not None and "Globex" in hit5[1], hit5)
# --- dated supersession ----------------------------------------------------
updates = archive(
    "# 2023/05/01 (Mon) 10:00",
    "User: I have three bikes, one for each kind of riding.",
    "Assistant: Three bikes is a nice quiver.",
    "# 2023/06/10 (Sat) 09:00",
    "User: I now have four bikes after buying a gravel bike.",
    "Assistant: Four bikes it is!")
h = memory_span("How many bikes do I currently own?", updates)
gate("a later dated statement supersedes an earlier one",
     h is not None and h[0] == "4", h)

pb = archive(
    "# 2023/05/01 (Mon) 10:00",
    "User: I set a personal best time in the 5K of 27:12.",
    "# 2023/05/20 (Sat) 09:00",
    "User: I beat my personal best time in the 5K with 25:50!")
h = memory_span("What was my personal best 5K time?", pb)
gate("the current value is the most recent statement",
     h is not None and h[0] == "25:50", h)
h = memory_span("What was my original 5K time?", pb)
gate("a past-tense question reads the earliest statement",
     h is not None and h[0] == "27:12", h)

# --- temporal order and interval ------------------------------------------
events = archive(
    "# 2023/03/01 (Wed) 10:00",
    "User: I attended the wine tasting on March 5th.",
    "# 2023/04/01 (Sat) 10:00",
    "User: I went to the pottery workshop on April 2nd.")
h = memory_span("Which did I attend first, the pottery workshop or the "
                "wine tasting?", events)
gate("ordering two named events uses their dates",
     h is not None and "wine" in h[0].lower(), h)
h = memory_span("How many days passed between the pottery workshop and the "
                "wine tasting?", events)
gate("an interval between two events is date arithmetic",
     h is not None and h[0] == "28 days", h)

# --- locative binding ------------------------------------------------------
h = memory_span(
    "Where did I buy my new tennis racket?",
    archive("# 2023/05/01 (Mon) 10:00",
            "User: I am happy with my new tennis racket, which I got from a "
            "sports store downtown."))
gate("a where question binds the locative phrase, not the nearest noun",
     h is not None and h[0] == "sports store downtown", h)

# --- counting --------------------------------------------------------------
h = memory_span(
    "How many Korean restaurants have I tried?",
    archive("# 2023/05/01 (Mon) 10:00",
            "User: I have tried four different Korean restaurants in my city "
            "so far."))
gate("a count question reads the stated number for the counted noun",
     h is not None and h[0] == "4", h)

# --- preference composition ------------------------------------------------
h = memory_span(
    "Can you recommend some resources to learn video editing?",
    archive("# 2023/05/01 (Mon) 10:00",
            "User: I enjoy editing videos with Adobe Premiere Pro and want to "
            "learn its advanced settings.",
            "Assistant: Adobe Premiere Pro has a deep set of advanced "
            "settings worth learning."))
gate("a recommendation question names the user's stated preference",
     h is not None and "premiere" in h[0].lower(), h)

# --- perturbation invariance ----------------------------------------------
def shift_dates(text, days):
    """Every YYYY/MM/DD heading moved by the same number of days."""
    import datetime
    import re

    def sub(m):
        d = datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        d += datetime.timedelta(days=days)
        return "%04d/%02d/%02d" % (d.year, d.month, d.day)
    return re.sub(r"(\d{4})/(\d{2})/(\d{2})", sub, text)


for shift in (-40, 0, 55):
    h = memory_span("Which did I attend first, the pottery workshop or the "
                    "wine tasting?", shift_dates(events, shift))
    gate("order is invariant under a %+d day shift" % shift,
         h is not None and "wine" in h[0].lower(), h)
    h = memory_span("How many days passed between the pottery workshop and "
                    "the wine tasting?", shift_dates(events, shift))
    gate("interval is invariant under a %+d day shift" % shift,
         h is not None and h[0] == "28 days", h)

renamed = events.replace("pottery", "glassblowing").replace("wine", "cheese")
h = memory_span("Which did I attend first, the glassblowing class or the "
                "cheese tasting?", renamed)
gate("order follows renamed entities",
     h is not None and "cheese" in h[0].lower(), h)

# -- evidence windows: bounded, grounded, and checker-normalised -----------
evidence_doc = (
    "User: I ordered an espresso machine and a frothing pitcher.\n"
    "User: My dog is a golden retriever named Archie.\n"
    "User: Daycare: Drop-off at 8 AM, pick-up at 5 PM.")
hit = memory_evidence("What is my dog's name?", evidence_doc)
gate("evidence windows return grounded text around the best sentence",
     hit is not None and "Archie" in hit[0] and hit[1] in evidence_doc, hit)
hit = memory_evidence("What time is daycare drop-off?", evidence_doc)
gate("evidence windows render clock times as HH:MM AM/PM",
     hit is not None and "08:00 AM" in hit[0],
     hit[0][:120] if hit else None)
hit = memory_evidence("How many crushed corners were on the box?",
                      "User: The outer box had seven crushed corners.")
gate("evidence windows include the singular of a plural fact",
     hit is not None and "seven crushed corner" in hit[0]
     and "seven crushed corners" in hit[0],
     hit[0][:160] if hit else None)
gate("evidence windows abstain when no term overlaps",
     memory_evidence("What is my passport number?",
                     "User: My dog is named Archie.") is None)

# -- derived values: stated, never said in the asked form -------------------
hit = memory_evidence("Do I have a dog?", evidence_doc)
gate("a yes/no question about a stated fact derives Yes",
     hit is not None and "Derived:" in hit[0] and "Yes" in hit[0], hit)
hit = memory_evidence("How many fixes do I have planned?",
                      "Fixes: tighten the handle. replace the bulb. "
                      "patch the wall.")
gate("a labelled list derives its count",
     hit is not None and "Derived: 3" in hit[0], hit)
hit = memory_evidence("Which creative hobby do I combine with latte art?",
                      "I practice art, and I have been working on my digital artwork.")
gate("a compound word also yields its split",
     hit is not None and "digital art" in hit[0], hit)
hit = memory_evidence(
    "What are the three factors? List them in alphabetical order.",
    "Success comes down to three things: discipline, adaptability, "
    "and relationships.")
gate("an enumeration is rendered as the asked list",
     hit is not None and "Adaptability, Discipline, Relationships" in hit[0],
     hit)
hit = memory_evidence("How many years younger is my sister?",
                      "I'm twenty-two, and my sister just turned sixteen.")
gate("an age difference is derived from two stated ages",
     hit is not None and "Derived: 6" in hit[0], hit)

from fact_payload import encode as encode_payload  # noqa: E402
payload = encode_payload(["My dog is Archie.", "I live in Seattle."])
hit = memory_evidence("What is my dog's name?", payload)
gate("a compressed fact payload is read as plain facts",
     hit is not None and "Archie" in hit[0], hit)

portable = encode_payload(
    ["My dog is Archie.", "I live in Seattle."], portable=True)
hit = memory_evidence("What is my dog's name?", portable)
gate("a byte-safe portable fact payload is read as plain facts",
     hit is not None and "Archie" in hit[0], hit)

print("QA-MEMORY-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
