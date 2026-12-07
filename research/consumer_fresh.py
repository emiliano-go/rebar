"""E1c held-out validation: a second archive, new documents, natural question phrasings.

The prototype (consumer_extract.answer) runs UNTOUCHED. The corpus, the facts, and the question
wording are all new; the question types are the reviewer's consumer tasks. Two failure classes
will be visible if present: content transfer (do the patterns extract new facts) and phrasing
sensitivity (does the router fire on natural variants). Fixes, if any, are NOT applied here -
per the seed-7 lesson, a fix tuned on this set must be validated on a third set.
"""
import math, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from lexical_index import LexicalIndex
from consumer_extract import answer

TILE = 1024

DOCS = [
    ("email re flat deposit",
     "Hi Emi, about the flat on Colonia street: the deposit is 900 dollars, due on 05/01/27. "
     "The landlady wants it by bank transfer."),
    ("vet card",
     "Vet appointment for Mochi the cat confirmed for 18/12/26 at 16:00. Bring the vaccination booklet."),
    ("bike shop receipt",
     "Bike service at the shop on Rivera street: full tune-up, the service came to 85 dollars. "
     "New brake pads included."),
    ("flight booking 1",
     "Flight to Lima booked for 21/12/26, seat 14A, leaving from Carrasco airport early."),
    ("flight booking 2",
     "Trip moved: the flight is now on 28/12/26 instead. Same seat 14A."),
    ("insurance note",
     "The bike insurance policy runs a one-year term starting 15/10/26, covering theft only."),
    ("book club note",
     "Book club meets at the cafe on 09/12/26 to discuss the new novel. Bring snacks."),
    ("gym note",
     "Gym membership renewed, 40 dollars a month, no lock-in contract."),
    ("shopping note",
     "Bought a lock for the bike at the hardware store, 25 dollars."),
    ("dentist card",
     "Dentist check-up on 12/01/27 at 09:00. Arrive ten minutes early."),
    ("plumber invoice",
     "The kitchen tap repair came to 70 dollars, parts included. Left the invoice in the folder."),
]

DISTRACTORS = [
    "Checked the deposit terms online but wrote nothing down.",
    "The vet question I keep postponing.",
    "The bike needs cleaning again.",
    "Flight prices look high this season.",
    "Insurance renewal letter arrived in the mail.",
    "The book club never agrees on anything.",
    "Gym was crowded today.",
    "The lock needs a spare key.",
    "The plumber never showed up this week.",
    "Dentist reminder stuck on the fridge.",
]

rng = np.random.default_rng(21)
VERBS = ["wrote", "called", "checked", "read", "moved", "watered", "sorted", "filed",
         "returned", "emailed", "scanned", "noted"]
TOPICS = ["papers", "closet", "balcony", "drawer", "kitchen", "desk", "shelf",
          "laundry", "mailbox", "bills", "tools", "books"]

def filler(seed, n):
    rr = np.random.default_rng(seed)
    out = []
    for i in range(n):
        if rr.integers(0, 6) == 0:
            out.append("%s, %s." % (rr.choice(DISTRACTORS, 1)[0].rstrip("."),
                                    rr.choice(["No action needed", "Still open",
                                               "Worth a look later", "Nothing else"], 1)[0]))
        else:
            out.append("Daily note %d: %s the %s." % (i, rr.choice(VERBS, 1)[0],
                                                     rr.choice(TOPICS, 1)[0]))
        out.append("Nothing else happened that day worth recording.")
    return "\n".join(out)

parts, SPANS, off = [], [], 0
for header, body in DOCS:
    parts.append(filler(100 + len(SPANS), 150))
    off += len(parts[-1]) + 2
    blob = "### %s\n%s" % (header, body)
    start = off
    SPANS.append((start, start + len(blob), header))
    off = start + len(blob) + 2
    parts.append(blob)
parts.append(filler(999, 150))
doc = "\n\n".join(parts).encode()

# held-out questions: natural phrasings, new content; expected behaviour recorded up front
BENCH2 = [
    {"q": "When is the book club meeting?", "gold": "09/12/26", "expect": "answer"},
    {"q": "Find the document where I discussed the deposit.", "gold": "email re flat deposit", "expect": "answer"},
    {"q": "When is my dentist appointment?", "gold": "12/01/27 at 09:00", "expect": "answer"},
    {"q": "How much did the bike service cost?", "gold": "85 dollars", "expect": "answer"},
    {"q": "When is my flight?", "gold": "conflict: 21/12/26 and 28/12/26", "expect": "conflict"},
    {"q": "When does the bike insurance expire?", "gold": "15/10/27", "expect": "answer"},
    {"q": "What is the name of my plumber?", "gold": None, "expect": "abstain"},
    {"q": "Which of these is supported: the deposit is 900 dollars, or the deposit is 1200 dollars?",
     "gold": "the deposit is 900 dollars", "expect": "answer"},
    {"q": "How much did I spend on the bike in total?", "gold": "110 dollars (85 + 25)", "expect": "answer"},
    {"q": "Which file talks about the insurance?", "gold": "insurance note", "expect": "answer"},
]

print("corpus 2: %.1f KB, %d tiles, %d documents" % (len(doc) / 1e3, len(doc) // TILE, len(DOCS)))
L2 = LexicalIndex(TILE, method="bm25", expand=True).build(doc)
ctx = {"doc": doc, "tile": TILE, "spans": SPANS}

ok = wrong = safe_abstain = gap = 0
print("%-58s %-9s %-9s %s" % ("question", "outcome", "expect", "value"))
print("-" * 118)
for it in BENCH2:
    kind, val, span = answer(it["q"], L2, ctx)
    exp = it["expect"]
    if exp == "abstain":
        good = kind == "abstain"
    elif exp == "conflict":
        good = kind == "conflict"
    else:
        g = it["gold"] or ""
        keys = re.findall(r"\d{2}/\d{2}/\d{2}|\d+", g)
        good = kind == "answer" and (all(k in str(val) for k in keys) if keys else str(val) in g)
    if good:
        ok += 1
    elif kind in ("abstain", "conflict"):
        gap += 1          # safe: refused or flagged, but an answer was owed
    else:
        wrong += 1
    mark = "OK" if good else ("SAFE-GAP" if kind in ("abstain", "conflict") else "WRONG")
    print("%-58s %-9s %-9s %-9s %s" % (it["q"][:58], kind, exp, mark, str(val)[:36]))
print("-" * 118)
print("ok %d | wrong %d | safe gaps (refused, answer owed) %d | total %d" % (ok, wrong, gap, len(BENCH2)))
print("precision on answered: %d wrong out of %d answered" % (wrong, ok + wrong))
print("FRESH-DONE")
