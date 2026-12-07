"""E1c third archive: the generalization check after the v5 fixes.

Honest scope: corpus-2 was the blind set (prototype untouched, 2/10 ok, 8 safe gaps). The v5
fixes were designed AFTER seeing those gaps, so corpus-2 now measures fix-of-known-gaps. This
third archive measures the fixes on new CONTENT and new PHRASINGS that did not exist when the
fixes were written - but it is authored by the same hand that wrote the machinery, with
knowledge of it. It validates consistency and content transfer, not phrasing independence.
A truly blind set needs a second author.
"""
import math, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from lexical_index import LexicalIndex
from consumer_extract import answer

TILE = 1024

DOCS = [
    ("lease renewal",
     "The lease on the flat runs out on 31/03/27. The landlord wants a decision by 01/02/27."),
    ("concert tickets",
     "Two tickets for the La Traviata show on 14/12/26 at 20:00, row F."),
    ("laptop repair",
     "Laptop screen replacement done, the repair was 130 dollars with the new cable included."),
    ("passport note",
     "Passport expires on 22/08/27. Renewal takes about six weeks by post."),
    ("hotel booking",
     "Hotel in Lima reserved for 03/01/27 to 07/01/27, booking code 8842."),
    ("hotel change",
     "Hotel booking moved: now checking in on 04/01/27 instead."),
    ("course note",
     "Signed up for the pottery course, 60 dollars for the term, first class 05/01/27."),
    ("car service",
     "Car service and oil change came to 95 dollars at the garage."),
    ("pharmacy note",
     "Picked up the prescription: 18 dollars for the inhaler refill."),
    ("gig note",
     "Band practice moved to 19/12/26 at 19:30."),
    ("home insurance",
     "Home insurance renews automatically on 01/02/27 for another one-year term."),
    ("bike accessories",
     "New helmet 35 dollars and a rear light 12 dollars at the bike shop."),
]

DISTRACTORS = [
    "Lease paperwork still sitting in the drawer.",
    "Concert was sold out last year.",
    "Passport photos need retaking.",
    "Hotel prices went up again.",
    "Band practice instrument still broken.",
    "Laptop bag strap ripped.",
    "Car wash done in the morning.",
    "Pharmacy closes early on Saturdays.",
    "Helmet strap adjusted at last.",
    "Pottery course was full last term.",
]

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
    parts.append(filler(200 + len(SPANS), 150))
    off += len(parts[-1]) + 2
    blob = "### %s\n%s" % (header, body)
    start = off
    SPANS.append((start, start + len(blob), header))
    off = start + len(blob) + 2
    parts.append(blob)
parts.append(filler(777, 150))
doc = "\n\n".join(parts).encode()

BENCH3 = [
    {"q": "When does my lease run out?", "gold": "31/03/27", "expect": "answer"},
    {"q": "When is the opera show?", "gold": "14/12/26 at 20:00", "expect": "answer"},
    {"q": "How much was the laptop repair?", "gold": "130 dollars", "expect": "answer"},
    {"q": "When does my passport expire?", "gold": "22/08/27", "expect": "answer"},
    {"q": "When is band practice?", "gold": "19/12/26 at 19:30", "expect": "answer"},
    {"q": "How much did the car service cost?", "gold": "95 dollars", "expect": "answer"},
    {"q": "What did the pharmacy charge?", "gold": "18 dollars", "expect": "answer"},
    {"q": "How much did the helmet and light cost in total?", "gold": "47 dollars (35 + 12)",
     "expect": "answer"},
    {"q": "What is the name of my landlord?", "gold": None, "expect": "abstain"},
    {"q": "When do I check in at the hotel?", "gold": "03/01/27 then 04/01/27", "expect": "conflict"},
    {"q": "Which of these is supported: the lease on the flat runs out on 31/03/27, "
          "or the lease on the flat runs out on 30/06/27?", "gold": "31/03/27", "expect": "answer"},
]

print("corpus 3: %.1f KB, %d tiles, %d documents" % (len(doc) / 1e3, len(doc) // TILE, len(DOCS)))
L3 = LexicalIndex(TILE, method="bm25", expand=True).build(doc)
ctx = {"doc": doc, "tile": TILE, "spans": SPANS}

ok = wrong = gap = 0
print("%-58s %-9s %-9s %s" % ("question", "outcome", "expect", "value"))
print("-" * 118)
for it in BENCH3:
    kind, val, span = answer(it["q"], L3, ctx)
    exp = it["expect"]
    if exp == "abstain":
        good = kind == "abstain"
    elif exp == "conflict":
        good = kind == "conflict" and all(k in str(val) for k in
                                         re.findall(r"\d{2}/\d{2}/\d{2}", it["gold"]))
    else:
        g = it["gold"] or ""
        keys = re.findall(r"\d{2}/\d{2}/\d{2}|\d+", g)
        good = kind == "answer" and (all(k in str(val) for k in keys) if keys
                                     else (str(val) in g or g in str(val)))
    if good:
        ok += 1
    elif kind in ("abstain", "conflict"):
        gap += 1
    else:
        wrong += 1
    mark = "OK" if good else ("SAFE-GAP" if kind in ("abstain", "conflict") else "WRONG")
    print("%-58s %-9s %-9s %-9s %s" % (it["q"][:58], kind, exp, mark, str(val)[:36]))
print("-" * 118)
print("ok %d | wrong %d | safe gaps %d | total %d" % (ok, wrong, gap, len(BENCH3)))
print("THIRD-DONE")
