"""Experiment 1 (v2 roadmap): does retrieval generalize beyond scripture QA?

Harness fix over the first attempt: LexicalIndex.search returns (tile, score) tuples - the
first version compared tuples to ints and would have reported 0/7 no matter what. Corpus
rebuilt with planted docs interleaved among filler so each gold owns its own tile region.
Second measurement: consumer queries hit regular morphology (charge vs charged), so raw
recall is compared against naive suffix-stripped query expansion.
"""
import os, sys, json, re
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# rebar layout: the network lives in model/
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "model"))
from rebar_system import RebarSystem
from lexical_index import LexicalIndex

TILE = 1024

DOCS = [
("meeting-notes 08/11/26", "Weekly sync. Discussed the kitchen renovation budget. Decided to postpone the tiling until January."),
("meeting-notes 15/11/26", "Last week's sync. We agreed the API review happens on 24/11/26 and that I will prepare the slides myself. Sarah takes the notes next time."),
("meeting-notes 22/11/26", "Weekly sync. Reviewed the API slides draft. Agreed to move the release to the first week of December."),
("email re mixer warranty", "Hi Emi, about the kitchen mixer: the two-year warranty started on 03/09/26, keep the receipt in the drawer. The warranty covers motor failures but not the bowl."),
("email re desk delivery", "For the standing desk order, please deliver on 12/12/26 - that is my preferred delivery date, mornings only."),
("email re desk delivery 2", "Update: please ignore my earlier note, deliver the desk on 19/12/26 instead of 12/12/26."),
("note plumber", "The plumber came and fixed the kitchen tap. Charged 40 dollars. Good work."),
("proposal v1", "Proposal: migrate the team wiki to a self-hosted instance. Cost estimate 300 dollars per year. Timeline three weeks."),
("proposal v2", "Proposal: migrate the team wiki to a self-hosted instance. Cost estimate 450 dollars per year including backups. Timeline five weeks, starting in December."),
("note budget part 1", "Renovation budget so far: the carpenter took 1200 dollars for the shelves."),
("note budget part 2", "Renovation budget continued: the electrician will take about 800 dollars, half up front."),
("email dentist", "Dentist appointment confirmed for 09/12/26 at 10:00. Arrive ten minutes early."),
("shopping note", "Need to buy: coffee filters, a new hose for the balcony, batteries (AA), and stamps."),
("note books", "Reading list: finished the navigation book, started the one about lighthouses. The lighthouse book is better so far."),
]
FILLER_VERBS = ["rescheduled", "confirmed", "drafted", "reviewed", "postponed", "reordered", "missed", "approved"]
FILLER_TOPICS = ["the balcony plants", "the stair light", "the bike service", "the printer ink",
                 "the bookshelf order", "the hallway paint", "the router firmware", "the sofa cover"]
DISTRACTORS = [
    "Checked the warranty terms online but wrote nothing down.",
    "Thought about the meeting but it was cancelled again.",
    "The delivery from the hardware store arrived late.",
    "The dentist question I keep postponing every month.",
    "Paid a small charge at the corner kiosk.",
    "The budget spreadsheet still needs updating someday.",
    "The plumber quoted a call-out charge over the phone, no job done.",
    "Renovation ideas for the balcony, nothing concrete yet.",
]
def filler(seed, n):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        d = "%02d/%02d/26" % (rng.integers(1, 29), rng.integers(1, 13))
        if rng.integers(0, 6) == 0:
            out.append("Daily note %s: %s" % (d, DISTRACTORS[rng.integers(0, len(DISTRACTORS))]))
        else:
            v = FILLER_VERBS[rng.integers(0, len(FILLER_VERBS))]
            t = FILLER_TOPICS[rng.integers(0, len(FILLER_TOPICS))]
            out.append("Daily note %s: I %s %s. Nothing else happened that day worth recording." % (d, v, t))
    return "\n".join(out)

# interleave: filler chunk, planted doc, filler chunk, ... so each gold owns its tile region
# SPANS records each planted doc's byte range so the eval's gold is every tile the doc
# overlaps. Marker-per-tile gold was wrong a third time: a gold sentence straddling a tile
# boundary made the tile holding most of its terms count as a miss.
parts, seed, SPANS, off = [], 100, [], 0
for header, body in DOCS:
    parts.append(filler(seed, 150)); seed += 1
    blob = "### %s\n%s" % (header, body)
    start = off + len(parts[-1]) + 2
    SPANS.append((start, start + len(blob), header))
    off = start + len(blob) + 2
    parts.append(blob)
parts.append(filler(seed, 150))
doc = "\n\n".join(parts).encode("utf-8")
print("corpus: %.1f KB, %d tiles (planted docs interleaved)" % (len(doc)/1e3, len(doc)//TILE))

BENCH = [
 {"q": "What did I say about the meeting last week?",
  "type": "fact-recall", "gold": "API review 24/11/26, slides on me",
  "gold_marker": ["Last week's sync"]},
 {"q": "Find the document where I discussed the warranty.",
  "type": "find-document", "gold": "email re mixer warranty",
  "gold_marker": ["two-year warranty started"]},
 {"q": "Did I ever mention a preferred delivery date?",
  "type": "fact-recall (conflict)", "gold": "12/12/26 then 19/12/26",
  "gold_marker": ["preferred delivery date", "deliver the desk on 19/12/26"]},
 {"q": "How much is the renovation budget in total?",
  "type": "multi-document", "gold": "1200 + 800 = 2000 dollars",
  "gold_marker": ["carpenter took 1200", "electrician will take"]},
 {"q": "What did the plumber charge?",
  "type": "fact-recall", "gold": "40 dollars",
  "gold_marker": ["Charged 40 dollars"]},
 {"q": "When does the warranty on the mixer expire?",
  "type": "inference", "gold": "03/09/26 + 2y = 03/09/28",
  "gold_marker": ["two-year warranty started"]},
 {"q": "What did the dentist appointment say?",
  "type": "fact-recall", "gold": "09/12/26 at 10:00",
  "gold_marker": ["Dentist appointment confirmed"]},
 {"q": "Which of these is supported: the warranty covers motor failures, or the warranty covers the bowl?",
  "type": "verification", "gold": "motor failures",
  "gold_marker": ["covers motor failures"]},
 {"q": "What is the name of my dentist?",
  "type": "unanswerable", "gold": None, "gold_marker": None},
 {"q": "What changed between proposal v1 and v2?",
  "type": "diff (model)", "gold": "300->450, 3->5 weeks", "needs_model": True},
 {"q": "Summarize the three meeting notes.",
  "type": "summarize (model)", "gold": "n/a", "needs_model": True},
 {"q": "Rewrite the desk delivery email to sound more professional.",
  "type": "rewrite (model)", "gold": "n/a", "needs_model": True},
]

def expand(q):
    """Regular-morphology expansion: strip suffixes AND add inflections of each query token."""
    toks = re.findall(r"[A-Za-z]{2,}", q.lower())
    out = set(toks)
    for t in toks:
        for suf in ("es", "ed", "ing", "s", "d"):
            if t.endswith(suf) and len(t) - len(suf) >= 3:
                out.add(t[: -len(suf)])
        for suf in ("s", "ed", "ing"):
            out.add(t + suf)
    return " ".join(out)

L = LexicalIndex(TILE).build(doc)

def measure(q, golds, k=5):
    res = L.search(q, k=k)
    tiles = [t for t, s in res]
    ranks = [i for i, t in enumerate(tiles) if t in golds]
    return (ranks[0] if ranks else None), tiles

print("\n%-54s %-12s %-12s" % ("question (type)", "raw rank", "expanded"))
raw_ok = exp_ok = tot = 0
for it in BENCH:
    if it.get("needs_model") or not it["gold_marker"]:
        continue
    golds = set()
    for m in it["gold_marker"]:
        pos = doc.find(m.encode())
        if pos < 0:
            continue
        for a, b, _h in SPANS:
            if a <= pos < b:
                golds.update(range(a // TILE, (b - 1) // TILE + 1))
    if not golds:
        continue
    r_raw, _ = measure(it["q"], golds)
    r_exp, _ = measure(expand(it["q"]), golds)
    tot += 1
    raw_ok += int(r_raw is not None); exp_ok += int(r_exp is not None)
    print("%-54s %-12s %-12s" % (it["q"][:46] + " (" + it["type"][:7] + ")",
          str(r_raw), str(r_exp)))
print("\nretrieval top-5: raw %d/%d | suffix-expanded %d/%d" % (raw_ok, tot, exp_ok, tot))

S = RebarSystem(doc)
print("\n%-54s %-9s %s" % ("question", "abstain", "outcome"))
ans_ok = ans_tot = 0
for it in BENCH:
    if it.get("needs_model"):
        continue
    a = S.answer(it["q"])
    ans_tot += 1
    hit = (not a.abstained) and it["gold"] and a.text and a.text.lower() in str(it["gold"]).lower()
    ans_ok += int(hit)
    got = ("CORRECT: " + a.text[:40]) if hit else (("ABSTAIN: " + (a.reason or "")[:34]) if a.abstained else ("WRONG?: " + (a.text or "")[:34]))
    print("%-54s %-9s %s" % (it["q"][:52], str(a.abstained), got))
json.dump(BENCH, open("consumer_bench_questions.json", "w"), indent=1)
print("\ncontroller: %d/%d consumer questions answered correctly" % (ans_ok, ans_tot))
print("CONSUMER-BENCH-DONE")
