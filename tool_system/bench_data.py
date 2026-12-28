"""Benchmark corpus fixtures (DOCS/doc/BENCH/SPANS) shared by the consumer
bench harness and consumer_text's QA fixtures. This is the fixture home
after the former consumer_bench.py was retired (10/12/26): loading it must
not exec a slice of a script (which printed corpus stats at import and hid
the fixtures' real home)."""
import re
import numpy as np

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
    parts.append(filler(seed, 150))
    seed += 1
    blob = "### %s\n%s" % (header, body)
    start = off + len(parts[-1]) + 2
    SPANS.append((start, start + len(blob), header))
    off = start + len(blob) + 2
    parts.append(blob)
parts.append(filler(seed, 150))
doc = "\n\n".join(parts).encode("utf-8")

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
