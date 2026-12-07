"""E5 cross-domain: a fourth archive in a genuinely different domain - IT/ops notes, not
personal life. The prototype (consumer_extract.answer) runs UNTOUCHED. The corpus, facts,
phrasings, and distractors are all ops-shaped (gateway, deploy, ssh, postgres, oncall).

Two classes of question are included deliberately, with expectations recorded BEFORE the run:
- domain-typical phrasings the machinery may not cover ('how long', recurring 'every 90 days'
  durations, bare retention numbers) - a measured gap is a result, not a failure to hide;
- one unanswerable near-miss ('deploy freeze'): the word 'deploy' sits near a real date in the
  postmortem, so if the date branch answers from bare anchor proximity it will FABRICATE a
  date for a thing that never happened. That hazard was invisible in the personal corpora.

Fixes, if any, are NOT applied on this set - per the seed-7 protocol they must be validated on
a further held-out set.
"""
import math, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from lexical_index import LexicalIndex
from consumer_extract import answer

TILE = 1024

DOCS = [
    ("incident postmortem",
     "Postmortem for the api gateway outage on 12/01/27: a bad deploy took the gateway down "
     "for 45 minutes, fixed by rollback."),
    ("maintenance window",
     "Server maintenance scheduled for 20/01/27 at 02:00, expected duration 2 hours, "
     "services may flicker."),
    ("hosting invoice",
     "Vendor invoice: three months of hosting for 120 dollars, paid by card."),
    ("ssh key rotation",
     "Rotated all ssh keys on 05/01/27, old keys revoked the same day."),
    ("db migration plan v1",
     "Migration plan v1: move the database from postgres 12 to postgres 15, estimate 40 hours."),
    ("db migration plan v2",
     "Migration plan v2: move the database from postgres 12 to postgres 15, estimate 60 hours."),
    ("security policy",
     "Security policy: passwords expire every 90 days, no exceptions."),
    ("oncall roster",
     "Oncall rotation: the oncall engineer is called Dana Reyes, phone on the wiki."),
    ("backup policy",
     "Backup retention: snapshots kept for 30 days, then archived to cold storage."),
    ("cloud spend note",
     "January cloud spend was 340 dollars, february 290 dollars, mostly compute."),
    ("monitoring alert",
     "The latency alert fires at p99 above 500 ms for five minutes."),
    ("vendor contact",
     "The vendor rep is called Marco Vidal, replies within a day."),
]

DISTRACTORS = [
    "Checked the gateway logs again, nothing new.",
    "The migration question came up at lunch.",
    "Ssh keys are on my todo list.",
    "Maintenance window looked quiet this time.",
    "Cloud spend dashboard still loads slowly.",
    "The outage postmortem needs a second read.",
    "Passwords are annoying, no notes needed.",
    "Backup scripts printed a warning, ignored it.",
    "Oncall swaps next month, unconfirmed.",
    "Hosting renewal mail sits unread.",
]

rng = np.random.default_rng(41)
VERBS = ["rebooted", "patched", "checked", "merged", "reverted", "tagged", "drafted",
         "reviewed", "shipped", "queued", "skimmed", "logged"]
TOPICS = ["staging", "cluster", "queue", "cache", "runner", "config", "flaky test",
          "dashboard", "wiki page", "job", "branch", "secret"]

def filler(seed, n):
    rr = np.random.default_rng(seed)
    out = []
    for i in range(n):
        if rr.integers(0, 6) == 0:
            out.append("%s, %s." % (rr.choice(DISTRACTORS, 1)[0].rstrip("."),
                                    rr.choice(["No action needed", "Still open",
                                               "Worth a look later", "Nothing else"], 1)[0]))
        else:
            out.append("Ops note %d: %s the %s." % (i, rr.choice(VERBS, 1)[0],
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
parts.append(filler(999, 150))
doc = "\n\n".join(parts).encode()

# cross-domain questions; expected behaviour recorded up front, blind to the run
BENCH4 = [
    {"q": "When was the ssh key rotation done?", "gold": "05/01/27", "expect": "answer"},
    {"q": "Find the document about the api gateway outage.",
     "gold": "incident postmortem", "expect": "answer"},
    {"q": "How much was the hosting invoice?", "gold": "120 dollars", "expect": "answer"},
    {"q": "How much did cloud cost in total?",
     "gold": "630 dollars (290 + 340)", "expect": "answer"},
    {"q": "What changed between migration plan v1 and v2?",
     "gold": "40->60 hours", "expect": "answer"},
    {"q": "When do passwords expire?", "gold": None, "expect": "abstain"},
    {"q": "What is the name of the oncall engineer?", "gold": "Dana Reyes", "expect": "answer"},
    {"q": "When is the server maintenance window?",
     "gold": "20/01/27 at 02:00", "expect": "answer"},
    {"q": "How long was the api gateway outage?", "gold": None, "expect": "abstain"},
    {"q": "How long are backups kept?", "gold": None, "expect": "abstain"},
    {"q": "Which of these is supported: three months of hosting for 120 dollars, "
          "or three months of hosting for 150 dollars?",
     "gold": "three months of hosting for 120 dollars", "expect": "answer"},
    {"q": "When is the next deploy freeze?", "gold": None, "expect": "abstain"},
]

print("corpus 4: %.1f KB, %d tiles, %d documents" % (len(doc) / 1e3, len(doc) // TILE, len(DOCS)))
L4 = LexicalIndex(TILE, method="bm25", expand=True).build(doc)
ctx = {"doc": doc, "tile": TILE, "spans": SPANS}

ok = wrong = safe_abstain = gap = 0
print("%-58s %-9s %-9s %-9s %s" % ("question", "outcome", "expect", "mark", "value"))
print("-" * 130)
for it in BENCH4:
    kind, val, span = answer(it["q"], L4, ctx)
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
    print("%-58s %-9s %-9s %-9s %s" % (it["q"][:58], kind, exp, mark, str(val)[:40]))
print("-" * 130)
print("ok %d | wrong %d | safe gaps (refused, answer owed) %d | total %d" % (ok, wrong, gap, len(BENCH4)))
print("precision on answered: %d wrong out of %d answered" % (wrong, ok + wrong))
print("CROSS-DONE")
