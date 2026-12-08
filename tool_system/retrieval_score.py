#!/usr/bin/env python3
"""Retrieval, scored: what the ranking arm actually buys.

retrieval_battery.py proves the arm changes six scenarios. It does not say how
often it is right, and "it helped once" is not a measurement. This scores three
arms on labelled questions over one archive:

    none    the order the rows sit in, which is what a list did before the arm
    plain   shared words, every one weighted the same, wherever it sits
    arm     idf, a doubled weight for the record's own name, one slip of a word

Questions are labelled by construction rather than by opinion. Three families,
because the arm claims three things:

    unique      a word only one record holds should find that record
    position    a record and an unrelated note share both words, and the record
                whose NAME carries one of them should win: this is what the
                doubled weight is for
    typo        the word is misspelled by one slip, so nothing matches exactly:
                this is what the one-slip arm is for

Each family reports recall@1 and recall@3, and every miss is printed with the
rank it landed at. A family where plain matching does as well is reported as
such: a component that buys nothing should be visible here, not defended in a
paragraph.

Run: python3 retrieval_score.py
"""
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(REPO), "rebar-mcp"))

import rebartools.tool_ctl as tool_ctl  # noqa: E402

ROOT = "/tmp/rebar_scores"
DATA = os.path.join(ROOT, "users", "default")
shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(DATA, exist_ok=True)

# Notes from other topics first, on purpose: a plain matcher breaks a tie by
# position, so a distractor that sits earlier is the case the doubled weight has
# to beat. Six topics a person keeps procedures about follow.
DISTRACTORS = [
    ("meds", "the nas disks hold the backup of the repeat prescription scan"),
    ("meds", "the charcoal tablets and the kettle filter both come from the "
             "pharmacy"),
    ("router", "the hinge on the cabinet beside the gate needs a screw"),
    ("gate", "the printer cable runs under the router and out by the latch"),
    ("kettle", "the scraps bin sits by the compost and the kettle, empty it"),
]

CORPUS = [
    ("backup", "copy the archive to the nas at midnight"),
    ("backup", "upload the archive to the cloud on sundays"),
    ("backup", "write the archive to glacier every quarter"),
    ("backup", "mirror the photographs onto the usb before travelling"),
    ("meds", "metformin with breakfast and refill on the twelfth"),
    ("meds", "lisinopril before bed and refill on the twentieth"),
    ("meds", "vitamin after lunch and refill on the thirtieth"),
    ("meds", "inhaler before running and replace the cartridge"),
    ("kettle", "descale with citric acid once a month"),
    ("kettle", "rinse the reservoir after each boil"),
    ("kettle", "change the charcoal filter each season"),
    ("kettle", "dry the base with a cloth to stop corrosion"),
    ("gate", "lock the side gate at dusk"),
    ("gate", "oil the hinge twice a year"),
    ("gate", "tighten the latch with the small screwdriver"),
    ("gate", "prop it open in high wind"),
    ("router", "reboot by unplugging the power for ten seconds"),
    ("router", "change the wifi password from the admin page"),
    ("router", "reserve the printer address so it stops moving"),
    ("router", "update the firmware after checking the release notes"),
    ("compost", "turn the heap every fortnight"),
    ("compost", "add only vegetable scraps, never meat"),
    ("compost", "keep the heap damp through summer"),
    ("compost", "cover the bin before heavy rain"),
]

# The topic word and the distinctive word both live in the note's body, and the
# record itself has one in its name and one in its value. A person would say
# either sentence and mean the record.
PAIRS = [
    ("the nas backup procedure", "nas"),
    ("the charcoal kettle procedure", "charcoal"),
    ("the hinge gate procedure", "hinge"),
    ("the printer router procedure", "printer"),
    ("the scraps compost procedure", "scraps"),
]

STOP = set(("the", "and", "for", "with", "that", "this", "what", "which", "who",
            "when", "where", "how", "was", "were", "are", "is", "did", "does",
            "you", "your", "about", "from", "into", "than", "then", "they",
            "them", "there", "here", "have", "has", "had", "not", "but", "all",
            "any", "before", "after", "every", "each", "onto", "stop", "only",
            "never", "once", "twice", "also"))


def tokens(text):
    out = []
    for w in re.findall(r"[a-z0-9]+", str(text).lower()):
        if len(w) >= 3 and w not in STOP:
            out.append(w)
    return out


rows = []
for i, (topic, phrase) in enumerate(DISTRACTORS + CORPUS):
    rows.append({"id": "r%d" % (i + 1), "title": topic, "value": phrase})
with open(os.path.join(DATA, "procedures.json"), "w") as fh:
    json.dump(rows, fh)

ctl = tool_ctl.ToolCtl(data=ROOT)
stored = ctl._read("procedures")
by_id = dict((r["id"], r) for r in stored)
archive_rank = dict((r["id"], i) for i, r in enumerate(stored))


def naive(turn):
    """Shared words, every one worth the same, no position, no slip.

    This is the honest comparison for the arm rather than a straw man: it is
    what a store does when it only counts matches. If the arm cannot beat this,
    its weights are decoration.
    """
    want = set(tokens(turn))
    out = {}
    for rec in stored:
        body = set(tokens(" ".join(str(rec.get(k, "")) for k in rec)))
        out[rec["id"]] = float(len(want & body))
    return out


def order(scores):
    """Ids best first, ties kept in the archive's own order."""
    return [i for i, _ in sorted(scores.items(),
                                 key=lambda kv: (-kv[1], archive_rank[kv[0]]))]


def scored(name, cases, arm_scores):
    hits1 = hits3 = 0
    for question, want in cases:
        ids = order(arm_scores(question))
        rank = ids.index(want) + 1 if want in ids else 0
        if rank == 1:
            hits1 += 1
        if 1 <= rank <= 3:
            hits3 += 1
        if rank != 1:
            print("           %-40s %s landed %s, top: %s%s" % (
                question, want, rank or "nowhere", ids[:2],
                "" if want in ids else ""))
    n = float(len(cases)) or 1.0
    print("  %-6s n=%-3d recall@1 %.2f  recall@3 %.2f" % (
        name, len(cases), hits1 / n, hits3 / n))
    return hits1 / n, hits3 / n


seen = {}
for rec in stored:
    for w in set(tokens(" ".join(str(rec.get(k, "")) for k in rec))):
        seen.setdefault(w, set()).add(rec["id"])

unique = []
for rec in stored:
    for w in tokens(" ".join(str(rec.get(k, "")) for k in rec)):
        if len(w) >= 5 and seen.get(w) == {rec["id"]}:
            unique.append(("the %s %s procedure" % (w, rec["title"]), rec["id"]))
            break

position = []
for question, word in PAIRS:
    holders = seen.get(word) or set()
    titled = [i for i in holders if by_id[i]["title"] in question]
    if len(titled) != 1:
        print("label error: %r has holders %s" % (question, sorted(holders)))
        sys.exit(2)
    position.append((question, titled[0]))

typo = []
for question, want in unique[:12]:
    parts = question.split()
    w = parts[1]
    if len(w) < 6:
        continue
    slipped = w[0] + w[2] + w[1] + w[3:]
    if slipped in seen:
        continue
    typo.append(("the %s %s procedure" % (slipped, parts[2]), want))

print("archive: %d rows, %d labelled questions\n"
      % (len(stored), len(unique) + len(position) + len(typo)))


def arm(turn):
    return ctl._rank("procedures", stored, turn)


def none_arm(_turn):
    return dict((r["id"], 0.0) for r in stored)


print("unique (a word only one record holds)")
u_plain = scored("plain", unique, naive)
u_arm = scored("arm", unique, arm)
print("\nposition (two records share both words, one carries one as its name)")
p_none = scored("none", position, none_arm)
p_plain = scored("plain", position, naive)
p_arm = scored("arm", position, arm)
print("\ntypo (one slip: nothing matches exactly)")
t_plain = scored("plain", typo, naive)
t_arm = scored("arm", typo, arm)

fail = 0


def gate(name, ok, detail=""):
    global fail
    print("%s %s%s" % ("PASS" if ok else "FAIL", name,
                       "" if ok else " - " + str(detail)[:200]))
    if not ok:
        fail += 1


print()
gate("a word only one record holds is found by plain matching too",
     u_plain[0] >= 0.99, u_plain)
gate("the arm does not lose what plain matching already gets",
     u_arm[0] >= u_plain[0], (u_arm, u_plain))
gate("when the words are shared, the record whose name carries one wins",
     p_arm[0] > p_plain[0], (p_arm, p_plain))
gate("a plain matcher breaks that tie by position and picks the note",
     p_none[0] <= p_plain[0], (p_none, p_plain))
gate("a slipped word is recovered by the arm and not by plain matching",
     t_arm[0] > t_plain[0], (t_arm, t_plain))

print("\narm   recall@1: unique %.2f, position %.2f, typo %.2f"
      % (u_arm[0], p_arm[0], t_arm[0]))
print("plain recall@1: unique %.2f, position %.2f, typo %.2f"
      % (u_plain[0], p_plain[0], t_plain[0]))
print("FAILS: %d" % fail)
shutil.rmtree(ROOT, ignore_errors=True)
sys.exit(1 if fail else 0)
