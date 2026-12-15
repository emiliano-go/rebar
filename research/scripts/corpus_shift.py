"""Corpus shift: the whole pipeline on a book it has never seen (05/12/26).

Every guard, stop-list, verb family and threshold in the controller was tuned on KJV English. The
Book of Mormon (Gutenberg #17) is the harshest available shift: same register and grammar,
entirely different text, names and vocabulary. Same generator, same question types, same
controller, same guards. If the precision claims survive here they are properties of the
pipeline; if not, they are properties of the KJV.
"""
import json
import os
import random
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
BOOK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_paper/bom.txt")
verses = [v.strip() for v in open(BOOK, encoding="utf-8").read().split("\n") if v.strip()]
NAME = r"[A-Z][a-z]+"
VERBS = ("knew slew smote loved hated married beguiled took gave sent brought delivered blessed "
         "cursed anointed baptized baptised killed wounded deceived mocked rebuked healed "
         "commanded called answered told asked sought found left followed served feared "
         "worshipped buried sold bought carried led drove cast threw put set "
         "ordained wrote taught preached consecrated appointed saw heard made chose named").split()
vpat = "|".join(sorted(set(VERBS), key=len, reverse=True))
PAIR = re.compile(r"\b(%s)\s+(?:\w+\s+){0,3}(%s)\s+(?:\w+\s+){0,2}(%s)\b" % (NAME, vpat, NAME))
KIN = re.compile(r"\b(%s)\s+(?:was\s+)?the\s+(son|daughter|father|mother|wife|brother|sister)"
                 r"\s+of\s+(%s)\b" % (NAME, NAME))
BEGAT = re.compile(r"\b(%s)\s+begat\s+(%s)\b" % (NAME, NAME))
STOP = {"And", "But", "For", "Then", "Now", "So", "Behold", "Yet", "Thus", "Therefore",
        "Wherefore", "Moreover", "Also", "If", "When", "As", "It", "He", "She", "They",
        "How", "Ye", "Thee", "Thou", "Him", "Her", "Them", "Us", "Who", "What", "Whom",
        "Where", "Why", "Will", "Shall", "May", "Might", "Would", "Could",
        "Book", "Chapter", "Part"}  # section headers in THIS corpus are not names either

facts = defaultdict(list)
for v in verses:
    for m in PAIR.finditer(v):
        s, vb, o = m.group(1), m.group(2), m.group(3)
        if s in STOP or s == o or o in STOP:
            continue
        facts[(s, vb)].append((o, v))
    for m in KIN.finditer(v):
        who, rel, other = m.group(1), m.group(2), m.group(3)
        if who in STOP or other in STOP:
            continue
        facts[(who, "be_" + rel)].append((other, v))
    for m in BEGAT.finditer(v):
        s, o = m.group(1), m.group(2)
        if s in STOP or o in STOP:
            continue
        facts[(s, "begat")].append((o, v))

BASE = {"ordained": "ordain", "wrote": "write", "taught": "teach", "preached": "preach",
        "consecrated": "consecrate", "appointed": "appoint", "saw": "see", "heard": "hear",
        "made": "make", "chose": "choose", "named": "name",
        "knew": "know", "slew": "slay", "baptized": "baptise", "baptised": "baptise",
        "smote": "smite", "took": "take", "gave": "give", "sent": "send", "brought": "bring",
        "led": "lead", "drove": "drive", "threw": "throw", "put": "put", "set": "set"}
KINQ = {"be_son": ("Whose son was %s?", 1), "be_daughter": ("Whose daughter was %s?", 1),
        "be_father": ("Whose father was %s?", 1), "be_mother": ("Whose mother was %s?", 1),
        "be_wife": ("Whose wife was %s?", 1), "be_brother": ("Whose brother was %s?", 1),
        "be_sister": ("Whose sister was %s?", 1), "begat": ("Who did %s beget?", 0)}

def phrasings(subj, verb, obj):
    if verb in KINQ:
        q, which = KINQ[verb]
        return [(q % subj, obj), (q % subj, obj),
                ("According to the passage, " + (q % subj).lower(), obj)]
    b = BASE.get(verb, verb)
    return [
        ("Who did %s %s?" % (subj, b), obj),
        ("Whom did %s %s?" % (subj, b), obj),
        ("According to the passage, who did %s %s?" % (subj, b), obj),
        ("Whom did %s strike or deal with here?" % subj, obj),
        ("Name the person %s %s." % (subj, verb), obj),
        ("In this verse, %s %s whom?" % (subj, verb), obj),
        ("Who is the one %s %s?" % (subj, verb), obj),
        ("Which person did %s %s?" % (subj, b), obj),
        ("Complete: %s %s ___." % (subj, verb), obj),
    ]

rows = []
for (subj, verb), objs in facts.items():
    obj, verse = objs[0]
    for q, a in phrasings(subj, verb, obj):
        rows.append({"q": q, "a": a, "passage": verse, "fact": subj})

subjects = sorted({r["fact"] for r in rows})
rng = random.Random(int(os.environ.get("SEED", "31")))
rng.shuffle(subjects)
cut = int(0.60 * len(subjects))
test_facts = set(subjects[cut:])
fresh = [r for r in rows if r["fact"] in test_facts]
rng.shuffle(fresh)
fresh = fresh[:250]
print("corpus: %d facts, %d subjects; test slice %d questions from %d subjects"
      % (len(rows), len(subjects), len(fresh), len({r["fact"] for r in fresh})), flush=True)

from rebar_system import RebarSystem, parse_question
doc = open(BOOK, "rb").read()
S = RebarSystem(doc)

ok = wrong = abst = 0
bad = []
for it in fresh:
    a = S.answer(it["q"])
    if a.abstained:
        abst += 1
    elif a.text and a.text.lower() == it["a"].lower():
        ok += 1
    else:
        wrong += 1
        bad.append((it["q"], it["a"], a.text, getattr(a, "method", "?")))

n = len(fresh)
prec = 100.0 * ok / max(1, ok + wrong)
print("ok %d (%.1f%%)  wrong %d (%.1f%%)  abstain %d (%.1f%%)  PRECISION %.1f%%"
      % (ok, 100 * ok / n, wrong, 100 * wrong / n, abst, 100 * abst / n, prec), flush=True)
for q, gold, got, m in bad[:10]:
    p = parse_question(q)
    hits = len(S.search_entity(p["subject"])) if p["subject"] else -1
    print("  WRONG: %r gold=%r got=%r method=%s subj=%r hits=%d" % (q, gold, got, m, p["subject"], hits), flush=True)
json.dump(fresh, open("corpus_shift_questions.json", "w"), indent=1)
print("CORPUS-SHIFT-DONE", flush=True)
