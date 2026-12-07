"""Validate the 100% precision claim on questions the guards were never shown.

The two guards (role-noun subjects abstain; frequent subjects need two agreeing occurrences) were
designed AFTER looking at the 12 wrong answers of the original 200-question eval. A precision number
tuned on the same errors it is evaluated on is not a number. This regenerates the question set with
a different seed and DROPS any question whose passage appeared in the old test set, then re-measures.
"""
import json, random, re, sys, os
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
KJV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_paper/kjv.txt")
verses = [v.strip() for v in open(KJV, encoding="utf-8").read().split("\n") if v.strip()]
NAME = r"[A-Z][a-z]+"
VERBS = ("knew slew smote loved hated married beguiled took gave sent brought delivered blessed "
         "cursed anointed baptized baptised killed wounded deceived mocked rebuked healed "
         "commanded called answered told asked sought found left followed served feared "
         "worshipped buried sold bought carried led drove cast threw put set").split()
vpat = "|".join(sorted(set(VERBS), key=len, reverse=True))
PAIR = re.compile(r"\b(%s)\s+(?:\w+\s+){0,3}(%s)\s+(?:\w+\s+){0,2}(%s)\b" % (NAME, vpat, NAME))
KIN = re.compile(r"\b(%s)\s+(?:was\s+)?the\s+(son|daughter|father|mother|wife|brother|sister)"
                 r"\s+of\s+(%s)\b" % (NAME, NAME))
BEGAT = re.compile(r"\b(%s)\s+begat\s+(%s)\b" % (NAME, NAME))
STOP = {"And", "But", "For", "Then", "Now", "So", "Behold", "Yet", "Thus", "Therefore",
        "Wherefore", "Moreover", "Also", "If", "When", "As", "It", "He", "She", "They",
        "How", "Ye", "Thee", "Thou", "Him", "Her", "Them", "Us", "Who", "What", "Whom",
        "Where", "Why", "Will", "Shall", "May", "Might", "Would", "Could"}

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

BASE = {"knew": "know", "slew": "slay", "baptized": "baptise", "baptised": "baptise",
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

# seed 7: a different subject split than the seed-0 set the guards were designed against
subjects = sorted({r["fact"] for r in rows})
rng = random.Random(int(os.environ.get("SEED", "21")))
rng.shuffle(subjects)
cut = int(0.85 * len(subjects))
test_facts = set(subjects[cut:])
old = json.load(open("spike_weights/qa_expanded.json"))["test"]
old_passages = {r["passage"] for r in old}

fresh = [r for r in rows if r["fact"] in test_facts and r["passage"] not in old_passages]
rng.shuffle(fresh)
fresh = fresh[:200]
json.dump(fresh, open("fresh_questions.json", "w"), indent=1)
print("fresh: %d questions, %d subjects, passages disjoint from the old test set"
      % (len(fresh), len({r["fact"] for r in fresh})), flush=True)

from eval_system import build_doc
from rebar_system import RebarSystem
doc, _ = build_doc(32)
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
from rebar_system import parse_question
for q, gold, got, m in bad[:10]:
    p = parse_question(q)
    hits = len(S.search_entity(p["subject"])) if p["subject"] else -1
    print("  WRONG: %r gold=%r got=%r method=%s subj=%r hits=%d" % (q, gold, got, m, p["subject"], hits), flush=True)
print("FRESH-EVAL-DONE", flush=True)
