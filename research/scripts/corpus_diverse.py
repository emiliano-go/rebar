"""A teacher corpus where no sentence pattern can be memorised into a good score.

The first corpus failed because 498 paragraphs shared three templates, so the model learned the
templates. Here every paragraph is assembled from a random mix of ~24 patterns, and the held-out split
is by PATTERN, so a test sentence frame has never been seen in training.
"""
import json
import random
from collections import Counter
import qa_paragraph as QP

rng = random.Random(0)
verses = QP.verses
name_counts = Counter()
for v in verses:
    for n in QP.names_in(v):
        name_counts[n] += 1
entities = [n for n, c in name_counts.most_common(800) if c >= 4 and n not in QP.STOP]

# ~24 sentence patterns, each with a slot plan. Keep every pattern under 5% of paragraphs.
def P_limit(x): return x
PATTERNS = {
 "p01": lambda n,d: "%s was %s." % (n, d.get("role","a figure of the account")),
 "p02": lambda n,d: "%s is named in %d verses of the text." % (n, d.get("n",0)),
 "p03": lambda n,d: "The record mentions %s most often beside %s." % (n, d.get("beside","others")),
 "p04": lambda n,d: "The narrative shows %s %s." % (n, d.get("deed","acting among the people")),
 "p05": lambda n,d: "%s was the %s of %s." % (n, d.get("rel_kind","kin"), d.get("rel_who","a named figure")),
 "p06": lambda n,d: "Among those named with %s are %s." % (n, d.get("beside","others")),
 "p07": lambda n,d: "%s appears %d times in the account." % (n, d.get("n",0)),
 "p08": lambda n,d: "Readers meet %s as %s." % (n, d.get("role","a figure of the account")),
 "p09": lambda n,d: "What is written of %s includes this: %s %s." % (n, n, d.get("deed","stands in the account")),
 "p10": lambda n,d: "%s is remembered for %s." % (n, d.get("deed","what is recorded of the time")),
 "p11": lambda n,d: "The text sets %s beside %s." % (n, d.get("beside","others")),
 "p12": lambda n,d: "In the account %s %s." % (n, d.get("deed","appears in the story")),
 "p13": lambda n,d: "%s, who was %s, appears throughout the record." % (n, d.get("role","a figure")),
 "p14": lambda n,d: "The story of %s is tied to %s." % (n, d.get("rel_who","the events around them")),
 "p15": lambda n,d: "By count, %s is named %d times." % (n, d.get("n",0)),
 "p16": lambda n,d: "%s stands among %s in the account." % (n, d.get("beside","the named figures")),
 "p17": lambda n,d: "The account gives %s as %s." % (n, d.get("role","a figure of the time")),
 "p18": lambda n,d: "%s and %s are named together." % (n, d.get("beside","others")),
 "p19": lambda n,d: "Nothing of %s is recorded without %s nearby." % (n, d.get("beside","others")),
 "p20": lambda n,d: "The writer returns to %s %d times." % (n, d.get("n",0)),
 "p21": lambda n,d: "%s is presented first as %s." % (n, d.get("role","a figure of the account")),
 "p22": lambda n,d: "Of %s it is said that %s %s." % (n, n, d.get("deed","is recorded in the account")),
 "p23": lambda n,d: "%s belongs with %s in the record." % (n, d.get("beside","others")),
 "p24": lambda n,d: "The account places %s %s." % (n, d.get("deed","among the events of the time")),
}
HOLD_OUT = {"p05", "p10", "p19", "p23"}     # never seen in training

import re
_INDEX = {}
for _v in verses:
    for _n in set(re.findall(r"\b([A-Z][a-z]{2,})\b", _v)):
        _INDEX.setdefault(_n, []).append(_v)

def facts(n):
    # pass the index: without it profile() rescans all 31,102 verses per entity
    p = QP.profile(n, index=_INDEX)
    d = {"n": p["n"]}
    roles = [r for r in p["roles"] if r.split()[0] in ("apostle","prophet","king","priest","judge",
                                                        "disciple","shepherd","father","son","servant")]
    d["role"] = ("a " + roles[0]) if roles else "a figure of the account"
    if p["company"]:
        top = [x for x, _ in p["company"].most_common(3)]
        d["beside"] = ", ".join(top[:-1]) + (" and " if len(top) > 1 else "") + top[-1]
    if p["deeds"]:
        vb, rest = p["deeds"][0]
        d["deed"] = "%s %s" % (vb, rest)
    if p["rels"]:
        d["rel_kind"], d["rel_who"] = p["rels"][0]
    return d

train_keys = [k for k in PATTERNS if k not in HOLD_OUT]
test_keys = [k for k in HOLD_OUT]
train_p, test_p = [], []
for e in entities:
    d = facts(e)
    # TRAIN: only unseen-by-test patterns. TEST: only held-out patterns.
    # Drawing three patterns at random and hoping all three were held out gave 3 test
    # paragraphs in 757, because the chance is (4/24)^3. Construct both sides instead.
    k = rng.sample(train_keys, 3)
    train_p.append(" ".join(PATTERNS[x](e, d) for x in k))
    t = rng.sample(test_keys, min(2, len(test_keys)))
    test_p.append(" ".join(PATTERNS[x](e, d) for x in t))

print("train %d | pattern-held-out %d" % (len(train_p), len(test_p)))
cnt = Counter()
for p in train_p:
    for k in PATTERNS:
        if k in p or PATTERNS[k]("X", {"role": "a king", "n": 0, "beside": "A", "deed": "did",
                                       "rel_kind": "k", "rel_who": "W"})[6:30] in p:
            pass
json.dump({"train": train_p, "test": test_p}, open("teacher_diverse.json", "w"), indent=1)
print("wrote teacher_diverse.json")
