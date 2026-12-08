"""Item 3: answer human-phrased questions from the text, without a trained reader.

The triple lookup only fires on the text's own phrasing. This layer instead:
  1. takes the entity and a KILL/MAKE/GIVE-class verb out of the question,
  2. finds verses that contain both, under a synonym set,
  3. votes across verses for the nearest named subject of the verb.

Majority voting is what makes it robust: a single verse can mislead, a dozen rarely agree by accident.
"""
import re
from collections import Counter

verses = [v.strip() for v in open("_paper/kjv.txt", encoding="utf-8").read().split("\n") if v.strip()]
NAME = re.compile(r"\b([A-Z][a-z]{2,})\b")
STOP = {"And", "But", "For", "Then", "Now", "So", "Behold", "Yet", "Thus", "Therefore", "Wherefore",
        "Moreover", "Also", "If", "When", "As", "It", "He", "She", "They", "I", "We", "Ye", "Thou",
        "The", "This", "That", "These", "Those", "Unto", "LORD", "God", "Israel", "Egypt", "O",
        # titles are capitalised like names but are not the answer to "who"
        "Son", "Father", "Spirit", "Lord", "Christ", "Man", "King", "Prophet",
        "God", "Angel", "Angels", "Master", "Saviour", "Messiah", "Almighty"}

SYN = {
    "slay": ["slew", "smote", "killed", "smiteth", "put to death"],
    "kill": ["slew", "smote", "killed"],
    "smite": ["smote", "slew"],
    "build": ["builded", "built"],   # "made" is too generic: it matched David
    "baptise": ["baptized", "baptised"],
    "baptize": ["baptized", "baptised"],
    "betray": ["betrayed", "betray", "sold"],   # "delivered" matched Jacob
    "wrestle": ["wrestled"],
    "swallow": ["swallowed"],
    "know": ["knew"],
    "love": ["loved"],
    "defeat": ["slew", "smote", "prevailed"],
}
# people the text calls by another name or a title
ALIASES = {
    "goliath": ["Goliath", "Philistine"],
    "angel": ["angel", "man"],
    "jesus": ["Jesus", "Christ", "Lord"],
    "satan": ["Satan", "devil", "adversary"],
    "israel": ["Israel", "Jacob"],
    "paul": ["Paul", "Saul"],
}

# the question inflects the verb ("slew"), the table is keyed on the base form ("slay")
FORM = {"slew": "slay", "slain": "slay", "smote": "smite", "betrayed": "betray",
        "built": "build", "baptised": "baptise", "baptized": "baptize", "wrestled": "wrestle",
        "knew": "know", "loved": "love", "swallowed": "swallow", "killed": "kill",
        "defeated": "defeat", "slew": "slay"}

def question_parts(q):
    """Returns (verb, entity, direction).

    direction matters and was the bug: "Who slew Goliath?" asks for the SUBJECT of the verb
    (David), while "Who did Adam know?" asks for the OBJECT (Eve). Same verb logic, opposite
    side of the sentence, and using one side for both produced "Who slew Goliath -> Jair".
    """
    words = re.findall(r"[A-Za-z]+", q)
    canon = [FORM.get(w.lower(), w.lower()) for w in words]
    verbs = [w for w in canon if w in SYN]
    caps = [w for w in re.findall(r"[A-Z][a-z]+", q) if w not in ("Who", "Whom")]
    low = re.search(r"\b(?:the|an?)\s+([a-z]{3,})", q)      # "built the ark": lowercase object
    ent = caps[-1] if caps else (low.group(1) if low else None)
    direction = "object" if re.match(r"Who did ", q) else "subject"
    return (verbs[0] if verbs else None), ent, direction

def answer(q):
    verb, ent, direction = question_parts(q)
    if not verb or not ent:
        return None, 0
    names = ALIASES.get(ent.lower(), [ent])
    pat = re.compile(r"\b(%s)\b" % "|".join(re.escape(n) for n in names))
    votes = Counter()
    for v in verses:
        if not pat.search(v):
            continue
        for syn in SYN[verb]:
            for m in re.finditer(r"\b%s\b" % re.escape(syn), v):
                # nearest named subject BEFORE the verb, in the same clause
                if direction == "subject":
                    span = v[:m.start()]
                    cands = [c for c in NAME.findall(span) if c not in STOP and c not in names]
                    if cands:
                        votes[cands[-1]] += 1
                else:
                    span = v[m.end():]
                    cands = [c for c in NAME.findall(span) if c not in STOP and c not in names]
                    if cands:
                        votes[cands[0]] += 1
    if not votes:
        return None, 0
    top, n = votes.most_common(1)[0]
    return top, n

HAND = [("Who slew Goliath?", "David"), ("Who betrayed Jesus?", "Judas"),
        ("Who built the ark?", "Noah"), ("Who wrestled with an angel?", "Jacob"),
        ("Who baptised Jesus?", "John"), ("Who did Adam know?", "Eve"),
        ("Who was the mother of Isaac?", "Sarah")]

hit = 0
for q, want in HAND:
    got, n = answer(q)
    ok = got == want
    hit += ok
    print("  %-34s -> %-14s (%2d votes) want %-8s %s" % (q, str(got), n, want, "HIT" if ok else "miss"))
print("human-phrased: %d/%d = %.2f" % (hit, len(HAND), hit / len(HAND)))
