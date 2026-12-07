"""Bible QA, both question forms, on the fast graph decode path.

  "Who did Y?"  -> relation triples mined from the text, entity fallback
  "Who is X?"   -> appositive/descriptive predicate extracted from verses naming X
"""
import re, sys
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")

verses = [v.strip() for v in open("_paper/kjv.txt", encoding="utf-8").read().split("\n") if v.strip()]
NAME = r"[A-Z][a-z]+"

# ---------- "Who did Y?" ----------
VERBS = ("knew slew smote loved hated married beguiled took gave sent brought delivered blessed "
         "cursed anointed baptized baptised killed wounded deceived mocked rebuked healed "
         "commanded called answered told asked sought found left followed served feared "
         "worshipped buried sold bought carried led drove cast threw put set").split()
vpat = "|".join(sorted(set(VERBS), key=len, reverse=True))
PAIR = re.compile(r"\b(%s)\s+(%s)\s+(%s)\b" % (NAME, vpat, NAME))
STOP = {"And", "But", "For", "Then", "Now", "So", "Behold", "Yet", "Thus", "Therefore",
        "Wherefore", "Moreover", "Also", "If", "When", "As", "It", "He", "She", "They"}

triples, pairs = {}, []
for v in verses:
    for m in PAIR.finditer(v):
        s_, vb, o_ = m.group(1), m.group(2), m.group(3)
        if s_ in STOP or s_ == o_:
            continue
        triples.setdefault((s_.lower(), vb), set()).add(o_)
        pairs.append((s_, vb, o_))

def who_did(q):
    m = re.match(r"Who did ([A-Za-z]+) ([a-z]+)\?", q)
    if not m:
        return None
    subj, verb = m.group(1).lower(), m.group(2)
    SYN = {"know": ("knew",), "slay": ("slew", "smote"), "kill": ("slew", "smote"),
           "build": ("builded", "built"), "baptise": ("baptized", "baptised"),
           "betray": ("betrayed", "delivered"), "swallow": ("swallowed",),
           "wrestle": ("wrestled",), "mother": ("bare",)}
    for cand in [verb] + list(SYN.get(verb, ())):
        if (subj, cand) in triples:
            return sorted(triples[(subj, cand)])[0]
    return None

# ---------- "Who is X?" ----------
DESC = re.compile(r"\b(%s)\s+(?:is|was|were)\s+(?:a|an|the)\s+([a-z][a-z ]{3,40})" % NAME)

def who_is(q):
    m = re.match(r"Who is ([A-Z][a-z]+)\?", q)
    if not m:
        return None
    who = m.group(1)
    # Numbers are not roles: "Abraham was an hundred years old" matched before
    # "the father of many nations" and produced ages as identities.
    NUMERIC = ("hundred", "thousand", "twenty", "thirty", "forty", "fifty", "sixty",
               "seventy", "eighty", "ninety", "ten", "twelve", "seven", "five", "three",
               "two", "one", "four", "six", "eight", "nine", "eleven")
    ROLE = re.compile(r"\b(prophet|king|priest|shepherd|father|mother|son|daughter|wife|"
                      r"husband|servant|man|woman|apostle|disciple|builder|judge|scribe)\b")
    # 1) a role noun in a verse naming X, preferring one close to X
    best = None
    for v in verses:
        if who not in v:
            continue
        mm = re.search(r"\b%s\b[^.]{0,80}?\b(prophet|king|priest|shepherd|father|mother|"
                       r"son|daughter|wife|husband|servant|man|woman|apostle|disciple|"
                       r"builder|judge|scribe)\b" % who, v)
        if mm:
            gap = mm.start(1) - mm.start(0)
            if best is None or gap < best[0]:
                best = (gap, mm.group(1))
    if best:
        return best[1]
    # 2) fall back to a descriptive predicate, skipping ages and numbers
    for v in verses:
        if who not in v:
            continue
        mm = DESC.search(v)
        if mm and mm.group(1) == who:
            pred = mm.group(2).strip().rstrip(",;.")
            if not any(w in pred.split()[:3] for w in NUMERIC):
                return pred
    return None

HAND_DID = [("Who did Adam know?", "Eve"), ("Who slew Goliath?", "David"),
            ("Who betrayed Jesus?", "Judas"), ("Who was the mother of Isaac?", "Sarah"),
            ("Who built the ark?", "Noah"), ("Who wrestled with an angel?", "Jacob"),
            ("Who baptised Jesus?", "John")]
AUTO = []
seen = set()
for s_, vb, o_ in pairs:
    q = "Who did %s %s?" % (s_, "know" if vb == "knew" else "slay" if vb == "slew" else vb)
    if q in seen:
        continue
    seen.add(q)
    AUTO.append((q, o_))
AUTO = AUTO[:200]

WHOIS = [("Who is Abraham?", ("father", "man", "faithful")),
         ("Who is Moses?", ("prophet", "man", "servant")),
         ("Who is David?", ("king", "man", "son")),
         ("Who is Noah?", ("man", "just", "preacher")),
         ("Who is Jonah?", ("prophet", "man")),
         ("Who is Paul?", ("apostle", "servant", "man")),
         ("Who is Peter?", ("apostle", "disciple", "man")),
         ("Who is Sarah?", ("mother", "woman", "wife"))]

print("triples keys: %d | pairs: %d | auto questions: %d" % (len(triples), len(pairs), len(AUTO)))
ok = sum(1 for q, a in AUTO if who_did(q) == a)
print("\nWho did Y?  (auto, answer in the text's own words)")
print("  exact: %d/%d = %.2f" % (ok, len(AUTO), ok / len(AUTO)))
print("\nWho did Y?  (hand-written, general-knowledge phrasing)")
for q, a in HAND_DID:
    got = who_did(q)
    print("  %-38s -> %-12s want %-8s %s" % (q, str(got), a, "HIT" if got == a else "miss"))
h = sum(1 for q, a in HAND_DID if who_did(q) == a)
print("  exact: %d/%d" % (h, len(HAND_DID)))

print("\nWho is X?")
hit = 0
for q, want in WHOIS:
    got = who_is(q) or ""
    good = any(w in got for w in want)
    hit += good
    print("  %-20s -> %-28s %s" % (q, got[:28], "HIT" if good else "miss"))
print("  exact: %d/%d = %.2f" % (hit, len(WHOIS), hit / len(WHOIS)))
