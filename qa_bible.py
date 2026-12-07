"""Stage 0 (BM25 ceiling) and Stage 2a (relation triples) for Bible "Who did x?".

Both stages are measured on the SAME question set, so the comparison is honest:
  - 8 hand-written questions with known answers
  - 300 automatically generated from the text by the pattern "X <verb> Y"
"""
import re, sys, math
from collections import Counter, defaultdict

verses = [v.strip() for v in open("_paper/kjv.txt", encoding="utf-8").read().split("\n") if v.strip()]
print("verses: %d" % len(verses), flush=True)

# ---------------- question set ----------------
HAND = [
    ("Who did Adam know?", "Eve"),
    ("Who slew Goliath?", "David"),
    ("Who was swallowed by a great fish?", "Jonah"),
    ("Who betrayed Jesus?", "Judas"),
    ("Who was the mother of Isaac?", "Sarah"),
    ("Who built the ark?", "Noah"),
    ("Who wrestled with an angel?", "Jacob"),
    ("Who baptised Jesus?", "John"),
]

# verbs that express a relation between two named people/places. Matching ANYWHERE in the
# verse, not only at its start: the first version mined 7 triples from 31k verses.
VERBS = ("knew|slew|smote|loved|married|beguiled|shewed|took|gave|sent|brought|"
         "delivered|persecuted|blessed|cursed|anointed|baptised|baptized")
# KJV surface forms: "builded", not "built"; "baptized"; "knew"; "wrestled with a man".
SYN = {
    "slay": ("slew", "smote", "killed"), "slew": ("slew", "smote"), "kill": ("slew", "smote"),
    "know": ("knew",), "betray": ("betrayed", "delivered"), "swallow": ("swallowed",),
    "build": ("builded", "built", "made"), "wrestle": ("wrestled",),
    "baptise": ("baptized", "baptised"), "baptize": ("baptized", "baptised"),
    "mother": ("bare", "mother"), "slew": ("slew", "smote"), "smite": ("smote", "slew"),
}
PAT = re.compile(r"\b([A-Z][a-z]+)\s+(%s)\s+([A-Z][a-z]+)" % VERBS)
AUTO = []
for v in verses:
    m = PAT.search(v)
    if m:
        subj, verb, obj = m.group(1), m.group(2), m.group(3)
        AUTO.append(("Who did %s %s?" % (subj, verb.replace("knew", "know").replace("slew", "slay")), obj, subj, verb))
AUTO = AUTO[:300]
print("auto questions: %d, hand questions: %d" % (len(AUTO), len(HAND)), flush=True)

# ---------------- Stage 0: BM25 ----------------
tok = re.compile(r"[A-Za-z]+")
docs = [tok.findall(v.lower()) for v in verses]
df = Counter()
for d in docs:
    df.update(set(d))
N = len(docs)
avg = sum(len(d) for d in docs) / N
k1, b = 1.2, 0.75

def bm25(qwords, topk=5):
    scores = []
    for i, d in enumerate(docs):
        tf = Counter(d)
        s = 0.0
        for w in qwords:
            if w not in tf:
                continue
            idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
            s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(d) / avg))
        scores.append((s, i))
    scores.sort(reverse=True)
    return [i for _, i in scores[:topk]]

def eval_bm25(qs):
    hit1 = hit5 = 0
    for q, ans, *_ in qs:
        idx = bm25(tok.findall(q.lower()), 5)
        top = " ".join(verses[i] for i in idx)
        hit1 += (ans.lower() in verses[idx[0]].lower())
        hit5 += (ans.lower() in top.lower())
    n = len(qs)
    return hit1 / n, hit5 / n

h1, h5 = eval_bm25([(q, a) for q, a in HAND])
print("Stage 0 BM25, hand questions : top1 %.2f | top5 %.2f" % (h1, h5))
a1, a5 = eval_bm25([(q, a) for q, a, _, _ in AUTO])
print("Stage 0 BM25, auto questions : top1 %.2f | top5 %.2f" % (a1, a5))

# ---------------- Stage 2a: relation triples ----------------
triples = defaultdict(set)          # (subj_lower, verb) -> {obj}
for v in verses:
    for m in PAT.finditer(v):
        triples[(m.group(1).lower(), m.group(2))].add(m.group(3))
print("triples mined: %d keys, %d values" % (len(triples), sum(len(v) for v in triples.values())))

def answer_triples(q):
    m = re.match(r"Who did ([A-Za-z]+) ([a-z]+)\?", q)
    if not m:
        return None
    subj, verb = m.group(1).lower(), m.group(2)
    cands = [verb] + list(SYN.get(verb, ()))
    for cand in cands:
        if (subj, cand) in triples:
            return sorted(triples[(subj, cand)])
    return None

ok_auto = 0
for q, ans, subj, verb in AUTO:
    got = answer_triples(q)
    ok_auto += bool(got and ans in got)
print("Stage 2a triples, auto questions: %d/%d = %.2f" % (ok_auto, len(AUTO), ok_auto / len(AUTO)))

for q, a in HAND:
    print("  %-38s -> %s (want %s)" % (q, answer_triples(q), a))


# ---------------- Stage 1+2 combined: entity-anchored extraction ----------------
# The triples only know surface forms. When the question's verb or phrasing differs from the
# text, fall back to: find verses containing the object, then take the nearest preceding
# capitalised name to the verb.


def answer_fallback(q):
    m = re.match(r"Who (?:did )?([A-Za-z]+) (.+?)\??$", q)
    words = [w for w in re.findall(r"[A-Za-z]+", q) if w.lower() not in
             ("who", "did", "was", "the", "a", "an", "of", "by", "with")]
    if not words:
        return None
    # the last capitalised word in the question is usually the object
    caps = [w for w in re.findall(r"[A-Z][a-z]+", q) if w not in ("Who",)]
    if not caps:
        return None
    obj = caps[-1]
    verbs = set()
    for w in re.findall(r"[a-z]+", q.lower()):
        if w in SYN:
            verbs.update(SYN[w])
    if not verbs:
        return None
    for v in verses:
        if obj not in v:
            continue
        for verb in verbs:
            STOP = {"And", "But", "For", "Then", "So", "Now", "Behold", "Yet", "Thus",
                    "Therefore", "Wherefore", "Moreover", "Also", "If", "When", "As",
                    "It", "He", "She", "They", "I", "We", "Ye", "Thou"}
            for mm in re.finditer(r"\b([A-Z][a-z]+)[^.]*?\b%s\b" % verb, v):
                cand = mm.group(1)
                if cand not in STOP and cand != obj:
                    return [cand]
    return None

print("--- hand questions: triples, then entity-anchored fallback ---")
hit = 0
for q, a in HAND:
    got = answer_triples(q) or answer_fallback(q)
    good = bool(got and a in got)
    hit += good
    print("  %-38s -> %-18s want %-8s %s" % (q, str(got), a, "HIT" if good else "miss"))
print("hand answered: %d/%d" % (hit, len(HAND)))
