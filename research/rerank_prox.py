"""Two-stage retrieval, second stage: rank the top-50 candidate tiles by RELATION EVIDENCE.

The review asked for recall-oriented first stage + precision-oriented rerank. Measured fact from
diag_recall_k: the gold tile is in the top-50 for 89% of questions but top-5 for only 63% - the
deficit is ordering, not matching. Entity-count reranking already failed (genealogy tiles mention
every name); the signal that should matter is PROXIMITY: the passage holds the subject and a verb
form of the asked relation within a few bytes ("And Cush begat Nimrod").
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_system import build_doc
from lexical_index import LexicalIndex
from rebar_system import parse_question

DIR = os.path.dirname(os.path.abspath(__file__))
doc, _ = build_doc(32)
TILE = 1024
L = LexicalIndex(TILE).build(doc)
pairs = json.load(open(os.path.join(DIR, "spike_weights/qa_expanded.json")))["test"][:150]

def expanded(q):
    p = parse_question(q)
    parts = [q]
    if p["verbs"]:
        parts.append(" ".join(p["verbs"]))
    if p["kin"]:
        parts.append("the %s of" % p["kin"])
    return p, " ".join(parts)

def proximity(seg: bytes, subject, forms, kin, span=80):
    """1.0 when subject and a verb form (or the kin pattern) sit within `span` bytes in this tile."""
    if subject:
        s = subject.encode()
        start = 0
        while True:
            i = seg.find(s, start)
            if i < 0:
                break
            start = i + 1
            for f in forms or []:
                if seg.find(f.encode(), max(0, i - span), min(len(seg), i + span + len(f))) >= 0:
                    return 1.0
            if kin and seg.find(b"the " + kin.encode() + b" of", i, min(len(seg), i + 2 * span)) >= 0:
                return 1.0
    return 0.0

def run(pool, k, mode):
    hit1 = hit5 = tot = 0
    t0 = time.perf_counter()
    for it in pairs:
        g = doc.find(it["passage"].encode()[:80])
        if g < 0:
            continue
        g = g // TILE
        p, q = expanded(it["q"])
        cands = L.search(q, k=pool)
        if mode != "none":
            scored = []
            for t, s in cands:
                prox = proximity(doc[t * TILE:(t + 1) * TILE].lower(),
                                 p["subject"], p["verbs"], p["kin"])
                if mode == "boost":
                    scored.append((s + 0.3 * prox, t))
                elif mode == "lex":            # proximal tiles first, tf-idf as tiebreak
                    scored.append((prox, s, t))
            if mode == "boost":
                scored = sorted(scored, reverse=True)
                top = [t for _, t in scored[:k]]
            else:
                scored = sorted(scored, key=lambda x: (-x[0], -x[1]))
                top = [x[2] for x in scored[:k]]
        else:
            top = [t for t, _ in cands[:k]]
        hit1 += int(g == (top[0] if top else -1))
        hit5 += int(g in top)
        tot += 1
    dt = (time.perf_counter() - t0) / tot * 1000
    return hit1, hit5, tot, dt

print("%-22s %-9s %-9s %s" % ("rerank", "recall@1", "recall@5", "ms/query"), flush=True)
for mode in ("none", "boost", "lex"):
    h1, h5, n, dt = run(50, 5, mode)
    print("%-22s %d/%d=%.0f%% %d/%d=%.0f%%  %.1f"
          % (mode, h1, n, 100 * h1 / n, h5, n, 100 * h5 / n, dt), flush=True)
print("RERANK-DONE", flush=True)
