"""Is the remaining retrieval miss a RANKING problem or a MATCHING problem?

recall@k for growing k on the winning expanded query: if the gold tile appears by k=50 for most
questions, the lexical index finds it and only the ordering is wrong (fixable with a better ranker).
If it never appears, the query vocabulary and the passage vocabulary simply do not overlap and no
amount of reranking helps - that gap needs semantic retrieval (blocked: no embedding model here).
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_system import build_doc
from lexical_index import LexicalIndex
from rebar_system import parse_question

DIR = os.path.dirname(os.path.abspath(__file__))
doc, _ = build_doc(32)
L = LexicalIndex(1024).build(doc)
pairs = json.load(open(os.path.join(DIR, "spike_weights/qa_expanded.json")))["test"][:150]

def expanded(q):
    p = parse_question(q)
    parts = [q]
    if p["verbs"]:
        parts.append(" ".join(p["verbs"]))
    if p["kin"]:
        parts.append("the %s of" % p["kin"])
    return " ".join(parts)

t0 = time.perf_counter()
queries = []
golds = []
for it in pairs:
    g = doc.find(it["passage"].encode()[:80])
    if g < 0:
        continue
    golds.append(g // 1024)
    queries.append(expanded(it["q"]))
print("gold defined for %d/%d questions" % (len(golds), len(pairs)), flush=True)
for k in (5, 10, 25, 50, 100):
    hit = 0
    for q, g in zip(queries, golds):
        top = [t for t, _ in L.search(q, k=k)]
        hit += g in top
    print("  k=%-4d gold in top-k: %d/%d = %.0f%%" % (k, hit, len(golds), 100 * hit / len(golds)),
          flush=True)
print("DIAG-DONE %.1fs" % (time.perf_counter() - t0), flush=True)
