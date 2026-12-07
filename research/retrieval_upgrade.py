"""Priority 1 of the second review (05/12/26): question -> tile retrieval.

The review's diagnosis: a question shares the entity with the passage but not the relation's
vocabulary - the question says "slay" while the KJV passage says "slew". Raw TF-IDF question
recall@5 is 55%. These variants measure whether that vocabulary gap is really the bottleneck,
before anything learned is attempted (no embedding model is installable in this venv).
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

def gold_tile(it):
    p = doc.find(it["passage"].encode()[:80])
    return p // TILE if p >= 0 else None

def query_for(q, mode):
    """Expand the question with the relation's OTHER FORMS (KJV vocabulary)."""
    p = parse_question(q)
    parts = [q]
    if mode in ("verbs", "verbs+ent", "verbs+ent+rerank") and p["verbs"]:
        parts.append(" ".join(p["verbs"]))
    if p["kin"] and mode != "raw":
        parts.append("the %s of" % p["kin"])
    if mode in ("verbs+ent", "verbs+ent+rerank") and p["subject"]:
        parts.append(" ".join([p["subject"]] * 3))
    return p, " ".join(parts)

def run(mode, k=5, pool=50):
    hit1 = hit5 = tot = 0
    t0 = time.perf_counter()
    for it in pairs:
        g = gold_tile(it)
        if g is None:
            continue
        p, q = query_for(it["q"], mode)
        cands = L.search(q, k=pool if mode.endswith("rerank") else k)
        if mode.endswith("rerank"):
            def rescore(t, s):
                tile_txt = doc[t * TILE:(t + 1) * TILE].lower()
                ent = tile_txt.count((p["subject"] or "").encode()) if p["subject"] else 0
                hasv = any(f.encode() in tile_txt for f in (p["verbs"] or []))
                return s + 0.15 * min(ent, 3) + (0.10 if hasv else 0.0)
            cands = sorted(((rescore(t, s), t) for t, s in cands), reverse=True)[:k]
        top = [t for _, t in cands] if cands and isinstance(cands[0][0], float) else [t for t, _ in cands]
        hit1 += int(g == (top[0] if top else -1))
        hit5 += int(g in top)
        tot += 1
    dt = (time.perf_counter() - t0) / tot * 1000
    return hit1, hit5, tot, dt

print("%-16s %-9s %-9s %s" % ("variant", "recall@1", "recall@5", "ms/query"), flush=True)
for mode in ("raw", "verbs", "verbs+ent", "verbs+rerank", "verbs+ent+rerank"):
    h1, h5, n, dt = run(mode)
    print("%-16s %d/%d=%.0f%% %d/%d=%.0f%%  %.1f"
          % (mode, h1, n, 100 * h1 / n, h5, n, 100 * h5 / n, dt), flush=True)
print("RETRIEVAL-UPGRADE-DONE", flush=True)
