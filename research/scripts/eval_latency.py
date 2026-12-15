"""Latency breakdown, which the review asked to be published rather than summarised.

Splits the per-question cost into the three stages so a slow stage can be identified rather than guessed.
"""
import json
import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_system import build_doc
from rebar_system import RebarSystem, parse_question

DIR = os.path.dirname(os.path.abspath(__file__))
doc, _ = build_doc(32)
t0 = time.perf_counter()
S = RebarSystem(doc)
build_s = time.perf_counter() - t0
print("index build: %.1f s for %.1f MB" % (build_s, len(doc) / 1e6), flush=True)

pairs = json.load(open(os.path.join(DIR, "spike_weights/qa_expanded.json")))["test"][:200]
t_search = t_extract = t_verify = 0.0
for it in pairs:
    p = parse_question(it["q"])
    if not p["subject"]:
        continue
    a0 = time.perf_counter()
    offs = S.search_entity(p["subject"])
    a1 = time.perf_counter()
    spans = []
    for off in offs:
        g = S.extract_at(off, p["subject"], p["verbs"], p["kin"])
        if g:
            spans.append(g)
    a2 = time.perf_counter()
    for v, pos in spans:
        S.verify(type("S", (), {"start": pos, "end": pos + len(v), "text": v})())
    a3 = time.perf_counter()
    t_search += a1 - a0
    t_extract += a2 - a1
    t_verify += a3 - a2

n = len(pairs)
print("\nper question (mean over %d):" % n, flush=True)
print("  entity search : %6.2f ms" % (t_search / n * 1000))
print("  extraction    : %6.2f ms" % (t_extract / n * 1000))
print("  verification  : %6.2f ms" % (t_verify / n * 1000))
print("  ----------------------------")
print("  total         : %6.2f ms" % ((t_search + t_extract + t_verify) / n * 1000))
print("LATENCY-DONE", flush=True)
