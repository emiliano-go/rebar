#!/usr/bin/env python3
"""How predictable is the next prompt's prefix? Measured on the 400 BFCL prompts
used by the grammar test (research/testing/super-decode/grammar/prompts_bfcl400.txt).

Predictors:
  prev      next prefix = the previous prompt (arrival order)
  nearest   next prefix = the longest common prefix with any other prompt (oracle
            nearest-neighbour; an upper bound for a template/plan predictor)
  trie      next prefix = the deepest shared prefix with any shorter prompt
Reports the reusable fraction (LCP / prompt length) as percentiles.
"""
import statistics, json

PROMPTS = "/home/eclipse/Documents/GitHub/rebar/research/testing/super-decode/grammar/prompts_bfcl400.txt"

def lcp(a, b):
    n = min(len(a), len(b)); i = 0
    while i < n and a[i] == b[i]: i += 1
    return i

def pct(xs, p):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(p * (len(xs) - 1)))]

texts = [l for l in open(PROMPTS, encoding="utf-8", errors="replace").read().split("\n") if l.strip()]
# prompts may span lines; also treat the whole file split on blank lines
if len(texts) < 50:
    texts = [t for t in open(PROMPTS, encoding="utf-8", errors="replace").read().split("\n\n") if t.strip()]
res = {"n_prompts": len(texts), "len_mean": statistics.mean(map(len, texts))}
prev = [lcp(texts[i], texts[i - 1]) / max(1, len(texts[i])) for i in range(1, len(texts))]
nearest = []
for i, t in enumerate(texts):
    best = 0
    for j, u in enumerate(texts):
        if i != j and len(u) >= len(t):
            best = max(best, lcp(t, u))
            if best == len(t): break
    nearest.append(best / max(1, len(t)))
trie = []
for i, t in enumerate(texts):
    best = max((lcp(t, u) for j, u in enumerate(texts) if j != i and len(u) <= len(t)), default=0)
    trie.append(best / max(1, len(t)))
for name, xs in (("prev", prev), ("nearest", nearest), ("trie", trie)):
    res[name] = {"p10": round(pct(xs, .1), 3), "p50": round(pct(xs, .5), 3), "p90": round(pct(xs, .9), 3), "mean": round(statistics.mean(xs), 3)}
print(json.dumps(res, indent=1))
json.dump(res, open("prefix-predictability.json", "w"), indent=1)
