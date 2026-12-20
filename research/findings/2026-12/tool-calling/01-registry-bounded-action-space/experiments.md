# Experiments - 01 registry-bounded action space

## E1 (CPU-only, feasible now): measure the registry shortlist's recall ceiling on Rebar's own registry
Goal: before building a resolver, check whether a cheap deterministic scorer can keep the right tool in a top-k list over Rebar's real 33-tool registry.

Data: `tool_system/fixtures/vocab.json` (33 tools with `keywords`, `strong`, `nouns`, `req_fields`). Build queries from held-out keyword/noun paraphrases (leave-one-out: remove one vocabulary item from a tool and use it as the query), then score all tools by exact/stem overlap.

```
python3 - <<'PY'
import json
d=json.load(open('tool_system/fixtures/vocab.json'))['tools']
def stems(t): return list(dict.fromkeys(t.get('strong',[])+t.get('keywords',[])))
for k in (3,5,8,10,33):
    hit=tot=0
    for name,t in d.items():
        for q in stems(t):
            scored=sorted(d, key=lambda n: -(sum(1 for v in stems(d[n]) if q==v) + 0.5*sum(1 for v in stems(d[n]) if q[:4]==v[:4])))
            hit+= name in scored[:k]; tot+=1
    print(k, round(100*hit/tot,1))
PY
```

Expected reading: recall@5 near 100% on a 33-tool registry, meaning the resolver is not the binding constraint at today's scale; recall@5 will degrade as the registry grows, which is when the organ pays.

## E2 (CPU-only, feasible now): token budget of bounded vs full exposure
Take the BFCL-official local run (`400` cases) and count the schema bytes that would be sent per case under (a) all 33 tools, (b) top-5. Using the compiled rendering from finding 02, all tools total 3,547-3,579 bytes (the exact number depends on dedup order); a top-5 shortlist spans **225 bytes** for the five smallest tools to **1,404 bytes** for the five largest (45-280 bytes per tool). Prediction: 36-94% input reduction depending on the shortlist, with no recall loss at 33 tools. Repeat with a synthetic 200-tool registry (permuted vocabulary) to find the registry size where recall@5 falls below 95%; that size is the trigger for adaptive depth.

## E3 (harness, needs Rebar model): routing ablation
Datasets: BFCL v3 non-live subset as wired in `tool_system/bfcl_official.py` (limit 400 for quick runs), plus a cold-start registry-size sweep (5, 20, 50, 100, 300, 1000 synthetic tools).
Arms: (a) full registry in context, (b) deterministic top-5, (c) adaptive depth with confidence floor, (d) top-5 + `describe()` on demand.
Metrics: route accuracy, action accuracy, args accuracy, irrelevance FPR/TPR, tokens/case, latency.
Controls: identical decoder settings and cases across arms; paired bootstrap over cases; log shortlist recall vs full registry on every case so a pruning miss is never counted as a model error.
Success criterion: no loss in route accuracy at >=70% fewer tool tokens, and a measurable gain on `multiple` and live categories.

## E4 (analysis): Plan-then-Retrieve vs Retrieve-then-Plan on Rebar's grammar
Classify the local BFCL cases by number of required tools (1 vs >=2). Prediction from 2610.19068: direct resolve wins single-tool; stub-first wins multi-tool. Test with the deterministic resolver only (no model) by comparing recall@5 of the two strategies per class. CPU-only once the stub generator exists (it can be a simple verb+field extractor).
