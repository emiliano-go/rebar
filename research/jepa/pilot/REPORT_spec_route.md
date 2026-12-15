# Zero-shot spec-embedding tool router — evaluation

Date: 15/12/2026. Owner files: `organ/spec_route.py`,
`tool_system/spec_route_test.py`, `research/jepa/pilot/exp/spec_route/`
(`probe_variants.py`, `evaluate.py`, `eval_results.json`, `probe_cache.npz`).
No other repo source was modified.

## Verdict

**Not good enough as a zero-shot fallback for newly registered tools.** The
frozen 3M decoder's last hidden feature ranked by whitened cosine to registry
specs carries *some* signal (held-out-8 recall@3 0.759) but its routing quality
is far below the existing keyword / hashed-n-gram routers on the same queries:
held-out positive top-1 **0.167** vs keyword **1.000** and dense_route **0.667**;
when it does route, conditional top-1 is **0.581** (held-out-8) and
**0.225** (all 27 tools), with **23.3% / 56.7%** false routes on off-topic
negatives at the train-calibrated thresholds. On the 6-tool val split it
routes only 5.3% of 600 positives (train-calibrated threshold transfer gap) at
0.719 conditional accuracy and 4% false-route, against the trained linear head's
0.886 conditional / 1% false-route. New tools still need a trained head (a few
examples) or a trained shared projection; plain spec cosine on this hidden
feature is not a usable router.

## What was built

`organ/spec_route.py` — lazy, torch-free at import; same decoder feature as the
semantic head (prompt `[256] + utf8(normalize_text(text)) + b"\ntool> "`, hook on
`model.norm`, 256-d `concat(l2(h[-1]), l2(h.mean(0)))`), same normalization /
window / short / leading-negation guards (imported from `organ.semantic_route`).

- `available()`, `warm()`, `reset_cache()`, `spec_digest(tools)`,
  `route(text, tools=None) -> {tool, confidence, margin} | None`,
  `rank(text, tools, k)` (top-k cosines, no thresholds),
  `query_vector(text)` (L2-normalised raw 256-d), `spec_vector(name, spec)`.
- Registry: default `tool_system/rebartools/tools_registry.json` (27 tools),
  overridable with `REBAR_SPEC_ROUTE_REGISTRY`; checkpoint override
  `REBAR_SPEC_ROUTE_CKPT` (fallback `REBAR_SEMANTIC_CKPT`), default
  `models/rebar-intent-v3d.pt`.
- Spec text convention (reference `organ/dense_route.py`): tool name,
  description, keywords, strong_keywords, nouns, phrasing templates + suffix
  values, field names/types; split into <=110-byte chunks, normalized, encoded
  in one padded batch, then averaged.
- **Scoring:** raw hidden cosines are near 0.9 for every pair (large common
  direction) and rank at chance. The module whitens with per-dimension mean/std
  computed **from the registry spec chunks themselves** (no labels, no
  retraining, cached under `spec_digest`); query and tool vectors are whitened,
  L2-normalised and compared by cosine. `TAU1=0.25`, `TAU2=0.0`.
- Abstains (None) on missing model/registry, empty/short (<6 B)/long (>120 B)/
  leading negation text, invalid registry, or score/margin below thresholds;
  never raises on serving input. Cache: query features, spec vectors (8
  digests), route results (512); one lock around model/spec state.
- Thresholds calibrated on **train only** (below); held-out sets were never
  used to pick them.

## Threshold calibration (train only)

`research/jepa/data/train.jsonl`, 600 positives + 200 negatives, 6 trained
tools, whitened cosine, grid tau1 0..0.85 step 0.05, tau2 0..0.40 step 0.02,
objective routed-correct F1 subject to train false-route <= 0.05. Chosen
**tau1 = 0.25, tau2 = 0.0**: 68/600 positives routed-correct, 111 routed,
train FRR 0.0468. tau2 = 0 means the margin guard added nothing on train.
The thresholds do not transfer: train FRR 4.7% vs held-out off-topic 23.3%
(held-out-8) / 56.7% (all 27), and train routed-recall 11.3% vs val6 5.3%.

## Results

### Held-out tools (8 tools never in the 6-tool head training data)

Queries generated deterministically from each held-out tool's registry phrasing
templates x 6 filler sets, suffix variants on/off -> 108 queries. Baselines on
the same queries with the full 27-tool registry:

| router | top1 (all pos) | top1 cond. | recall@3 | routed pos | abstain pos |
|---|---|---|---|---|---|
| spec_route (heldout-8 subset) | 0.1667 | 0.5806 | 0.7593 | 0.2870 | 0.7130 |
| spec_route (all 27 tools) | 0.1481 | 0.2254 | 0.3611 | 0.6574 | 0.3426 |
| dense_route (all 27) | 0.6667 | 1.0000 | 0.9537 | 0.6667 | 0.3333 |
| keyword (all 27) | 1.0000 | 1.0000 | n/a | 1.0000 | 0.0000 |

With 30 constructed off-topic/negation negatives appended:

| router | false-route rate |
|---|---|
| spec_route (heldout-8) | 0.2333 |
| spec_route (all 27) | 0.5667 |
| dense_route (all 27) | 0.2667 |
| keyword (all 27) | 0.1333 |

Caveat: the held-out queries are built from registry phrasing templates, which
contain the tools' own keywords, so keyword naturally scores 1.0; the point is
that spec-route cosine cannot yet turn the same queries into correct routes.

### 6-tool val split (700 rows: 600 positives, 100 negatives)

| router | top1 all pos | top1 cond. | recall@3 | abstain pos | false-route |
|---|---|---|---|---|---|
| spec_route (6 tools) | 0.0383 | 0.7188 | 0.7450 | 0.9467 | 0.0400 |
| dense_route (6 tools) | 0.0867 | 0.4444 | 0.1983 | 0.8050 | 0.2400 |
| keyword | 0.5217 | 0.7985 | n/a | 0.3467 | 0.2400 |
| semantic head (trained) | 0.6867 | 0.8860 | n/a | 0.2250 | 0.0100 |

`spec_route` predicts tool only (no action). Its high conditional accuracy
comes with 94.7% abstention on val; as an overall router it is ~12x worse than
keyword and ~18x worse than the trained head (all-positive top-1).

## Latency and memory (CPU, single core, loaded host)

| item | measured |
|---|---|
| module import (torch-free) | 0.042 s |
| model load / available() | ~2.0 s cold |
| first route (build 27-tool spec vectors + query) | ~4.4 s |
| steady-state uncached query | ~26 ms |
| cached query | 0.0005 s |
| RSS before load / after load | 16.1 MB / 268.3 MB (torch) |
| 6-tool val p50 per query | ~32 ms (spec_route) / ~34 ms (trained head) / 0.4 ms keyword / 0.6 ms dense |

The spec-vector build is per registry digest; caching makes steady-state
queries ~26 ms (forward pass) + ~0.4 ms cached. The hidden-feature forward is
the same cost as the semantic head.

## Why it fails / options

1. The frozen decoder's last hidden feature is trained for next-token
   prediction, not for cross-text semantic similarity; raw cosines are
   dominated by a common direction and spec-chunk whitening only recovers
   partial ranking signal (recall@3 0.76 on 8 tools, 0.36 over 27).
2. Thresholds calibrated on 6 trained tools transfer poorly to unseen tools
   and off-topic negatives (conditional precision on routed requests drops to
   0.22 with 27 tools; false-route 23-57%).
3. The trained linear head (which uses the same feature) already separates
   tool:action with 0.886 conditional / 1% FRR on the 6 tools; for a new tool
   the practical fix is **retraining the head with a few examples** (~1-3 min
   CPU, feature extraction dominates; or reuse cached features), not plain
   cosine. A trained shared projection (dual encoder on query + spec) is a
   possible middle ground but was not built here; zero-shot coverage for new
   tools is better served today by the existing keyword / dense_route fallback.

## Commands

```
cd /home/eclipse/Documents/GitHub/rebar
OMP_NUM_THREADS=1 taskset -c 7 .venv/bin/python tool_system/spec_route_test.py
OMP_NUM_THREADS=1 taskset -c 7 .venv/bin/python research/jepa/pilot/exp/spec_route/evaluate.py
OMP_NUM_THREADS=1 taskset -c 7 .venv/bin/python research/jepa/pilot/exp/spec_route/probe_variants.py
```

`tool_system/spec_route_test.py` prints **SPEC-ROUTE-OK** (19 gates: lazy
import, digest changes on add/change, fail-closed inputs, determinism and
reset, feature parity vs independent raw-hook reference <1e-5, held-out query
generation, held-out ranking recall@3 >= 0.50, val6 comparison of all three
routers, cache latency) and exits 0.
