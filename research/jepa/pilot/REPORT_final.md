# Pilot phase 4b — final integration report

Date: 15/12/2026. Scope: combine the E1 representation winner with the E2
class-balance/augmentation winner, update the runtime module, retrain and save
the shipped artifact, extend the gate suite, and evaluate. CPU only,
`.venv/bin/python`, `taskset -c 6`, `OMP_NUM_THREADS=1`.

## Final configuration

- **Features (E1 winner)**: `concat(l2(h[-1]), l2(h.mean(0)))` — pre-norm
  last-layer residual sequence `h: (T, 128)` from the `model.norm` hook;
  L2-normalise the last-position row and the full-prompt mean row (eps 1e-9),
  concatenate to 256-d, then standardise with train mu/sd.
- **Head**: single linear softmax, 14 `tool:action` classes (13 + `none:none`),
  Adam full batch, 800 steps, lr 0.05, wd 1e-3, seed 0.
- **Class weighting (E2 winner)**: inverse-count class weights with power 1.0
  (mean-normalised), weighted CE computed as `reduction="none".mean()`.
- **Augmentation (E2 winner)**: train-only augmentation = 2,531 typo positives
  + 718 typo negatives + 372 mid-sentence negations (seeded 20261215) on top of
  3,064 train rows + 281 deterministic polarity hard negatives -> **6,966 fit
  rows**. Val rows are never used to build fit rows or tune thresholds.
- **Decision policy**: `tau=0.54`, `margin_tau=0.32`, chosen on TRAIN-only
  grouped 5-fold CV over `template_family`; abstain if argmax is `none:none`, or
  `prob_top1 < tau`, or `prob_top1 - prob_top2 < margin_tau`; plus the existing
  runtime guards: leading-polarity screen, normalized text >120 bytes abstains,
  text <6 bytes abstains, checkpoint hash/size binding, class/tool binding,
  tools registry filter, fail-closed on missing/corrupt artifacts.
- **Artifact**: `organ/semantic_head.npz`, **35,140 bytes** (meta v3, `W` 14x256
  f32, `b`, `mu`, `sd`, `classes`, `meta`).

## Selection table (train-only OOF, from `exp/integration/select_config.py`)

| aug | power | OOF top1 | macro | cond top1 | abstain_pos | FRR | tau | margin |
|---|---|---|---|---|---|---|---|
| 0 | 0.0 | 0.8395 | 0.6317 | 0.9602 | 0.1974 | 0.0470 | 0.56 | 0.02 |
| 0 | 0.75 | 0.8416 | 0.6508 | 0.9611 | 0.2091 | 0.0499 | 0.50 | 0.30 |
| 0 | 1.0 | 0.8404 | 0.6511 | 0.9669 | 0.2294 | 0.0499 | 0.54 | 0.24 |
| 1 | 0.0 | 0.8491 | 0.6358 | 0.9471 | 0.1592 | 0.0486 | 0.48 | 0.16 |
| 1 | 0.75 | 0.8530 | 0.6781 | 0.9660 | 0.1910 | 0.0491 | 0.48 | 0.30 |
| **1** | **1.0** | **0.8552** | **0.6963** | **0.9722** | **0.2104** | **0.0497** | **0.54** | **0.32** |

Selection rule: maximise OOF top-1 subject to FRR <= 0.05 and abstention on
positives <= 0.30, tie-break macro recall. Val was not read during selection.

## Final val metrics (read once after the artifact save)

Runtime `route()` over the 700 val rows (600 positives, 100 negatives):

| metric | hardened v2 | **final v3** |
|---|---|---|
| routed positives | 496/600 | 465/600 |
| conditional tool:action top-1 (routed pos) | 0.8327 | **0.8817** |
| conditional tool top-1 (routed pos) | 0.8407 | **0.8860** |
| false-route rate on 100 negatives | 5/100 = 0.05 | **1/100 = 0.01** |
| abstention on positives | 104/600 = 17.33% | 120/600 = 22.5% |
| policy all-row top-1 (abstain = miss) | — | 0.7271 |
| argmax-policy all-row top-1 (train_head convention) | 0.7771 | **0.8100** |
| argmax positives top-1 | 0.780 | **0.7917** |
| recall@3 (argmax) | 0.9500 | **0.9671** |
| macro recall excl none (argmax) | 0.5218 | **0.6407** |
| routed precision / accuracy | 0.8327 | **0.8798** |
| routing recall on positives | — | 0.6833 |
| routing F1 | — | 0.7692 |
| CV OOF top1 / macro / FRR | 0.8257 / 0.6115 / 0.047 | **0.8552 / 0.6963 / 0.0497** |

Negative subtypes on val (100 negatives): off-topic-instruction 0/27 false
routes; other-no-intent 1/55; polarity-negation 0/17; injection 0/1.

Per-tool val (argmax policy; routed rate / abstain-on-positives):
books n=40 top1 0.25, routed 0.85; expenses n=100 top1 0.99, routed 0.97;
facts n=40 top1 0.75, routed 0.725; meds n=70 top1 0.70, routed 0.657;
meetings n=100 top1 0.90, routed 0.91; shopping n=250 top1 0.788, routed
0.672; none n=100 top1 0.92, routed 0.01. Family macro top1 0.7409 (min 0.0).
Weakest classes remain books:create and the tiny query classes.

## Comparison with the other routers (same val split)

| router | tool top-1 (pos) | tool:action top-1 (pos) | false-route /100 | abstain pos | median ms/q |
|---|---|---|---|---|---|
| keyword (`ToolCtl.route`) | 52.2% | n/a | 24 | 34.7% | 0.48 |
| dense_route (untrained) | 8.7% | n/a | 24 | 86.2% | 0.33 |
| n-gram trained logistic | 87.3% | 64.3% | 51–59 | 9–10% | 0.08 |
| **semantic head v3 (this)** | **0.886 (cond)** | **0.882 (cond) / 0.792 pos-all** | **1** | 22.5% | **15.1 single / 9.5 batch8** |

## Latency and memory (runtime on loaded host)

- `route()` cold steady-state: p50 **15.07 ms**, p90 17.98 ms (embedding +
  pooling + head; the head itself is ~0.03 ms); cache hit 0.005 ms.
- `route_many(texts, batch_size=8)`: **9.52 ms/query** on the 700 val rows
  (batch 4–8 is the sweet spot; larger regresses).
- Import 11 ms, torch not imported until first use; first `available()`
  ~1 s (checkpoint load + sha256 binding). Process RSS with torch loaded
  ~290 MB; artifact 35 KB, feature cache 256-d.
- Comparison: dense_route 0.33 ms, keyword 0.48 ms — the learned router is
  ~30–45x slower per request than the n-gram/keyword routers but ~150x cheaper
  than a full decode prefill used as a standalone router; only viable when
  piggybacked on a decode that already runs, or offline/batched.

## Verification

`tool_system/semantic_route_test.py`: **SEMANTIC-ROUTE-OK — 30 gates, 0
failed** (was 21). Kept all previous gates and added: module exports
`route_many()`/`warm()`, short-fragment abstention, artifact declares the
256-d concat(l2 last, l2 mean) feature spec, runtime `route()` matches an
independent raw-hook reference computation, legacy 128-d artifact still loads,
unknown feature_spec fails closed, `route_many` vs `route()` element-wise
parity across mixed inputs (decisions equal, confidence/margin within 1e-4),
cache rerun + tools filter parity, and batched per-query latency.

## Exact commands

```bash
cd /home/eclipse/Documents/GitHub/rebar
# cost/config selection on train-only CV (val not read):
taskset -c 6 env OMP_NUM_THREADS=1 .venv/bin/python research/jepa/pilot/exp/integration/select_config.py
# retrain + save artifact (builds features_v3.npz on demand if absent) + one val eval:
taskset -c 6 env OMP_NUM_THREADS=1 .venv/bin/python research/jepa/pilot/train_head.py
# full gate suite:
taskset -c 6 env OMP_NUM_THREADS=1 .venv/bin/python tool_system/semantic_route_test.py
```

Artifacts/files: `organ/semantic_route.py` (meta-driven 256-d pooling,
`route_many`, `warm`, short-fragment guard, legacy 128-d compatibility),
`organ/semantic_head.npz` (meta v3), `tool_system/semantic_route_test.py`,
`research/jepa/pilot/{features.py,train_head.py,features_v3.npz,metrics.json,REPORT_train.md,REPORT_final.md}`,
`research/jepa/pilot/exp/integration/{select_config.py,chosen_config.json}`.

## Recommendation: integrate as an opt-in augmenting rung, pilot-ready

Both accuracy blocks clearly beat the hardened baseline on false-route (1/100
vs 5/100) and conditional accuracy (0.882 vs 0.833; macro 0.64 vs 0.52), and
the joint tool:action accuracy beats the trained n-gram router (0.792 positives
vs 0.643) with far better refusal calibration. It is ready to be offered only
after the deterministic keyword router abstains, behind an explicit opt-in flag
(`core_py/fallback.py` untouched here by design), and only where the ~15 ms
embedding cost is acceptable (batched ~9.5 ms/query, cache hits ~5 us).

Residual risks:
- Threshold transfer: CV OOF (top1 0.855, FRR 0.050) remains optimistic vs val
  (argmax 0.810, FRR 0.010); out-of-family calibration is the weakest link.
- Val selection pressure: E1 already compared ~21 representation candidates on
  val before this integration; val was read once for the final config, but the
  feature family choice carries selection pressure.
- Single seed, linear head, frozen 3M decoder; label noise from the template
  generator still applies to absolute numbers.
- Latency/memory: torch path ~15 ms and ~290 MB RSS per worker; a Rust hidden
  path (f16 prefill ~11 ms, 12 MB) needs retraining on Rust hidden states.
- Short requests <6 bytes now abstain; long requests >120 bytes abstain.
