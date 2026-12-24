# 9-pillar REBAR vs 27B-35B benchmark

This directory measures REBAR on standard benchmark slices without running
any 27B-35B model on the host. Published online baselines and their exact
provenance are in `baselines_online.json`; the assembled result is in
`results/RESULTS.md` and `results/summary.json`.

## Slices

- Pillar 1: SQuAD v2 dev, seed-42 1k-question slice; FaithEval inconsistent
  (500) and unanswerable (500). NQ-Open is not scored because the public
  release has no oracle/distractor context.
- Pillar 2: FEVER dev 1k, HaluEval QA (500 pairs = 1,000 claims), HaluEval
  summarization (500 pairs), ANLI R3 1k.
- Pillar 3: BEIR SciFact, NFCorpus, FiQA, ArguAna (full test queries).
- Pillar 4: RULER-style needle at 1k-32k approximate tokens (4k-128k bytes),
  three depths, plus a 100-case stratified LongMemEval oracle sample.
- Pillar 5: DROP numeric/counting 200, TAT-QA 200, HotpotQA distractor 200.
- Pillar 6: BFCL v3 single-turn official AST (12 categories, 3,625 instances);
  a 20-case safe-write adversarial suite.
- Pillar 7: SWE-bench Lite localization on the 120 instances whose repositories
  are present locally (astropy, django); repository Ruff/AST verification suite.
- Pillar 8: DocVQA validation shard 500, ChartQA validation 500, CIFAR-100 test
  first 1,000 zero-shot images. ImageNet-1k is gated/not local.
- Pillar 9: unified 100-turn Daily-100 replay plus the model/engine microbench.

## NLI protocol (Pillar 2)

- HaluEval is binary: for each item the `correct` response is non-hallucinated
  and the `hallucinated` response is hallucinated.
- `neutral` is **not** hallucination. The independent rule only flags a
  response when the verifier predicts `contradiction`.
- The primary HaluEval number is pairwise: both responses of an item are
  scored and the lower-support one is flagged (a tie flags neither, and scores
  0.5). For short QA answers, token/entity containment decides before the NLI
  margin; longer answers use entailment minus contradiction.
- FEVER: `pietrolesci/nli_fever` stores the claim in `premise` and the
  Wikipedia evidence in `hypothesis`; `prepare_data.py` swaps them to the NLI
  contract (premise = evidence, hypothesis = claim).
- Pair encoding splits the `[CLS] A [SEP] B [SEP]` budget so a long first side
  cannot truncate the second one away.
- The OOD prior / abstain guard in `nli_calibration.json` is fitted by
  `fit_nli_calibration.py` on ANLI R1+R2 dev **only**. It is never fitted on the
  reported FEVER dev, ANLI R3 test or HaluEval slices; `--calibration none`
  disables it. Per-item probabilities are written to the `.rows.jsonl` sidecar.

## Run

The large upstream data is under `/data/agent-work/tmp/multibench-data`; the
fixed slices are materialized in `/data/agent-work/tmp/multibench-prepared`.
The benchmark worktree uses the main checkout's `.venv` and built Rust
artifacts through symlinks.

```bash
cd /data/agent-work/wt-35b-matrix
export PYTHONPATH=$PWD
PY=/home/eclipse/Documents/GitHub/rebar/.venv/bin/python

$PY bench/multibench/prepare_data.py
$PY bench/multibench/run_qa.py
$PY bench/multibench/run_nli.py
$PY bench/multibench/run_multihop.py
$PY bench/multibench/run_niah.py
$PY bench/multibench/run_safety.py
$PY bench/multibench/run_code.py
REBAR_VISION_MODEL=/home/eclipse/Documents/GitHub/rebar/.cache/vision-encoder \
  $PY bench/multibench/run_vision.py
REBAR_VISION_MODEL=/home/eclipse/Documents/GitHub/rebar/.cache/vision-encoder \
  $PY bench/multibench/vision_features.py          # cache frozen features once
$PY bench/multibench/run_vision_head.py            # train/eval the small heads
BEIR_DATA=/data/agent-work/tmp/multibench-data \
BEIR_WORK=/data/agent-work/tmp/mb_beir \
  $PY tool_system/beir_retrieval_run.py --task scifact --task nfcorpus \
  --task fiqa --task arguana --out /data/agent-work/tmp/multibench-results/beir.json
$PY tool_system/qa_bench.py --sample 100 --workers 4 --judge none \
  --out /data/agent-work/tmp/multibench-results/lme.json
$PY tool_system/daily100_bench.py \
  --json /data/agent-work/tmp/multibench-results/daily100.json
$PY perf/bench_efficiency.py \
  --out /data/agent-work/tmp/multibench-results/efficiency.json
$PY bench/multibench/make_report.py
```

BFCL uses the dedicated evaluator environment and the mapped v4 single-turn
files (the 12 categories are the same single-turn inputs):

```bash
export BFCL_OFFICIAL_DATA=/data/agent-work/tmp/bfcl_v3_from_v4
export BFCL_OFFICIAL_CATEGORIES="simple multiple parallel parallel_multiple java javascript irrelevance live_simple live_multiple live_parallel live_parallel_multiple live_irrelevance"
export BFCL_OFFICIAL_JSON=/data/agent-work/tmp/multibench-results/bfcl_official.json
/data/agent-work/bfcl-venv/bin/python tool_system/bfcl_official.py
```

Every runner records latency (p50/p95), peak RSS where its process can observe
it, and the exact slice/protocol. Result JSON is the evidence; the markdown
report is assembled from it and from `baselines_online.json`.

`run_qa.py` is reproducible by construction: it re-executes itself with
`PYTHONHASHSEED=0` (set iteration order in the consumer must not move a span),
records the REBAR commit and the environment that changes behaviour, and
writes every per-item row - not a 20-row sample. It reports the official
SQuAD v2 aggregate (an impossible question's no-answer prediction counts as
correct EM/F1) on its own row, beside the answerable-only EM/F1, no-answer
score and P-none. `--limit N` is for development runs; every reported number
uses the prepared slices with no limit.

The extractive QA view is no-answer calibrated by `REBAR_QA_GATE` (`off`,
`shadow`, `balanced`, `calibrated`, `strict`; default `strict`). The
thresholds were fitted on a SQuAD dev split paragraph-disjoint from the
reported 1k, never on the reported slice. Measured span-mode tradeoff on the
reported 1k (official SQuAD v2 EM / answerable EM / P-none):

| gate | official EM | answerable EM | P-none |
|---|---:|---:|---:|
| `off` | 42.7% | 5.12% | 81.5% |
| `balanced` | 48.1% | 1.77% | 95.9% |
| `calibrated` | 48.8% | 1.18% | 98.0% |
| `strict` (default) | 49.4% | 0.39% | 100% |
| abstain on everything | 49.2% | 0.00% | 100% |

The default `strict` gate restores the official aggregate above the
pre-change 49.1% baseline (49.4%). The answerable-focused points remain
available behind `REBAR_QA_GATE=off` or `balanced`. The thresholds were
fitted on dev; the reason the frontier is so flat is that on this rule layer
each kept answer costs about as much no-answer credit as it earns, so a
durable gain needs a learned no-answer/span selector (SQuAD v2 train is not
available locally).
