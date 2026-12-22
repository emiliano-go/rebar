# REBAR benchmark improvement plan

Date: 2026-12-22. Synthesized from six read-only SubQ Savant 1.4 Free research lanes covering grounded QA, NLI/fact checking, BEIR retrieval, multi-hop arithmetic, tools/code, and vision/Daily-100. Source measurements remain in `results/RESULTS.md`.

## TL;DR

The biggest gains are not model scaling. They are three bugs and three selection/reader gaps:

1. **BEIR:** per-shard RRF rank compression is the main gap. Rebuilding the same corpora as one shard recovers almost all published BM25 quality.
2. **NLI:** HaluEval is degenerate because the harness maps `neutral` to hallucination, the hypothesis is truncated away for 63% of summaries, and FEVER evidence/claim order is reversed.
3. **Grounded QA:** routing plus span finalization, not candidate generation, is the bottleneck. An oracle over generated n-grams reaches 82.1% EM, while current span mode is 0.4%.
4. **Vision:** DocVQA is an extraction failure. The gold answer is already in OCR for 63% of sampled pages.
5. **Tools/code:** function selection is mostly right; argument spans and code-search ranking are the failures. The old codeverify 0/6 result is stale.

Do not tune thresholds on the reported eval slices. Use train splits for fitting and a separate dev split for thresholds; report confidence intervals.

## Scoreboard: current vs realistic first-wave target

| Pillar | Current | First-wave target | Main lever |
|---|---:|---:|---|
| BEIR SciFact nDCG@10 | 0.465 | 0.659-0.669 | global fusion; variants off; b=0.75 |
| BEIR NFCorpus | 0.270 | 0.324-0.326 | same |
| BEIR FiQA | 0.154 | 0.215-0.233 | same; daemon latency 1491 ms -> ~10 ms |
| BEIR ArguAna | 0.195 | 0.275-0.319 | same |
| HaluEval QA acc / FPR | 50% / 100% | 70-84% / 20-40% | pairwise scoring, containment, truncation fix |
| FEVER acc / macro-F1 | 42.1 / 34.3 | 45-55 / 42-55 | pair order, calibration, then head training |
| ANLI R3 acc / macro-F1 | 33.8 / 26.6 | 36-48 / 30-40 | calibration, then head training |
| SQuAD span EM / P-none | 0.4 / 99.4 | 5-10 / 80-90 | routing, typed span finalizer, coverage gate |
| DROP full EM | 4.5 | 10-15 | numeric span, aggregate wiring, table reader |
| TAT-QA full EM | 4.0 | 12-18 | table grid reader, aggregate wiring |
| HotpotQA full EM | 3.5 | 4-8 | bridge/comparison intents |
| DocVQA ANLS | 2.1 | 8-15 | OCR evidence ranking, typed span extraction |
| ChartQA relaxed | 12.2 | 25-40 | chart geometry parser (wave 2) |
| BFCL simple Python AST | 51.75 | 68-78 | fusion default, lane priority, typed binder |
| BFCL 3-language mean | 31.2 | 40-46 | plus Java/JS literal emission |
| SWE file R@5 / line R@5 | 7.5 / 0.8 | 20-33 / 3-6 | file-level ranking, test-path demotion |
| Daily-100 useful / abstention | 74 / 54.5 | 82-88 / ~95 | referent contract, abstain recovery |

Targets are projections from probes unless marked measured. They overlap and do not add.

## Wave 0: measurement and protocol fixes (0.5-1 day)

1. **BEIR latency:** report search-only latency separately from per-query process/archive load. Use the daemon or `search_batch`; FiQA p50 was 1491 ms by process load versus ~10 ms search-only.
2. **HaluEval:** document the binary mapping; stop treating `neutral` as hallucination; score paired responses; reserve token budget for the hypothesis.
3. **QA:** dump all rows (the harness stores only 20), fix run-to-run nondeterminism, and report official SQuAD v2 aggregate separately from answerable-only EM/F1.
4. **ChartQA:** do not count substring matches from abstained turns as relaxed accuracy; use the official metric if possible.
5. **BFCL/codeverify:** pin v3 versus v4 data and checker versions; rerun codeverify at HEAD. Current codeverify is already 6/6 correct-pass and 6/6 patch-accept, not 0/6.

## Wave 1: highest ROI product fixes (3-5 days)

### 1. BEIR global fusion and retrieval config (measured probes)

Change `organ-rs/src/archive_search.rs` so the BM25 channel fuses global scores (or rescored union) instead of per-shard RRF deltas; keep RRF for auxiliary channels. Add a flag and A/B all four tasks.

Supporting changes:
- `organ-rs/src/shard.rs` / `retrieval.rs`: one-shard fallback or adaptive shard count.
- Disable query-side variants for English; set body BM25 `b=0.75`, `k1=1.2`.
- `tool_system/beir_retrieval_run.py`: use one long-lived server per task.

Measured one-shard probe: SciFact 0.659, NFCorpus 0.324, FiQA 0.215, ArguAna 0.275. With variants off and b=0.75: 0.669, 0.326, 0.233, 0.319. This is the strongest measured ROI in the suite.

### 2. NLI deterministic and harness fixes (no training)

- `bench/multibench/run_nli.py`: pairwise HaluEval scoring; neutral is not hallucination; use token/entity containment for short QA answers.
- `organ/cq_core_backend.py::HfTokenizerAdapter.encode_pair`: reserve budget for both sides; the current `only_second` truncation deletes the summary for 63% of HaluEval items and produces identical probabilities for correct and hallucinated pairs.
- `bench/multibench/prepare_data.py::prep_fever` / `run_nli.py`: fix FEVER pair direction (claim versus evidence). Probe: macro-F1 0.331 -> 0.384, accuracy 0.400 -> 0.420.
- `organ/non_generative_pipeline.py`: context-aware numeric/date contradiction guard; existing overrides raise contradiction at the cost of false contradictions.
- Calibrate OOD priors on a separate dev split. Probe: FEVER `w_ent=2` gives 0.427 accuracy and 0.425 macro-F1 but 8% false entailment; cap the prior to keep false entailment <=5%.

After this wave, HaluEval QA should reach 70-84% with FPR around 20-40%. Then train the NLI head on FEVER train plus ANLI R1/R2/MNLI for the durable FEVER 55-65 and ANLI 40-48 range.

### 3. Grounded QA: routing, span finalization, coverage gate

- Expand interrogative routing in `model/rebar_lang/en.py` and `organ/consumer/consumer_text.qtype` for which/who-were/how-many/what-year/in-what-city; 72.3% of SQuAD questions currently route to `unknown`.
- Replace regex-shaped `minimal_span` in `organ/consumer/consumer_span.py` with the existing typed extractor (`_want/_fits/_typed_value/_entities/_named_answer/_residual`) as a span finalizer.
- Port the measured prose-mode typed sentence reader prototype; gate answers on lexicon coverage. Measured prototype: EM 11.0 / F1 14.8 at P-none 26; coverage >=0.7 gives 5.7 EM at P-none 80.5.
- Add boundary refinement and type-aware arbitration in `answer_select`.

The rule layer cannot deliver >10% EM at P-none >90 on this slice. That requires a learned no-answer/span selector trained on SQuAD v2 train.

### 4. Vision and Daily-100 contract fixes

- `organ/visual_organ.py::answer_visual_question`: rank OCR evidence units with IDF-weighted question overlap plus answer-type prior; extract minimal typed spans. The gold is in OCR for 63% of sampled DocVQA pages, and a crude span extractor already doubled ANLS on 100 pages.
- `core_py/session_referents.py` / `referents.py`: record all search result rows, add a `last_content` slot, attach an `advice` field to every no-tool abstain, and treat empty input as abstention.
- `tool_system/daily100_bench.py`: treat `status == "ask"` as abstention and check the recovery contract.

Keep the Rust SigLIP2 CQ vision path off by default: its CQ checkpoint is 0.684 cosine from FP32, it is slower than PyTorch (186 vs 83 ms), and it does not fix OCR-bound DocVQA/ChartQA. Measure downstream CIFAR/DocVQA after QAT quality work.

### 5. Tools/code: file ranking and call fusion

- `organ-rs/src/codeindex.rs::CodeIndex::search`: aggregate symbol scores per file, demote tests/docs/data paths, emit at most two symbols per file, keep ranges. Probe on 12 SWE instances: demoting tests/docs/data alone moved file R@5 from 8.3% to 33.3%; gold is in top 200 for 10/12.
- `tool_system/bfcl_official.py`: enable call fusion by default for single-call categories (prior measured baseline 61.25 vs 51.75 on 400 simple rows).
- `core_py/handle_core.py` / `referents.py`: do not let bash or referent lanes claim a turn when a declared tool has the best shortlist score and the text is not shell-shaped.
- Typed candidate-span binder behind a flag: `core_py/extraction_parts/anchor.py`, `engine.py`, `core_py/extraction_bind.py`, `call_plan.py`.

First-wave projections: BFCL simple Python 52 -> 68-78; 3-language mean 31 -> 40-46; SWE file R@5 7.5 -> 20-33; line R@5 0.8 -> 3-6.

## Wave 2: structural readers (1-2 weeks)

1. **Table grid reader:** parse TABLE blocks into rows/columns, forward-fill headers, match row labels and column paths, return cells. Reuse for receipts. Basis: TAT-QA gold is often an exact cell; table flattening loses header hierarchy.
2. **Multi-hop intents:** add bridge and compare intents; wire the aggregate organ on prose archives; fix the `archive_spans()` tuple versus turn-dict TypeError. DROP aggregate wiring measured as the main 4.5 -> 10-15 path.
3. **NLI head training:** freeze encoder, cache pooled states for FEVER/ANLI/MNLI pairs, train the 768->384->3 head with class-balanced negatives, refit temperature, export. FEVER 55-65; ANLI 40-48.
4. **Chart geometry parser:** axis/tick calibration, legend colors, bar/line/pie extraction, then max/min/diff/sum. ChartQA 12 -> 25-40. This is a separate large effort.
5. **BFCL Java/JS literals and parallel segmentation:** declared-type literal emission and list pairing; Java/JS and parallel categories are the remaining mean-AST gap.

## Do not do yet

- Do not enable the Rust vision tower by default until it beats PyTorch latency and preserves downstream accuracy.
- Do not spend effort on codeverify 0/6; that number is stale at current HEAD.
- Do not tune b/k1/prior/coverage thresholds on the 1k or 500-item reported slices.
- Do not claim SQuAD/DocVQA/ChartQA parity with full VLM numbers; this path is extractive and OCR-bound.
- Do not compare BFCL v3 single-turn scores directly to BFCL v4 leaderboard overall scores.

## Next action

Run Wave 0 first, starting with the BEIR daemon and the HaluEval truncation/pair fixes. Then implement BEIR global fusion behind a flag and measure all four tasks. The BEIR lane has the only measured result that closes a gap to BM25 while also cutting latency by roughly 100x.
