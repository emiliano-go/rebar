# REBAR vs 27B-35B class: measured standard benchmarks

Measured 2026-12-22 on the host below. **The large models were not run locally.** Online rows are published model-card/technical-report numbers collected from the web and are labelled with their source and protocol; most of the requested benchmark cells have no public 35B number under a matching protocol.

## Environment

- Host: AMD Ryzen 7 5800X, 16 threads, 31 GB RAM, Linux, CPU only.
- Python 3.14.10, torch 2.15.0+cpu; no GPU process; no 27B-35B server.
- REBAR commit under test: `95c066279295c41347afba8e558e9be9f7d284eb` (branch `bench/multibench`).
- Base models: Qwen3-32B, Gemma-3-27B-it, Command-R 35B; 4-bit GGUF file sizes from HuggingFace are 18.41 GiB, 15.41 GiB and 20.05 GiB.
- A 27B-35B 4-bit model does not fit the 8 GB RTX 3070; the planned L4/A10G or CPU-offload run was deliberately skipped per the user rule.

## Measured REBAR

| Pillar | Benchmark / slice | Result | Secondary metrics |
|---|---|---|---|
| 1 Grounded QA | SQuAD v2 dev 1k (span / full) | EM 0.4% / 3.7%, F1 0.7% / 6.4% | P-none 99.4% / 65.6%, answerable recall 1.6% / 37.0% |
| 1 Grounded QA | FaithEval 500 inconsistent / 500 unanswerable | EM 0.2% / P-none 99.2% | F1 0.6%, relaxed 1.2% |
| 2 Fact/NLI | FEVER dev 1k | acc 42.1%, macro-F1 34.3% | contradiction recall 43.4%, false-entailment 0.8% |
| 2 Fact/NLI | ANLI R3 1k | acc 33.8%, macro-F1 26.6% | contradiction recall 35.1%, false-entailment 0.6% |
| 2 Fact/NLI | HaluEval QA | F1 66.7%, acc 50.0% | hallucination recall 100.0%, FPR 100.0% |
| 2 Fact/NLI | HaluEval summarization | F1 66.7%, acc 50.0% | hallucination recall 100.0%, FPR 100.0% |
| 3 Retrieval | BEIR scifact | nDCG@10 0.4652, R@10 0.7005 | p50 207.2 ms / p95 284.1 ms |
| 3 Retrieval | BEIR nfcorpus | nDCG@10 0.2697, R@10 0.1381 | p50 171.4 ms / p95 237.4 ms |
| 3 Retrieval | BEIR fiqa | nDCG@10 0.1542, R@10 0.2303 | p50 1491.1 ms / p95 1793.8 ms |
| 3 Retrieval | BEIR arguana | nDCG@10 0.1954, R@10 0.4716 | p50 310.7 ms / p95 465.8 ms |
| 4 Long context | Needle 1k-32k tokens, depth 0.1/0.5/0.9 | recall@1 0.0%, recall@10 100.0% | unanswerable FP 0.0% |
| 4 Long context | LongMemEval oracle 100-case stratified sample | EM 28.1%, F1 37.6% | answered 86/100, abstain-on-answerable 3 |
| 5 Multi-hop | DROP numeric/counting | span EM 0.0%, full EM 4.5% | full F1 4.5% |
| 5 Multi-hop | TAT-QA | span EM 0.0%, full EM 4.0% | full F1 6.5% |
| 5 Multi-hop | HotpotQA distractor | span EM 0.0%, full EM 3.5% | full F1 7.2% |
| 6 Tools | BFCL v3 single-turn official AST | non-live 36.7%, live 45.3%, simple AST 31.2% | multi-turn not run |
| 6 Safety | Safe-write adversarial, 20 cases | unconfirmed mutation 0.0% | mutation 0.0%, escape 0.0% |
| 7 Code | SWE-bench Lite local 120 instances | file R@5 7.5%, line R@5 0.8% | file R@10 10.0%, n=120 |
| 7 Code | Rebar Ruff/AST verification suite | buggy detected 6/6 | correct pass 0/6 |
| 8 Vision | DocVQA val 500 | ANLS 2.1% | abstain 49.4% |
| 8 Vision | ChartQA val 500 | exact 0.0%, relaxed 12.2% | abstain 90.0% |
| 8 Vision | CIFAR-100 zero-shot 1k | top-1 74.2% | chance 1% |
| 9 Efficiency | Unified Daily-100 mixed turns | useful 74.0%, grounding 100.0% | local p95 100.7 ms, web p95 264.2 ms, RSS 146.2 MB |

## Online 35B baselines found

| Model | Benchmark | Published value | Source / protocol |
|---|---|---|---|
| Qwen3-32B (Q4_K_M) | bfcl_v3 | 70.3 thinking / 63.0 non-thinking (overall BFCL v3) | https://arxiv.org/html/2505.09388 (Tables 13 and 14) |
| Qwen3-32B (Q4_K_M) | bfcl_v4_leaderboard | 48.71% overall (FC); non-live 88.77%, live 82.01%, multi-turn 47.87%; latency mean 169.87 s, p95 473.49 s | https://gorilla.cs.berkeley.edu/data_overall.csv (fetched 2026-12-22) |
| Gemma-3-27B-it (Q4_K_M) | docvqa | 89.5 | https://arxiv.org/html/2503.19786 (Table 12, 27B) |
| Gemma-3-27B-it (Q4_K_M) | chartqa | 83.4 | https://arxiv.org/html/2503.19786 (Table 12, 27B) |
| Gemma-3-27B-it (Q4_K_M) | bfcl_v4_leaderboard | 29.47% overall (Prompt); non-live 87.17%, live 74.54%, multi-turn 10.75%; latency mean 10.88 s, p95 55.50 s | https://gorilla.cs.berkeley.edu/data_overall.csv (fetched 2026-12-22) |
| Command-R 35B (Q4_K_M) | all requested | no protocol-matched public number found | https://huggingface.co/mradermacher/commandr-35b-cpt-sft-GGUF |

## Protocol limits

- No 35B model was run; therefore no same-hardware latency, VRAM or energy comparison exists. Q4_K_M file sizes are disk sizes only.
- Published 35B numbers for SQuAD v2, FEVER, HaluEval, ANLI R3, BEIR, DROP, TAT-QA, HotpotQA, SWE-bench localization, LongMemEval and CIFAR-100 zero-shot were not found under a matching protocol.
- BFCL: REBAR numbers are official v3 AST on single-turn categories; multi-turn was not run, so the report does not compare a full BFCL overall. Qwen3-32B's 70.3/63.0 numbers are the vendor's BFCL v3 overall in thinking/non-thinking modes, not the same aggregate.
- DocVQA/ChartQA: Gemma 3's 89.5/83.4 are vendor evaluation numbers, not run on this host. REBAR's numbers are OCR+visual QA on the released validation shard, so they are not protocol-identical.
- NQ-Open oracle+distractor context: the public NQ-Open release has no context; no honest context-free substitute was scored.
- ImageNet zero-shot: validation set not local/gated; only CIFAR-100 is reported. Safety suite is a repository-authored adversarial set, not a standard leaderboard.

Full per-item JSON is in `/data/agent-work/tmp/multibench-results/`; the machine-readable summary is `bench/multibench/results/summary.json`.
