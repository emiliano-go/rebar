# Popular benchmarks on Rebar: what ran, what scored, what cannot run

Measured 2026-12-19 on the `popular-benchmarks` worktree of Rebar at
`f1ea4ba0` (merge `dead-code-cleanup`). CPU only: AMD Ryzen 7 5800X,
16 threads, 31 GB RAM, Python 3.14.10, no GPU used, no local model server.
Every score below was produced in this session; none is quoted from an
earlier run.

The system under test is Rebar as shipped: the deterministic rules layer,
the typed record tools, and the Rust retrieval organ, driven through the
user-facing turn surface `ToolCtl.handle`, decoder off (`REBAR_DECODER=0`).
Rebar is a 3.08M-parameter byte-level network plus rules and retrieval -
not a generative LLM - so the benchmark selection is split into what it can
honestly answer (memory over documents, tool calling, retrieval) and what it
cannot (closed-book knowledge, free-form generation), and the second group
is measured or named rather than skipped silently.

## Headline

| Benchmark | Version / split | n | Metric | Rebar | Reference point |
|---|---|---|---|---|---|
| LongMemEval | oracle, all | 500 q (470 answerable) | EM / F1 | **0.2383 / 0.3307** | latest recorded baseline 0.2340 EM |
| LongMemEval | oracle, held-out 20% | 85 q | EM / F1 | **0.1928 / 0.3328** | - |
| LoCoMo | locomo10, QA cat 1-5 | 1986 q | EM / F1 | **0.0126 / 0.0405** | - |
| LoCoMo | non-adversarial | 1540 q | EM / F1 | **0.0162 / 0.0522** | - |
| BFCL v4 | simple_python, official AST checker | 400 | AST accuracy | **0.5000** | BFCL leaderboard (link below) |
| BFCL v3/v4 | simple + irrelevance, own ladder | 400 + 240 | args rung | **0.4900** (official protocol) | route 0.965, action 0.805 |
| MemoryAgentBench | Accurate_Retrieval subset | 60 q, 4 haystacks | EM / F1 | **0.0167 / 0.0271** | - |
| BEIR (MTEB Retrieval) | SciFact | 300 q, 5183 docs | nDCG@10 | **0.4652** | BM25 0.665 |
| BEIR (MTEB Retrieval) | NFCorpus | 323 q, 3633 docs | nDCG@10 | **0.2701** | BM25 0.325 |
| MMLU | closed-book probe | 285 q | accuracy | **0.0000** | chance 0.25 |

## 1. LongMemEval (memory QA) - ran

- Dataset: `longmemeval_oracle.json` (15,388,478 bytes) from
  `/data/longmemeval/data/`, the 500-question oracle slice.
- Harness: `tool_system/qa_bench.py` (existing), workers 8, per-case isolated
  data root and organ archive, `--judge local`.
- Judge: `local-conservative-v1`, an **approximation** of the official
  GPT-4-family judge, labelled as such by the harness; EM/F1 never depend on it.

| Split | n | answerable | EM | F1 | overall acc (incl. abstention) | judge acc |
|---|---|---|---|---|---|---|
| all | 500 | 470 | 0.2383 | 0.3307 | 0.2460 | 0.3170 |
| heldout | 85 | 83 | 0.1928 | 0.3328 | 0.2000 | 0.3373 |

Per type (all split): knowledge-update 0.4028 EM (n=78), single-session-user
0.5156 (70), single-session-assistant 0.2500 (56), temporal-reasoning 0.1811
(133), multi-session 0.1074 (133), single-session-preference 0.0000 (30, F1 0.2025).

Baseline confirmation: earlier runs recorded in `/data/agent-work` gave EM
0.0851 (`lme-runs/baseline.json`), 0.1191 (`lme-baseline3.json`) and 0.2340
(`lme-baseline3b.json`); the two lower records disagree with the latest, and
this run's 0.2383 reproduces 0.2340 within noise. The held-out slice (hash-selected 20%,
never part of the dev split) scores 0.1928 EM, ~4.5 points below the full set.

Reference: Wu et al., *LongMemEval*, ICLR 2025, arXiv:2410.10813.

## 2. LoCoMo (long-conversation memory QA) - ran

- Dataset: `locomo10.json` (2,805,274 bytes, 10 conversations, 1986 QA)
  from github.com/snap-research/locomo.
- Harness: `tool_system/locomo_run.py` (new; reuses `longmemeval_run`'s
  turn surface and scorer). One conversation ingested once as dated session
  documents, then every question asked against that archive; workers 5.
- Judge: none. Primary metric is normalized EM/F1 against the released
  gold; the official script uses an LLM judge, so this is an approximation.

| Category | n | EM | F1 | answered |
|---|---|---|---|---|
| single-hop | 841 | 0.0262 | 0.0719 | 79% |
| temporal | 321 | 0.0062 | 0.0422 | 25% |
| multi-hop | 282 | 0.0035 | 0.0187 | 76% |
| open-domain | 96 | 0.0000 | 0.0119 | 51% |
| adversarial | 446 | 0.0000 | 0.0000 | 69% |
| all | 1986 | 0.0126 | 0.0405 | 66% |

Refusal behaviour on the 446 adversarial (unanswerable) questions: 136
abstained (30.5%), 309 answered (69.3%), 0 explicit refusal sentences.
On answerable questions the system abstained on 522/1540 (33.9%).

Reference: Maharana et al., *Evaluating Very Long-Term Conversational Memory
of LLM Agents*, ACL 2024, arXiv:2402.17753.

## 3. BFCL (tool calling) - ran

- Data: BFCL v3 at `/data/bfcl_v3` and the official BFCL v4 repo at
  `/data/gorilla/berkeley-function-call-leaderboard` (`bfcl_eval/data`).
  BFCL v4's `simple_python` instances are byte-identical to v3's simple set
  (verified: 400/400 same question and function schema), and the v4 irrelevance run
  reproduced the v3 numbers exactly; the v4-only categories (memory, multi-turn, live,
  web search) are not covered by this adapter.
- Harness: `tool_system/bfcl_run.py` (existing), two protocols:
  - **stress**: all 369 simple functions registered at once (a catalogue test);
  - **official**: each instance gets only its own function list, and
    irrelevance means the offered function must not be called.

| Protocol | route | action | args (graded) | irrelevance (must call nothing) |
|---|---|---|---|---|
| official | 386/400 = 96.5% | 322/400 = 80.5% | 196/400 = 49.0% | 224/240 = 93.3% |
| stress | 276/399 = 69.2% | 249/399 = 62.4% | 151/399 = 37.8% | 187/240 = 77.9% |

The graded number above is Rebar's own args rung. The comparable official
number is the AST score, produced by `tool_system/bfcl_ast_score.py`, which
converts each turn's call to BFCL's `model_output` shape and runs the
**official** `ast_checker` from the BFCL package (only its vendor-SDK model
registry is stubbed, with a single `rebar` entry):

- **BFCL v4 simple_python AST accuracy: 200/400 = 50.0%** (322 calls made,
  0 unsupported schemas, 28.0 s).

Reference: Patil et al., *The Berkeley Function Calling Leaderboard (BFCL)*,
ICML 2025; leaderboard https://gorilla.cs.berkeley.edu/leaderboard.html.
Published per-model numbers at 9B/12B/~20B/35B were not extracted in this
pass; the leaderboard is the authoritative table, and a direct comparison is
caveated by Rebar not being a generative LLM.

## 4. MemoryAgentBench - ran (subset)

- Dataset: `ai-hyz/MemoryAgentBench`, `Accurate_Retrieval` split (22 rows,
  RULER-style haystacks, 197K-context scale), parquet.
- Harness: `tool_system/memoryagentbench_run.py` (new). Each row's context is
  ingested once; each question asked through `ToolCtl.handle`; EM/F1 against
  the best released answer variant.
- Subset: first 4 haystacks, first 15 questions each (60 questions).
- Result: **EM 0.0167, F1 0.0271**; 41 answered, 17 abstained, 0 errors,
  ingest 4/4, median 1.48 s per question. Contexts were ~197K-scale haystacks;
  the archive held every one, so the misses are reader answers, not ingest.

Reference: Hu et al., *MemoryAgentBench: Evaluating Memory in LLM Agents via
Incremental Multi-Turn Interactions*, arXiv:2507.05257.

## 5. MTEB Retrieval / BEIR - ran

- Dataset: official BEIR archives (`scifact.zip`, `nfcorpus.zip`) from
  public.ukp.informatik.tu-darmstadt.de, corpus + queries + qrels unchanged.
- Harness: `tool_system/beir_retrieval_run.py` (new). The Rust organ is the
  retriever: one document per corpus id, `rebar-organ search --k 100 --json`,
  spans deduplicated to a document ranking. Standard BEIR metrics.

| Task | docs | queries | nDCG@10 | R@10 | R@100 | MRR@10 | BM25 nDCG@10 |
|---|---|---|---|---|---|---|---|
| SciFact | 5183 | 300 | 0.4652 | 0.7005 | 0.8803 | 0.3985 | 0.665 |
| NFCorpus | 3633 | 323 | 0.2701 | 0.1381 | 0.2531 | 0.4349 | 0.325 |

Rebar's organ is lexical (BM25, exact, field, date, trigram channels fused by
RRF), so the BM25 column is the honest reference point, not a dense retriever.
It is below BM25 on SciFact (-0.20) and close on NFCorpus (-0.055).

Reference: Thakur et al., *BEIR*, NeurIPS 2021, arXiv:2104.08663; MTEB task
group after Muennighoff et al., arXiv:2210.07316.

## 6. MMLU (closed-book knowledge) - ran as a limit probe

- Dataset: official `cais/mmlu` test split (14,042 items, 57 subjects), HF parquet.
- Harness: `tool_system/mmlu_run.py` (new), 5 items per subject (285 items),
  standard four-choice prompt, exact letter match.

**Accuracy 0.0000 (0/285), 1 answered (0.35%), abstention rate 0.6491,
1 error; chance is 0.25.** Rebar has no world-knowledge channel: it copies
values from the user's words or computes over spans, and it abstains with a
named reason otherwise. This is the honest statement that MMLU is not a
benchmark Rebar can take, measured rather than asserted.

Reference: Hendrycks et al., *Measuring Massive Multitask Language
Understanding*, ICLR 2021, arXiv:2009.03300.

## Not runnable here, with the reason

| Benchmark | Why not |
|---|---|
| GSM8K | needs free-form multi-step generation; Rebar has no generation channel, only computed answers over given spans |
| HellaSwag, ARC, TruthfulQA | closed-book multiple choice, same limit as MMLU (measured once, there) |
| HumanEval, MBPP | needs free-form code synthesis. Probe: `HumanEval/0` "write a function that ..." routes to `review` and returns `abstain no_tool` - no code is produced, so a pass@1 would be an adapter score, not Rebar's |
| IFEval | instruction-following generation; no generation channel |
| RULER, LongBench | long-context generation. MemoryAgentBench's Accurate_Retrieval subset is RULER-style and is run above |
| tau-bench, tau2-bench | needs an LLM agent and an LLM user simulator; no local model server is allowed and no API key is available |
| API-Bank, ToolBench / TOUCAN | multi-turn planning over APIs with an LLM in the loop; datasets not local and the same server constraint applies |
| BEAM (128K/1M) | dataset not obtained under the names checked (`mlong/beam` is not public) |
| MemBench, MemSim | not obtained/run in this pass |
| PersonaMem-v2 | available on HF (text benchmark.csv) but not run in this pass |
| MMLU-Pro | same closed-book limit as MMLU |

## Refusal, calibration, latency

- **Refusal.** LongMemEval unanswerable questions: 11/30 correctly abstained,
  and 19 were answered anyway. LoCoMo adversarial: 136/446 abstained. Rebar's
  decisions are abstentions with a named reason (`no_tool`, `nonexistent`,
  `no_record`, `fused_answer`), not refusal prose.
- **Calibration.** Not measurable as a probability: the turn surface returns a
  decision and a reason, not a confidence. What is reportable is the decision
  outcome above, and LongMemEval's answerable-vs-abstained split.
- **Latency** (this host, CPU only):
  - LongMemEval: median 3.78 s, p95 8.22 s per case (ingest + question),
    peak RSS 57.9 MB.
  - LoCoMo: median 0.18 s, p95 0.52 s per question after one ingest.
  - BEIR: ~0.55 s per query including one process start per query.
  - BFCL AST: 400 turns in 28.0 s (per-instance server start included).

## Reproduce

Environment used for every command (the Rust artifacts were built in this
worktree, not borrowed):

```bash
export TMPDIR=/data/agent-work/tmp
export REBAR_FASTPATH_LIB=/data/agent-work/tmp/popbench-target/release/librebar_core.so
export REBAR_ORGAN_RS_BIN=/data/agent-work/tmp/popbench-target/release/rebar-organ
CARGO_TARGET_DIR=/data/agent-work/tmp/popbench-target cargo build --release --manifest-path core-rs/Cargo.toml
CARGO_TARGET_DIR=/data/agent-work/tmp/popbench-target cargo build --release --manifest-path organ-rs/Cargo.toml
```

```bash
python3 tool_system/qa_bench.py --workers 8 --judge local --out lme_full.json
python3 tool_system/qa_bench.py --workers 8 --split heldout --judge local --out lme_heldout.json
python3 tool_system/locomo_run.py --workers 5 --out locomo_full.json
BFCL_PROTOCOL=stress   python3 tool_system/bfcl_run.py
BFCL_PROTOCOL=official python3 tool_system/bfcl_run.py
PYTHONPATH=/data/gorilla/berkeley-function-call-leaderboard \
  /data/agent-work/bfcl-venv/bin/python tool_system/bfcl_ast_score.py --out bfcl_ast_v4.json
python3 tool_system/memoryagentbench_run.py --limit 4 --max-questions 15 --out mab_accurate.json
python3 tool_system/beir_retrieval_run.py --task scifact --task nfcorpus --baselines --out beir.json
python3 tool_system/mmlu_run.py --per-subject 5 --out mmlu_full.json
python3 tool_system/popular_bench_test.py
```

Artifacts (outside the repo, under `/data/agent-work/tmp/`): `lme_full.json`,
`lme_full.log`, `lme_heldout.json`, `lme_heldout.log`, `locomo_full.json`,
`locomo_full.log`, `bfcl_v3_stress.log`, `bfcl_v3_official.log`,
`bfcl_v4_stress.log`, `bfcl_v4_official.log`, `bfcl_ast_v4.json`,
`mab_accurate.json`, `beir-scifact.json`, `beir-nfcorpus.json`,
`mmlu_full.json`.

## Residual

1. The official LLM judges were not run (no API key, no model server), so
   LongMemEval and LoCoMo numbers are EM/F1 plus a labelled local proxy.
2. BFCL v4's new categories (memory, multi-turn, live, web search) are not
   covered; only simple_python and irrelevance are.
3. MemoryAgentBench ran on an Accurate_Retrieval subset; Conflict_Resolution,
   Long_Range_Understanding and Test_Time_Learning were downloaded but not run.
4. BEIR covers the two small retrieval tasks; FIQA/ArguAna/others are not run.
5. PersonaMem-v2, MemBench, MemSim and BEAM remain unrun.
