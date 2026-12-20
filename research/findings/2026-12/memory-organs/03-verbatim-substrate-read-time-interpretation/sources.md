# Sources - Verbatim substrate

## 2609.36059 - Mnemon: Raw Records, Fast Judgments, Slow Thoughts (2026-09-28)
- arXiv: https://arxiv.org/abs/2609.36059
- Section 3 (Equation 1): "Since phi(H) is a function of H, the variables form a
  Markov chain Y -> (M, H) -> (M, phi(H)), and the data processing inequality [9]
  gives I(Y; M, phi(H)) <= I(Y; M, H), with equality only if phi(H) retains all
  that H says about the answer to every question that may be asked."
- Section 3: "Processing at write time can therefore lose information about
  questions not yet asked, and it cannot add any."
- Abstract: "It keeps conversations as raw, dated records."
- Abstract: LoCoMo 91.7%, LongMemEval-S 83.8% from under 4k tokens; 92.2% / 94.4%
  with a reasoning model; BEAM 100K -> 10M cost per question x1.11.

## 2612.04831 - LongMemOS (2026-12-03)
- arXiv: https://arxiv.org/abs/2612.04831
- Abstract: "zero-LLM, zero-learned-embedding write path".
- Section 2.1: "Incoming UTF-8 payloads are stored verbatim in an encrypted
  append-only local ledger."
- Table 2: LongMemEval-S 95.40%, -M 92.40%.

## 2608.12888 - ReFind: When Your Agent Opens the Chat App (2026-08-13)
- arXiv: https://arxiv.org/abs/2608.12888
- Abstract: "builds no semantic structure at all: it leaves the conversation
  archive unmodified, indexes it lexically at turn granularity".
- Abstract: "ReFind attains the highest mean accuracy (58.2) of any system
  compared, above the strongest graph- and tree-based memory systems (HippoRAG 2,
  53.2)".
- Abstract: LongMemEval-S/M 93.2 +/- 3.3 and 89.3 +/- 6.0 with GPT-5-mini.

## 2610.30755 - Is Complex Agentic Memory Always Needed? (RAW-RAG) (2026-10-22)
- arXiv: https://arxiv.org/abs/2610.30755
- Abstract: "RAW-RAG ranks first among the compared memory systems in six of
  seven benchmark-model settings, outperforming the strongest compared agentic
  memory system by 0.13-5.53 points."
- Abstract: "Even complete access to transformed memory stores leaves an accuracy
  gap relative to raw evidence."
- Section 5 / Table 10: complete store + gold location 57.54 vs raw evidence
  61.60, paired gap -4.06 (EverMemOS -10.01).
- Section 5.1: MAB coverage 19.07-45.29% vs utilization 80.00-89.71%; MEME
  coverage range 40.66 points vs 21.04 for utilization.
- Figure 1: BEAM-1M ingestion 0.3 h vs MemOS 27.0 h.

## 2612.28614 - Proxiima / Substrate Before Synthesis (2026-12-17)
- arXiv: https://arxiv.org/abs/2612.28614
- Abstract: "substrate before synthesis, a design principle that preserves
  observations verbatim and links each conclusion to its evidence."
- Section 5.3: index-only session abstractions vs flat k=26 tie exactly (409/438,
  p=1.00); LoCoMo 76.94% vs 76.74%.

## 2611.40954 - VERNIER: Compare Before You Pack (2026-11-30)
- arXiv: https://arxiv.org/abs/2611.40954
- Section 3: "Offline indexing uses zero LLMs, encoding verbatim turns and session
  dates with frozen BGE-M3 and TF-IDF."
- Table 1 (LongMemEval-S, 3-model average): Vernier 80.7, Rerank-TopK 78.1,
  HippoRAG2 73.0, Naive RAG 71.0, LightMem 66.7, A-MEM 54.1, Mem0 48.1; prompt
  tokens 0.6k vs 1.3-1.5k.
- Table 1 caption: Build column in offline 8B tokens: Mem0 50.0M, A-MEM 35.6M,
  LightMem 32.3M, HippoRAG2 30.1M, Vernier 0.

## 2609.05553 - EdgeMem (2026-09-03)
- arXiv: https://arxiv.org/abs/2609.05553
- Abstract: "preserve original interaction turns and organize them through
  complementary content, temporal, and episodic cues."
- Abstract: "on LoCoMo, EdgeMem achieves the highest strict-judge score among
  seven reproduced systems under a shared prompt"; construction 11.77M generative
  tokens vs 100M for a generative-memory baseline.

## Why these papers

They are the strongest statements of the same design axis from different
communities: an information-theoretic argument (Mnemon), a production Rust system
(LongMemOS), an agentic-search interface (ReFind), a controlled baseline study
(RAW-RAG), a provenance-typed store (Proxiima) and a zero-build selector
(VERNIER), plus a hypergraph construction system (EdgeMem). Together they show
the substrate must be retained while structure stays auxiliary.
