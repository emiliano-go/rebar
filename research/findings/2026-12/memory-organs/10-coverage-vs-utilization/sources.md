# Sources - Coverage vs utilization

## 2610.30755 - RAW-RAG (2026-10-22)
- arXiv: https://arxiv.org/abs/2610.30755
- Section 5.1 / Tables 7-8: MAB coverage 19.07-45.29%, utilization 80.00-89.71%;
  MEME coverage range 40.66 points vs 21.04 for utilization; RAW-RAG highest
  coverage on both (45.29%, 76.35%).
- Section 5.2 / Table 9: P(path | result) 62.34% RAW-RAG, 56.70% MemMachine,
  24.03% MemOS, 9.62% MemU.

## 2608.12888 - ReFind (2026-08-13)
- arXiv: https://arxiv.org/abs/2608.12888
- Abstract: MemoryAgentBench mean accuracy 58.2, above HippoRAG 2 at 53.2, with
  no semantic structure (lexical index over unmodified archive).

## 2608.00009 - AgentMemBench (2026-06-16)
- arXiv: https://arxiv.org/abs/2608.00009
- Abstract: on LoCoMo long-range questions, ICW/WAM/GEM/CBS retrieve Recall@5 <=
  0.005 while the external key-value store reaches 0.573.

## 2410.10813 - LongMemEval (2024-10-14, ICLR 2025)
- arXiv: https://arxiv.org/abs/2410.10813
- Abstract: "commercial chat assistants and long-context LLMs showing a 30%
  accuracy drop on memorizing information across sustained interactions."
- Abstract: five abilities - information extraction, multi-session reasoning,
  temporal reasoning, knowledge updates, abstention; 500 questions.

## 2612.28614 - Proxiima (2026-12-17)
- arXiv: https://arxiv.org/abs/2612.28614
- Section 5.3: LongMemEval-S multi-session (n=133), Haiku, fap vs raw k=26:
  -7.52 points (79.70% vs 87.22%, p=0.0213) "despite tied evidence recall".

## 2610.14952 - Do Personalized LLMs Need the Whole Conversation? (2026-10-10)
- arXiv: https://arxiv.org/abs/2610.14952
- Abstract: "both judges answered about half correctly with no conversation at
  all, against a chance level of 25%."

## 2610.36308 - When Retrieval Is Not Enough (2026-10-26)
- arXiv: https://arxiv.org/abs/2610.36308
- Section 3.1: BM25 budget 64 -> 512 lowers 6K accuracy 45% -> 32%.

## Why these papers

They define and measure the coverage/utilization split (RAW-RAG), show the
coverage side with a structure-free system (ReFind) and with structure that
collapses on long-range recall (AgentMemBench), establish the long-context
illusion (LongMemEval), give a case where coverage held but utilization fell
(Proxiima), warn about trivially answerable questions (2610.14952), and show the
counter-effect where more coverage hurts (2610.36308).
