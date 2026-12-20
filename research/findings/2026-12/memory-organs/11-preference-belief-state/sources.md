# Sources - Preference belief state

## 2512.06688 - PersonaMem-v2 (2025-12-07)
- arXiv: https://arxiv.org/abs/2512.06688
- Abstract: 1,000 realistic user-chatbot interactions, 300+ scenarios, 20,000+
  user preferences, 128k context, most preferences implicit.
- Abstract: "frontier LLMs still struggle with implicit personalization,
  achieving only 37-48% accuracy"; RFT Qwen3-4B "reaches 53%"; the agentic memory
  framework reaches "state-of-the-art 55% accuracy while using 16x fewer input
  tokens, relying on a 2k-token memory instead of full 32k conversation
  histories."

## 2611.10683 - TransMem (2026-11-07)
- arXiv: https://arxiv.org/abs/2611.10683
- Abstract: stores preference updates as explicit retrieval units; detects shift
  events; grounds them as transition records.
- Section 3.2: "the largest improvement reaching 4.84 overall points."
- Table 3 (PersonaBench F1): 24.67 vs LightMem 22.43 (8B); 30.38 vs 28.38 (27B).
- Section 3.5: FlatTrans 54.32/46.92, ChronoExpand 53.47/46.51, TransMem
  56.84/48.03.
- Per-category: Track Evolution 23.60% -> 21.05% (32k), 12.26% -> 10.18% (128k).

## 2611.25855 - HabitusMem (2026-11-19)
- arXiv: https://arxiv.org/abs/2611.25855
- Abstract: memory as the assistant's belief about the user; "each with its
  evidence, scope, and status"; best among memory systems on PersonaMem-v2 and
  VitaBench 2.0; "learned request conditioning drives the answering gain".

## 2608.16168 - QUMem (2026-08-17)
- arXiv: https://arxiv.org/abs/2608.16168
- Abstract: variable-length episodes by semantic continuity; independently
  retrievable factual, preference and transferable-insight memories with temporal
  positions and source evidence; agents plan multi-query retrieval and jointly
  infer a temporally and contextually valid user state; state of the art on
  PersonaMem and KnowU-Bench.

## 2612.04831 - LongMemOS (2026-12-03)
- arXiv: https://arxiv.org/abs/2612.04831
- Section 4.2: PersonaMem-v2 128k updated items 80.27% vs static 74.77%
  (+5.50 pp); neutral_preferences 68.22%; knowledge_query 68.40%.

## 2608.21381 - PersonaMem-v3 (2026-08-25)
- arXiv: https://arxiv.org/abs/2608.21381
- Abstract: evaluates whether agents "hold back when personalization would be
  inappropriate, repetitive, outdated, or unnecessary."

## 2610.14952 - Do Personalized LLMs Need the Whole Conversation? (2026-10-10)
- arXiv: https://arxiv.org/abs/2610.14952
- Abstract: about half of PersonaMem-v2 questions answered correctly with no
  conversation at all; 5% of text matches full history.

## Why these papers

They define the benchmark and its ceiling (PersonaMem-v2), the three main mechanisms
(transition records, belief with evidence/scope/status and request conditioning,
typed stores with query-conditioned inference), the update-vs-static slice result,
the over-personalization requirement, and the guessability caveat.
