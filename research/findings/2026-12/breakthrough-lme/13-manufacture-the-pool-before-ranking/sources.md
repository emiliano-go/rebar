# Sources

1. Local probe - `probe.py` in this folder over `research/lme_llm_judge/qa_bench_main_full_local.json` and `per_case_pass1.csv` (500 rows, 421 with fused answers, 120 independently judged). CPU, stdlib only.
2. **2608.25937** - Candidate supply and answer selection shape the value of LLM judging in multi-agent systems. 26 Aug 2026. https://arxiv.org/abs/2608.25937
   - Abstract: 81,390 replayed candidate pools from 16,278 questions; frequency + judge 63.82% -> 70.82-70.95%.
3. **2609.29828** - ChunkRank. 24 Sep 2026. https://arxiv.org/abs/2609.29828
   - Abstract: no content-based ranker reliably beats the first non-empty answer; cause is reader abstention on chunks, not answer position.
4. **2612.21999** - DGMA. 14 Dec 2026. https://arxiv.org/abs/2612.21999
   - Abstract: multi-view agreement; error 14.5% vs 70.9%; LongMemEval +5.8.
5. **2611.17068** - MAPE. 12 Nov 2026. https://arxiv.org/abs/2611.17068
   - Abstract: query-intent composition; +12 absolute at 35% cost; composition transplant improves five systems.
6. Sibling scan - `research/findings/2026-12/small-models-heads/08-specialist-composition-depth/` (specialist composition depth).
