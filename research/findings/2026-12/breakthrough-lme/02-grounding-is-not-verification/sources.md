# Sources

1. **2611.32088** - From Memory Access to Evidence Sufficiency: Diagnosing and Addressing Demand-Evidence Misalignment (MemPath, BiDE-Mem). 24 Nov 2026. https://arxiv.org/abs/2611.32088
   - Table 1: Mnemis retrieval coverage 93.68%, prompt coverage 95.85%, accuracy 85.26; ReadAgent 99.87% prompt coverage, 74.48 accuracy.
   - Section 3.2: evidence-only oracle recovers 404 cases (46.49%), combined 476 of 869 valid error cases.
2. **2610.09348** - Relevance Is Not Sufficiency: What Actually Closes the Evidence Gap in Long-Term Memory QA. 7 Oct 2026. https://arxiv.org/abs/2610.09348
   - Abstract: LME-S 72.4% -> 82.2%, Turn Hit 91.4%.
   - Table 1: order-only and arrival-only each have Gold Hit 1 but LLM-Suff@Set 0; the pair is 1.
3. **2611.10238** - CoRA-Bench: Evaluating Evidence Preservation by Context Selectors Under Token Budgets. 6 Nov 2026. https://arxiv.org/abs/2611.10238
   - Abstract: dense retrieval 0.993 answer-bearing-turn recall on LongMemEval at 64K; 71.13% LME accuracy at a 32K budget; rankings vary across evidence types and between evidence recall and downstream accuracy.
4. **2612.25039** - Lossless Is Not a Benchmark Score: An Occurrence Contract and Storage Audit for Agent Memory. 15 Dec 2026. https://arxiv.org/abs/2612.25039
   - Abstract: leaderboard rows cannot stand in for an audit; a text matcher found none of one PersonaMem-v2 category's 509 dev gold turns in the delivered context.
5. **2607.10795** - STEC: Evidence Compression for Deep Search in Open-domain Multi-Hop QA. 12 Jul 2026. https://arxiv.org/abs/2607.10795
   - Abstract: groups trajectories by normalized answer identity and compares candidate-specific evidence representations for final selection.
6. **2612.21999** - DGMA. 14 Dec 2026. https://arxiv.org/abs/2612.21999
   - Section 3: grounding `g(a,E)` is a verifier conjunct, not the trigger; `accept a' => phi_I(q,E') = 1 and g(a',E') >= 0.6`.
7. Local probe - `probe.py` in this folder over the 241 rows of `research/lme_llm_judge/qa_bench_main_full_local.json` that carry evidence spans, 67 of them with independent judge labels. CPU, stdlib only.
