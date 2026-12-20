# Sources

1. **2608.09393** - Temporal Misgrounding in Legal RAG: A Versioned-Corpus Benchmark for French Tax Law. 10 Aug 2026. https://arxiv.org/abs/2608.09393
   - Abstract: "parametric knowledge yields 3.0% mean strict accuracy and RAG over a static current-version corpus 2.7% ... Static RAG retrieves the date-applicable version 0% of the time, confidently citing a real but inapplicable version. Our end-to-end retriever over a multi-version index, with no oracle, reaches 98.3% mean strict; an oracle-article ablation reaches 99.1%, locating the residual gap in first-stage recall, not version selection."
   - Section 7.2: "the sole provenance miss is art. 1417 (2 questions ...)"; "a cross-encoder reranker adds nothing on this niche set"; windowing at 8,000 chars.
2. **2602.04755** - When Silence Is Golden: Can LLMs Learn to Abstain in Temporal QA and Beyond? 4 Mar 2026. https://arxiv.org/abs/2602.04755
   - Section 5.2: GPT-4o TimeQA-Hard 39.95 -> 45.15 EM with time-relevant sub-context; KGs less effective than contexts; 1.5B RL beats GPT-4o by 3.46% / 5.80%.
3. **2611.19199** - What Moves a LoCoMo Score? 14 Nov 2026. https://arxiv.org/abs/2611.19199
   - Section 6: "Putting the session date on every message instead of once per session raises the whole conversation on conv-47 from 67.3 to 73.3 (temporal 26.5 to 44.1)."; date-lenient judge raises temporal 50.5 -> 58.3 and 79.8 -> 81.9.
4. **2611.40954** - Vernier. 30 Nov 2026. https://arxiv.org/abs/2611.40954
   - Section 5.1: "Omitting session dates further hurts dated dialogues by up to 2.74 pp".
5. **2609.09664** - PRAGMA. 23 Sep 2026. https://arxiv.org/abs/2609.09664
   - Section 5.3: session vs turn granularity by query type.
6. **2612.28614** - Substrate Before Synthesis. 17 Dec 2026. https://arxiv.org/abs/2612.28614
   - Abstract/Section 5.4: 165 descendants retracted; 28/23 disclosures flagged.
