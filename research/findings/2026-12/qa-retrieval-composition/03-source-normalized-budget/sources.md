# Sources

1. **2610.23313** - From Memory Hits to Answerable Evidence: Query-Conditioned Memory Compilation for Long-Term Agent Memory. 16 Oct 2026. https://arxiv.org/abs/2610.23313
   - Section 4.4: "A Top-20 ranking contains 20 hits but only 14.60 distinct sources on average while same-source hits consume 27.02% of the nominal budget and affect 97.27% of questions."
   - Table 3: exact-text dedup 48.56 (-0.33); source-normalized 51.91 (+3.35, CI [2.45, 4.26]); complementary scheduler 80.84 (+28.93, CI [26.81, 31.14]).
   - Table 4: representative claim 57.01 / raw SourcePacket 75.32 / full claim bundle 80.52 at identical packet recall 85.50%.
2. **2610.26401** - One Fact, Many Places: Redundant Evidence in Long Visual Documents Breaks Single-Gold Evaluation of Retrieval, Citation and Attribution. 19 Oct 2026. https://arxiv.org/abs/2610.26401
   - Abstract: "19.5% of MMLongBench-Doc test questions have a strict copy outside the gold, and in 28% of MMDocRAG questions a non-gold candidate alone supplies a required fact"; "page recall@1 ... underestimated by 13-24 points"; "crediting equivalent evidence reverses 11% of pairwise orderings among 65 competitive MMDocRAG systems".
3. **2612.28614** - Substrate Before Synthesis: Facts, Abstractions, Perspectives, and Goals as a Provenance-Typed Memory for Agent Continuity. 17 Dec 2026. https://arxiv.org/abs/2612.28614
   - Abstract: "Proxiima retracted all 165 listed descendants of the targeted Facts. Among 69 eligible responses, the Haiku judge flagged 28 disclosures of forgotten information and the Sonnet judge flagged 23."
   - Section 5.4: store retraction boundaries - deleting the graph is not semantic silence.
