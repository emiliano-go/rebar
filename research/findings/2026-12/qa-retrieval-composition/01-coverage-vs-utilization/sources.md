# Sources

1. **2610.30755** - Is Complex Agentic Memory Always Needed? Naive RAG Is Stronger Than We Thought. 22 Oct 2026. https://arxiv.org/abs/2610.30755
   - Section 5.1, Finding 1: "On MemoryAgentBench, coverage spans 19.07-45.29%, whereas utilization spans only 80.00-89.71%. MEME shows the same pattern: coverage varies by 40.66 points versus 21.04 for utilization."
   - Table 7/8: Raw-RAG coverage 45.29 / 76.35, utilization 84.43 / 73.76.
   - Section 5.2, Table 9: "Raw-RAG achieves the highest conditional path coverage (62.34%), followed by MemMachine (56.70%); MemU reaches only 9.62%."
   - Section 5.3: complete-store oracle still leaves transformed stores "7.58-29.38 points below raw evidence".
2. **2611.10170** - Where Did the Evidence Go? Diagnosing Proof-Set Loss in Long-Term Conversational Memory. 6 Nov 2026. https://arxiv.org/abs/2611.10170
   - Table 4: flat top-60 ER .526, req. discovery top-60 .575; flat final top-10 .349, setwise .379; complete sets 36/108 -> 38/108; oracle top-10 .624.
   - Table 5: judge accepted .611 -> .620; accepted/partial +.028 CI [-.020, .083]; F1 -.009.
3. **2608.27925** - Entity-Memory Graph Retrieval Improves Evidence Coverage in Long-Conversation Question Answering. 28 Aug 2026. https://arxiv.org/abs/2608.27925
   - Table 1: recall 79.7468 -> 84.4842 (+4.7374, CI 3.6504-5.8425, p=0.0002); F1 42.0681 -> 42.5680, CI includes zero.
   - Table 3: recall intervals above zero and F1 intervals including zero at every cutoff 5/10/25/50.
4. **2610.36991** - SpectRAG: Weighted Chunk Graphs for Token-Budgeted Context Selection in Multi-Hop RAG. 10 Nov 2026. https://arxiv.org/abs/2610.36991
   - Table 6: overall recall 91.8 vs LightRAG 65.6, Hybrid 76.1; Table 7: EM 71.2 vs LightRAG 70.5, Hybrid 70.6.
   - Section 5.2: "retrieval improvements compress once a sufficiency threshold is reached".
5. **2611.40954** - Compare Before You Pack: Single-Pass Joint Evidence Selection for Long-Term Conversational Memory. 30 Nov 2026. https://arxiv.org/abs/2611.40954
   - Section 4.2: UtilMem evidence-session recall 62.3% -> 72.9% (Table A21) yet "it still trails by 1.58 points under the unfiltered local-27B judge (Holm p=0.11; Table A20). Thus, broader session coverage alone does not guarantee stronger dense-synthesis QA under budget saturation."
6. **2609.09664** - PRAGMA: Evaluating Personalized Guidance with Memory Alignment in Lifelong Conversations. 23 Sep 2026. https://arxiv.org/abs/2609.09664
   - Section 5.1: "A-MEM achieves 81.00 alignment but only 16.00 grounding on Trajectory-Align".
   - Section 5.2: Oracle-Session reaches 78 alignment / 17 grounding on Trajectory-Align, Oracle-Summary 99 / 86.
