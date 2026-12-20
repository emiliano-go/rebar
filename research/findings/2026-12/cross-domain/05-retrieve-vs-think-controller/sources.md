# Sources

## 2601.08747 - Cross-boundary Context Evolution (EvoCtx) for Multi-hop Complex Reasoning
- Authors: Rubing Chen, Jian Wang, Wenjie Li, Xiao-Yong Wei, Qing Li (PolyU / Sichuan).
- Date: arXiv:2601.08747, submitted 2026-01.
- URL: https://arxiv.org/abs/2601.08747
- Exact numbers (Table 1, EM):
  - 2WikiMultihopQA: EvoCtx 46.2 vs DRAGIN 40.6, AdaptiveRAG 38.4, IRCoT 36.2.
  - HotpotQA: EvoCtx 49.1 vs DRAGIN 39.8, AdaptiveRAG 39.6, IRCoT 41.4.
  - MultiHop-RAG: EvoCtx 74.6 vs IterDRAG 59.8.
  - TriviaQA: EvoCtx 64.3 vs DRAGIN 58.4.
- Quoted: "estimates the semantic gap between the reasoning-trace embedding and the
  knowledge accumulated so far"; "brute-force context expansion incurs unnecessary
  computational cost and may degrade reasoning performance".

## 2510.27566 - Interact-RAG
- Authors: Yulong Hui, Chao Chen, Zhihang Fu, Yihao Liu, Jieping Ye, Huanchen Zhang (Tsinghua / Alibaba Cloud).
- Date: arXiv:2510.27566, submitted 2025-10.
- URL: https://arxiv.org/abs/2510.27566
- Quoted: "treat the retrieval process as a black-box"; primitives are "Multi-Faceted
  Retrieval ... Anchored Matching ... Context Shaping"; "achieving a relative
  improvement of 22.5%" over advanced RAG approaches on six benchmarks.

## 2610.40444 - Prefix Executability: Evaluating Tool-Using Agents Beyond Final Success
- Authors: Amir H. Rezaeian, Weiyi Sun, Yassine Benajiba, Dan Roth (Oracle AI).
- Date: arXiv:2610.40444, submitted 2026-10.
- URL: https://arxiv.org/abs/2610.40444
- Quoted: the protocol "measures whether every prefix of a predicted tool-call
  sequence remains executable under tool schemas, state preconditions, and data
  dependencies"; metrics PEC, FED, TER, AUC-PEC, RR; "agents whose execution is
  conditioned on an unverified plan often achieve higher point-estimate final
  success than non-plan-conditioned baselines while substantially lowering TER and
  AUC-PEC"; evaluated on "stratified samples from BFCL-v3 multi-turn and
  ToolSandbox, and on the complete Airline/Retail base splits of tau^3-bench".
