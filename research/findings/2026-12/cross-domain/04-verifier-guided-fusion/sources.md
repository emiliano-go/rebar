# Sources

## 2611.06606 - Verifier-Guided Self-Consistency: Test-Time Reasoning with Imperfect Generators and Verifiers
- Authors: Ekaterina Fadeeva, Xueyan Li, Mrinmaya Sachan, Maxim Panov (ETH Zurich / MBZUAI / MPI-IS).
- Date: arXiv:2611.06606, submitted 2026-11.
- URL: https://arxiv.org/abs/2611.06606
- Exact numbers: "VGSC with alpha=10 achieves the highest average accuracy, 63.1%,
  exceeding the strongest non-VGSC baseline, BS+SC-Future, by 2.4 percentage points
  and WSC with a similar nominal budget of N=25 by 3.7 points" (§4). "Table 3 shows
  that joint guidance improves average accuracy for BS from 46.0% to 53.6% and for
  BS+SC from 57.0% to 60.8%" (§4). "removing either component reduces average
  accuracy at both trust settings" (§4). "aggregation choice has only a small effect
  on average accuracy" (§4).

## 2605.26132 - Self-Verified Distillation
- Authors: Tony Lee, Percy Liang (Stanford).
- Date: arXiv:2605.26132, submitted 2026-05.
- URL: https://arxiv.org/abs/2605.26132
- Exact numbers: "For Qwen3-4B, our method improves aggregate held-out pass@1 by
  +16.7 points in math (AIME26 and HMMT), +11.1 points in science (GPQA Diamond and
  HLE), and +8.3 points in coding (LCBv5 and LCBv6), with gains also extending to
  0.6B and 8B models" (abstract). "simply training on self-generated data can hurt
  performance, while stronger UQ verification improves the quality of the training
  data" (contributions). The verification cascade is cycle-consistency, factuality,
  correctness with unanimous judge votes (abstract, Fig. 2).

## 2605.06040 - Novelty-based Tree-of-Thought Search for LLM Reasoning and Planning
- Authors: Leon Hamm, Zlatan Ajanovic (RWTH Aachen).
- Date: arXiv:2605.06040, submitted 2026-05.
- URL: https://arxiv.org/abs/2605.06040
- Quoted: novelty "describes the uniqueness of a new node (thought) in comparison
  to nodes previously seen in the search tree"; "This metric can then be used to
  prune branches and reduce the scope of the search"; "Although this method
  introduces more prompts per state, the overall token cost can be reduced by
  pruning and reducing the overall tree size."

## 2609.30936 - Self-Play Search Distillation for Large Language Model Reasoning
- Authors: Lorenzo Molfetta, Wai-Chung Kwan, Giacomo Frisoni, Luca Ragazzi, Gianluca Moro,
  Pavlos Vougiouklis, Jeff Z. Pan, Pasquale Minervini.
- Date: arXiv:2609.30936, submitted 25 Sep 2026 (stated on the abs page).
- URL: https://arxiv.org/abs/2609.30936
- Exact numbers: "On Qwen3-4B-Base, it raises the mean over six mathematics
  benchmarks from 24.1 to 36.6 while increasing the held-out-game win rate from 15%
  to 45%" (abstract).
