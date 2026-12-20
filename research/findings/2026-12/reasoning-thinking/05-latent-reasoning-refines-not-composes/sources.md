# Sources for 05-latent-reasoning-refines-not-composes

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2612.25599 | Do Loops Count as Reasoning Steps? On the Nature of Recurrence in Pretrained Looped Language Models | 2026-12-15 | https://arxiv.org/abs/2612.25599 |
| 2612.17704 | Depth Without Composition: Why Pretrained Looped Language Models Fail Latent Two-Hop Reasoning | 2026-12-10 | https://arxiv.org/abs/2612.17704 |
| 2612.26220 | Rethinking Latent Reasoning Methods: Latent Reasoning LLMs Have Not Taken Advantage of Token Continuity | 2026-12-16 | https://arxiv.org/abs/2612.26220 |
| 2612.26327 | Structural Limits of Parallel Search in Continuous Chain-of-Thought | 2026-12-16 | https://arxiv.org/abs/2612.26327 |
| 2612.12575 | LiTe: A Linear Probe Is Enough to Stop Latent Reasoning | 2026-12-08 | https://arxiv.org/abs/2612.12575 |
| 2612.28819 | Geometric Decomposition of Reasoning Logic in Latent Spaces | 2026-12-17 | https://arxiv.org/abs/2612.28819 |

Local, non-arXiv: `research/THINK.md` (frozen think modes and trained retrofit on the 3.08M arm),
`research/REASON_METHODS.md` (serving A/B of reasoning methods).

## Exact quoted numbers

**2612.25599 loops as steps**
- Abstract: "a later loop refines an existing prediction far more often than it changes it: in every model it keeps the top-ranked token and raises its probability for 42% to 68% of generated tokens and replaces it for 3% to 22%."
- Abstract: "Of the math answers that loops correct, at most 16% first pass through an intermediate result."
- Abstract: "extending a chain of thought (CoT) raises reasoning accuracy more than adding loops at matched compute."

**2612.17704 depth without composition**
- Abstract: "Across 52,827 real-fact queries ... additional loops raise single-hop atomic accuracy while conditioned composability fails to surpass dense baselines and drops near zero on co-occurrence-free queries."
- Abstract: "each loop recomputes its prediction from prompt-prefix states rather than reusing the previous loop's last-position state, and that last-position state remains unable to drive second-hop prediction even when source-entity re-reading is masked."
- Abstract: "latent accuracy remains zero on unseen test compositions even as per-loop probing shows the bridge entity becoming progressively more decodable across loops."

**2612.26220 latent reasoning critique**
- Abstract: "the codebooks rapidly collapse to a single active vector per position, so every input receives the same latent tokens, yet the quantized models retain most of the accuracy of their continuous counterparts (41.56 vs. 41.94 average accuracy for CODI on Llama-3.2-1B, and within 0.7 points on three other backbones)."
- Abstract: "latent rollout matters during training rather than as an input-dependent channel at inference."
- Abstract: "reducing end-to-end time to 0.67x on Llama-3.2-1B."

**2612.26327 structural limits**
- Abstract: "once |Vocab| > h+1, answer-level supervision drives beta(t) -> infinity and k_eff(t) -> 1 even below the static window, full-frontier supervision stalls at a finite Pareto equilibrium, and bypassing condensation via depth requires L = Omega(k) serial peeling layers."
- Abstract: "pretrained Pythia and Qwen2.5 models (r_eff in [15,24]) align with all three laws, closing single-vector parallel search at |Vocab| > d."

**2612.12575 LiTe**
- Abstract: "Across 20 frozen models (five backbones, four methods), LiTe reduces latent steps by 30% on average and by up to 73% while keeping average accuracy within 0.31 points of the original models."
- Abstract: "accuracy is already within 0.5 points of its full-K value after about two thirds of the K steps ... If each question instead stopped as soon as its answer no longer changed, latent steps would fall by 58% with exactly the same answers."

**2612.28819 geometric decomposition**
- Abstract: "outcome-rewarding models can lead to ill-conditioned reasoning as intermediate states converge to an 'ideal exit' in the reasoning space, which harms the reasoning ability on difficult problems."
- Abstract: "Experiments on Llama 3 and Qwen 3 models show 12.7%-35.5% average Pass@1 relative improvements over outcome-rewarding methods on difficult mathematical reasoning settings."

## Notes on reliability

- The looped-LM results are on pretrained looped models (Ouro, Huginn, Parcae, Dory, Inkling); a 3M byte-level
  model is not in that family, but Rebar's own retrofit null is.
- 2612.26327 is a theory paper with a specific single-vector recurrence model; multi-vector or discrete-token
  reasoning is outside its closed regime.
- Q-Latent's 0.67x speedup depends on verified codebook collapse; it is not a general speedup.
