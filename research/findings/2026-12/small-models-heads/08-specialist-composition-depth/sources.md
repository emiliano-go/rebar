# Sources for 08-specialist-composition-depth

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2612.28238 | A Fusion of Minds: Multi-Teacher On-Policy Distillation across Dynamic Depth | 2026-12-18 | https://arxiv.org/abs/2612.28238 |
| 2608.04084 | SpecDrop: Parameter-Free Category-Conditioned Routing for Modular Specialization | 2026-09-27 (v2) | https://arxiv.org/abs/2608.04084 |
| 2611.24540 | Do Frontier Model Ingredients Add Up? A Replicated Factorial Study of Small Language Models | 2026-11-18 | https://arxiv.org/abs/2611.24540 |
| 2611.37471 | Scaling Laws for LLM Memory Sparsity | 2026-11-27 | https://arxiv.org/abs/2611.37471 |

## Exact quoted numbers

**2612.28238 Depth-MOPD**
- Sec. 1: "closes roughly 90% of the overall performance gap ... improving overall capability recovery by 8.2 to 14.5 percentage points over domain-routed MOPD"; "dynamic depth selection improves overall recovery by 4.60 percentage points over full-depth supervision while reducing training compute by 39.7%."
- Contributions: "In the 1.5B and 7B models, interior divergence reaches up to 2.3x the output-layer KL. In the 3B model, interior peaks range from 6.3x to 9.1x the output-layer KL."

**2608.04084 SpecDrop**
- Abstract: "we find the answer tracks partition granularity, not router design"; "SpecDrop reaches 79.23% on CIFAR-100 and 79.89% on ImageNet-1K, exceeding parameter-matched baselines that do not use the label (+4.75 over dense on CIFAR-100; +6.53 over the No-Routing+SE control on ImageNet-1K)."
- Sec. 4: "Soft SpecDrop achieves 45.38 +/- 0.02 PPL; ours trails matched-SE No-Routing by +0.10 PPL ... within the seed-noise envelope"; "Soft SpecDrop achieves 0.5106 +/- 0.003 ROUGE-L F1, within seed noise".

**2611.24540 Factorial SLM**
- Abstract: "Mixture-of-experts layers, Muon optimisation and a Gated DeltaNet hybrid give the largest gains. Extra normalisation also helps, while an attention gate with a matched parameter budget adds little on average."
- Limitations: "about 51.5M active parameters, one corpus, a 1,024-token context, and a nominal 300M-token budget."

**2611.37471 Memory Sparsity Scaling Laws**
- Abstract: "PKM achieves the lowest predicted loss when capacity is abundant relative to compute, MoE is preferred in an intermediate regime, and dense Transformers become preferable when compute is abundant relative to capacity"; "a roofline analysis estimates a 7.6x PKM token-throughput advantage over MoE in the modeled mobile inference setting."

## Notes on reliability
- Depth-MOPD is very recent (2026-12-18) and reports two families, three scales; strong but single-lab.
- SpecDrop's negative language results are the most valuable part for Rebar and are within-noise claims, which require accepting the seed-noise envelope.
- The scaling-law paper fits its own model families; the regime map is the transferable part, not the constants.
