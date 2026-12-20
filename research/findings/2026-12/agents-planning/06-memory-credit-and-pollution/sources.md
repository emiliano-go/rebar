# Sources - 06 memory credit and pollution

## arXiv:2610.27406 - More Memory, Worse Agents: Error Reproduction and Anti-Persistence in LLM Agents (2026-10)
https://arxiv.org/abs/2610.27406
- "We propose Anti-Persistence, a memory module that retains observed interaction records while synthesizing abstractions for the current task." (Contributions)
- "Averaged equally across settings, it reached 59.9%, compared with 53.5% for trajectory memory, 49.0% for abstraction memory, and 49.3% for joint memory." (Results)
- "Anti-persistence achieved higher success in all nine settings against five baselines and in eight settings against Reflexion and joint memory (Table 7), with mean differences ranging from +6.4 to +19.2 percentage points." (Results)
- "Within this auxiliary evaluation, filtering increased the final success rate of abstraction memory from 38.7% to 46.0%, whereas adding the frozen layer to anti-persistence reduced its final success rate from 56.0% to 44.0%." (Ablations)

## arXiv:2609.02074 - CHIME: Credit-Aware Hierarchical Memory Evolution for Long-Horizon Agentic Planning (2026-09)
https://arxiv.org/abs/2609.02074
- "We propose Credit-Aware HIerarchical Memory Evolution (CHIME), a self-evolving memory framework that maintains a separate planning bank and execution bank and follows an attribute-before-memorize principle: CHIME first attributes each task outcome to the plan, the execution, both, or neither, and then updates only the corresponding memory bank." (Abstract)
- "Experiments on four long-horizon benchmarks with two backbone models show that CHIME consistently outperforms training-based and self-evolving memory baselines, improving the eval average over the strongest baseline by 2.96% and 3.68% on the two backbones, respectively." (Results)
- "Table 2 reports the results with Qwen3.5-Flash: (1) Hierarchical memory design: On the eval split, removing planning memory, execution memory, or both reduces the average performance by 3.26%, 4.81%, and 3.13%, respectively." (Results)
- "Moreover, collapsing the two banks into a shared one (w/o Hierarchical Bank) reduces it by 3.60%." (Results)
- "Removing the Credit Attribution Gate (w/o Attribution Gate) reverts memory updates to direct outcome feedback and reduces the eval average by 2.44%." (Results)
- "Figure 4 shows a monotonic increase at both stages: from low to high value, accuracy rises from 21.7% to 50.8% for planning memories and from 23.7% to 35.4% for execution memories." (Results)

## arXiv:2609.33013 - The Epistemics of Agent Memory: Measuring, and Governing, the Consolidation Decision in Long-Horizon LLM Agents (2026-09)
https://arxiv.org/abs/2609.33013
- "Phase 2 learns when to promote experience and to which abstraction level under a token budget, achieving a verified +22.7% task-success improvement with ~7x compression, but exposing a degenerate-forgetting failure, in which high precision is earned by near-total inaction, along with a new distribution-shift failure mode we name lambda-prevalence coupling." (Abstract)
- "Forgetting precision sits at chance (0.319 vs. a junk base rate of 0.333); the policy uses FORGET as a budget-pressure release valve, destroying 74% of load-bearing clusters at least once, and 75% of a hard-configuration transfer regression (-15.0 pp, CI excluding zero) traces to a single causal chain: budget-pressure forget -> premature re-promotion -> wrong artifact -> transfer poisoning." (Results)
- "Critically, the literature-faithful retrieval systems achieve solid retention (oracle-normalized 0.53 / 0.49) yet zero transfer: on the axis that distinguishes a filing cabinet from a memory, the dominant production designs score nothing." (Phase 3)
- "With the metric now resolving a twelve-policy panel, a two-benchmark study with 2,532 real answer cells finds that the quality score does not predict real transfer accuracy: pooled Spearman rho = -0.24 (n=12, 95% CI spanning zero), with all three axes failing individually." (Abstract / Limitations)

## arXiv:2602.22769 - AMA-Bench: Evaluating Long-Horizon Memory for Agentic Applications (2026-02)
https://arxiv.org/abs/2602.22769
- "We introduce AMA-Bench (Benchmarking Agent Memory with Any length), which comprises two complementary subsets: a real-world subset and a synthetic subset." (Contributions)
- "We propose AMA-Agent that addresses the identified bottlenecks with two mechanisms: (i) Causality Graph that preserves the integrity of objective information and causal dependencies, and (ii) Tool-Augmented Retrieval, which utilizes both graph node search and keyword-based search." (Contributions)
- "AMA-Agent achieves 57.22% accuracy on AMA-Bench, outperforming the strongest baseline by 11.16%." (Abstract)
- "Second, similarity-based retrieval is unreliable: HippoRAG2 remains strong under constructed memory with needle turn but drops by 43.2% performance end-to-end." (Motivation)
- "A clear pattern emerges: the long context baseline is consistently strong and often achieves the best performance, whereas existing memory systems exhibit large variance across families and frequently underperform, even when they introduce structured memory construction or retrieval augmentation." (Evaluation)
- "Removing the Causality Graph causes a substantial degradation, with the average score dropping from 0.57 to 0.43." (Ablations)
