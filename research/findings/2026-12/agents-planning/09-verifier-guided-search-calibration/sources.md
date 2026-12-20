# Sources - 09 verifier-guided search

## arXiv:2609.38672 - Provable Test-Time Scaling for Beam Search in LLM Reasoning (2026-09)
https://arxiv.org/abs/2609.38672
- "We first establish a lower bound for vanilla beam search, showing that at least Omega(C*(x)^2) samples are required for the optimal response to survive, where C*(x) is the token-level coverage coefficient for prompt x." (Abstract)
- "While the guarantees of these approaches typically involve coverage coefficients that grow exponentially with the horizon L, CF-Beam controls the dominant search-induced term through a token-level coverage coefficient that scales polynomially with L." (Abstract)
- "Table 2 shows that Empirical CF-Beam achieves the highest accuracy among the evaluated methods, reaching 0.388 with a sampling budget of 16.2k." (Results)
- "This improves on Vanilla-Beam by 1.6 percentage points while using a smaller budget (16.2k versus 18.6k)." (Results)
- "The limitation is that this advantage relies on prefix alignment between likelihood and final reward; otherwise, reward-optimal prefixes may be pruned before final reward evaluation." (Limitations)

## arXiv:2611.06606 - Verifier-Guided Self-Consistency: Test-Time Reasoning with Imperfect Generators and Verifiers (2026-11)
https://arxiv.org/abs/2611.06606
- "We propose Verifier-Guided Self-Consistency (VGSC), a stochastic decoding framework that combines step-level correctness and future-outcome estimates to guide reasoning during generation." (Abstract)
- "VGSC with alpha = 10 achieves the highest average accuracy, 63.1%, exceeding the strongest non-VGSC baseline." (Results)
- "For example, VGSC with alpha = 5 achieves 81.2% accuracy using 13,839 tokens per example, compared with 77.4% accuracy and 19,837 tokens for BS-Step, a 30.2% token reduction." (Results)
- "Table 3 shows that joint guidance improves average accuracy for BS from 46.0% to 53.6% and for BS+SC from 57.0% to 60.8%." (Results)
- "Our results on CommonsenseQA with ReProbe illustrate this regime, where verifier-based guidance is less helpful than in mathematical and logical settings." (Discussion)

## arXiv:2606.19354 - Granularity-Regulated Adaptive Computational Efficiency for Optimal Verification in Test-Time Scaling (2026-06)
https://arxiv.org/abs/2606.19354
- "We prove that there exists a phase transition: fine-grained verification dominates when either the compute budget is large or the problem is hard, whereas coarse-grained verification is preferred in the low-budget, easy-problem regime." (Abstract)
- "Empirical results on MATH-500, GSM8K, and AIME benchmarks corroborate all four theoretical claims, with our adaptive strategy outperforming fixed-granularity baselines by up to 3.1% accuracy at matched compute." (Abstract)
- "We prove that there exists a critical compute threshold C*(g, delta, alpha) such that fine-grained verification dominates for C > C* and coarse-grained verification dominates for C < C*, with an explicit closed-form characterization of C*." (Theory)
- "Removing adaptive granularity causes the largest performance drop (-3.3%), confirming its central role in GRACE-Adapt." (Ablations)

## arXiv:2610.16427 - Resample the Answer: Where to Spend Test-Time Compute in Recursive Reasoning (2026-10)
https://arxiv.org/abs/2610.16427
- "Through controlled experiments on TRM, we find that a failed trajectory carries its failure in its answer state. At equal compute, whether retries continue a failed trajectory (depth scaling) or draw multiple trajectories from the initial states (width scaling), resampling y recovers more failures than any perturbation of z we tested, and the performance gap widens as the test-time compute budget grows." (Abstract)
- "With at most 64 restarts per puzzle and no training or hyperparameter search, GAR takes TRM from 85.9% to 99.4% on Sudoku-Extreme and from 68.8% to 85.6% on Pencil Puzzle Bench validation." (Abstract)
- "On the same checkpoints, GAR also outperforms Probabilistic TRM (PTRM), which perturbs z at each step, even when PTRM uses 42 to 197 times as much compute." (Abstract)
- "After 64 restarts, it recovers 96% of the standard-pass failures on Sudoku-Extreme and 54% on PPBench validation, compared with 85% and 27% when z is resampled instead, and 85% and 33% for PTRM itself, on the same checkpoints and under the shared harness." (Results)
- "With up to 64 restarts and no noise scale to tune, it raises TRM from 85.9% to 99.4% and from 68.8% to 85.6%, at only 2.03x and 7.08x the cost of a standard pass." (Results)

## arXiv:2602.17633 - When to Trust the Cheap Check: Weak and Strong Verification for Reasoning (2026-02)
https://arxiv.org/abs/2602.17633
- "We formalize this tension through weak-strong verification policies, which decide when to accept or reject based on weak verification and when to defer to strong verification." (Abstract)
- "Over population, we show that optimal policies admit a two-threshold structure and that calibration and sharpness govern the value of weak verifiers." (Abstract)
- "In contrast, our adaptive policy achieves a comparable 43.1% accuracy (at alpha = beta = 0.01) while requiring only 2.87 strong calls - a 46% reduction in the load on the strong verifier." (Results)
- "Yet SSV still concentrates resources where they are most needed, reaching 60% accuracy with 2 calls per problem, compared to the Oracle's 2.8 calls for 63.5% accuracy." (Results)
