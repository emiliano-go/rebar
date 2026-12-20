# Sources - 12 first-error localization

## arXiv:2609.17930 - Locating Hidden Failures Makes Long-Horizon Agents More Reliable (2026-09)
https://arxiv.org/abs/2609.17930
- "We study 2,518 agent trajectories across software engineering, computer use, and science, close to real deployment, and classify 6,967 mistakes into 78 failure types." (Abstract)
- "After its first mistake, an agent recovers in only 30.5% of runs and never detects the error at all in 38.5%, yet keeps acting either way, so one early error runs to the end while the run still looks correct." (Results)
- "Annotators agree with Cohen's kappa = 0.77 on whether a run failed and 0.73 on where." (Methods)
- "Even the strongest locates the first mistake on just 26.8% of software-engineering runs and 32.3% of computer-use runs, none exceeds a third on either, the open-weight judges perform no better than the proprietary ones, and accuracy falls further as trajectories lengthen." (Results)
- "Scoring an agent's candidate trajectories with Scout and keeping the best raises task success from 81.8% to 90.2% on Terminal-Bench, from 75.6% to 78.0% on SWE-bench, and from 50.1% to 53.2% on BixBench, above every frontier verifier and lifting agents far larger than itself, with no retraining of the agent." (Abstract)
- "Action and planning faults make up about 69% of all mistakes (45.1% and 24.0%)." (Results)

## arXiv:2611.31063 - From Local Errors to System Failures: Modeling and Benchmarking Error Propagation in Multi-Agent LLM Systems (2026-11)
https://arxiv.org/abs/2611.31063
- "REPA achieves a mean condition-level Spearman correlation of 0.84 across base models, compared with 0.47 for direct regression." (Abstract)
- "REPA-guided retrieval-augmented generation (RAG) improves accuracy over no retrieval by an average of 19 percentage points with 16% additional tokens." (Abstract)
- "In the inverse test, REPA achieves a localization success rate of 0.77, compared with 0.43 for local differences, while lowering the FPR from 0.23 to 0.05." (Results)
- "Q122 achieves the highest Origin accuracy in every configuration, yet its MAS accuracy decreases by 21-33 percentage points under common exposure." (Results)
- "Higher Origin accuracy does not necessarily indicate greater robustness, as accuracy in Q14's mesh workflow falls from 0.38 to 0.08 under common exposure, whereas accuracy in its feedback workflow declines from 0.34 to 0.28." (Results)

## arXiv:2610.10263 - When Sub-Agents Work in Parallel: The Promises and Pitfalls of Dynamic Concurrency in Long-Horizon Coding Tasks (2026-10)
https://arxiv.org/abs/2610.10263
- "The resulting taxonomy comprises four main categories, 13 subcategories, and 28 failure patterns." (Results)
- "Shared State and Merge Problems 267 (33.2%) ... Concurrent Writes (213; 26.5%) ... Deliverable Overwrite (120; 14.9%)" (Table 3)
- "Execution Governance Problems 233 (29.0%) Wrong Start, Join, or Result Timing (166; 20.6%) ... Failure Propagation (42; 5.2%)" (Table 3)
- "Task Orchestration Problems 229 (28.5%) ... Load Imbalance (166; 20.6%) Fan-out Budget Exhaustion (154; 19.2%) ... Early Sub-Agent Termination (128; 15.9%)" (Table 3)

## arXiv:2610.27954 - Lost in Recovery: Demystifying Recovery Behavior of Computer-Use Agents via Goal-Oriented Action Replay (2026-10)
https://arxiv.org/abs/2610.27954
- "We formalize Transition-Consistent Recovery: identical downstream actions from the recovered and target states must yield identical outcomes." (Abstract)
- "Explicit model-based recovery substantially outperforms implicit recovery, by an average margin of 17.86% across the Linux and Windows environments." (Results)
- "Model-based recovery improves Qwen3.5-9B over the no-recovery baseline under every recovery setting, with an average gain of 2.12% in the end-to-end setting." (Results)
- "Moreover, the recovery success rates of most agents consistently decrease as the maximum number of recovery steps increases, suggesting that simply allowing more steps does not resolve their recovery limitations." (Results)
