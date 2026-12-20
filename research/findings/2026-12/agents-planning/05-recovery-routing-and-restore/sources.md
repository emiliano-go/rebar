# Sources - 05 recovery routing and restore

## arXiv:2612.09291 - Trace Triage: Learning to Route Recovery for Failed Agent Executions (2026-12)
https://arxiv.org/abs/2612.09291
- "We introduce Trace Triage, the task of predicting a recovery action for a failed LLM-based execution trace. Our six-action taxonomy covers local repair, retry, replan, retrieve-more, tool-fix, and escalate." (Abstract)
- "TF-IDF + random forest reaches 0.500 macro-F1 versus 0.292 for domain-only routing and 0.130 for the majority baseline, gains of +0.21 and +0.37." (Results)
- "The triage policy recovers 43.6% of failures, an observed, modest improvement over the domain-only baseline (41.8%)." (Results)
- "Human-label routing reaches 45.1%, while an empirical oracle over evaluated implementations reaches 54.9%." (Abstract)
- "This ceiling is only 3.3 percentage points above the domain-only policy, so even perfect recovery-action classification under the current labels cannot produce a large absolute gain over that baseline." (Results)

## arXiv:2608.11772 - Diagnosis Before Recovery: Turning Agent Failures into Selective Self-Correction (2026-08)
https://arxiv.org/abs/2608.11772
- "We propose DARC, a diagnosis-guided recovery harness that profiles task-family failure modes, prunes mismatched interventions from a shared recovery library, and freezes a verifier-selected success-cost policy for deployment." (Abstract)
- "With DeepSeekV4-Flash, valid-unseen success increases from 39.55% for the base agent and 54.48% for ACE to 90.30%." (Results)
- "For AppWorld Test-Normal ..., correct diagnosis reaches 70.24% TGC compared to 61.90% (generic) and 64.88% (mismatched), while achieving the best SGC with fewer environment steps than the generic playbook (36.60 vs. 42.97)." (Results)
- "Granting the base agent the same parsed metadata (task type, target object, movable and goal containers) improves success only marginally (39.55% -> 43.28%), so information access alone is not the driver." (Results)
- "On Finance, the format-precision policy reaches 94.50% macro accuracy with DeepSeek-V4-Flash, compared with 80.50% for ACE and 74.00% for MIPROv2 under the reported protocol." (Results)

## arXiv:2612.05065 - EDGAR: Experience- and Graph-Guided Recovery for Agentic Reasoning (2026-12)
https://arxiv.org/abs/2612.05065
- "A learned controller combines the diagnosis, remaining budget, and previous recovery outcomes to select guided continuation, rollback, restart, or reflective restart." (Abstract)
- "An execution dependency graph supplies revision candidates and relevant history, while a persistent fact ledger preserves gathered knowledge across recovery attempts." (Abstract)
- "Across six benchmarks with matched per-episode budgets, Edgar achieves the highest average success among the evaluated methods. Its memories and controller transfer across model backbones." (Abstract)

## arXiv:2610.27954 - Lost in Recovery: Demystifying Recovery Behavior of Computer-Use Agents via Goal-Oriented Action Replay (2026-10)
https://arxiv.org/abs/2610.27954
- "We formalize Transition-Consistent Recovery: identical downstream actions from the recovered and target states must yield identical outcomes." (Abstract)
- "Analysis on Explicit Recovery: The results in Figures 4 and 5 further show that explicit model-based recovery substantially outperforms implicit recovery, by an average margin of 17.86% across the Linux and Windows environments." (Results)
- "As shown in Table 2, model-based recovery improves Qwen3.5-9B over the no-recovery baseline under every recovery setting, with an average gain of 2.12% in the end-to-end setting." (Results)
- "Moreover, the recovery success rates of most agents consistently decrease as the maximum number of recovery steps increases, suggesting that simply allowing more steps does not resolve their recovery limitations." (Results)
