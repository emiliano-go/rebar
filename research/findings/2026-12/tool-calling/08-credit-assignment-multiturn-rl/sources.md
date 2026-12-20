# Sources - 08 credit assignment for multi-turn tool RL

## arXiv:2609.02417 - Coverage, Not Targeting: A Structural Regime in Multi-Turn Agent Credit Assignment (2026-09-02)
https://arxiv.org/abs/2609.02417
- "The mechanism is coverage: terminal-state verification collapses the observable credit signal to a single final-write turn (k=1 in 98% of rollouts) while success requires a 5-8 step chain of hard-prerequisite tool calls, so any fixed-budget concentration under-covers it." (Abstract)
- "The uniform arm exceeds the binary arm by +0.079 on gradable assert-support (sign 4/5 across seeds; one-sided per-task Wilcoxon p = 0.003 over the 95 task-seed pairs; seed-then-task hierarchical bootstrap 95% CI [+0.009, +0.149]), and by +5.2pp on official success." (Section 3)
- "A ternary discretization of the dense reward (three levels: 0, 0.5, 1) retains 96% of the advantage (+0.076 over binary, 5/5)." (Section 3)
- "A census of common multi-turn tool-agent benchmarks (Table 3) finds none that exposes a naturally high Vd: the highest, BFCL V3's per-turn checker, reaches only Vd ~ 0.4, and the terminal-verifier majority sits at Vd ~ 0.1-0.2." (Section 5.4)

## arXiv:2609.24985 - Critical-State RL: Diagnosing Trainable States for Multi-Turn Tool Use (2026-09-21)
https://arxiv.org/abs/2609.24985
- "Experiments on the Berkeley Function Calling Leaderboard (BFCL) v4 compare training at diagnostic-selected states with training at alternative states." (Abstract)
- "Training the selected responses improves performance, including about 14 percentage points on the missing-function task, while training the alternatives leaves performance flat or worse." (Abstract)

## arXiv:2609.29050 - SLCA-GRPO: Resolving Cross-Segment Credit Misattribution in Tool-Calling RL (2026-09-24)
https://arxiv.org/abs/2609.29050
- "On a 7B backbone, SLCA-GRPO accelerates convergence and outperforms standard GRPO, ToolPO, and RLTR by +2.53 pp on in-domain evaluation, +1.36 pp on the Berkeley Function-Calling Leaderboard (BFCL), and +9.15 pp on tau2-Bench under the same training budgets." (Abstract)
- "The controlled isolation comparison is between SFT+GRPO and SFT+SLCA-GRPO: these two rows share the same data partitions, SFT initialization, SGLS endpoint, mocker configuration, decoding settings, evaluation protocol, rollout group size G = 16, one RL epoch, and HierR rewards, differing in unified versus segment-locked advantage computation." (Section 4)

## arXiv:2612.11854 - When the Loop Closes: Diagnosing and Repairing RLVR for Small Tool-Use Agents (2026-12-07)
https://arxiv.org/abs/2612.11854
- "We report a controlled null result: across seven RLVR objective formulations ... no formulation improves over its SFT initialization beyond seed noise." (Abstract)
- "On-policy importance ratios degenerate to unity, within-group reward variance collapses early, and the dominant evaluation failures, multi-turn trajectory pathologies such as redundant-reload loops, never occur inside single-turn rollouts, leaving the reward blind." (Abstract)
- "This repairs the smallest model's collapse outright: the 2B SFT anchor, which completes only 4.3% of evaluation trajectories, reaches 58.7% under multi-turn GRPO (p=4.5x10-129, n=3 seeds), matching a 4B SFT agent at half the parameters." (Abstract)
- "Two infrastructure masquerades each moved scores 10-14 points before trace forensics exposed them." (Abstract)

## arXiv:2602.03025 - RC-GRPO: Reward-Conditioned Group Relative Policy Optimization for Multi-Turn Tool Calling Agents (2026-02-03)
https://arxiv.org/abs/2602.03025
- "We propose RC-GRPO ... which treats exploration as a controllable steering problem via discrete reward tokens ... enabling the model to learn how to generate distinct quality trajectories on demand." (Abstract)
- "On the Berkeley Function Calling Leaderboard v4 (BFCLv4) multi-turn benchmark, our method yields consistently improved performance than baselines." (Abstract)
