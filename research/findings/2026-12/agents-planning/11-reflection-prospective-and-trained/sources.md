# Sources - 11 reflection

## arXiv:2512.20845 - MAR: Multi-Agent Reflexion Improves Reasoning Abilities in LLMs (2025-12)
https://arxiv.org/abs/2512.20845
- "However, our replication shows that the single agent design of Reflexion leads to systematic shortcomings. The same model generates actions, evaluates its own behavior, and produces reflections, which often results in repeated reasoning errors, confirmation bias, and limited corrective feedback." (Abstract)
- "We consistently observe that self reflections tend to repeat earlier misconceptions and do not introduce new reasoning paths on difficult examples." (Abstract)
- "MAR increases HotPotQA exact-match accuracy by 3 points, from 44 to 47, and improves HumanEval pass@1 from 76.4 to 82.6, a 6.2-point gain." (Abstract)
- "Table 4 shows that Reflexion improves GPT-3.5 performance from 67.1% to 76.4% pass@1, while MAR further increases performance to 82.6%." (Results)

## arXiv:2602.07187 - PreFlect: From Retrospective to Prospective Reflection in Large Language Model Agents (2026-02)
https://arxiv.org/abs/2602.07187
- "We introduce PreFlect, a prospective reflection mechanism that shifts the paradigm from post hoc correction to pre-execution foresight by criticizing and refining agent plans before execution." (Abstract)
- "On GAIA, PreFlect achieves the highest total score of 58.18% (GPT4.1) and 59.39% (Gemini-2.5-pro), representing an average improvement of 17.14% and 11.68% over baselines." (Results)
- "Besides, the performance gap on Level 3 tasks, where PreFlect outperforms baselines by 14.29% on average, suggests that prospective reflection excels at high-complexity reasoning where error propagation is most severe." (Results)
- "While the baseline Smolagents costs $46.31, our method reaches a highest score of 58.18% with only a marginal 17.64% cost increase ($54.48)." (Results)

## arXiv:2610.17953 - Agent-Reflex: Teaching Language Agents to Act Reflectively (2026-10)
https://arxiv.org/abs/2610.17953
- "Built on Qwen3-8B, Agent-Reflex reaches 58.6 overall on five long-horizon tool-use benchmarks and 29.1 on AgentNoiseBench, surpassing strong environment-scaling and reflection baselines." (Abstract)
- "Pooled over both sides, Agent-Reflex is derailed on 28.5% of rollouts against 44.8% for EnvScaler-8B and 56.1% for the backbone." (Results)
- "The skill library alone is insufficient: with the library retained..." (Ablation)

## arXiv:2509.18847 - Failure makes the agent stronger: Enhancing Accuracy through Structured Reflection for Reliable Tool Interactions (2025-09)
https://arxiv.org/abs/2509.18847
- "We propose structured reflection, which transforms the 'from error to repair' process into a first-class, controllable, and trainable action." (Abstract)
- "Our post-training consistently boosts repair across all backbones: Llama-3.1-8B-Instruct improves from 0.7/5.1/6.8 to 4.7/20.5/26.4, Qwen2.5-7B-Instruct from 2.4/6.1/8.0 to 9.3/10.3/11.4, and Qwen3-4B-Instruct from 9.6/10.6/10.6 to 14.9/18.5/19.5 (Repair@1/3/5)." (Results)
- "Despite comparable cost, our method achieves the best repair capability, improving Repair@5 from 20.8 (DAPO) / 20.5 (GSPO) to 26.4." (Ablations)

## arXiv:2611.19244 - Agentic On-Policy Distillation Implicitly Reshapes LLMs' ReAct Patterns (2026-11)
https://arxiv.org/abs/2611.19244
- "Meanwhile, we find that ALFWorld-domain OPD makes student's tau2 performance drastically drop from 41.5% to 6.6%." (Abstract)
- "As shown in Table 3, dependency violations occur in 55.8% of ALF student trajectories, compared with 0.50% for Base." (Results)
- "We find that excluding a small fraction of tokens (i.e., with the least 5% RL-induced Delta) in the ALFWorld-domain OPD training can effectively mitigate the catastrophic negative transfer on the tau2 tasks, while maintaining most of the performance gain on ALFWorld tasks." (Results)
