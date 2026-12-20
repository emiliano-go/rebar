# Sources - 05 tool memory as a soft prior

## arXiv:2610.21571 - Rethinking the Role of Tool Graph Memory in Multi-Turn Tool Use (2026-10-15)
https://arxiv.org/abs/2610.21571
- "We evaluate tool graph memory on nine models and two benchmarks, finding that it seldom improves significantly over baselines, and that its gains, where present, cost over twice the LLM calls." (Abstract)
- "The memory's guidance is often incorrect, and random or no guidance retains most of the gain, implying that the benefit stems from extra computation rather than the memory itself." (Abstract)
- "Storing the same experience instead as textual insights outperforms tool graph memory with almost no extra LLM calls." (Abstract)
- "ToolNet underperforms Base in most cases, including all nine models on BFCL-v4, with a statistically significant gap in 12 (p < 0.05; Table 6)." (Section 3)
- "H-EPM on average uses 2.72x as many LLM calls and 2.21x as many tokens as Base on ToolSandbox, with a similar increase in LLM calls on BFCL-v4." (Section 3.1)
- "Figure 2a shows that H-EPM provides a correct tool suggestion in only 30% of these turns, meaning its recommendations are often misleading." (Section 3.1)
- BFCL-v4 multi-turn subset: "800 tasks over eight APIs in four categories: base, missing function, missing parameter, and long context." (Appendix)

## arXiv:2611.20569 - ToolGraph as a Q-Function for Test-Time Scaling of Tool-Use Agents (2026-11-16)
https://arxiv.org/abs/2611.20569
- "The LLM estimator improves on personalized-PageRank ranking of the identical graph in all six benchmark-backbone settings, by 8.3 points on average, while the two purely structural estimators fall below it, because a value defined over tool types cannot separate a correct tool called with a wrong argument." (Abstract)
- "Flat retrieval to TG-PPR then holds the interface, embedding, and k fixed and changes only whether dependency structure informs the ranking: it helps in five of six settings (+1.0/+2.5/-2.6, +3.0/+4.5/+2.0; Mean 60.9 -> 62.7) ... TG-PPR staying 0.9 points below Native on the Mean." (Section 4)
- Benchmarks: ToolComp (214 tasks) and tau2-Bench (100 tasks: airline 20, retail 40, telecom 40). (Section 4)

## arXiv:2609.11060 - Grounding Agent Memory: Environment-Probing Curation for Enterprise Agents (2026-09-10)
https://arxiv.org/abs/2609.11060
- "On CLBench, probing raises pass rate from 39% to 73% and pass-discounted reward from 8.60 to 22.60 while reducing queries from 8.8 to 4.7 per question and task-agent cost from $3.38 to $1.68." (Abstract)
- "Across six APEX worlds, all 18 memory-versus-baseline mean reward comparisons are positive and task-agent tool calls fall by 16-75%; probing gives the best task-agent reward gain per dollar in five worlds." (Abstract)
- Architecture: an asynchronous curator agent with CRUD memory tools; the task agent gets a least-privilege read-only subset of environment tools. (Figure 1)
