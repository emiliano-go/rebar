# Sources - 01 hierarchical capability decomposition

## arXiv:2511.02424 - ReAcTree: Hierarchical LLM Agent Trees with Control Flow for Long-Horizon Task Planning (2025-11; v2 2026-02)
https://arxiv.org/abs/2511.02424
- "To address this limitation, we propose ReAcTree, a hierarchical task-planning method that decomposes a complex goal into manageable subgoals within a dynamically constructed agent tree. Each subgoal is handled by an LLM agent node capable of reasoning, acting, and further expanding the tree, while control flow nodes coordinate the execution strategies of agent nodes." (Abstract)
- "Notably, on WAH-NL, ReAcTree achieves a 61% goal success rate with Qwen 2.5 72B, nearly doubling ReAct's 31%." (Abstract)
- "Notably, even with a much smaller 7B model, it reaches 37%, showing that ReAcTree maintains strong performance despite reduced model capacity." (Results)
- "The most compelling evidence is that even without memory support, the 72B ReAcTree achieves a GSR of 31.00%, substantially outperforming the 72B ReAct at 13.00%." (Results)
- "At the same 70B model size, ReAcTree+WM requires more decision steps and a longer runtime but achieves a significantly higher GSR (+25%p) than ReAct+WM." (Section 5.5)

## arXiv:2610.11268 - TaReD: Tool-Aware Recursive Decomposition for Long-Horizon Tasks (2026-10)
https://arxiv.org/abs/2610.11268
- "We propose tool-aware recursive decomposition, which organizes tools by functional relationships into a hierarchy of capabilities. During execution, the agent discovers tools on demand and uses the hierarchy to recursively decompose a complex task into a subtask tree whose levels are aligned with the capabilities required at each stage." (Abstract)
- "Method TGC SGC ATVS ReAct 51.3% 26% 66.81 Plan-and-Solve 29.3% 16% 60.60 ADAPT 46.7% 22% 66.01 TaReD (ours) 69.3% 48% 80.28" (Table 1, AppWorld Test-C, TGC = task goal completion, SGC = scenario goal completion, ATVS = average task verification score)
- "TGC SGC ATVS Predictor subset 51.3% 32% 66.52 Full tool injection 52.0% 22% 71.81 Expandable tool subset 58.7% 42% 77.78 Hierarchical tool awareness 69.3% 48% 80.28" (Table 2, tool-awareness ablations)
- "12% of the tasks showed strong evidence of a blocking omission, accounting for 24.3% of the total failed cases." (Section 5)
- "A remaining limitation is the overhead of hierarchical tool discovery: navigating several capability levels can require additional model calls and increase execution time relative to one-shot tool selection." (Limitations)

## arXiv:2610.22195 - HTN-Orchestrate: A Hierarchical Task Network Framework for Multi-Agent Orchestration (2026-10)
https://arxiv.org/abs/2610.22195
- "On five benchmarks spanning web research, scientific reasoning, and research workflows, HTNOrchestrate outperforms ReAct, Agent Team, and DeepSeek Harness using the same base model, achieving 89.73% accuracy on BrowseComp and 73.44% on SUPERChem, exceeding Agent Team by 2.45 and 4.69 percentage points, respectively." (Abstract)
- "On BrowseComp, it achieves 89.73% accuracy, exceeding ReAct by 15.80 percentage points and Agent Team by 2.45 points." (Results)
- "PRL-Bench reinforces this pattern, with a mean rubric score of 46.00 exceeding the next-best result from Gemini 3.1 Pro (44.27) by 1.73 points, while the 10.19-point gain over Agent Team is the largest on any benchmark." (Results)
- "Averaged across all questions, worker concurrency is 2.47 for HTN-Orchestrate and 1.70 for Agent Team; on the 165 shared successes, it remains higher at 2.42 vs 1.82." (Execution analysis)
- "Among the 165 questions both HTN-Orchestrate and Agent Team answer correctly, HTN-Orchestrate finishes faster on 112 (67.9%), with a median per-question completion-time ratio of 0.699 relative to Agent Team." (Execution analysis)
- "Rebuilding also occurs more frequently in this group, at 50.0% compared with 14.7% for questions scored correct." (Execution analysis; "this group" = incorrect questions)

## arXiv:2602.23668 - PseudoAct: Leveraging Pseudocode Synthesis for Flexible Planning and Action Control in Large Language Model Agents (2026-02)
https://arxiv.org/abs/2602.23668
- "PseudoAct synthesizes a structured pseudocode plan that decomposes a task into subtasks and explicitly encodes control flow, including sequencing, conditionals, loops, parallel composition, and combinations of these logic primitives." (Abstract)
- "FEVER Method ReAct DFSDT PseudoAct HotpotQA Accuracy (%) F1 (%) Accuracy (%) 60.78 67.31 88.24 62.63 64.16 83.35 46.40 73.21 82.14" (Table II)
- "Compared to the strongest baseline (DFSDT), our approach improves accuracy by an absolute margin of 20.93% and F1 by 19.19%." (Results)
- "By managing context and data dependencies, it avoids common failure modes such as infinite loops and redundant exploration, and it significantly reduces token consumption compared to reactive baselines that rely on growing action histories." (Contributions)
