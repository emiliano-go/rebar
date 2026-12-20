# Sources - 04 error delivery and verification

## arXiv:2611.11581 - Same Error, Different Recovery: How Delivery Changes LLM Agent Behavior (2026-11)
https://arxiv.org/abs/2611.11581
- "We isolate this delivery problem by varying placement, guidance, retained history and turn structure. Two studies with plans fixed before data collection, across 13 open models from 3B to 70B parameters, compare the next action and subsequent task completion, with exact deterministic reruns." (Abstract)
- "On ToolMaze, it raises success on explicit errors by 14.2 points with 7-8B models and 10.5 points with 32-70B models; Loud/Quiet, 24 multi-turn tasks with visible failures and silent corruption, scored by final-state agreement, shows no measurable gain." (Abstract)
- "In small models (135M-1.7B parameters), a record of the failed call raises the probability of repeating it from 0.06 to 0.54, a runtime-generated description of the failure removes 76% of that effect, and retrying from a clean context that drops the failed attempt repeats the call most often." (Abstract)
- "The largest gains come from avoiding the Llama stopping failure: for Llama-3.3-70B, stopping on unrecoverable errors is 95% with the client's form, 2% with C2 and 100% with C3, so C2 itself breaks a stopping behavior that works without intervention." (Results)

## arXiv:2610.08097 - When Tools Lie: Reliability of Mathematical Agents Under Corrupted Tool Feedback (2026-10)
https://arxiv.org/abs/2610.08097
- "Without verification, corruption causes dramatic accuracy loss, from 100% down to 72.4%." (Abstract)
- "Mandatory reflection fully recovers this performance to 100%." (Abstract)
- "Optional verification improves accuracy only when models actively invoke it." (Abstract)
- "Mandatory policies enforce verification while optional policies depend on the model's own choice to invoke it." (Introduction)
- "A supporting recovery experiment shows that full problem restart succeeds in 100% of cases after explicit detection." (Abstract)

## arXiv:2611.20711 - AgentFaultBench: State-Verified Evaluation of Tool-Fault Recovery (2026-11)
https://arxiv.org/abs/2611.20711
- "In the primary comparison of 1,944 planned runs, advice changes success by -8.33, 0.00 and +1.06 percentage points relative to a neutral reminder; missing outcomes leave the latter two comparisons inconclusive." (Abstract)
- "In a separate 624-run study on six related tasks not previously used by that policy, the guided condition records 161 correct final states and one unknown outcome in 192 planned runs, versus 142/192 with neutral feedback. The gain lies between +9.90 and +10.42 pp when missing outcomes are included." (Abstract)
- "For GPT-4o mini, advice also reduces state completion: G-N has 0 wins, 20 losses and 196 ties (-9.26 pp), compared with -8.33 pp for full success." (Results)
- "Recovery versus safety has 108 known matched pairs: 25 recovery-only wins, two safety-only wins and 81 ties, a 21.30 percentage-point difference." (Results)

## arXiv:2612.12854 - ProSPECT: Progress-State Consistency for Task Progress Tracking and Error Propagation Control in LLM Agents (2026-12)
https://arxiv.org/abs/2612.12854
- "We introduce Task Progress Tracking, which evaluates whether an agent action establishes new task-relevant facts supported by environmental evidence while satisfying task constraints and preserving previously established progress." (Abstract)
- "ProSPECT maintains an external progress state independent of the actor and performs prospective and retrospective consistency verification before and after action execution." (Abstract)
- "Using the same actor, tasks, and budget, ProSPECT improves over the Progress-Score Verifier by 7.20 percentage points on WebShop SR, 2.87 on overall tau2-bench Pass1, and 2.97 and 0.96 on AppWorld Normal and Challenge TGC, respectively." (Results)
- "On WebShop, rule screening flags 86.5% of inconsistent actions." (Results)
