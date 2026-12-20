# Sources - 10 small-model competence floor

## arXiv:2612.28037 - How Much Can Small Language Models Learn on the Job? Measuring the Learning Potential of Notes, Retrieval and LoRA for Tool Use (2026-12-17)
https://arxiv.org/abs/2612.28037
- "We build an evaluation protocol and measure the learning potential of six small models (0.8B-1.7B nominal parameters): the most each gains when feedback is perfect." (Abstract)
- "First, learning depends on whether a model can already solve a multi-turn task: three that could not learned almost nothing from notes or examples, but fine-tuning taught them; of the rest, LFM2.5-1.2B learned most reliably and Qwen3.5-0.8B the most." (Abstract)
- "Second, only fine-tuning taught much, and its gains, up to 56 points on unseen practice-like tasks, shrank sharply on the benchmark." (Abstract)
- "A practice ground of 2,400 multi-turn tasks uses the tools, simulators and checker of the Berkeley Function Calling Leaderboard (BFCL), but its tasks were written from the tools' documentation, never from BFCL's questions." (Section 3)

## arXiv:2612.11854 - When the Loop Closes (2026-12-07)
https://arxiv.org/abs/2612.11854
- "The 2B SFT anchor, which completes only 4.3% of evaluation trajectories, reaches 58.7% under multi-turn GRPO (p=4.5x10-129, n=3 seeds), matching a 4B SFT agent at half the parameters." (Abstract)

## arXiv:2612.22025 - Nanbeige4.3-3B: Effective On-Policy Distillation for Strong Compact Agents (2026-12-14)
https://arxiv.org/abs/2612.22025
- "Across 41 benchmarks spanning coding, tool use, professional office work, deep search, and complex reasoning, Nanbeige4.3-3B outperforms all <=4B baselines by a wide margin and takes the overall lead over larger 9B and 15B models." (Abstract)
- "We introduce On-Policy Distillation (OPD) between supervised fine-tuning (SFT) and reinforcement learning (RL). The objective combines dense token-level supervision on student-generated turns with response-level reward weighting." (Abstract)

## arXiv:2609.07370 - Beyond Fluent Generation: A CPU Reliability Benchmark for MCP-Style Tool Calling in Sub-2B Small Language Models for Edge Deployment (2026-09-07)
https://arxiv.org/abs/2609.07370
- "Under this recovered-call criterion, Qwen2.5-1.5B reaches 75% with greedy decoding and 79% with sampling, while Qwen2.5-0.5B reaches 72% and 32%, respectively. Phi-1.5 scores 0% in both conditions, and Pythia and TinyLlama remain at or below 7%." (Results)

## arXiv:2608.23078 - AgentWeave (2026-08-24)
https://arxiv.org/abs/2608.23078
- "On 48 fresh BFCL V4 multiple-function tasks, AgentWeave achieves 6/48 (12.5%) native BFCL successes, whereas all-tools, deterministic random top-8, and semantic top-8 baselines each achieve 0/48 ... uses 61.70% fewer input tokens." (Abstract)

## arXiv:2612.11826 - Orthogonal Scaling in Agentic AI (2026-12-04, working preprint)
https://arxiv.org/abs/2612.11826
- "Scaling Llama-3 by 70x (1B to 70B) raises Python AST accuracy from 75.0% to 96.2%, yet degrades Live Irrelevance abstention from 67.3% to 40.38%." (Abstract)
- "An external output audit of all 2,248 non-passing YPipe cases confirms 0.0% missing-required-parameter fabrication." (Abstract)

## Local artefact - Rebar BFCL official subset provenance
`/home/eclipse/tmp/bench-w04/bfcl-official-w04-base.json`: route {doorman: 581, rules: 59}, action {declared: 260, rules: 380}, fields {extractor: 640}, gate {none: 640}.
