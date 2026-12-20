# Sources - 02 editable plan state

## arXiv:2610.24717 - DiffuPlan: Editable Planning State for Diffusion Language Model Agents (2026-10)
https://arxiv.org/abs/2610.24717
- "We introduce DIFFUPLAN, a diffusion search agent that maintains a single editable planning state and reconstructs only the affected steps when later evidence resolves an entity or changes the search route." (Abstract)
- "More importantly, under identical data and training, editable planning state improves the diffusion agent by 2.44 F1 versus only 0.47 for its AR source model." (Abstract)
- "On LLaDA2.0-mini, editable state improves average F1 from 47.80 to 50.24 (+2.44) and reduces model-generated tokens from 411 to 338 (18%)." (Results)
- "Moreover, the diffusion gain is mechanism-aligned: it is only 0.20 F1 when no edit is requested, but rises to 4.63 F1 with multiple updates and 7.12 F1 when replanning is required." (Results)
- "EPM improves validation EM from 31.64 to 42.19, F1 from 43.46 to 53.12, and format validity from 73.83% to 93.75%." (Results)

## arXiv:2602.02486 - RE-TRAC: REcursive TRAjectory Compression for Deep Search Agents (2026-02)
https://arxiv.org/abs/2602.02486
- "We propose Re-TRAC, an agentic framework that recursively constructs structured state representation at the end of each trajectory and uses them as the prompting context for subsequent trajectories." (Contributions)
- "Our experiments demonstrate that Re-TRAC achieves absolute gains of 15-23% over ReAct on the BrowseComp benchmark when applied with frontier LLMs." (Results)
- "Empirically, on o3 in a training-free setting, Re-TRAC outperforms ReSum and IterResearch on BrowseComp300 (51.9 / 62.7 vs. 69.8), BrowseComp-ZH (59.3 / 60.5 vs. 64.6), and GAIA (70.5 / 73.8 vs. 75.0)." (Results)
- "Notably, Re-TRAC shows a monotonic reduction in tool calls and token usage across rounds, indicating progressively targeted exploration driven by cross-trajectory reflection rather than redundant search." (Abstract)
- "Second, however, applying Re-TRAC at inference on top of Standard SFT yields only a marginal gain (15.7 -> 16.2%), whereas training on Re-TRAC trajectories nearly doubles the score (15.7 -> 30.0%)." (Results)
- "In our early experiments, we find that the model can over-rely on the summary of previous rounds and get stuck in previous search path, failing to explore other branches." (Method)

## arXiv:2610.07625 - Stateless Language Agents: Scaling Long-Horizon Automated Research (2026-10)
https://arxiv.org/abs/2610.07625
- "We introduce Stateless Language Agents (SLAs), built on the principle of stateful search with stateless agents: no agent carries its conversation across invocations; instead, the harness owns the research state (candidate solutions and measured outcomes) and reconstructs a fresh and role-specific context for every invocation." (Abstract)
- "SLA achieves the best final result on every task and reaches the strongest kernel baseline's final performance with over 84% fewer tokens." (Abstract)
- "On the Anthropic kernel task with Codex, SLA needs only 67.9M tokens, compared with 986.3M for SwarmResearch, a 93.1% reduction." (Results)
- "The Advisor consumes 0.24-0.51% of tokens and 1.2-2.3% of model cost, compared with 8.4-10.7% of tokens and 6.1-7.4% of cost for SwarmResearch's Shepherd." (Results)
- "SLA trails the strongest baseline on all four FrontierSWE tasks at one-quarter of the token budget, yet leads on all four at the full budget." (Results)

## arXiv:2512.22087 - Context as a Tool: Context Management for Long-Horizon SWE-Agents (2025-12)
https://arxiv.org/abs/2512.22087
- "CAT formalizes a structured context workspace consisting of stable task semantics, condensed long-term memory, and high-fidelity short-term interactions, and enables agents to proactively compress historical trajectories into actionable summaries at appropriate milestones." (Abstract)
- "Experiments on SWE-BenchVerified demonstrate that SWE-Compressor reaches a 57.6% solved rate and significantly outperforms ReAct-based agents and static compression baselines, while maintaining stable and scalable long-horizon reasoning under a bounded context budget." (Abstract)
- "The key innovation of CAT is to explicitly model context management as a callable tool operation and to place it at the same decision level as environment-interaction tools such as file editing or command execution." (Section 2.2)
