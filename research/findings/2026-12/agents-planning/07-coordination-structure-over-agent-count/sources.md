# Sources - 07 coordination structure over agent count

## arXiv:2610.16120 - Scaling Multi-Agent Intelligence with Substrate-Centric Coordination (2026-10)
https://arxiv.org/abs/2610.16120
- "For example, with Qwen3.5-9B (Figure 1), at a similar compute of about 20M tokens per example on BrowseComp-Plus, 8 ScaleMAS agents reach 60.0% while 16 DeLM agents reach 26.0%; and on SWE-bench Verified, 4 ScaleMAS agents reach the same 80.0% as 8 ReAct agents with about half the tokens (15.3M against 28.3M)." (Results)
- "Larger groups absorb dropout better (at p = 0.8 on FATE-M, 22.0% with eight agents against 2.0% with one), whereas AOrchestra, which routes every result through a single coordinator, loses more than half of its score already at p = 0.2 because it cannot tolerate the loss of the coordinator." (Section 3.4)
- "Removing the citation weight lowers accuracy at every group size on BrowseComp-Plus and Contradiction Audit x4 without reducing tokens read: at N = 8, 60.0% against 40.8% and 23.1% against 9.7%." (Ablations)
- "Search returns at most k messages, so an agent's read stays bounded at any group size; results are ranked by relevance and by how often they are cited, which we find to be an effective proxy for quality; and messages persist after their producers leave, so the group carries on when individual agents fail." (Introduction)
- "A private substrate, partitioned by author so that each agent reads only its own messages, lowers accuracy on every benchmark, by 8.3 points on BrowseComp-Plus and 8.4 on SWE-bench Verified." (Ablations)

## arXiv:2609.32939 - Theory of Scene: Breaking the Symmetry Trap in Multi-Agent LLM Coordination (2026-09)
https://arxiv.org/abs/2609.32939
- "We show that when such agents act concurrently without communication, they collide on targets they must split and diverge on targets they must take together, a double failure we term the symmetry trap." (Abstract)
- "Against ToM given the same inputs, ToS raises the DivvyBench success rate from 71.1% to 99.6%, the GovSim total gain from 207 to 400, and the Overcooked level-normalized throughput from 1.41 to 1.67." (Abstract)
- "Adding both readings raises GovSim survival only to 39.1 against 85.2 for ToS and lowers DivvyBench Cooperative success below that of Classic ToM alone, the two cases in which every agent must select the same action." (Ablations)
- "An index already recovers most of the success in DivvyBench Competitive (92.7%), and the leader and follower labels carry the same 1 bit yet close the remainder and cut the stuck rate in DivvyBench Mixed from 9.8% to 6.4%, so equal information does not yield equal coordination." (Results)

## arXiv:2610.10263 - When Sub-Agents Work in Parallel: The Promises and Pitfalls of Dynamic Concurrency in Long-Horizon Coding Tasks (2026-10)
https://arxiv.org/abs/2610.10263
- "Interestingly, we find that dynamic concurrency does not consistently improve end-to-end task success rates, e.g., the resolution effects range from an 11.9 percentage point decrease to a 2.3 point increase, while mean token use reaches 1.41 to 3.31 times compared to the sequential mode." (Contributions)
- "For Claude Code, its task pass rate decreases by 24.0 percentage points on SWE-bench Verified but increases by 14.3 percentage points on LoopsBench." (Results)
- "The overall declines for Claude Code (p = 5.08348 x 10^-7) and Kimi Code (p = 0.0132176) are statistically significant, whereas the improvement for Codex (p = 0.229481) is not." (Results)
- "Even Codex, the agent showing a small overall gain in resolved tasks, consumes 24.12 million recorded tokens per solved task under concurrency, compared with 7.69 million under sequential execution." (Results)
- "Shared State and Merge Problems 267 (33.2%) ... Concurrent Writes (213; 26.5%) ... Deliverable Overwrite (120; 14.9%)" (Failure taxonomy, Table 3)

## arXiv:2612.05071 - Are They Really Multi-Agent? Architectures, Claims, and Containers in LangGraph Systems (2026-12)
https://arxiv.org/abs/2612.05071
- "We find that 67.3% of systems are fixed workflows or single-agent applications, while 40.7% of systems making architectural claims overstate their agent multiplicity." (Abstract)
- "Two-thirds of fixed-roster multi-agent systems hide agents beyond the outer graph, and only three systems assign an agent role its own container." (Abstract)
- "Multi-agent and runtime-roster systems run model-generated code seven to eight times as often as workflows (45% and 50% vs 6%; V = .38, bootstrap interval [.31, .47])." (Results)
- "Tool-protocol integration is substantially more prevalent than agent-to-agent protocol integration. 42.0% of systems integrate MCP, against 3.6% for an agent-to-agent protocol." (Results)
- "Of the 145 multi-agent or runtime-roster systems, at most 14 (9.7% [5.8-15.6]) call an agent deployed elsewhere, an upper bound from a code scan that excludes SDK clients." (Results)
