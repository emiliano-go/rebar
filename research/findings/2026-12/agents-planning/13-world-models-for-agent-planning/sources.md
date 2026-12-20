# Sources - 13 world models for agent planning

## arXiv:2609.28416 - Agent-Editing World Model: Rethinking World Modeling for LLM Agents (2026-09)
https://arxiv.org/abs/2609.28416
- "We propose the Agent-Editing World Model (AEWM), which models how reasoning and actions shape future task progress rather than simulating tool responses." (Abstract)
- "AEWM achieves 70.5% macro-F1 on our Action Judge benchmark, exceeding the strongest frontier baseline by 10.6 points." (Abstract)
- "As shown in Figure 3, AEWM achieves the highest macro-F1 among the compared frontier models, reaching 70.5% overall and outperforming the strongest baseline, DeepSeek-V4-Pro (59.9%), by 10.6 percentage points." (Results)
- "Across six benchmarks and three agent backbones, EditAct improves average scores by 3.2-6.7 points over the strongest baseline." (Abstract)
- "Compared with ReAct, EditAct improves the average score by 13.3, 9.6, and 6.6 points, respectively." (Results)
- "Average turns decrease by 30.0% and 16.7% on the first two benchmarks." (Results)
- "Ablations show benefits beyond candidate selection: EditAct surpasses agent resampling and reasoning hints, supporting direct replacement of the current reasoning-action continuation over critique-guided regeneration." (Ablations)

## arXiv:2612.03945 - CALICO: Why Planning Agents Become Overconfident When Composing Heterogeneous World Models (2026-12)
https://arxiv.org/abs/2612.03945
- "However, composing these models through point predictions makes the planner overconfident. Point predictions ignore the residual errors that remain even between accurate models, so search selects exactly the plans whose failure risk is most underestimated." (Abstract)
- "We propose pairwise-calibrated distributional composition (CALICO), which composes error distributions instead of point predictions." (Abstract)
- "By propagating these errors through the frozen experts, it predicts each plan's expected return and failure probability. Thus, its risk estimates include these residual errors, so search no longer favours underestimated plans and regret grows only logarithmically in the number of candidates." (Abstract)
- "Method Regret: Point 0.942, Ensemble 0.808, PETS 0.488, E2E 16k joint 0.858, Ours 0.468." (Table 6)
- "A perfect model of every mechanism used as a point predictor is even more optimistic (mean optimism +0.47 against +0.36 at K=768), because a more accurate point model is also more confidently wrong at the margin it optimises." (Results)

## arXiv:2606.30639 - Self-Evolving World Models for LLM Agent Planning (2026-06; v2 2026-09)
https://arxiv.org/abs/2606.30639
- "We introduce WORLDEVOLVER, a self-evolving world model framework that revises its deployment-time context while keeping the downstream agent and all model parameters frozen." (Abstract)
- "Gains are WORLDEVOLVER w/ Ft beats the no-world-model baseline across all four Gemma-4-26B-A4B cells, averaging +2.24 Success Rate points on ALFWorld and +3.33 on ScienceWorld over the no-foresight variant." (Results)
- "Resetting memory substantially reduces next-observation prediction accuracy but changes best-of-5 planning success by only 0.5 to 1.1 points." (Results)
- "Episodic retrieval is the dominant factor: increasing kME from 1 to 5 improves Exact Match by 16.8/23.5 points on ALFWorld and ScienceWorld for Gemma-4-26B-A4B." (Results)
- "Figure 6 makes these mixed results explicit: the confidence intervals overlap with their no-world-model counterparts in all four settings." (Conclusion)

## arXiv:2611.10392 - Tiresias: A Benchmark and Agent for Language-Guided Planning with World Models (2026-09; v2 2026-11)
https://arxiv.org/abs/2611.10392
- "The agent, Tiresias-Agent, plans via selective imagination: a language-conditioned diffusion policy proposes candidate trajectories, a trajectory ranker shortlists them, a video-pretrained world model imagines the visual consequences of the shortlist, and a visual ranker scores these rollouts; trajectory and visual scores jointly select the final plan." (Abstract)
- "On Tiresias-Bench, Tiresias-Agent attains overall scores of 63 and 51 on the seen and unseen validation splits, improving over the strongest baseline by 9 points on each." (Abstract)
- "The default 128 -> 8 -> 1 pipeline achieves an SR of 0.60 with a latency of 36 s. Reducing the shortlist to two candidates lowers latency to 9 s, with an SR of 0.55, illustrating the trade-off between planning performance and imagination cost." (Results)
- "Both learned rankers outperform the consensus heuristics, while score fusion raises SR from 0.30 for the Tr-Ranker and 0.28 for the V-Ranker to 0.39, demonstrating their complementary value." (Results)
- "Adding a scene-aware direct scorer that skips imagination yields only 0.31 SR, suggesting that the gain stems from imagined outcomes rather than scene access alone." (Results)
