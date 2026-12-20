# Sources - 08 scoped, gated test-time adaptation

## arXiv:2610.00722 - JEPA-TTT: Persistent Test-Time Training of Latent World Models for Planning under Dynamics Shifts (2026-10)
https://arxiv.org/abs/2610.00722
- "We present JEPA-TTT, which adapts the latent dynamics predictor of a pretrained action-conditioned Joint-Embedding Predictive Architecture world model throughout test time. Self-supervised updates accumulate across episodes, while the visual encoder and reward head remain fixed." (Abstract)
- "Across eight dynamics shifts in four continuous-control environments, JEPA-TTT improves planning on every shift. Over 500 test-time episodes, it improves the best held-out planning score by 153% over the frozen JEPA world model. After adaptation, autoregressive latent prediction error is 83% lower on average." (Abstract)
- "It achieves a mean normalized held-out planning-score AUC of 0.571, compared with 0.267 for the frozen JEPA world model, and raises mean best held-out score from 0.267 to 0.678." (Results)
- "Across the same real observations, updating the encoder increases the frozen reward head's MSE from 0.00045 to 0.01462, whereas predictor-only updates preserve its estimates." (Ablations)

## arXiv:2610.12002 - Agentic-TTT: Training test-time policy for test-time training (2026-10)
https://arxiv.org/abs/2610.12002
- "Agentic-TTT turns TTT procedures into callable tools, treats accumulated skills as an evolving deployment environment, and trains its policy using the observed utility gains from its decisions." (Abstract)
- "Table 1 shows that Agentic-TTT increases overall utility from 0.256 to 0.510, with positive gains in all eight domains." (Results)
- "Prompting and embedding-based routing provide smaller overall gains, reaching 0.271 and 0.347, respectively." (Results)
- "Within our training pipeline, guidance distillation raises utility to 0.375, and outcome-driven RL further improves it to 0.510." (Results)
- "As lambda_comp increases from 0 to 0.4, the mean direct-answer rate rises monotonically from 11.8% to 39.8%, while normalized adaptation compute decreases from 1375.5 to 886.9, a reduction of 35.5%." (Results)

## arXiv:2609.35738 - Harness Learning Enables Generalizable Test-Time Adaptation (2026-09)
https://arxiv.org/abs/2609.35738
- "We introduce harness learning, which trains a proposer model to revise a solver's harness using execution feedback. We formulate this process as meta-learning over executable programs, with harness revisions playing the role of weight updates in gradient-based adaptation." (Abstract)
- "At test time, the proposer uses feedback from successive executions on a new task to refine the harness, without performing any parameter-space update." (Abstract)
- "On 21 unseen Reasoning Gym families, SFT followed by RL raises mean single-step revision scores from 0.32 with the base proposer to 0.62, with the trained 4B proposer outperforming its 35B teacher on average." (Results)
- "On MuSiQue, Single-step RL averages 0.15 exact match for independent revisions, only marginally above the seed (Table 23), versus 0.27 after ten revision rounds." (Results)

## arXiv:2609.35109 - Using Context Is Not Enough: Test-Time Training for Personalized Reward Modeling (2026-09)
https://arxiv.org/abs/2609.35109
- "We propose Preference-Aligned Test-Time Training (P-TTT), which explicitly encodes these relations into user-specific fast weights for personalized reward prediction." (Abstract)
- "Extensive experiments demonstrate that P-TTT consistently outperforms state-of-the-art baselines by up to 5.85 percentage points in accuracy." (Results)
- "As shown in Table 1, P-TTT achieves the highest mean accuracy across all three datasets with both backbones, outperforming the strongest baseline in each setting by an average of 3.94 percentage points." (Results)
- "Without SLUA, accuracy drops substantially (e.g. 64.00% to 50.24% on UF-P-4), supporting the importance of matching adaptation granularity to response-level preference feedback." (Ablations)
- "Without PAO, accuracy falls to near-BTL levels across all datasets (e.g. 75.40% to 50.12% on UF-P-2), suggesting that updates under a misaligned objective fail to encode useful user-specific preference information into the fast weights." (Ablations)
