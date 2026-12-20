# Sources - 14 small-model agent competence

## arXiv:2612.25716 - PinPatch: Self-Evolving Agent Procedures that Learn from Failure without Self-Diagnosis (2026-12)
https://arxiv.org/abs/2612.25716
- "We present PINPATCH, in which executable procedures induced from demonstrations do most of the acting and the LLM is consulted only to decide, repair or finish." (Abstract)
- "The results hold across five model families." (Abstract)
- "Table 2 shows that PINPATCH calls the LLM 4.8 times per ScienceWorld episode, compared with 24-54 times for the prompting baselines and about 20 for the fine-tuned models." (Results)
- "Ordering candidate repairs by the LLM's own diagnosis is no better than random, whereas outcome-supervised credit finds a repair in fewer tries." (Abstract)
- "The gate needs 3.57 tries on average to find the first repair, compared with 4.37 for random order, 4.43 for ranking by LCH, and 6.53 for most-recent-step-first." (Results)
- "Reading the hidden state pays off: at a 0.2% false-block rate, the head catches 68% of violations, against 40% for a lookup table of past violations and 20% for TF-IDF on the action text." (Results)

## arXiv:2512.24618 - Youtu-LLM: Unlocking the Native Agentic Potential for Lightweight Large Language Models (2025-12; v2 2026-01)
https://arxiv.org/abs/2512.24618
- "Unlike typical small models that rely on distillation, Youtu-LLM (1.96B) is pre-trained from scratch to systematically cultivate reasoning and planning capabilities." (Abstract)
- "A significant improvement occurs within the first 34B tokens (approximately 20% of the total), indicating that agentic behaviors can be efficiently acquired through agentic mid-training." (Results)
- "Moreover, agentic mid-training yields consistent performance gains across the entire 340B-token training budget, achieving an overall improvement of more than 6%." (Results)
- "The average relative improvement rate of the six agent benchmarks is 14.4%." (Results)
- "Specifically, at k = 1, the AMT-enhanced model achieves a resolve rate of 17.7%, a relative improvement of 42.7% over the 12.4% baseline." (Results)
- "Youtu-LLM 2B w/o AMT / Youtu-LLM 2B: GAIA 31.1 -> 33.9; SWE-Bench-Verified 12.4 -> 17.7; BFCL V3 59.3 -> 58.0; tau2-Bench 12.5 -> 15.0." (Table 14)

## arXiv:2609.22258 - RS-Claw-Evolution: Environment-Feedback-Driven Evolution for Lightweight Remote Sensing Agents in Long-Horizon Tasks (2026-09)
https://arxiv.org/abs/2609.22258
- "Taking Qwen3-4B-Instruct as an example, after SFT, the Accuracy in AP mode increases from 31.8% to 41.5%." (Results)
- "For Qwen3-4B-Instruct, the Accuracy in AP mode reaches 65.9% after RL, an improvement of 24.4 percentage points." (Results)
- "Taking Qwen3-4B RL as an example, its AP Accuracy reaches 65.9%, significantly outperforming the untrained Qwen3-32B (43.8%), and reaching or exceeding the execution level of some large-scale general-purpose models - for instance, surpassing DeepSeek-V3.1 under the Code paradigm (60.8%), and only slightly lower than GPT-5 (71.6%)." (Results)
- "The overall average success rate increased from 23.5% to 69.3%, indicating that instructional information generated using failed execution experiences can effectively narrow the invalid exploration space of the teacher agent." (Results)
- "Although Oracle SFT improves tool matching metrics, its EIR conversely rises to 57.4% and 57.8%, indicating that solely relying on error-free trajectory supervision cannot improve the model's recovery capabilities when facing abnormal states." (Ablations)
- "Masked SFT improves Accuracy to 41.5% and Tool-In-Order to 49.4%, while reducing EIR to 31.6%." (Ablations)

## arXiv:2602.19000 - MagicAgent: Towards Generalized Agent Planning (2026-02)
https://arxiv.org/abs/2602.19000
- "Our MagicAgent-32B and MagicAgent-30B-A3B models achieve the accuracy of 80.3% on Worfbench F1 Chain, 69.9% on Worfbench F1 Graph, 55.9% on NaturalPlan, 57.5% on tau2-Bench, 86.9% on BFCL-v3, and 81.2% on ACEBench." (Results)
- "On the BFCL-v3 benchmark, MagicAgent-32B achieves the highest reported Live Accuracy of 84.1% and Non-Live Accuracy of 89.7%, with an average of 86.9%." (Results)
