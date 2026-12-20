# Sources - 03 retrieve-vs-think boundary

## arXiv:2602.07213 - Adaptive Retrieval helps Reasoning in LLMs -- but mostly if it's not used (2026-02)
https://arxiv.org/abs/2602.07213
- "Although our experiments show that static retrieval is inferior to CoT, the adaptive retrieval shows interesting behavior: While traces including retrieved results show slightly worse performance compared to CoT, traces that do not include retrieval actually perform better compared to CoT." (Abstract)
- "Adaptive Retrieval-CoT consistently achieves the highest accuracy, exceeding the CoT baseline by 1.1 percentage points(pp.) on GSM8K and by 6.4pp. on the more challenging MATH-500 dataset." (Results)
- "Dataset LLM CoT Baseline Static Retrieval-CoT Adaptive Retrieval-CoT GSM8K 43.7% 82.1% 75.8% 83.2% MATH-500 29.8% 44.2% 42.4% 50.6%" (Figure 2)
- "The retrieval rate increases steadily with difficulty, from 14.0% on Level 1 problems to 60.4% on Level 5 problems." (Section 3.2)
- "When the baseline CoT was already correct, retrieval rarely improved performance - helping in 57 cases (5.3%) and hurting in 16 (1.5%) - and when CoT was wrong, retrieval corrected only 6 cases (2.5%)." (Section 3.2)
- "In cases where the agent did not invoke a search, its accuracy was 84.2% on GSM8K and 63.7% on MATH-500 - outperforming the standard CoT baseline by +2.1pp and a massive +19.5pp, respectively." (Section 3.2)

## arXiv:2607.07380 - Interpretable Uncertainty for Adaptive Retrieval and Reasoning in Question Answering (2026-07)
https://arxiv.org/abs/2607.07380
- "We distinguish between knowledge insufficiency and knowledge ambiguity or conflict, and efficiently estimate these from hidden states in a single forward pass. These signals guide system behaviour: RAG is triggered when knowledge is insufficient, while additional reasoning is applied when ambiguity or conflict is high." (Abstract)
- "Results show that our framework significantly outperforms (according to McNemar's test) both the LLM-only baseline (+5.9% for SE, +4.7% for WEPR) and the always-on RAG baseline (+3.3% for SE, +2.1% for WEPR)." (Results)

## arXiv:2612.20834 - Retrieval-Optimal is not Knowledge-Optimal: Disentangled Agentic Search with Confidence Shaping (2026-12)
https://arxiv.org/abs/2612.20834
- "A knowledge-optimal trajectory, whose subqueries follow a logically sound decomposition plan, may fail to retrieve the evidence needed to answer the question. In contrast, a retrieval-optimal trajectory may rely on seemingly tangential subqueries to obtain the necessary evidence." (Abstract)
- "We propose Disc, a disentangled agentic retrieval framework that separates retrieval planning from knowledge-conditioned reasoning through two complementary policies. The retrieval policy adapts to retriever interaction patterns, while the knowledge policy determines whether the accumulated evidence is sufficient to answer the question." (Abstract)
- "Moreover, the critic learned by the knowledge policy serves as a knowledge-state estimator, enabling more reliable refusal decisions." (Abstract)
- "Across four multi-hop question-answering benchmarks, Disc outperforms recent agentic retrieval systems." (Abstract)

## arXiv:2609.36505 - BRIDGE: Bilevel Retrieval-Credit-Aware Agentic Reinforcement Learning (2026-09)
https://arxiv.org/abs/2609.36505
- "However, most agentic RL methods optimize only LLM-generated tokens and treat retrieved evidence as environment observations. This creates an information-credit gap: failures caused by missing or misleading evidence are attributed to the LLM policy rather than to the retriever, which motivates training the LLM and the retriever jointly." (Abstract)
- "In this paper, we show that retrieval and LLM policy learning are order-sensitive: adapting the retriever before optimizing the policy yields a larger reward gain than the reverse order." (Abstract)
- "Across seven open-domain QA benchmarks, BRIDGE achieves the highest average accuracy with both 3B and 7B backbones, improving the multi-hop average over the strongest baseline by 9.6 and 3.4 EM points, respectively." (Abstract)
- "With the same backbone and rollout group size, BRIDGE attains 31.3 multi-hop and 40.3 overall EM, compared with 23.8 and 35.9 for RAG-then-RL, the strongest internal ablation baseline." (Results)
- "Relative to the two-state first-order estimator, BRIDGE reduces the peak memory of each retriever update by 49.7%, while its gradient estimate stays closely aligned with the two-state estimate." (Results)
