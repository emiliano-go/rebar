# Sources for 12-ttt-consolidation

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2611.02104 | Consolidating Reasoning with Test-Time Training | 2026-11-01 | https://arxiv.org/abs/2611.02104 |
| 2610.36794 | Select-TTT: Query-Conditioned Selective Fast Weight Updates for In-Place Test-Time Training | 2026-10-27 | https://arxiv.org/abs/2610.36794 |
| 2610.19210 | Titan-Llama: Retrofitting Pre-trained LLMs with External Neural Memory Modules | 2026-10-13 | https://arxiv.org/abs/2610.19210 |
| 2610.15715 | History Replays Itself: Unleashing Long-Context Capability in Linear Attention (NoteBank) | 2026-10-11 | https://arxiv.org/abs/2610.15715 |

## Exact quoted numbers

**2611.02104 TTT-Consolidate**
- Abstract: "TTT-Consolidate outperforms the best aggregation baselines by up to 20 percentage points, even under matched compute and runtime settings, with the gap widening at larger model scales"; "it recovers from unsuccessful individual trajectories more robustly, an ability that improves as the number of available (even incorrect) trajectories increases"; corpus "OpenParallelThinking ... 12,810 math problems paired with a mixture of trajectories from six LLMs."

**2610.36794 Select-TTT**
- Results: "on LongMemEval-S it improves over IP-TTT by +3.8 (Llama) and +3.4 (Qwen) ... on LoCoMo it reaches 40.42 (Llama) and 26.19 (Qwen)."

**2610.19210 Titan-Llama**
- Abstract: "On Llama-3.2-1B-Instruct, Titan-Llama raises accuracy over segmented attention windows from 23.87% to 40.51% on QuALITY and from 14.50% to 40.75% on LongHealth. Inference benchmarks show more than 20% faster prefill, 37% faster decode at medium context lengths, and 24% lower steady-state decode memory usage."

**2610.15715 NoteBank**
- Table 1: GDN NB-TF 16.07 vs NB-LoRA 23.03 overall on LongBench-v1.

## Notes on reliability
- TTT-Consolidate's +20 pp is against aggregation baselines on math benchmarks; it is a strong but single-paper result.
- Titan-Llama compares against segmented attention windows rather than a full-attention baseline at equal compute; the gains are real but the baseline is weak.
- NoteBank's NB-LoRA uses <9.3M tokens - tiny, so the adaptation gain is cheap and believable.
