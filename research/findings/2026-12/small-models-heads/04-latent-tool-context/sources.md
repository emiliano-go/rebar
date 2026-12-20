# Sources for 04-latent-tool-context

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2612.00790 | Latent Tools and Latent Context: Grounding Generation in Deterministic Sources | 2026-12-01 | https://arxiv.org/abs/2612.00790 |
| 2610.37680 | Artifact Distillation: Training-Free Transfer from Frontier to Small Language Models | 2026-10-12 | https://arxiv.org/abs/2610.37680 |
| 2608.02560 | Structured Memory for Edge Language Models ... O(1) SSM State Injection (PRECOG) | 2026-08-03 | https://arxiv.org/abs/2608.02560 |

## Exact quoted numbers

**2612.00790 zmem**
- Abstract: "on a private tool table and an engineering handbook the model answers 3/16 and 0/12 correctly without sources, and every wrong answer is fabricated; with source pages mounted it answers 15/16 and 9/12, on par with putting the source text in context, with prompts 10-14 times shorter"; "the model issues search instructions itself in its thinking, it answers 44/48 held-out questions on synthetic memos and 11/13 on the private handbook and tool table."
- Abstract: "a search over 312 MB of sources takes 1.2 ms on average"; "over 8 turns of source-based question answering, prefill per turn drops from 2.7-2.9 s to 0.49 s"; "a page cache hit cuts time to first token from 2.0 s to 0.23 s."
- Abstract: "on Qwen3.5-9B the same training framework raises held-out question answering on synthetic memos from 0/48 to 42/48"; "32 mounted pages score 9/30 when encoded separately and 30/30 when encoded together."
- Sec. 1: "the model writes an instruction on a line of its own in its thinking ... The moment the line is finished (a newline is written), the server executes it; the model receives no returned tokens."

**2610.37680 Artifact Distillation**
- Sec. 4: "Haiku 4.5 outscore unaided Sonnet 4.5 on spatial (0.707 vs. 0.647) at 60% of its cost and reach Sonnet 4.5's level on tablejoin (0.675 vs. 0.698) at 89% of its cost. Pooled raw-bank gains are +0.071 for Haiku 4.5 and +0.070 for Qwen3.5-27B, but only +0.020 for Sonnet 4.5 and +0.026 for Opus 4.5."
- Abstract: "The same raw bank raises Qwen3.5-27B's pooled score from 0.730 to 0.800."
- Sec. 4.1: "to be useful, an artifact must apply across instances and supply a step the student is missing."
- Sec. 4.2: "Haiku 4.5's pooled gain falls from +0.071 to +0.039" after cleaning.

**2608.02560 PRECOG**
- Sec. 1: "The injection is exact: the SSM recurrence is time-translation invariant ... This mechanism is architecturally impossible for Transformer KV-caches, which are position-entangled and grow linearly with context length."

## Notes on reliability
- zmem is one paper with many ablations, on two backbones, with a full Chinese translation appended; the byte-level LD3 results and the Qwen3.5-9B results are reported together. The training-recipe contribution (on-policy preference for trusting pages) is the least isolated part - the authors themselves say the comparisons "are not sufficient to isolate the role of the encoder".
- Artifact Distillation uses Anthropic API models with five runs per cell and paired t statistics; cost figures are list-price.
