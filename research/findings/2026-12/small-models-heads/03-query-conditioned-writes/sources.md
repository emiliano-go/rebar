# Sources for 03-query-conditioned-writes

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2610.36794 | Select-TTT: Query-Conditioned Selective Fast Weight Updates for In-Place Test-Time Training | 2026-10-27 | https://arxiv.org/abs/2610.36794 |
| 2612.25687 | Knowing the Questions before the Exam: Enabling Selective Memory in Linear Attention Layers | 2026-12-16 | https://arxiv.org/abs/2612.25687 |
| 2610.15715 | History Replays Itself: Unleashing Long-Context Capability in Linear Attention (NoteBank) | 2026-10-11 | https://arxiv.org/abs/2610.15715 |
| 2608.04084 | SpecDrop: Parameter-Free Category-Conditioned Routing for Modular Specialization | 2026-09-27 (v2) | https://arxiv.org/abs/2608.04084 |

## Exact quoted numbers

**2610.36794 Select-TTT**
- Sec. 4: "enabling In-Place TTT with the Llama-3.1-8B-Instruct backbone raises the average accuracy only from 33.4% (zero-shot Baseline) to 33.6%"; "on Qwen3-4B it drops the LongMemEval-S average from 27.2 to 25.4, and on Llama-3.1-8B-Instruct from 39.55 to 38.90."
- Results: "on LongMemEval-S it improves over IP-TTT by +3.8 (Llama) and +3.4 (Qwen), and over the Baseline by +4.0 and +1.6 respectively; on LoCoMo it reaches 40.42 (Llama) and 26.19 (Qwen)."
- Method: relevance "is read directly from the model's frozen output head, as the probability mass that a chunk's hidden states assign to the query tokens."

**2612.25687 Selective memory**
- Abstract: "both a recurrent model (RWKV-7 7.2B) and a hybrid model (Qwen3.5 0.8B) recall less when the question appears first. Low-rank adaptation on question-first data reverses this result, enabling selective retention at lengths far beyond fine-tuning and even beyond the pretrained context window."
- Sec. 5: "Recall remains above 0.91 through 64 distractors"; "overall recall is maximized by a Hard-leaning mixture best near rho=0.3"; "Selectivity therefore arises mainly by suppressing distractor writes rather than ..."

**2610.15715 NoteBank**
- Sec. 3.2: addressing scores each note "by the maximum cosine similarity between its address" and the compacted query.

**2608.04084 SpecDrop**
- Sec. 4 (SlimPajama): "Soft SpecDrop achieves 45.38 +/- 0.02 PPL; ours trails matched-SE No-Routing by +0.10 PPL ... within the seed-noise envelope."
- Sec. 4 (SuperNI): "Soft SpecDrop achieves 0.5106 +/- 0.003 ROUGE-L F1, within seed noise".

## Notes on reliability
- Select-TTT is a single-author-prefixed paper with two benchmarks and two backbones; effect sizes (+3.4 to +3.8) are larger than typical seed noise but no multi-seed report is given.
- 2612.25687 is a NeurIPS 2026 workshop paper; the LoRA reversal is the robust part, the rho optimum is a single sweep.
