# Sources for 02-exact-retrieval-store

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2610.15715 | History Replays Itself: Unleashing Long-Context Capability in Linear Attention (NoteBank) | 2026-10-11 | https://arxiv.org/abs/2610.15715 |
| 2612.28608 | How Hybrid Language Models Use Attention and Recurrent State for In-Context Memory | 2026-12-17 | https://arxiv.org/abs/2612.28608 |
| 2611.04327 | Anchor: Augmented Cross-Layer Recurrent State for Long-Context Retrieval in Test-Time Training | 2026-11-03 | https://arxiv.org/abs/2611.04327 |
| 2608.02560 | Structured Memory for Edge Language Models ... via O(1) SSM State Injection (PRECOG) | 2026-08-03 | https://arxiv.org/abs/2608.02560 |
| 2612.04321 | Unwrite: Deleting Records from Linear Attention Memory without Replay | 2026-12-02 | https://arxiv.org/abs/2612.04321 |

## Exact quoted numbers

**2610.15715 NoteBank**
- Abstract: "At one million tokens, it raises Gated DeltaNet's mean accuracy across six RULER retrieval tasks from 1.7% to 70.3%, with no observed significant retrieval degradation from 4K to 1M tokens. This recovery adds <=0.025% to analytical FLOPs, with persistent context storage approximately 1/2,600 that of a Transformer's full MHA KV cache at matched width, depth, and precision."
- Table 1 (LongBench-v1 overall, 1.3B): GDN Plain 15.49 / JRT 15.67 / NB-TF 16.07 / NB-LoRA 23.03; Mamba-2 6.79 / 5.12 / 13.43 / 17.10; Transformer Plain 16.05.
- App. D.2: replay budget R 1->4 at 1M: GDN 59.5% -> 75.2%, Mamba-2 37.1% -> 40.8%.

**2612.28608 Hybrid-LM memory study**
- Abstract: "this effect falls below 0.5 after two softmax layers and to 0.05-0.15 with eight."
- Sec. 4: "eight softmax layers remove 85-95% of the recurrent state's effect on recall."

**2611.04327 Anchor**
- Table 1 and Sec. 3.1: "- Interior TTT: 10.01 PPL, 37.7 MB" vs "Non-unified state: 10.19 PPL, 201.3 MB".

**2608.02560 PRECOG**
- Sec. 1: "The injection is exact: the SSM recurrence is time-translation invariant ... We prove this formally as Theorem 1".
- Table 3 (SQuAD v1.1, 1000 q): in-context RAG EM 58.2 / F1 73.6; PRECOG top-1 58.0 / 73.4; top-3 56.4 / 71.8.

**2612.04321 Unwrite**
- Abstract: "a deletion takes about 1.4 ms and is up to 739x faster than checkpoint replay on Gated DeltaNet 1.3B."

## Notes on reliability
- NoteBank is training-free for the main RULER claim (strong), but its LongBench read-stage numbers use LoRA trained on <9.3M tokens; those are small-data adaptations, not full fine-tunes.
- The 2612.28608 result is on 1.3B research hybrids with single training runs per configuration; the direction is robust across five architectures.
