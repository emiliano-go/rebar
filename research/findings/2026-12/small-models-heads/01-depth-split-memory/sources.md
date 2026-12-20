# Sources for 01-depth-split-memory

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2611.04327 | Anchor: Augmented Cross-Layer Recurrent State for Long-Context Retrieval in Test-Time Training | 2026-11-03 | https://arxiv.org/abs/2611.04327 |
| 2608.02560 | Structured Memory for Edge Language Models: Persistent Context and Corpus Retrieval via O(1) SSM State Injection (PRECOG) | 2026-08-03 | https://arxiv.org/abs/2608.02560 |
| 2612.18111 | Gordian: Cutting the Knot to Upcycle Transformers into Position-Free Long-Context Hybrids | 2026-12-11 | https://arxiv.org/abs/2612.18111 |
| 2612.28238 | A Fusion of Minds: Multi-Teacher On-Policy Distillation across Dynamic Depth | 2026-12-18 | https://arxiv.org/abs/2612.28238 |
| 2612.28608 | How Hybrid Language Models Use Attention and Recurrent State for In-Context Memory | 2026-12-17 | https://arxiv.org/abs/2612.28608 |

## Exact quoted numbers

**2611.04327 Anchor**
- Abstract: "2.3-3.1x higher recall and 6.7-8.9 points higher MMLU accuracy than LoLCATs with a 10x smaller recurrent state, retains 91-95% of the teacher's MMLU accuracy, and cuts end-to-end latency by up to 4.3x relative to softmax attention."
- Fig. 1 caption: "the anchor layers (l in {0, 1, 28, ..., 31}) are strongly aligned with one another (mean CKA 0.92), whereas the interior layers are not (0.49)."
- Table 1: Non-unified state PPL 10.19 / 201.3 MB; -Anchor TTT 487.56 / 163.6 MB; -Interior TTT 10.01 / 37.7 MB.
- Table 2: Anchor state 12.6 MB, 7.25 k tok/s; Anchor-F 201.0 MB, 3.41 k tok/s; Baseline LAMBADA 75.28, Anchor 72.27.

**2608.02560 PRECOG**
- Table 6 (App. G.1): all_24 F1 73.4 / EM 58.0 / 192 KB; bottom_12 72.5 / 57.0 / 96 KB; top_12 65.0 / 47.0 / 96 KB; top_6 58.0 / 38.0 / 48 KB; none 35.0 / 22.0 / 0 KB.
- App. G.1: "bottom_12 preserves 99% of full-layer F1 (72.5 vs. 73.4) at half the storage. Position dominates density: bottom_12 outperforms alternate (72.5 vs. 70.0) despite the same layer count, indicating the lower SSM layers act as context aggregators while upper layers perform query-conditioned reasoning."

**2612.18111 Gordian**
- Abstract: "our NoLo models stay within 3 points of their RoPE twins inside the trained window in 22 of 24 cells and match or beat them at 256k, four times the trained length, while decoding 3x faster than the dense base with 3% of its KV cache."
- Sec. 3 item 3: "CARVE ... scores whole layouts by a teacher-forced retrieval objective and removes attention layers by backward elimination, with no spacing prior"; Sec. 1: "as in pretrained hybrids, keeps early layers linear."

**2612.28238 Depth-MOPD**
- Sec. 1: "closes roughly 90% of the base-to-specialist gap ... improving overall capability recovery by 8.2 to 14.5 percentage points over domain-routed MOPD"; "dynamic depth selection improves overall recovery by 4.60 percentage points over full-depth supervision while reducing training compute by 39.7%."
- Contributions: "In the 1.5B and 7B models, interior divergence reaches up to 2.3x the output-layer KL. In the 3B model, interior peaks range from 6.3x to 9.1x the output-layer KL."

**2612.28608 Hybrid-LM memory study**
- Abstract: "this effect falls below 0.5 after two softmax layers and to 0.05-0.15 with eight"; "attention supports exact copying (facts and formatting), while the recurrent components steer global generation behavior such as language and style."
- Conclusion: "eight softmax layers cut the recurrent state's effect on factual recall to 0.05-0.15 of the pure linear-attention model's level, even while the answer stays linearly decodable from summed linear-attention outputs".

## Notes on reliability
- Anchor, PRECOG and Gordian use models 1.2B-8B, far above Rebar's 3.08M. The *direction* (bottom aggregators, boundary writes, late reasoning) is consistent; the exact layer indices are not transferable without measurement.
