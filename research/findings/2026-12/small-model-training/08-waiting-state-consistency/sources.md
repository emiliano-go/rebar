# Sources for 08-waiting-state-consistency

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2612.15632 | When Do Two Hops Suffice? Learning Reusable Composition in Looped Transformers | 2026-12-09 | https://arxiv.org/abs/2612.15632 |
| 2612.19736 | Light the Corners: Slot-Memories Control Information Highways over Loops | 2026-12-12 | https://arxiv.org/abs/2612.19736 |

## Exact quoted numbers

**2612.15632**
- Abstract: "under shallow (<=2-hop) supervision they collapse immediately past the training horizon."
- Results: "With answer labels of depth at most two, our full-causal loop with Denoising Wait-CS achieves 100.00% accuracy through depth 1024 and 99.92% at depth 2048 (1024 times the maximum labeled depth)". Clean Wait-CS reaches 100% at depths 128-1024 and 99% at 2048.
- Results: at depth 2048, Gemini 3.8 Flash scores 25% and Claude Opus 5.5 scores 5% (mostly safety refusals).
- Abstract: "deep composition turns on once waiting drift and write error fall below this threshold and saturates inside a locally contractive basin".

**2612.19736**
- Abstract: "plain loops lack explicit control over what information to retain or update across iterations, leading to residual-state explosion."
- Abstract: "evaluate it on 2D and 3D control tasks (+1.5%-4.3% SR)".
- Abstract: "remains stable as the planning horizon increases (5-20) or the visual conditions shift".

## Notes on reliability
2612.15632 is a 25.6M-parameter-scale study (per its compute description) on synthetic composition tasks; it is the closest scale to Rebar in this scan and the strongest evidence for the mechanism. 2612.19736's LLM experiments freeze a 1.7B/4B backbone and train adapters, so its gains are not from-scratch loop training.
