# Sources for 07-loops-refine-not-reason

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2612.25599 | Do Loops Count as Reasoning Steps? On the Nature of Recurrence in Pretrained Looped Language Models | 2026-12-15 | https://arxiv.org/abs/2612.25599 |
| 2611.35712 | Looped Transformers: Architecture, Training, and Inference | 2026-11-26 | https://arxiv.org/abs/2611.35712 |
| 2611.06206 | Loop Before You Leap: What Recurrent Depth Can and Cannot Buy in Data-Limited Pretraining | 2026-11-04 | https://arxiv.org/abs/2611.06206 |
| 2612.26865 | Trading Loops for Layers: Distilling Recurrent-Depth Transformers into Feed-Forward Students | 2026-12-16 | https://arxiv.org/abs/2612.26865 |

## Exact quoted numbers

**2612.25599**
- Abstract: "in every model it keeps the top-ranked token and raises its probability for 42% to 68% of generated tokens and replaces it for 3% to 22%."
- Abstract: "Of the math answers that loops correct, at most 16% first pass through an intermediate result."
- Abstract: "extending a chain of thought (CoT) raises reasoning accuracy more than adding loops at matched compute."

**2611.35712**
- Abstract: "benefits of parameter sharing depend on resource constraints and evaluation metrics, while reductions in recurrent computation do not necessarily translate into practical efficiency gains."
- Section on inference depth: "increasing the recurrence count from 8 to 16 and then to 32 iterations improves normalized accuracy on HellaSwag from 58.54% to 64.67% and 65.21%, respectively."

**2611.06206**
- Abstract: "a 12-layer stack repeated four times exceeds a standard 48-layer Transformer by 5.4 BLiMP percentage points at matched inference compute."
- Results: gain over the parameter-matched 12-layer model is much smaller, about one point, and remains uncertain with three seeds.

**2612.26865**
- Abstract: "Trained without labels on the 32-step teacher's outputs alone, a 12-step student matches the teacher at 32 steps."
- Abstract: "A looped control with one shared adapter of the same size matches the students at 4 and 8 steps and falls points behind at 12. The price is weight memory, copies of the block for Ouro and under more parameters for Huginn."
- Abstract: "on generative reasoning the 72-layer student trails the three-loop teacher".

## Notes on reliability
The four papers agree, but they study different things: what loops compute (2612.25599), what is known across the literature (2611.35712), what loops buy under a data budget (2611.06206), and how to remove them (2612.26865). None studies a 3M-parameter byte model.
