# Sources for 14-representation-geometry

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2608.10251 | Off-Axis, On Purpose: Where a Transformer Computes Concepts and Why it Does So | 2026-08-10 | https://arxiv.org/abs/2608.10251 |
| 2612.13667 | Are Correct Causal Answers Decodable Even When Model Behavior Is Weak? | 2026-12-08 | https://arxiv.org/abs/2612.13667 |
| 2612.15402 | MAPP: Cross-Lingual Transfer through Representation Alignment with Performance-Gap Probing | 2026-12-09 | https://arxiv.org/abs/2612.15402 |

## Exact quoted numbers

**2608.10251**
- Abstract: "attention between 75 and 96 degrees off it at every depth".
- Abstract: "Moving attention's values onto the read-out is 64-84x more damaging than a matched random rotation".
- Abstract: "one rotation, fitted to the token stream and never to the concepts, carries the whole concept constellation from layer to layer at R^2=0.93".
- Abstract: early-exit-style pressing "matches the baseline on perplexity, LAMBADA and BLiMP while cutting the concept-phase workspace from about twenty-five effective dimensions to fourteen".
- Abstract: loss-prescribed geometry collapses in 6 of 8 seeds; a fixed rotation at the phase boundary lands in 7 of 8 seeds.

**2612.13667**
- Abstract: "hypothesis-end balanced accuracy is 91.2% for Llama-3.1-8B-Instruct and 88.3% for Qwen2.5-7B-Instruct. Both results exceed the performance of the models' behavioral answers."
- Abstract: "Llama itself predicts No for every test item (50.0% balanced accuracy) ... Qwen ... near chance (53%, 95% interval 50.6-55.4%)."
- Results: TF-IDF control 74.9%; probe exceeds it by 16.3 points (Llama) and 13.4 (Qwen); probe exceeds behavior by 41.2 and 35.3 points.
- Results: premise-end probes 55.1% (Llama) and 55.2% (Qwen).

**2612.15402**
- Abstract: "steering along the full representation difference not only erodes output-language identity, but also yields smaller performance gains compared to steering along the estimated performance component".
- Results: probe score vs MASSIVE F1 gap r=0.52, against r=-0.07 for the mean-shifted L2 distance baseline.
- Introduction: MGSM example, Qwen3-30B-A3B 96.3% English vs 41.2% Swahili.

## Notes on reliability
2608.10251 is at GPT-2-small scale with 9 seeds - the most Rebar-like in scale - but on a tokenizer. 2612.13667 is a short workshop-style study on two 7-8B models. 2612.15402 is a single method paper on three tasks. The probe-behavior dissociation is replicated across all three in different forms.
