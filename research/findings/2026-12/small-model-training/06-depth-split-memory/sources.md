# Sources for 06-depth-split-memory

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2611.06084 | Shallow Encoding Emits Deep Memories | 2026-11-04 | https://arxiv.org/abs/2611.06084 |
| 2612.23920 | Compute, Commit, Retrieve: How Recurrent Computation Reaches Attention Memory in Hybrid Language Models | 2026-12-15 | https://arxiv.org/abs/2612.23920 |
| 2608.10251 | Off-Axis, On Purpose: Where a Transformer Computes Concepts and Why it Does So | 2026-08-10 | https://arxiv.org/abs/2608.10251 |
| 2612.19736 | Light the Corners: Slot-Memories Control Information Highways over Loops | 2026-12-12 | https://arxiv.org/abs/2612.19736 |

## Exact quoted numbers

**2611.06084**
- Abstract: "all prompt tokens but the last run as few as 63% of the layers."
- Results: anchor layer at 63-89% of depth; KL below 0.1 nats per token; state 2.0-3.9x smaller; 63/66 checkpoint-exam cells within two standard errors; 1.2-1.4x per-GPU throughput.
- Results: "Pooled over heads, the sink holds 69-99.7% of the state energy on all five models." "In the median Gated DeltaNet head of Qwen3.8-Flash-Next, one direction holds 85% of the state's energy."
- Results: recurrent states of one request on Qwen3.8-Flash-Next are 113.2 MB, as much as the attention cache of about 4.5K tokens.

**2612.23920**
- Abstract: "Keeping only KV* preserves 70-93% of the prefill shift in answer margin, whereas keeping only S* flips no answer."
- Results: keys alone recover none (-0.14 to 0.02 logits), value vectors in the deepest four attention layers recover most.

**2608.10251**
- Abstract: "attention between 75 and 96 degrees off it at every depth"; "Moving attention's values onto the read-out is 64-84x more damaging than a matched random rotation".
- Abstract: "first becoming the top decoded token at layer 9 of 12 on average".
- Abstract: pressing every layer onto the read-out "matches the baseline on perplexity, LAMBADA and BLiMP while cutting the concept-phase workspace from about twenty-five effective dimensions to fourteen".
- Abstract: "one rotation, fitted to the token stream and never to the concepts, carries the whole concept constellation from layer to layer at R^2=0.93".

**2612.19736**
- Abstract: "plain loops lack explicit control ... leading to residual-state explosion".
- Results: +1.5%-4.3% success rate in the world model; stable as planning horizon increases (5-20) and under visual shifts.

## Notes on reliability
2611.06084 is an inference-efficiency study on production checkpoints: its claims are about trained hybrids and are proven for specific state updates. 2608.10251 studies GPT-2-small-class models (12 layers) - the closest scale to Rebar in this batch - but with a tokenizer and 9 seeds. 2612.19736's LLM experiments freeze a 1.7B/4B backbone and train adapters, which is not the same as training a looped model from scratch.
