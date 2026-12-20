# 11 - Compression removes the readout before it removes knowledge

**Confidence:** high for the pruning/format dissociation, medium-high for the quantization claims (different models, one paper each)
**Promise for Rebar:** high - at 3M parameters the vocabulary and embeddings are a large share of an 11.8 MiB checkpoint, and the decoder must stay quantizable.

## Claim

When a small model is compressed, the first thing to break is often the output format, not the stored information. After removing mid-depth layers, multiple-choice letter accuracy falls to chance while a linear probe still recovers the answer from the same hidden states at original accuracy; a short format fine-tune restores most of the lost accuracy. Quantization behaves similarly: the recurrent half of a hybrid can be quantized to 4-bit with no measurable loss because the delta-rule update bounds error, while the fragile parts are elsewhere (KV values, gate normalization). And a large hidden cost at small scale is the vocabulary: rows that no deployment language can select are a median 4.4% of model bytes below 0.5B parameters, with a 90th percentile of 22.1%.

## Cross-paper evidence

- **What Does Layer Pruning Remove? (2612.27951)** - eight-layer blocks removed from Qwen3-8B, Mistral-7B and OLMo-2-7B. For blocks centered at 53-76% of depth, letter-format MMLU falls to 22.8-32.0% (near chance) while the option probe recovers 97-133% of the original above-chance accuracy; fine-tuning on 2,000 non-MMLU questions restores 81-88% of letter accuracy. Ablating 32 final-layer heads reduces letter accuracy by up to 34 points without changing cloze accuracy, and probe accuracy predicts which models recover (rho = 0.80). Early-layer removal is different: both letter format and probe fall to chance.
- **Why Gated DeltaNet Survives 4-Bit Quantization (2609.04098)** - NVFP4 W4A4 on all 496 linear layers of a 27B hybrid (48 GDN + 16 attention), GDN included, matches BF16 within seed noise while being the smallest (17.5 GiB) and fastest-prefill recipe compared. The supposedly fragile gate projections are the least sensitive: softplus/exp and sigmoid compress an 11.0%/8.5% GEMM error into 7.5%/5.2% output error. The delta-rule recurrence bounds injected noise at a flat plateau over 32K tokens and forgets a state impulse within hundreds of steps, because each write overwrites along the current key direction. Calibrated FP8 KV scales recover 83% of the long-context KV penalty.
- **The Vocabulary Tax (2611.19913)** - vocabulary rows unused by a Thai+English deployment are a median 4.4% of model bytes below 0.5B parameters (90th percentile 22.1%), 4.3% at 0.5-2B, 2.8% at 2-8B and 2.1% above 8B: the tax is regressive. Corpus-based BPE trimming is unsound because merge closure leaves a median 828 kept rows (5.0%) unreachable and the real re-split rate is a median 1.9x the nominal one. A script-based keep rule is exact (at most 0.008% of held-out tokens lost across 189 language-tokenizer pairs), and a Good-Turing trim certificate predicts the re-split rate within 4.5-6.6%, against 23-27% for hold-out or cross-validation.
- **KDA+ (2611.34051)** - GDN-2's independent channel-wise erase and write gates produce a non-normal erase operator; directional gains accumulate and the state can grow exponentially even with no new writes, causing numerical failures at 64K. KDA+ keeps channel-wise gates but restores non-expansive propagation and decay-regulated residual writing, proves a state-growth bound, and at 1.6B improves 128K average RULER by 6.80 points in the recurrent setting and average downstream accuracy by 0.62 in the hybrid setting.

## Synthesis

Compression studies that evaluate only the final task score conflate two failures: losing information and losing the ability to express it. Probes and alternate formats separate them, and the separation matters because the two have different fixes (more capacity vs a format fine-tune or a constrained decoder). Quantization is not uniformly risky: recurrence with a delta rule is error-bounding, while readout-side caches and non-normal updates are where instability lives. Vocabulary size is a first-order parameter cost at small scale and is often overlooked.

## Applicability to Rebar

- Rebar's checkpoint is 11.8 MiB at 3.08M parameters; the byte vocabulary is only 256+special, so the vocabulary tax in the BPE sense is already minimal - one structural advantage of being byte-level. But the per-layer embedding/head tables still deserve an audit.
- Evaluate compression with probes and alternate answer formats (LME span vs BFCL JSON vs multiple choice), not just one score. If BFCL degrades after quantization while a probe still decodes the argument, the fix is the grammar/decoder, not more weights.
- Recurrent/slow-path state can be quantized aggressively if its update is delta-rule-like and normalized; keep normalization (non-expansive) to avoid state blow-up. This is a direct design constraint if Rebar's slow path is quantized for the 11.8 MiB budget.
- Calibrated KV scales are worth shipping if the active context is quantized; they recovered 83% of the penalty at no throughput cost.

## Expected gain / risk

- Gain: better compression decisions and better evaluation of them; avoids discarding weights that still contain the answer.
- Risk: the pruning study is on 7-8B models with many layers; a 3M model may have no redundant mid-depth block, in which case pruning is genuinely destructive. The probe-vs-format test is still the right diagnostic.

## Open questions / contradictions

- The quantization paper finds gates least sensitive, while KDA+ finds the gate normalization is what prevents state explosion. These are compatible (the parameterization compresses error; the normalization controls dynamics) but a naive reading is contradictory.
- The vocabulary-tax census is over Hugging Face models; Rebar's byte vocabulary makes most of it inapplicable, but the byte-embedding table at 3M may still be a large fraction of parameters.
