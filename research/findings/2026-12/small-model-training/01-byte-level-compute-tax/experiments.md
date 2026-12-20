# Experiments for 01-byte-level-compute-tax

## Goal
Measure the byte/token trade at Rebar's scale in the metric that is comparable (BPB), and test whether a
local byte-hierarchy (patch or dilated convolution) buys context per parameter.

## Design
- Factor: input interface `I in {byte_flat, byte_patch4, byte_dilated_conv}`.
- Fixed: parameter count (3.08M +/- 2%), training bytes, optimizer recipe, byte context 128.
- Primary: validation BPB on a held-out byte stream with a fixed denominator.
- Secondary: LME EM/F1 (official), BFCL v3 overall, tokens/s CPU.

## Procedure
1. Train three variants, 3 seeds each, on the same byte stream in the same order.
2. Score all models on the same byte ranges with the same left context (matched spans).
3. Report BPB, LME, BFCL and per-seed spread; do not compare bits/token across variants.
4. Ablate the patch size (2/4/8) on the winner.

## Controls and leakage checks
- Same validation documents and byte denominator for every model.
- No evaluation text in the training stream; check with an n-gram overlap scan.
- Parameter-match the variants; report total parameters including embeddings.

## Cheap CPU pre-check (feasible now)
The 350M study's main lesson can be checked in a one-off script: compute BPB for two saved
next-byte probability arrays (one from a byte model, one from a BPE model) after converting both to the
same byte ranges. The test is bookkeeping, not quality: it shows how often the ranking changes when the
denominator or the scored span is fixed. (No models are trained.)

## Expected outcome
At 3M, byte variants should be within noise of each other on BPB, and a patch/dilated variant may gain
context at equal parameters. A null (all equal) means Rebar should keep the flat byte interface and put
effort into the organ rather than local hierarchy. Given the 350M matched-twin result, do not expect a
byte model to beat a BPE twin at this scale; the purpose is to choose among byte variants, not to
re-litigate bytes vs BPE.
