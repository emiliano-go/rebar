# Experiments for 11-compression-readout

## Goal
Separate lost knowledge from lost readout when Rebar is quantized or pruned, and audit the embedding share of the 11.8 MiB checkpoint.

## Design
- Factor: compression `C in {none, int8, int4, top-k layer drop}`.
- Readout: `R in {LME span, BFCL JSON, multiple-choice letter, linear probe}` on the same hidden states.
- Fixed: evaluation items, prompts, decoding.
- Primary: probe accuracy vs task accuracy per readout.
- Secondary: checkpoint bytes, tokens/s.

## Procedure
1. Record parameter bytes by module (embedding, attention, MLP, head, organ interface).
2. For each compression level, evaluate all four readouts.
3. Compute the "format gap" = probe accuracy - best task readout; if large, add a constrained decoder or format fine-tune before concluding the weights are damaged.
4. Re-run after a 2,000-example format fine-tune to see how much is recoverable.

## Controls and leakage checks
- Probe trained on a disjoint split, with shuffled-label control.
- Same quantization calibration data for all levels.
- Report exact-match and F1; BFCL with the official AST checker.
- Check that JSON validity is not the only thing changing: score arguments as well as schema.

## Cheap CPU pre-check (feasible now)
Parameter accounting is a one-liner over the checkpoint's state dict: group bytes by module and print the share of the total. This immediately says whether the vocabulary/embedding table is a large fraction at 3M (the paper's "vocabulary tax" logic) and whether 4-bit quantization could plausibly reach 3 MiB without touching the organ interface. (Not run here: the checkpoint is outside this research task.)

## Expected outcome
If the pruning result transfers, int4 should barely change probe accuracy while a task readout (BFCL JSON) may drop; the fix is then the grammar, not the weights. If the embedding share is large, quantizing or factorizing embeddings is the highest-leverage byte saving.
