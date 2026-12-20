# 13 - Structured decoding is a latency lever, not an accuracy lever - and parallel argument filling can change values

**Claim.** Grammar-constrained and speculative decoding substantially speed up tool-call generation while preserving downstream accuracy, but the moment argument slots are generated in parallel or filled ahead of the realized prefix, the generated values deviate from what autoregressive decoding would produce: the deviation grows with the number of slots and calls (~3% after one slot to ~49.5% after eight; 6.7% after one call to 43.3% after three). For Rebar, whose byte-level decoder already has a grammar organ, this supports grammar-forced drafting and cautions against independent slot filling.

## Cross-paper evidence

- **SchemaFill (2610.07086, 2026-10-05).** Slot-parallel speculative decoding for tool calls: up to **4.05x** end-to-end throughput over autoregressive decoding on Glaive and BFCL, outperforming existing speculative baselines. But within a fixed 200-response parameter cohort, the fraction of slots where independent candidates deviate from the target model's autoregressive output changes from **3.0% after the first slot to 49.5% after eight slots**; within a 270-response multi-call cohort it changes from **6.7% after the first call to 43.3% after the third**. The paper's own design therefore verifies candidates against the corrected MAIN prefix.
- **Grammar-as-a-Drafter (2611.28349, 2026-11-20).** Merges grammar-forced tokens (out-degree 1) with any drafter's proposal; on JSONSchemaBench, BFCL v4 tool calling and GSM8K JSON under greedy and sampled decoding it "raises acceptance length on every workload, preserves downstream task accuracy", with **1.05-1.58x** end-to-end speedups in the Rust runtime and **2.24x** over MTP on A100 (Qwen3.5-9B, B=1), **1.23x** at B=64. It also documents tokenization drift: committing grammar drafts can change greedy output (one example emits about **40% more tokens** because spaces are tokenized individually).
- **ToolSpec (2604.13519, 2026-04-15).** Schema-aware, retrieval-augmented speculative decoding for tool calls, exploiting the structure of traces and recurring invocation patterns; up to **4.2x** speedup, training-free.

## Contradictions and failure modes

- **Parallel is not equivalent.** SchemaFill's AR-deviation numbers show that independent slot generation drifts from the target distribution as dependencies accumulate; a verifier is mandatory.
- **Grammar drafts can change the output.** GaaD reports greedy-output changes from tokenization drift even while downstream accuracy is preserved on its benchmarks; "preserves accuracy" is an aggregate claim, not a per-example guarantee.
- **Speedups are runtime- and batch-dependent.** 1.05-1.58x in the Rust runtime vs 2.24x on GPU at B=1 shows the number is not portable.

## Applicability to Rebar

Rebar's byte-level decoding makes grammar constraints natural (the grammar organ already exists) and makes each forced byte cheap:

1. **Grammar-forced tokens as free drafts.** For tool-call syntax (braces, keys, enum values, field separators), the grammar has out-degree 1; emit those bytes without a model step. This is the GaaD idea and it is likely a real latency win for a 3M model on CPU.
2. **Never generate argument values in parallel without verification.** Fill required fields in dependency order; a field that references an earlier result must be generated after that result is realized (the ledger from finding 03 marks dependencies). If a speculative value is generated early, verify it against the corrected prefix before emission.
3. **Byte-level is an advantage here.** With a byte tokenizer there is no merge-rule drift of the kind GaaD documents; the remaining risk is purely semantic dependency, which the ledger can express.
4. **Keep the grammar permissive enough for live APIs.** Enum and type constraints from the registry should be enforced; over-constraining free-form strings can block legitimate values.

## Expected effect (BFCL v3)

Accuracy: **0 pp** expected; the risk is negative if slot filling is parallelized without verification. Latency: 1.05-4.2x depending on runtime, which matters for Rebar's CPU-only deployment. If verified slot filling lets a longer tool-call sequence fit inside the same budget, the indirect multi-turn effect could be +1 to +3 pp.

## Risk

- Speculative decoding that changes values can silently lower AST accuracy; verify per example, not only on average.
- Grammar constraints can hide a model's uncertainty (every invalid option is masked), so log where the grammar forced a token and whether the model disagreed.
- CPU memory and implementation complexity for a 3M model may not pay off; measure before building.
