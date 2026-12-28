# Findings: PointerCopyGenHead v2 on code generation

Date: 2026-12-22. Harness: `bench/codegen_gen_head/run.py`. Raw rows:
`results/codegen_gen_head.json`. Tables: `results/RESULTS.md`.

Artifacts under test (shared from the main checkout, hashes in the JSON meta):

- `pointer_copy_head_v2.pt` (13.9M params, 3 decoder layers, d_model 384, vocab 50368)
- `pointer_copy_head_v2_cq3.rbcq` (CQ3/CQ4 Rust export, shortlist_k 4096)
- `modernbert_4head_cq3.rbcq` encoder + `librebar_decoder.so`

## Bottom line

**The generative head does not generate code in any tested setting.** Across
25 tasks x 6 runs (150 generations): 0/120 code tasks passed their tests,
0/120 compiled, and 0/30 unsupported requests were declined. It emits short
grounded-realization prose ("Yes the evidence confirms a ..."), copies words
from the prompt, and stops at EOS after 12-31 tokens. No output in the whole
matrix contained `def `.

This is a capability boundary, not a tuning result: the checkpoint was trained
for four natural-language realization tasks (`training/train_pointer_copy_head.py`:
grounded ANSWER, VERIFY, ELI5, NOTE), and the docs describe it as concise
synthesis over verified spans. Nothing in the code-generation path routes code
to it: `wants_pointer_copy_realization()` only matches ELI5 / note / email /
rephrase phrasing.

## Main matrix (greedy, 128 new tokens, 220 source tokens)

| run | pass@1 | compile | abstain | gen p50 ms | tok/s |
|---|---:|---:|---:|---:|---:|
| rust shortlist + num-mask | 0/20 | 0/20 | 0/5 | 16.9 | 892 |
| rust full-vocab + num-mask | 0/20 | 0/20 | 0/5 | 70.1 | 202 |
| rust shortlist, no num-mask | 0/20 | 0/20 | 0/5 | 8.9 | 1731 |
| torch fp32 full-vocab | 0/20 | 0/20 | 0/5 | 345.1 | 49 |
| rust shortlist, trained prompt template | 0/20 | 0/20 | 0/5 | 16.3 | 845 |
| rust shortlist + solution in context (diagnostic) | 0/20 | 0/20 | 0/5 | 19.2 | 811 |

Per family, every code family is 0: function 0/6, io 0/5, bugfix 0/5, repo 0/4
in every run.

## Ablations

1. **Shortlist vs full vocabulary: no quality difference, 4.1x latency.**
   25/25 outputs are token-identical between `use_shortlist=1` and `0`
   (gen p50 16.9 ms vs 70.1 ms; 892 vs 202 tok/s). The 4096-token shortlist is
   not the bottleneck for these prompts - chosen tokens are in the shortlist
   or the source anyway. Keep the shortlist on.
2. **Numeric grounding mask: behaviour-preserving on prose, 1/25 differs.**
   24/25 outputs identical with the mask on vs off (`io_rle` differs: the mask
   blocks repeated `1` digits that are not attested in the source). It costs
   ~8 ms per task (16.9 vs 8.9 ms p50). Keep it for grounded realization; it is
   the wrong constraint for code, which needs unattested literals.
3. **Rust CQ3/CQ4 vs PyTorch fp32: same failure, different prose.**
   0/25 outputs identical (quantized encoder + weights differ), both 0/20 pass.
   PyTorch is ~20x slower than the Rust shortlist path (345 vs 17 ms p50).
   Use PyTorch only for numerics debugging, not as a serving default.
4. **Prompt format matching training: no help.** The `[TASK: ANSWER] Question/
   Verified/Evidence` template makes the head produce its trained opener
   ("According to the evidence, the answer is ...") but still no code: 0/20.
5. **Solution in context: copy fragments, not code.** With the canonical
   solution embedded in the prompt, copy fraction rises 0.608 -> 0.612 and
   only 5/25 outputs stay identical to the no-hint run, so the context is read;
   the head still emits fragments like ``implementation(`` or ``when_(`` and
   never a parseable statement: 0/20.

## Behaviour

- **Pointer-copy works, on words.** Mean `p_copy` 0.39-0.49 and 57-61% of
  generated tokens occur in the prompt. It copies identifiers and words
  (`sum`, `even`, `reversed`, `shop`) rather than code structure.
- **It always stops early.** 12-31 tokens, never hit the 128-token cap; EOS is
  predicted long before a function could be written.
- **No abstention.** Unsupported prompts (private API, impossible CUDA-in-pure-
  Python, vague web app, nonexistent package, disallowed data access) got
  ordinary prose in all 30 cases; 0/5 abstained in every run.
- **Latency is encoder-bound.** On the Rust path the frozen ModernBERT encoder
  is ~320-590 ms p50 while the 6 MiB generative decoder is 9-19 ms p50 with the
  shortlist (70 ms full-vocab). The head is not the serving cost; the encoder is.
- **Intended task still works.** The same artifacts realize a grounded answer:
  `realize("Explain ... Q3 budget", "$4,200", evidence, task="ELI5")` ->
  `"In simple terms, the key fact is $4,200."`. Code generation is outside
  what this head was trained to do.
- **The production wrapper fails safe.** `wants_pointer_copy_realization()`
  returns False for a plain "Write a function ..." request, so code never
  reaches the head. For code-adjacent ELI5 requests it does engage, but
  `realize_with_pointer_copy()` returned `None` on both probes (the
  verified-span preservation check rejects the prose), which falls back to
  deterministic formatting rather than emitting bad code.
- **Existing regression test passes.** `tests/test_pointer_copy_rust.py`
  (zero-PyTorch Rust generation, with artifacts symlinked) passes 1/1 in 0.78 s.

## Non-generative codegen lane (contrast, different task set)

`tool_system/codegen_eval.py` on its own shop corpus:

| engine | pass | compile | checks |
|---|---:|---:|---:|
| template (`skeleton.generate`) | 12/12 | 11/11 | 34/34 |
| scaffold (`rebar_code.scaffold_cegis`) | 1/1 supported | 1/1 | 5/5 |
| identity control | 0/13 | 10/12 | 10/26 |

The deterministic lane passes every task it supports and the identity control
fails, so the checks discriminate. This is a different task set from the 25
above; the contrast is qualitative - REBAR's usable code generation is the
deterministic lane, not the generative head.

## Settings to default or avoid

- **Default:** Rust backend, shortlist on. Identical output to full-vocab at
  4.1x lower decoder latency.
- **Keep for realization, avoid for code:** the numeric mask - it is
  behaviour-preserving on prose but forbids unattested literals.
- **Avoid as a serving default:** the PyTorch fallback (20x slower, no
  quality gain here).
- **Do not route code requests to the generative head.** It cannot emit code;
  a code request should go to the deterministic codegen lane or a code-trained
  model.

## Caveats

One greedy sample per task, 128 new tokens, 220 source tokens, CPU-only. The
head was not trained on code, so these numbers bound a capability, they do not
estimate what a code-trained version could do. Exact per-task outputs and
latencies are in the JSON so every claim above can be recomputed.
