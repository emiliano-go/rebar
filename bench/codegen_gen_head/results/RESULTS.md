# PointerCopyGenHead v2 code-generation probe

Date: 2026-12-22 19:55:03

Checkpoint: `/home/eclipse/Documents/GitHub/rebar/models/pointer_copy_gen_head/pointer_copy_head_v2.pt`
RBCQ: `/home/eclipse/Documents/GitHub/rebar/models/pointer_copy_gen_head/pointer_copy_head_v2_cq3.rbcq` (sha256 2760db0e26d2b5904746458ac037942b6e17668e79859ae84e92e04deb785ed8)
Decoder `.so`: `/home/eclipse/Documents/GitHub/rebar/decoder-rs/target/release/librebar_decoder.so` (sha256 c9990052a172bf242b4ccd6b659d048eb9b23044174c623a8fb003abc3ab70f5)
Source token cap 220, max new tokens 128, greedy decoding.

## Summary

| run | pass@1 | compile | abstain | p50 gen ms | tok/s | copy frac |
|---|---:|---:|---:|---:|---:|---:|
| rust_shortlist_mask [rust shortlist num-mask prompt:plain] | 0/20 (0.0%) | 0/20 (0.0%) | 0/5 | 16.9 | 892.31 | 0.61 |
| rust_full_mask [rust full-vocab num-mask prompt:plain] | 0/20 (0.0%) | 0/20 (0.0%) | 0/5 | 70.1 | 201.74 | 0.61 |
| rust_shortlist_nomask [rust shortlist no-num-mask prompt:plain] | 0/20 (0.0%) | 0/20 (0.0%) | 0/5 | 8.9 | 1730.96 | 0.61 |
| torch_full [torch num-mask prompt:plain] | 0/20 (0.0%) | 0/20 (0.0%) | 0/5 | 345.1 | 48.83 | 0.57 |
| rust_shortlist_mask [rust shortlist num-mask prompt:trained] | 0/20 (0.0%) | 0/20 (0.0%) | 0/5 | 16.3 | 845.34 | 0.59 |
| rust_shortlist_mask [rust shortlist num-mask prompt:plain context:hint] | 0/20 (0.0%) | 0/20 (0.0%) | 0/5 | 19.2 | 811.14 | 0.61 |

## Per-family pass@1 (code tasks)

| run | function | io | bugfix | repo |
|---|---:|---:|---:|---:|
| rust_shortlist_mask [rust shortlist num-mask prompt:plain] | 0/6 | 0/5 | 0/5 | 0/4 |
| rust_full_mask [rust full-vocab num-mask prompt:plain] | 0/6 | 0/5 | 0/5 | 0/4 |
| rust_shortlist_nomask [rust shortlist no-num-mask prompt:plain] | 0/6 | 0/5 | 0/5 | 0/4 |
| torch_full [torch num-mask prompt:plain] | 0/6 | 0/5 | 0/5 | 0/4 |
| rust_shortlist_mask [rust shortlist num-mask prompt:trained] | 0/6 | 0/5 | 0/5 | 0/4 |
| rust_shortlist_mask [rust shortlist num-mask prompt:plain context:hint] | 0/6 | 0/5 | 0/5 | 0/4 |

## Representative failures

- **rust_shortlist_mask [rust shortlist num-mask prompt:plain]** (25 failures)
  - `fn_add` [compile] 'Yes the evidence confirms a ` function sum sum sum.' -> no parseable code
  - `fn_is_even` [compile] 'Yes a evidence confirms aeven when even even False False False.' -> no parseable code
  - `fn_reverse` [compile] 'Yes a evidence confirms a__string sstring reversed reversed reversed reversed reversed reversed reversed.' -> no parseable code
- **rust_full_mask [rust full-vocab num-mask prompt:plain]** (25 failures)
  - `fn_add` [compile] 'Yes the evidence confirms a ` function sum sum sum.' -> no parseable code
  - `fn_is_even` [compile] 'Yes a evidence confirms aeven when even even False False False.' -> no parseable code
  - `fn_reverse` [compile] 'Yes a evidence confirms a__string sstring reversed reversed reversed reversed reversed reversed reversed.' -> no parseable code
- **rust_shortlist_nomask [rust shortlist no-num-mask prompt:plain]** (25 failures)
  - `fn_add` [compile] 'Yes the evidence confirms a ` function sum sum sum.' -> no parseable code
  - `fn_is_even` [compile] 'Yes a evidence confirms aeven when even even False False False.' -> no parseable code
  - `fn_reverse` [compile] 'Yes a evidence confirms a__string sstring reversed reversed reversed reversed reversed reversed reversed.' -> no parseable code
- **torch_full [torch num-mask prompt:plain]** (25 failures)
  - `fn_add` [compile] 'In simple terms, the key fact isa(a thea and b sum.' -> no parseable code
  - `fn_is_even` [compile] 'Hi — quick note a to the source, it is even even n.' -> no parseable code
  - `fn_reverse` [compile] 'Hi — quick note a to the source, it isreverse reversed ss.' -> no parseable code
- **rust_shortlist_mask [rust shortlist num-mask prompt:trained]** (25 failures)
  - `fn_add` [compile] 'According to the evidence, the answer is (none sum sum.' -> no parseable code
  - `fn_is_even` [compile] 'According to the evidence, the answer is (none otherwise even False.' -> no parseable code
  - `fn_reverse` [compile] 'According to the evidence, the answer is (none.' -> no parseable code
- **rust_shortlist_mask [rust shortlist num-mask prompt:plain context:hint]** (25 failures)
  - `fn_add` [compile] 'Yes + the evidence confirms     implementation( sum( sum sum b sum.' -> no parseable code
  - `fn_is_even` [compile] 'Yes == the evidence confirms     implementation isreturn n even False False False False.' -> no parseable code
  - `fn_reverse` [compile] 'YesReference the evidence confirms    ___ s s(s(s(s ss.' -> no parseable code

## Reading the numbers

- `pass@1` is single greedy sample: generated code executed and every assertion passed.
- `compile` means at least one extracted candidate parsed as Python; a prose answer can still fail here.
- `abstain` counts unsupported requests answered with a refusal/limitation, not with invented code.
- `copy frac` is the share of generated tokens that also occur in the prompt: pointer-copy behaviour.
