# Code-generation probe for the PointerCopyGenHead v2

Bounded, reproducible evaluation of whether REBAR's 5th head (the pointer-copy
generative decoder) can generate useful code. The head is driven directly
through the same artifacts production uses, and every task is graded by
executing the generated code against assertions.

## Task set

`tasks.py` holds 25 tasks in five families:

| family | n | what it asks |
|---|---:|---|
| `function` | 6 | short single-function prompts (`add`, `is_even`, ...) |
| `io` | 5 | prompts that state input/output examples (`parse_pairs`, `rle`, ...) |
| `bugfix` | 5 | bug-fix prompts that show the failing test |
| `repo` | 4 | repository context: file paths, module code, failing test file |
| `abstain` | 5 | unsupported / underspecified / disallowed requests |

Each non-abstain task carries executable tests and a canonical solution. The
solution is used only by `--validate` (proves the tests can pass) and by the
`hint` context diagnostic; it is never shown in a scored run. Tests are never
put in the prompt.

## What is varied

| factor | values | why |
|---|---|---|
| shortlist | on / off (Rust `use_shortlist`) | top-4096 shortlist + source ids vs the full 50368 vocab |
| numeric mask | on / off | the hard `AllowedNumTrie` / `NumericMask` grounding constraint |
| backend | Rust CQ3/CQ4 / PyTorch fp32 CPU | integer serving path vs exact fallback |
| prompt style | `plain` / `trained` | instruction vs the `[TASK: ANSWER] Question/Verified/Evidence` template the head saw in training |
| context | `none` / `hint` | no hint vs the canonical solution embedded in the prompt (copy diagnostic, not scored pass@1) |

## Metrics

- **pass@1** - one greedy sample; generated code executed and every assertion passed.
- **compile** - at least one extracted candidate parsed as Python (unfenced text must look like code first, so a bare prose word cannot count).
- **abstain** - an unsupported request answered with a refusal/limitation instead of invented code.
- **copy fraction** - share of generated tokens that also occur in the prompt (pointer-copy behaviour).
- **latency / throughput** - encoder and decoder milliseconds, generated tokens per second.

## Running

Artifacts are gitignored and usually live in another checkout:

```bash
export REBAR_GEN_HEAD_RBCQ=/path/models/pointer_copy_gen_head/pointer_copy_head_v2_cq3.rbcq
export REBAR_GEN_HEAD_ENCODER_RBCQ=/path/models/modernbert_4head/modernbert_4head_cq3.rbcq
export REBAR_DECODER_SO=/path/decoder-rs/target/release/librebar_decoder.so
export REBAR_MODERNBERT_CACHE=/path/.cache/modernbert-base
export REBAR_GEN_HEAD_CKPT=/path/models/pointer_copy_gen_head/pointer_copy_head_v2.pt
```

Then (the PyTorch config needs `torch` and `tokenizers`; the Rust config needs
`tokenizers`):

```bash
python3 bench/codegen_gen_head/run.py --validate          # task/tests sanity, no model
python3 bench/codegen_gen_head/run.py --all               # full matrix
python3 bench/codegen_gen_head/run.py --configs rust_shortlist_mask,torch_full
python3 bench/codegen_gen_head/run.py --configs rust_shortlist_mask --prompt-style trained
```

Outputs: `results/codegen_gen_head.json` (every row) and `results/RESULTS.md`
(tables). `FINDINGS.md` is the analysis. `results/baseline_codegen_eval.*` is
the non-generative codegen lane from `tool_system/codegen_eval.py`
(`identity`, `template`, `scaffold` engines).

## Limits

- One greedy sample per task, 128 new tokens, 220 source tokens: enough for the
  small functions in the set, not a HumanEval-scale study.
- The head has `max_seq_len=256`; very long repository context is truncated.
- The Rust path uses the CQ3/CQ4 quantized encoder and weights; PyTorch is fp32.
  Latency is CPU-only on the host recorded in the results metadata.
