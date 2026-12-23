# Schema-Conditioned Call Decoder

The BFCL harness can use `PointerCopyGenHead v2` as a call decoder in front of
the deterministic planner. The decoder reads a compact tool catalogue and the
user request, then emits canonical `<call> name(arg=value) </call>` blocks.

## Pipeline

1. `model/schema_call_decoder.py::build_source` serializes up to eight offered
   schemas into a compact `[TOOLS]` block after `[TASK: CALL] User: ...`.
2. The frozen ModernBERT encoder produces token states for the prompt.
3. `PointerCopyGenHead` decodes the call string with the copy gate and numeric
   trie.
4. `parse_calls_text` parses the blocks with `ast`; `_valid_calls` requires
   offered function names and declared argument keys.
5. The BFCL harness defaults to `fallback` mode: valid, complete decoder calls
   are used only when the deterministic planner produced no call or left a
   required argument unbound. `REBAR_BFCL_SCHEMA_DECODER_MODE=replace` makes
   the decoder run first; missing/invalid output falls back to the planner.

## Training

Training data is schema-grounded function-calling JSONL:

```json
{"query": "...", "functions": [...], "calls": [{"name": "...", "args": {}}]}
```

Open datasets and Savant-generated schema examples are kept under
`/data/agent-work/tmp/`; no BFCL `question` or `possible_answer` files are used.

Commands:

```bash
# PyTorch encoder training
.venv-cuda/bin/python training/train_schema_call_decoder.py \
  --data /data/agent-work/tmp/savant_fc/*.jsonl \
  --out /data/agent-work/tmp/schema_call_head.pt

# Adapt to the CQ encoder used by Rust serving
.venv-cuda/bin/python training/train_schema_call_decoder_cq.py \
  --data /data/agent-work/tmp/savant_fc_10k/*.jsonl \
  --out /data/agent-work/tmp/schema_call_head_cq.pt

# Export the head for Rust serving
.venv-cuda/bin/python training/export_pointer_copy_cq.py \
  --in /data/agent-work/tmp/schema_call_head_cq.pt \
  --out /data/agent-work/tmp/schema_call_head_cq_full.rbcq \
  --shortlist-k 60000
```

## BFCL Wiring

```bash
REBAR_BFCL_SCHEMA_DECODER=1 \
REBAR_BFCL_SCHEMA_DECODER_MODE=fallback \
REBAR_SCHEMA_CALL_BACKEND=rust \
REBAR_GEN_HEAD_BACKEND=rust \
REBAR_GEN_HEAD_RBCQ=/data/agent-work/tmp/schema_call_head_cq_full.rbcq \
REBAR_GEN_HEAD_ENCODER_RBCQ=/data/agent-work/tmp/modernbert_4head_cq4.rbcq \
BFCL_OFFICIAL_CATEGORIES=simple \
BFCL_OFFICIAL_DATA=... \
BFCL_OFFICIAL_JSON=/data/agent-work/tmp/schema-decoder-simple.json \
/data/agent-work/bfcl-venv/bin/python tool_system/bfcl_official.py
```

## Grammar Mask Fast Path

`CallGrammar.get_blocked_mask` walks every vocabulary piece on every decode
step, which costs 0.15-1.3 s per step on a 50k vocabulary in Python.
`decoder-rs` now implements the same five-phase FSM in Rust
(`call_grammar.rs`, `abi_grammar.rs`) and `model/call_grammar_rust.py` exposes
it as a drop-in `RustCallGrammar`. `build_call_grammar` selects it when
`librebar_decoder.so` is loadable, or always with
`REBAR_GRAMMAR_BACKEND=rust`; `REBAR_GRAMMAR_BACKEND=python` forces the
reference FSM. Both implementations are checked against each other by
`tests/test_call_grammar_rust.py`.

The CQ precompute in `training/train_schema_call_decoder_cq.py` encodes
sources in chunks through `CqCoreBackend.encode_states_batch`
(`--encode-batch`, default 32) instead of one `rb_cq_encode_states` call per
source. `perf/bench_call_grammar_mask.py` and `perf/bench_cq_precompute.py`
reproduce the measurements.

## Known Constraints

- The head must be adapted to the same CQ encoder used by Rust serving;
  `encode_states` (post-final-norm) is required, not `encode_unorm_states`.
- The shortlist pins grammar/control tokens (`<call>`, `</call>`, `<none>`,
  `@0`..`@15`, punctuation, quotes, `true`/`false`) and common schema keys, so
  the default 4096-token shortlist no longer drops them; full-vocab export
  remains available with `--shortlist-k >= vocab_size`.
- With only 3k training pairs the decoder is still below the deterministic
  planner on single-turn BFCL. It is default-off until the full Savant corpus
  and retraining produce a measured gain.
