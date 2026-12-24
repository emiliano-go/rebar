# Schema-Conditioned Call Decoder

The tool-use harness can use `PointerCopyGenHead` as a call decoder in front of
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
5. The harness defaults to `fallback` mode: valid, complete decoder calls
   are used only when the deterministic planner produced no call or left a
   required argument unbound. `REBAR_BFCL_SCHEMA_DECODER_MODE=replace` makes
   the decoder run first; missing/invalid output falls back to the planner.

## Grammar Mask Fast Path

`CallGrammar.get_blocked_mask` walks every vocabulary piece on every decode
step. `decoder-rs` implements the same five-phase FSM in Rust
(`call_grammar.rs`, `abi_grammar.rs`) and `model/call_grammar_rust.py` exposes
it as a drop-in `RustCallGrammar`. `build_call_grammar` selects it when
`librebar_decoder.so` is loadable, or always with
`REBAR_GRAMMAR_BACKEND=rust`; `REBAR_GRAMMAR_BACKEND=python` forces the
reference FSM. Both implementations are checked against each other by
`tests/test_call_grammar_rust.py`.

The CQ precompute in `training/train_schema_call_decoder_cq.py` encodes
sources in chunks through `CqCoreBackend.encode_states_batch`
(`--encode-batch`, default 32) instead of one `rb_cq_encode_states` call per
source.

## Constraints

- The head must be adapted to the same CQ encoder used by Rust serving;
  `encode_states` (post-final-norm) is required, not `encode_unorm_states`.
- The shortlist pins grammar/control tokens (`<call>`, `</call>`, `<none>`,
  `@0`..`@15`, punctuation, quotes, `true`/`false`) and common schema keys, so
  the default 4096-token shortlist no longer drops them; full-vocab export
  remains available with `--shortlist-k >= vocab_size`.
- The decoder is default-off; the deterministic planner remains the default
  path.
