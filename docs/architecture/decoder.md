# Decoding and serving

The 150M stack is served by `decoder-rs` through a small C ABI; Python holds
the orchestration and the deterministic engine holds authority. There is no
byte-level repair arm any more: an abstention is answered by the rules, by a
learned repair the owner already accepted, or by a refusal with its reason.

## The serving stack

| layer | what it does |
|---|---|
| `organ/cq_core_backend.py` | loads an `RBCQ1` `.rbcq` file into `librebar_decoder.so` and calls the Cactus CQ encoders (`rb_cq_*`) |
| `organ/pointer_copy_runtime.py` | the pointer-copy 5th head (`rb_pcg_*`): shortlist, masked generation and numeric trie |
| `organ/vision_cq_runtime.py` | the quantized vision encoder (`rb_vision_*`) |
| `model/call_grammar_rust.py` | the schema call grammar (`rb_grammar_*`) |
| `organ/cq_chat_fallback.py`, `organ/cq_core_backend.py` | chat/answer fallback over the CQ core |

`decoder-rs` is a Rust crate with no PyTorch dependency. Its modules are the
CQ kernels (`cq.rs`, `cq_encoder.rs`), the pointer-copy decoder
(`pcg_decoder.rs`), the vision encoder (`vision_cq.rs`) and the call grammar
(`call_grammar.rs`); the `abi_*` modules expose them as `rb_*` symbols. The
Python side loads the shared library with `ctypes` and locates it under
`decoder-rs/target/{release,debug}/librebar_decoder.so`.

## A turn

1. The deterministic engine parses the request. If it can answer, it does;
   nothing loads a model.
2. If it abstains, the organ may run the 150M stack: the ModernBERT core
   scores and selects spans, the FunctionPlanner proposes a tool/action, and
   the pointer-copy head fills values from the evidence.
3. A proposal is adopted only after the contract and the copy gate accept it
   and a replay through the engine answers. Otherwise the original refusal
   stands, with its reason.

## Windows

Two windows are named and they are not the same thing: the model's attention
window (a property of the weights) and the document context window
(`REBAR_DOC_CONTEXT_WINDOW`, a retrieval budget). Retrieval selects spans out
of a corpus far larger than either. See [Harness caps](harness-caps.md) for
the resolution order of every bounded resource.

## Building and testing

```
cargo build --release --manifest-path decoder-rs/Cargo.toml
cargo test --manifest-path decoder-rs/Cargo.toml
```

The Python suites that exercise this stack are `tests/test_api_cq.py`,
`tests/test_call_grammar_rust.py`, `tests/test_pointer_copy_rust.py`,
`tests/test_pointer_copy_gen_head.py`, `tests/test_function_planner.py` and
`tests/test_schema_call_decoder.py`.
