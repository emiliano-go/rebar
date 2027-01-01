# Decoding and serving

Voice and Hands are served by `decoder-rs` through a small C ABI; Python holds the orchestration (`big_loop.py` and `jepa_writer.py`) and the deterministic engine holds authority.

## The serving stack

| layer | what it does |
|---|---|
| `organ/jepa_writer.py` | 350M Graph-Bound Writer orchestration over `TurnGraph` (`State.known`) |
| `organ/cq_core_backend.py` | loads an `RBCQ1` `.rbcq` file into `librebar_decoder.so` and calls the `CQ3`/`CQ4` encoders (`rb_cq_*`) |
| `organ/vision_cq_runtime.py` | quantized vision encoder (`rb_vision_*`) |
| `model/call_grammar_rust.py` | `llguidance` grammar masks (`rb_grammar_*`) for `ANSWER`, `COMPUTE`, `CODE`, and `BASH` |

`decoder-rs` is a Rust crate with no PyTorch dependency. Its modules are the `CQ3`/`CQ4` kernels (`cq.rs`, `cq_encoder.rs`), the vision encoder (`vision_cq.rs`), and the `llguidance` grammar mask engine (`call_grammar.rs`); the `abi_*` modules expose them as `rb_*` symbols. The Python side loads the shared library with `ctypes` under `decoder-rs/target/{release,debug}/librebar_decoder.so`.

## A turn

1. `big_loop.py` runs the Brain (`TurnGraph` + `<1M` shared Graph-JEPA) and Senses (specialist retrieval, reader, NLI, vision, HTR encoders, and MCP-only tools) to populate `State.known`.
2. If the deterministic engine can answer directly from `State.known`, it does so without invoking the writer.
3. Otherwise, the 350M Graph-Bound Writer (`jepa_writer.py`, `decoder-rs`) generates `ANSWER`, `COMPUTE`, `CODE`, or `BASH` constrained by `llguidance` grammar masks.
4. Contract and grounding gates verify the output against `State.known`. If evidence is missing, the engine abstains with a named reason.

## Windows

Two windows are named and they are not the same thing: the model's attention window (a property of the weights) and the document context window (`REBAR_DOC_CONTEXT_WINDOW`, a retrieval budget). Retrieval selects spans out of a corpus far larger than either. See [Harness caps](harness-caps.md) for the resolution order of every bounded resource.

## Building and testing

```
cargo build --release --manifest-path decoder-rs/Cargo.toml
cargo test --manifest-path decoder-rs/Cargo.toml
```

The Python suites that exercise this stack are `tests/test_api_cq.py`, `tests/test_call_grammar_rust.py`, `tests/test_function_planner.py`, and `tests/test_schema_call_decoder.py`.
