# The Rust boundary

Three Rust crates carry the hot paths. Python owns policy, assembly, and
judgement; Rust owns the loops that run per token, per posting, and per
candidate. Every crossing is explicit, versioned, and measured.

## The crates

| Crate | Owns |
|---|---|
| `organ-rs` | Archive, ingest, sidecars, search channels, daemon (`serve`), spreadsheet ingest, `ContextPackage` |
| `decoder-rs` | Byte decoding: KV carry, RoPE, pool experts, matvec kernels, speculative substrate |
| `core-rs` | Routing kernels (`rb_route_core`), catalogue scoring, schema binder (`rb_bind_arguments`) |

## Transports

- **FFI (ctypes).** `core-rs` and `decoder-rs` load as shared libraries
  (`REBAR_FASTPATH_LIB`, `REBAR_DECODER_RS_LIB`). Argument types are
  declared once at load. A load failure degrades to the Python reference
  path unless `REBAR_ROUTE_DEBUG` is set, in which case it raises.
- **Daemon.** `organ-rs serve` holds the archive open and answers
  JSON-lines operations: `ping`, `search`, `ingest_blobs`, `sections`,
  `join_on_record`, `fetch`, `find_definition`, `trim_to`. The Python
  adapter (`organ/consumer/rust_organ.py`) batches document bodies over
  the pipe; if the daemon dies, the adapter falls back to spawning the
  CLI per call, so a crashed daemon degrades latency, not correctness.
- **Weights dump.** The Rust decoder runs on weights dumped from the
  checkpoint (`tool_system/dump_decoder_weights.py`, RBW1 format) by
  `scripts/bootstrap.sh`, which also builds all three crates. A stale dump
  next to a newer checkpoint is the known failure mode; bootstrap always
  re-dumps.

## Environment switches (the ones that change behaviour)

| Variable | Effect |
|---|---|
| `REBAR_ORGAN_RS` | Route serving retrieval through the Rust organ (the default serving path). |
| `REBAR_DECODER_BACKEND` | `torch` (reference) or `rust` (decoder-rs) for repair decoding. |
| `REBAR_FASTPATH` / `REBAR_FASTPATH_LIB` | Enable the Rust route core. |
| `REBAR_DECODER` | Enable the repair decoder at all. |
| `REBAR_ROUTE_DEBUG` | Re-raise Rust route-core load failures. |
| `REBAR_HOOKS` | `module:factory` hook wiring for turns. |

The full catalogue, with the meaning of every variable, is generated in
[Environment variables](../reference/env.md).

## Versioning and failure behaviour

Archive sidecars and manifests are versioned as a pair (manifest v2,
sidecars v9 at the time of writing). A mismatch refuses to load: the
failure is loud at ingest or startup, never a silent empty search.
Ranking comparators guarantee a total order (score, then document id,
then section id), so parallel search cannot produce run-dependent tie
orders. Every Rust path is parity-tested against its Python reference on
fixed batteries; the suites table in the reference says which gates cover
which kernel.
