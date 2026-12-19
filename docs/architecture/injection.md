# Per-session injection (`decoder-rs/src/injection.rs`)

Context-generated deltas on one decoder handle's block computations, without
editing the loaded weights. This is the serving half of the weight-injection
family studied in `training/fusion/weight_inject.py`: that file compares
pathways (prompt bytes, hidden-state fusion, writing weights for a request);
this module makes the third pathway per-session and reversible.

## Shape of a delta

A payload targets one block module - `qkv` (in `d`, out `3d`), `out` (`d` to
`d`), `w1` (`d` to `ffn`) or `w2` (`ffn` to `d`) - and is one of:

| kind | arithmetic on the module output `y` | payload |
|------|--------------------------------------|---------|
| `bias` (1) | `y += gate * b` | `out` |
| `film` (2) | `y = y * (1 + gate * g) + gate * s` | `2 * out` (scale, shift) |
| `lowrank` (3) | `y += gate * B (A x)` | `rank * in + out * rank` |
| `steer` (4) | same as bias, kept distinct for the export's provenance | `out` |

The base tensors are read-only. A delta is arithmetic on a module's output
(and, for low rank, its input), so two handles cannot share a mutated weight
and dropping the injection restores the baseline exactly.

## Invariants

- **Identity is exact.** A zero gate, an empty set, or an all-zero payload
  returns before touching a float, and the identity digest is 0. The prefix
  cache and snapshot tags mix that digest in only when it is nonzero, so every
  existing cache key is unchanged.
- **Per handle, per row.** One `Decoder` owns one `Injection`. Deltas are
  applied to each row of a call independently, in a fixed arithmetic order;
  no state crosses rows or handles. Batching several *sessions* in one handle
  is not expressible (the KV ring is shared); batching *rows* of one session
  is, and each row is isolated.
- **Activation is a feature bit.** `FEATURE_INJECTION` (32768) is always
  reported by `rb_features` as a capability, but it is not in the default
  active mask. `rb_active_features` reports what is on; changing the bit
  resets the session, because KV computed without a delta cannot be reused
  with it.
- **No cross-injector KV.** The prefix cache geometry tag and the snapshot
  restore tag include the injection digest, so KV from one injector is
  refused for another (or for the baseline).
- **Bounded.** `MAX_PAYLOAD` is 64 Mi f32 (256 MiB) per handle, `MAX_RANK`
  is 64, and the journal keeps at most 8 previous states or 32 MiB.

## ABI (`decoder-rs/src/abi_inject.rs`)

Additive and optional, like every entry point the library grew later: a caller
feature-detects by symbol presence and negotiates with the feature bit.

| symbol | contract |
|--------|----------|
| `rb_inject_set` | install one delta; 0 ok, 1 bad args, 2 unsupported target/layer, 3 over the payload bound; a refusal keeps the previous set |
| `rb_inject_clear` | drop every delta (journalled) |
| `rb_inject_rollback` | restore N mutations; returns how many were restored |
| `rb_inject_digest` | stable identity, 0 for the identity |
| `rb_inject_entries` / `rb_inject_bytes` / `rb_inject_journal` | installed modules, payload floats, reachable previous states |
| `rb_inject_encode` / `rb_inject_decode` | RBIJ v1 out/in; decode verifies the header digest and is journalled |
| `rb_inject_materialize` | dense affine `(out x in weight, out bias)` with the delta folded in; 0 when f16 dropped the masters |
| `rb_inject_layers` | block count the RBIJ digest is keyed to |
| `rb_inject_dims` | `(in, out)` width of a target |
| `rb_inject_dim` | residual width |
| `rb_masters_kept` | whether f16 mode kept the f32 masters |

Python bindings live in `organ/decoder_rs_runtime.py` (`can_inject`,
`enable_injection`, `set_injection`, `materialize_injection`, ...).

## RBIJ v1 checkpoint

All little-endian:

```text
"RBIJ"  u32 version=1  u32 entries  u64 digest
per entry, ordered by (layer, target):
  u32 layer u32 target u32 kind f32 gate
  u32 in_dim u32 out_dim u32 rank u32 len
  f32 payload[len]
```

The payload is canonical: bias (bias/steer), scale then shift (film), A then B
(low-rank). The digest is FNV-1a over the same fields plus the handle's block
count; a header whose digest does not match the body is refused. The writer
and reader are `training/fusion/inject_export.py` and
`Injection::decode`; the golden fixture `decoder-rs/src/testdata/injection_v1.bin`
is asserted by both sides.

## f16/f32

f16 mode converts the block matrices and normally drops the f32 copies.
Injection is applied in f32 after the (possibly f16) matmul, so it works in
both modes without the masters. Materialization is different: a delta on a
half copy is not the arithmetic decode runs, so it requires the masters,
kept with `REBAR_RS_F16_KEEP_MASTERS=1`. `masters_kept` reports the choice.

## Measured cost

`decoder-rs/src/bin/injectbench.rs` on the shipped arm (8 layers, d=128,
ffn=512; 256-token prefill + 32 decoded tokens, median of 9; shared host, so
these are bounds and ratios, not absolutes):

| delta | payload floats | payload bytes | latency vs baseline |
|-------|---------------:|--------------:|--------------------:|
| bias on `out` | 128 | 564 | -1% (noise) |
| film on `out` | 256 | 1,076 | -4% (noise) |
| steer on `qkv` | 384 | 1,588 | +11% |
| low-rank r8 on `w1` | 5,120 | 20,532 | +2% |
| low-rank r32 on `w1` | 20,480 | 81,972 | +11% |
| low-rank r64 on `w2` | 40,960 | 163,892 | +28% |

Baseline: 143.5 ms, 18.3 MiB RSS. Encode is 3-198 us, materialization 3-544
us. RSS deltas are below the 0.1 MiB resolution of `/proc/self/status` for
these payloads; the retained payload is exactly `4 * payload floats` and the
hard bound is 256 MiB. The low-rank cost grows with `rank * (in + out)` per
row, so a rank-64 delta on the widest module is the one to budget for.

## Remaining quality experiments

The serving mechanism is not a quality claim. What is still open:

1. Train a real delta on the fusion task and compare task quality against the
   prompt-byte and hidden-state fusion baselines at matched parameter budget.
2. Measure whether a per-session delta survives prefix-cache reuse in a real
   multi-session server (the cache refuses cross-injector today, so the hit
   rate for many distinct sessions needs measuring).
3. Tune rank against the accuracy/cost curve above; r8 is nearly free, r64 is
   not.
