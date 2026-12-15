# JEPA routing vector: serving cost and Rust work

Measured 15/12/26 on this box (8C/16T Ryzen 7 5800X, host heavily loaded), CPU only,
`taskset -c 12`, torch 2.15.0+cpu in `.venv`, 1 thread. Probe: `measure.py`.

## 1. What the Rust port exposes

`Decoder::step_into` (decoder-rs/src/model.rs) computes the final hidden state `x`
(n x 128 f32) and, only when the pointer head is active or `all_logits` is set, its
RMS-normalised form `xn_all`. It then multiplies by `emb` and returns **logits only**.
The public API is `step` / `step_all` / `step_into` (logits), plus the FFI
`rb_step`, `rb_step_all`, `rb_step_pick`; `rb_features` is a capability bitmask,
not activations. There is no pooled hidden state, no per-layer summary, and no
pointer to `x` escaping the call: `s.x = x; self.scratch = s;` is the last use.

A learned routing vector therefore needs:
- **model.rs**: capture the pooled hidden before `s.x = x` in `step_into`. No new
  forward: mean-pool `x[i*d..]` over i (or copy the last `rn`-normalised row) into
  a caller-provided slice. ~15-25 lines, no change to the existing logits path.
- **lib.rs**: a new additive symbol, e.g. `rb_step_hidden(d, tokens, n, out_logits,
  out_hidden, hidden_len) -> i32`, wrapping the same `catch_unwind` validation as
  `step_common`. Keep `rb_step`/`rb_step_all` unchanged; bump nothing (features
  bit optional). ~25-35 lines.
- **organ/decoder_rs.py**: bind the new symbol with `getattr` (same pattern as
  `rb_step_all`/`rb_step_pick`) and expose `step_hidden`. ~10-15 lines.
- **organ/decoder.py**: call it only where a hidden is wanted (the model is asked
  only on abstention today). ~5 lines, optional.

Total: ~50-70 lines of additive code. Risk: **low** — nothing in the decode path
changes; the new output is a copy of an existing buffer. The real risks are
(a) pooling convention must match training exactly (mean-pool vs last token vs
normalised row; a mismatch silently degrades the router) and (b) a new ABI symbol
must be feature-detected by the Python side, which the existing `_bind` pattern
already does. Hidden state is 128 f32 = **512 B** out.

## 2. Measured cost of embedding one request

Prefill, 64-byte request (`how much did i spend on coffee and milk this week please`):

| path | median | notes |
|---|---|---|
| Rust bench, `REBAR_RS_F16=1` | **26.1 ms** (runs 26.1 / 22.7 / 26.2) | 0.35-0.41 ms/byte |
| Rust bench, f32 | **145 ms** (138.3 / 151.9) | host load today; earlier 0.33-0.44 ms/byte f16 |
| torch `Rebar6` forward, 64 tok | **31.2 ms** | threads=1, pinned core 12 |

Pooling + small head (torch, 200 reps):

| op | cost |
|---|---|
| mean over 64x128 hidden | **5.6 us** |
| 128->256 projection then dot with N tool vectors, N=10 | **8.2 us** |
| same, N=64 | **8.2 us** |
| same, N=256 | **15.2 us** |
| Rust equivalent (8192 adds + 32k MAC) | ~3-5 us (estimate, not measured) |

Resident bytes for the router: hidden 512 B; projection 128x256 f32 = 131 KB
(f16 65.5 KB); N=64 tool vectors 256-wide f32 = 65.5 KB; N=256 = 262 KB.
So ~0.2 MB total for 64 tools — negligible next to the decoder's 13.3 MB HWM.

Incremental routing cost is **~10 us** (torch) / **~5 us** (Rust) per request
that already runs the model: **0.02-0.04%** of the 24-31 ms prefill.

## 3. Hashed n-gram dense router

`organ/dense_route.py`, 32 specs, same query, 2000 reps:

| op | cost |
|---|---|
| `embed_text(query)` | 69 us |
| `route(query, idx)` (embed + 32 sparse cosines) | **614 us** |

Per-spec cosine is ~17 us, so it scales linearly with registry size; embed is
fixed. That is **40-50x cheaper than one 64-byte model prefill** (614 us vs 24-31 ms),
and 40-100x cheaper than any separate forward pass designed only to route.

## 4. Recommendation

1. **Do not add a second forward for routing.** Producing the JEPA vector requires
   the hidden state, which only exists after the 24-31 ms prefill; paying that
   to route is the same cost as just asking the decoder to answer.
2. **Piggyback on the request that already runs the decoder**: expose the pooled
   hidden (512 B) from `step_into` and run the 128->256 head + N dots in ~5 us in
   Rust or ~10 us in torch. Then the JEPA router replaces the *second* decision
   stage at essentially zero marginal latency.
3. **Cache per spec, not per query**: tool vectors (N x 256) are static, computed
   once at registration / offline and held resident (~66-262 KB). Query text is
   mostly unique; only an LRU on (text -> embedding) helps repeated prompts.
4. **Latency budget if adopted**: +~0.01 ms and +~0.2 MB per request that calls
   the model; +24-31 ms and +0.5 MB if ever run as a standalone routing pass.
   Against the hashed router (0.61 ms) a standalone JEPA pass is ~40-50x slower;
   on the existing-decode path it is free. If the abstaining request would not
   otherwise hit the decoder, keep `dense_route` (614 us) as the router.

## 5. Minimum Rust change and risk

Minimum: one additive `rb_step_hidden` FFI + 15-25 lines in `step_into` to
mean-pool or copy the final hidden into the out buffer + ~15 lines of ctypes
binding. ~50-75 lines total, no decode-path change, no accuracy change to
logits. Risk low; main failure mode is the pooling convention disagreeing with
how the JEPA head was trained, which is testable with a one-request parity check
against the torch reference (max |delta| of the 128-vector). ABI stays
backward-compatible because the Python binding already feature-detects symbols
with `getattr`.
