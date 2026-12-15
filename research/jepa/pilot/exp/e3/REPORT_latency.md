# Arm E3 — latency, throughput and API shape

Host: AMD Ryzen 7 5800X, load average 3.8/6.2/17.1 during runs; pinned
`taskset -c 9`, `OMP_NUM_THREADS=1`, torch threads 1, CPU only.
Artifact: `organ/semantic_head.npz` (14 classes, tau=0.56, margin_tau=0.22).

## 1. Clean latency breakdown (`measure.py`)

| stage | measured |
|---|---|
| `import organ.semantic_route` | 11.5 ms (torch/numpy NOT imported) |
| first `available()` (load ckpt + sha256 binding + hook) | 969 ms |
| first `route()` on a fresh text | 15.2 ms |
| steady-state `route()` cold, 99 val queries | p50 **14.25 ms**, p90 16.99 ms, mean 13.88 |
| `route()` cache hit (LRU by normalized text) | p50 **0.004 ms** |
| `sha256_file(ckpt)` | 7.2 ms (paid once per load) |
| `dense_route.route()` same queries | p50 0.246 ms, p90 0.288 ms |
| RSS | 18 MB before torch → 271 MB after `available()` (287 end) |
| val prompt length (normalized) | text mean 28.1 B, prompt mean 36.1 tokens |

The 14.25 ms is essentially the torch forward of the 3M decoder over the
prompt; head + softmax + normalization are ~0.01 ms of it.

## 2. Faster path prototype (`fast_route.py`, `bench.py`)

Batched `route_many(texts, batch_size)` with right-padding (causal model, so
padding after the prompt cannot affect the last real position; parity checked
against the production module: 40/40 identical decisions, max confidence
difference 4e-6).

| batch size | total ms (200 texts) | ms/query | routed |
|---|---|---|---|
| 1 (loop) | 2582 | 12.91 | 148 |
| **4** | **1779.5** | **8.90** | 148 |
| **8** | **1793.8** | **8.97** | 148 |
| 16 | 2458 | 12.29 | 148 |
| 32 | 2603.7 | 13.02 | 148 |
| 64 | 3141.9 | 15.71 | 148 |

Batch 4–8 is ~1.45x faster per query than a per-text loop; larger batches
regress on this loaded host (cache/thread contention).

Other knobs:
- `torch.inference_mode()` vs `torch.no_grad()`: 1790 vs 1779 ms — no
  difference; keep `no_grad`.
- threads 1/2/4/8 for a batch of 16: 1791 / 1985 / 2621 / 3469 ms — **1 thread
  is fastest** on this host; multi-thread helps nothing here.
- normalized cache-key hit rate: 80.4% when the same 200 texts arrive with
  perturbed surface forms (case, "please " prefix, trailing ".", stray spaces)
  — the production cache already keys by normalized text, so this is already
  captured.
- output head share: the forward computes `logits = norm(h) @ emb.weight^T`
  (128→260 per position) before returning. That is ~33k MACs vs ~3.08M params
  of trunk per position, ≈1% of FLOPs (the Rust profile showed the same emb
  matvec at <1% of a decode byte); skipping it is not worth a custom forward.
- lazy checkpoint hash reuse across `reset_cache()`: sha256 is 7.2 ms, only
  paid on (re)load; caching `(path, size, mtime) -> sha` in a module global
  saves it on repeated resets, not on the hot path.

## 3. Rust serving path

Measured with the shipped f16 Rust decoder (`REBAR_RS_F16=1`, pinned core 9):

| prompt | prefill | resident |
|---|---|---|
| 40 bytes | 11.1 ms (0.28 ms/B) | 12.1 MB |
| 64 bytes | 17.8 ms (0.28 ms/B) | 12.2 MB |

Val prompts average 36 tokens, so a Rust-hidden path would be ~10–11 ms per
query — about the same or slightly better than torch's 14.25 ms, with 12 MB
RSS instead of 271 MB, and essentially free when the request already runs the
Rust decoder. Minimum change (not applied): in `step_into`, after the logits
are written and before `self.scratch = s`, copy the last residual row
`x[(n-1)*d..n*d]` to a caller buffer (~15–25 lines); add an additive FFI
`rb_step_hidden` (~25–35 lines in lib.rs, following `rb_step_pick`'s catch_unwind
pattern); bind it in `organ/decoder_rs.py` (~10–15 lines using the existing
getattr feature-detect pattern). Total ~50–75 additive lines, low risk.
**Caveat**: the head was trained on the torch f32 hidden state; the f16 Rust
decoder's hidden state will differ by its weight rounding (logit drift was up
to 0.17 on the 14-sentence battery), so the head must be re-probed or
re-trained on the Rust hidden before it can replace the torch path; otherwise
keep torch for routing.

## 4. Proposed API additions to `organ/semantic_route.py`

Not applied here; the production module is unchanged.

```python
def route_many(texts, tools=None, batch_size=8):
    """Route a list of requests with one batched forward per chunk.

    Same policy, normalization, cache and fail-closed rules as route();
    returns a list of dict|None aligned with `texts`. Chunk size 8 was
    the fastest measured on this CPU (4-8); larger batches regress.
    """

def warm():
    """Call _ensure_locked() once (loads model + artifact, verifies
    checkpoint binding). Returns True when available()."""

def stats():
    """Return {"cache_size", "cache_hits", "cache_misses", "loaded"}."""
```

Implementation sketch for batching (matching `fast_route.py`):
- group texts that pass `normalize_text` / not too long / not negated;
- build `ids` (B,T) with a pad id, right-pad, remember each row's real length;
- one `torch.no_grad()` forward, hook captures `(B,T,128)`;
- take `h[row, len-1]`, batch `x = (last - mu)/sd`, `logits = x @ W.T + b`,
  softmax, margin, same abstain checks, then fill results in input order.

## 5. Recommendation

- Ship `route_many(texts, tools=None, batch_size=8)` + `warm()` and leave
  `route()` unchanged; batch 4–8 is the only latency win measured (~1.45x).
- Keep single-thread, `no_grad`, normalized-key cache (already in place).
- For serving: the torch path is 14.25 ms/query, 271 MB RSS; the Rust hidden
  path would be ~10–11 ms and 12 MB RSS, but needs the head validated on Rust
  f16 hidden — do that before switching, not as part of this pilot.
- Don't chase skipping the output head (~1%) or multi-threading.
