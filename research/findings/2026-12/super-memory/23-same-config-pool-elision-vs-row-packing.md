# 23 - Same-configuration measurement: cheap pool elision does not compose with row packing

**Claim.** The cycle-15 serving model predicted that row packing and pool
elision compose for ~1.35x over row packing alone. Re-measured in one
configuration, they do not. The quality-preserving elision (equal mean of the
two routed experts, KL .0155) is only **1.11x** faster than the exact row-packed
pool end to end, below the pre-registered 1.2x bar. The 2x+ pool win requires
dropping the pool entirely (KL .191) or a distilled student (KL .126), not a
cheap approximation.

**Pre-registered (before the re-measure).** Survive if cheap elision over exact
row packing is >= 1.2x end to end; kill if < 1.1x. The model's 1.35x was the
thing under test, not an input.

**Measured in one configuration.**

Command (from the repo root, one torch thread, CPU only):

```
TMPDIR=/data/agent-work/tmp .venv/bin/python \
  research/testing/super-decode/pool-elision/pool_elision_bench.py \
  --sections quality,speed --threads 1 \
  --out /data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/pool-elision-remeasure.json
# exit 0
```

| Variant | KL | top-1 | pool ms | pool speedup | e2e ms/tile | e2e speedup |
|---|---|---|---|---|---|---|
| full pool (shipped) | - | - | 88.867 | 1.00x | 37.74 | 1.00x |
| row-packed exact (`grouped_exact`) | **0** | **1.0000** | 71.563 | 1.24x | 35.97 | 1.05x |
| equal mean routed 2 (`mean_routed2`) | **.015462** | **.9569** | 73.338 | 1.21x | **32.51** | **1.16x** |
| single routed expert (`single_top1`) | .016142 | .9482 | 35.418 | 2.51x | - | - |
| distilled student h64 | .126441 | .8719 | 2.584 | 34.4x | 15.65 | 2.41x |
| pool off | .191001 | .8200 | 0.088 | 1010x | 13.93 | 2.71x |

Composition check: exact row packing 35.97 ms vs cheap elision 32.51 ms =
**1.106x**. That is below the 1.2x survive bar and above the 1.1x kill line by
.006, so the strict verdict is *not survived*; given the .006 margin I record it
as **kill-adjacent / not promotable**, not as a clean kill. The modeled 1.35x is
refuted either way.

**What this does and does not measure.**
- Measured: pool-level row packing (fused exact pool) and pool elision in the
  same torch harness, same arm, same texts, same thread count.
- Measured: the quality cost of the cheap elision is KL .0155 / top-1 .957,
  reproduced exactly from the earlier report; the exact packed pool is
  bit-identical (KL 0).
- Not measured: band-level row packing (the 4.5x rowblock kernel) combined with
  pool elision in one binary. Exact blocker: the rowblock prototype lives in
  `research/prototypes/super-decode/rust-dispatch` while the pool flags
  (`RB_POOL_GROUP`, `RB_MOE_BATCH`, `RB_SKIP`) live in the decoder build, and
  the equal-mean map exists only in the torch harness. Minimal code test: add
  `mean_routed2` to the rowblock prototype (or band packing to the torch
  harness), then rerun both arms in one process.

**Reading.** The measured cheap-elision win is 1.16x end to end, not 2x, and it
does not stack with exact packing. The 2.71x pool-off number is real but its KL
.191 is at the quality floor where the arm already loses 18 points of top-1.
The serving budget should therefore be spent on band-level row packing (already
4.5x on the kernel) and prefix admission (prefill), not on pool elision. This is
a measured correction to cycle 15, which was modeled.

**Residual.**
- Host load was shared; ratios are within-run and CPU-time based, absolute ms
  move.
- The torch e2e loop is a 64-byte-tile decode, not the full serving path.
- `mean_routed2` is one cheap map; other maps (linear, per-layer) are worse in
  KL and not faster enough.
- The band-packing x pool-elision combination remains untested; the blocker and
  the minimal test are stated above.
