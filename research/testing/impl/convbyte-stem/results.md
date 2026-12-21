# ConvByte-Stem implementation test - Rust decoder + Python reference

Candidate 06 from `research/findings/2026-12/super-transformers/methods/06-convbyte-stem.md`:
a residual depthwise causal convolution (k=3-5), zero-initialised, SiLU, at the byte
boundary before attention. CPU-only, no GPU, no model server, no LME/BFCL.

Worktree: `/data/agent-work/wt-impl-convstem`, branch `feat/convbyte-stem`,
created from `master` at `338148bd` (`git worktree add ... -b feat/convbyte-stem
master`, exit 0). No edit to the primary checkout, no push, no restart.

## 1. What was implemented

**Rust (`decoder-rs`) - the graft itself**

- `ConvStem` / `ConvBranch` in `decoder-rs/src/model.rs`, arithmetic in
  `decoder-rs/src/model/conv.rs`.
- Feature bit `FEATURE_CONV_STEM = 16384`: loaded dumps default it on, and
  `rb_set_features` can switch it off/on. Switching it resets the conv history.
- The stem runs in `step_into` after the embedding, the slow read and the
  persistent index, immediately before block 0 - the same byte boundary as the
  Python reference's `_tile_embed` graft.
- Streaming history: `State::conv_buf` holds the last `history = max((k-1)*dilation)`
  input vectors. It is continuous across calls and tiles, zeroed by `reset`,
  and carried in `SpecSnapshot` (snapshot layout version bumped 1 -> 2).
- Checkpoint tensors (RBW1 dump, all optional):
  - `conv_stem.convs.{i}.weight` - `[d, 1, kernel]`, PyTorch Conv1d order,
    contiguous from `i = 0`;
  - `conv_stem.scale` - `[d]`, the per-channel residual scale;
  - `__geometry.conv_dilations` - one entry per branch, default 1.

**Python reference / training path** (`research/testing/impl/convbyte-stem/`)

- `conv_stem.py`, `harness.py`, `ablate.py` - the graft on `Rebar6`, the corpus,
  the fixed-window CE, and the identical-protocol fine-tune (copied from the
  earlier prototype; the prototype itself is unchanged).
- `parity.py` - writes an augmented dump and compares Python against the Rust
  `logits` binary.

## 2. Correctness and parity

Rust unit tests (`cargo test --lib conv::`, debug, exit 0, 7/7 passed):

| Check | Result |
|---|---|
| conv vs naive zero-padded causal definition (3 branches, dilations 1/2/5) | max abs <= 1e-5 |
| chunked streaming (1/2/4/6) vs one pass | max abs <= 1e-5, history buffer equal |
| zero weights | bit-identical output |
| zero-init stem on the shipped arm | bit-identical logits (`assert_eq`) |
| loader + feature bit off/on | changes logits, replays exactly after reset |
| two-call streaming vs one pass through `Decoder` | max abs < 1e-2 |
| snapshot/restore replay | exact logits |

Cross-implementation parity (`parity.py`, Python 3.14 / torch 2.15.0+cpu vs the
release `logits` binary, one-byte steps, 16 tokens, exit 0 for all three runs):

| stem | base Rust-Python max abs | conv Rust-Python max abs | **stem delta Rust-Python max abs** | top-1 |
|---|---|---|---|---|
| k=3, dil 1 | 1.6e-05 | 1.5e-05 | **2.7e-05** | 1.000 |
| k=5, dil 1 | 1.6e-05 | 1.7e-05 | **2.1e-05** | 1.000 |
| k=3, dil 4 | 1.6e-05 | 1.6e-05 | **1.9e-05** | 1.000 |

The third column subtracts the trunk, so it isolates the stem: the ported conv
contributes at most 2.7e-05 logit error, the same scale as the pre-existing
trunk port delta. Zero-init in Python is exactly identity (`max_abs 0.0`).

## 3. Quality - small CPU fine-tune

Protocol: shipped arm `models/rebar-intent-v3d.pt`, base parameters train at
lr 1e-5, conv at lr 1e-2, AdamW, B=4, T=128, 200 steps, 3 seeds (0/1/2),
192 fixed held-out 128-byte windows, repository text split by document.
CE is nats/byte, PPL = exp(CE). Identical seeded batch order per arm.

| arm | stem params | val CE mean | per-seed CE | PPL | vs base |
|---|---|---|---|---|---|
| base | 0 | 2.186922 | 2.187163 / 2.193459 / 2.180145 | 8.9079 | - |
| stem-k3 | 512 | 2.169530 | 2.171967 / 2.174601 / 2.162022 | 8.7543 | **-1.72% PPL** |
| stem-k5 | 768 | 2.167856 | 2.170091 / 2.171388 / 2.162090 | 8.7396 | **-1.89% PPL** |

Every stem seed beats every base seed (worst stem 2.174601 < best base
2.180145). k=5 is 0.00167 CE ahead of k=3, which is smaller than either arm's
seed range (0.009-0.013), so k5 vs k3 is **not resolved** here. The direction and
size agree with the prior prototype (-1.64% for k3).

## 4. Speed - Rust production path

Host is shared and heavily loaded (load average 90-97 on 16 cores), so absolute
times are inflated and only paired/min-of-round ratios are used.

Isolated stem, `d=128`, 64-byte chunk, release, min of 7 batches
(`CONV_COST`, exit 0): k3 149.7 us, k5 164.0 us, k3-dil4 121.3 us per chunk.
Attribution against the same run's decoder: 64 bytes of decode took ~181 ms
(2.83 ms/byte), so the k3 stem is ~0.08% of decode; prefill is ~0.41 ms/byte,
so ~0.6% of prefill. The kernel is scalar with an f64 `silu`; a fused SIMD
version would be lower.

End-to-end (`CONV_E2E`, release, `RB_THREADS=1`, `taskset -c 2`, min of 9):

| path | with stem | without | overhead |
|---|---|---|---|
| prefill 64 bytes | 26.253 ms | 25.810 ms | **+1.71%** |
| decode 32 bytes | 90.665 ms | 96.876 ms | **-6.41%** |

A second run with the default thread pool gave prefill -3.28% and decode
+0.30%. The signs flip between runs: the end-to-end effect is **below this
host's noise**, bounded by the isolated 0.08-0.6% attribution above. Block
placement (8 convs) was not ported; the earlier Python prototype measured
~10% prefill for it.

## 5. Commands and exits

All with `TMPDIR=/data/agent-work/tmp`, from the worktree.

```
# Rust unit suite (114 tests)
cd decoder-rs && RB_THREADS=1 cargo test --lib                       # exit 0, 114 passed
# release cost measurements
RB_THREADS=1 taskset -c 2 cargo test --release --lib 'conv::conv_stem' -- --nocapture  # exit 0
# release CLI used for parity
cargo build --release --bin logits                                   # exit 0
# Python reference/training
cd research/testing/impl/convbyte-stem
for arm in base stem-k3 stem-k5; do for seed in 0 1 2; do
  /home/eclipse/Documents/GitHub/rebar/.venv/bin/python ablate.py --arm $arm --seed $seed --steps 200 \
    --train-base --val-windows 192 --out q-$arm-$seed.json & done; done; wait  # exit 0
/home/eclipse/Documents/GitHub/rebar/.venv/bin/python parity.py \
  --rust-bin .../target/release/logits --out parity.json               # exit 0
```

The full Rust unit suite passes (114 passed, 0 failed) and so do the
integration tests (`cargo test --tests`, exit 0: alloc 1, block8 parity 1,
load time 1).

## 6. Verdict

**Supported as a safe, cheap graft; quality gain small but consistent.**

1. It is exactly identity at zero init (bit-identical logits in both
   implementations), so it can be added to an existing arm without changing it.
2. Streaming and snapshot state are exact; parity with the Python reference is
   within the trunk's own port tolerance for k=3, k=5 and a dilated branch.
3. It gives -1.72% (k3) / -1.89% (k5) PPL after 200 fine-tune steps, 3 seeds,
   with complete seed separation from the baseline.
4. Inference cost is unmeasurable end-to-end on this host and ~0.08% of decode
   by isolation.

Recommendation: keep the flag and proceed with a longer trained-arm comparison
of k3 vs k5 (and optionally multi-dilation/per-block, which remain Python-only),
using a quiet host for the speed decision.

## 7. Residuals

1. Host load average 90-97 during all timing; absolute speed numbers are not
   portable, and the E2E prefill/decode signs are not stable across runs.
2. Only 200 fine-tune steps; every arm was still improving at the last eval, and
   k5 vs k3 is inside seed noise.
3. One corpus (repository text), not the intent training distribution.
4. The quality run adapts the shipped 3.08M arm with base lr 1e-5; it is not a
   from-scratch train.
5. Rust implements stem placement only. Per-block placement and multi-dilation
   quality remain from the earlier Python prototype (block-k3 ~10% prefill).
6. The conv kernel is scalar; no SIMD/fusion yet.
7. `models/` is untracked, so the worktree uses a symlink to the primary
   checkout's `rebar-intent-v3d.pt.rs.bin` for Rust tests.
