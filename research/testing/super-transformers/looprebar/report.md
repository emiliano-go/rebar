# LoopReBar (super-transformers candidate 02): validation on the 3.08M Rebar arm

Date: 2026-12-20. CPU-only, one torch thread, no model server.

## Verdict

LoopReBar is **feasible and stable on the real arm, but it does not improve held-out
perplexity at this scale and budget**. Applying the shared 8-block stack twice with a
learned loop blend, input injection and 8 latent workspace slots costs **+0.63% parameters**
and **1.95x forward time at k=2**, and lands within **-0.08% to +0.03% PPL** of a plain
continued-training baseline (same steps, same batches, same seed). The workspace slots add
nothing measurable over the loop blend alone. The one real win is **elastic depth**: the
loop arms keep k=2 quality equal to k=1, while the plain stack at k=2 collapses (NaN on the
repo corpus, PPL 262 on intent) because the second pass overflows an unnormalised residual.

## Method

The task referenced `research/findings/2026-12/super-transformers/methods/02-looprebar.md`,
but that directory contains only `INDEX.md` (verified with `find` over the checkout and
worktrees). The method was reconstructed from the INDEX entry and the underlying paper
digests:

- INDEX: "Apply the block stack twice with a learned loop embedding and 4-8 latent
  workspace slots; elastic depth at inference."
- `2610.22796` Causal Latent Workspaces: shared block applied 4 rounds, anchored input,
  gated writes into prefix-specific slots and a content-addressed read before the next round.
- `2611.03998` Dory: one recurrent block applied a variable number of times at inference.

Implementation on `Rebar6`:

| Piece | Mechanism | Parameters |
|---|---|---|
| Shared stack twice | `think_mode='loop'`, `think_steps=2` -> `_run_loops` calls the same block list twice | 0 |
| Learned loop embedding | `loop_gate * (y - x)` residual blend, `loop_inject * loop_proj(x0)` input injection | 1,024 + 1,024 + 16,384 |
| Latent workspace | 8 learned slots; slots query the tile (write), positions attend the slot state (read); zero-init write/read gates | 8*128 + 2 = 1,026 |

`model/loop_workspace.py` and the 9-line wiring in `model/v6.py` are the engine change,
committed on branch `test/supertrans-looprebar` only. Unlike CLW's 4x32 prefix-specific
slots at 0.918M, this workspace is 8x128 and recomputes a tile-level summary with no
per-prefix causal slot state: the exact method text was unavailable.

## Environment

- CPU only, no GPU, no model servers, no llama/ollama/Qwen/Ornith.
- Python 3.14.10, torch 2.15.0+cpu (repo `.venv`), `torch.set_num_threads(1)`.
- Why one thread: one fwd+bwd on 512 bytes measured **155.9 s at 8 threads** vs **~2 s at
  1 thread**. This matches the arm's own eval harness note that the default pool spends
  more time synchronising than computing at this size.

## Setup

- Arm: `models/rebar-intent-v3d.pt` (3,079,826 params as built; 4000-step intent decoder).
- Corpora, byte-level, sequence length 128:
  - `repo`: Markdown/Python from this checkout, split by content hash (~20% held out):
    2,072,810 train / 436,142 val bytes.
  - `intent`: the arm's own distribution, `/data/ornith-byte/intent/train.jsonl`
    (`text\ntarget\n`) and the shipped `val.jsonl`: 1,723,255 / 90,763 bytes.
- Val: 48 fixed 128-byte windows = 6,144 scored bytes.
- Training: batch 4 x 128, AdamW (pretrained 1e-4, new loop/workspace params 1e-3 or 1e-2,
  weight decay 0.01, cosine to 1e-5, grad-clip 1.0), 200 steps (800 for the long runs),
  one seed 1234. Base trains at k=1; loop arms train at k=2.
- Arm ladder: `base` (plain), `loop2naive` (stack twice, no blend), `loop2` (blend +
  injection), `loopws` (blend + injection + 8 slots).

Commands (all exit 0 unless noted):

```
git worktree add /data/agent-work/wt-test-supertrans-loop -b test/supertrans-looprebar master
TMPDIR=/data/agent-work/tmp <venv>/python model/think_test.py                 # all gates ok
TMPDIR=/data/agent-work/tmp <venv>/python model/loop_workspace_test.py        # all gates ok
TMPDIR=/data/agent-work/tmp <venv>/python research/testing/super-transformers/looprebar/looprebar_experiment.py \
    --corpus repo --steps 200 --out .../results.json
TMPDIR=/data/agent-work/tmp <venv>/python .../looprebar_experiment.py \
    --corpus intent --steps 200 --out .../results_intent.json
TMPDIR=/data/agent-work/tmp <venv>/python .../looprebar_experiment.py \
    --corpus intent --steps 800 --arms base loopws --out .../results_intent_long.json
TMPDIR=/data/agent-work/tmp LOOPREBAR_NEW_LR=1e-2 <venv>/python .../looprebar_experiment.py \
    --corpus intent --steps 800 --arms loopws --out .../results_intent_long_loop_lr1e-2.json
TMPDIR=/data/agent-work/tmp <venv>/python .../speed_probe.py
```

An earlier sweep was killed (no exit code) after discovering that `n_passes=2` is silently
ignored unless `think_mode='naive'`: `_tile_blocks` loops `range(npass if tmode == "naive"
else 1)`. The two arms had produced bit-identical losses. `configure_depth` now sets both.

## Parameters

| Arm | Params | Delta vs base |
|---|---|---|
| base | 3,079,826 | - |
| loop2 | 3,098,258 | +18,432 (+0.60%) |
| loopws | 3,099,284 | +19,458 (+0.63%) |

## Speed (forward prefill, T=128, batch 1, 1 thread, median of 10)

| Arm | k=1 | k=2 | k=4 |
|---|---|---|---|
| base | 33.4 ms / 3835 B/s | 65.1 ms / 1966 B/s (1.95x) | 107.8 ms / 1187 B/s (3.23x) |
| loop2 | 33.8 ms / 3785 B/s | 66.6 ms / 1922 B/s (1.97x) | 111.4 ms / 1149 B/s (3.30x) |
| loopws | 34.7 ms / 3688 B/s | 67.5 ms / 1897 B/s (1.95x) | 136.6 ms / 937 B/s (3.94x) |

Training wall clock, 800 steps, single process: base 321.4 s (0.40 s/step), loopws
561.9 s (0.70 s/step, 1.75x). Process peak RSS: 710 MB after the base run, 1,018 MB after
loopws (cumulative within one process, so not a clean per-arm figure).

## Quality (held-out CE / PPL; lower is better)

### Intent corpus, 200 steps

| Arm | k=1 | k=2 |
|---|---|---|
| base | 0.45153 / 1.5707 | 5.69629 / 297.76 |
| loop2naive | 0.93687 / 2.5520 | 0.55660 / 1.7447 |
| loop2 | 0.45195 / 1.5714 | 0.45147 / 1.5706 |
| loopws | 0.45195 / 1.5714 | 0.45147 / 1.5706 |

### Intent corpus, 800 steps

| Arm | k=1 | k=2 |
|---|---|---|
| base | 0.38793 / 1.4739 | 5.56837 / 262.01 |
| loopws, new-param lr 1e-3 | 0.38838 / 1.4746 | 0.38775 / 1.4737 |
| loopws, new-param lr 1e-2 | 0.38939 / 1.4761 | 0.38818 / 1.4743 |

### Repo corpus, 200 steps

| Arm | k=1 | k=2 |
|---|---|---|
| base | 2.44509 / 11.532 | NaN |
| loop2naive | NaN | NaN |
| loop2 | 2.44719 / 11.556 | 2.44429 / 11.522 |
| loopws | 2.44722 / 11.556 | 2.44433 / 11.523 |

Zero-shot before any training: base k=1 CE 8.7274 (repo) / 1.9746 (intent), base k=2
14.7179 / 7.6797. The loop and workspace arms are exactly equal at k=1 and k=2 before
training (CE equal to all printed digits), which is the zero-gate identity.

## Findings

1. **Elastic depth works, with no upside.** After training at k=2, the loop arms score
   -0.00006 nats (200 steps), -0.00018 nats (800 steps) and -0.0012 nats (10x loop lr)
   better at k=2 than k=1. The plain stack at k=2 collapses: NaN on the repo corpus after
   200 steps and CE 5.57 (PPL 262) on intent. Since k=2 costs 1.95x time, the useful budget
   is k=1, where the loop arms are already within 0.002 nats of base.
2. **No PPL gain over the baseline.** Best loop arm at k=2 vs base at k=1: -0.00018 nats
   (-0.018% PPL) on intent-800, -0.00076 nats (-0.076% PPL) on repo-200, +0.00026 nats
   (+0.026% PPL) with the 10x loop lr. The candidate's expected -3-8% PPL does not appear.
3. **The workspace adds nothing beyond the loop blend.** loop2 vs loopws at k=2 differ by
   4e-5 nats at 200 steps. Its gates stay small (read 4.6e-4 to 4.5e-3, write 0.008 to
   0.133); the slots are nearly inert.
4. **The learned blend is what keeps looping stable.** Naive two-pass fine-tuning went NaN
   by step 25 on the repo corpus (first loss 17.30 vs 9.08 for one pass); on intent it
   survived but lost single-pass quality (PPL 2.55 vs 1.57). The normalised blend +
   injection keeps k=1 quality and makes k=2 finite.
5. **The gates do not open.** Even at 800 steps and 10x lr, mean |loop gate| is 0.0035 and
   the read gate 0.0045: the optimiser prefers the identity. This is consistent with the
   earlier Rebar finding that extra loops refine rather than add computation.

## Residual

- The method document was missing; this is a reconstruction and may under-implement the
  intended prefix-specific workspace.
- Single seed, 200/800-step fine-tunes of a 4000-step intent arm. Not from-scratch
  training: the method's reported gains are at convergence with matched parameters, which
  this budget cannot reach.
- 6,144 scored val bytes: differences below ~0.001 nats are not resolved.
- Intent rows are scored as a byte stream (`text\ntarget`), not target-only CE.
- Speed is T=128 prefill forward, not incremental byte decode.
- CPU only, one thread; absolute times will not transfer to the serving hardware.

## Artifacts

In this directory: `looprebar_experiment.py`, `speed_probe.py`, `results.json`,
`results_intent.json`, `results_intent_long.json`,
`results_intent_long_loop_lr1e-2.json`, `speed_probe.log`, and the matching `run*.log`.
Engine: `model/loop_workspace.py`, `model/loop_workspace_test.py`, `model/v6.py`.
