# Independent audit: 50M PLE-only result and memory subsystem

Date 2026-12-21. Worktree `/data/agent-work/wt-memory-next`. Read-only over the
main-checkout prototype `research/prototypes/memory-100m`; no training was
re-run. Audit script `audit_50m.py` (exit 0), raw `audit_results.json`.

## Claims audited

From `REPORT.md` sections 4, 8b and 12 and `PRE_REG_SCALE50.md`: PLE-only at
~50M active beats matched dense by 3.45% bpc with 3 seeds, matches dense2x at
59.8% of its FLOPs, uses 2^20 hash buckets, 67.1 MB of tables, and is
token-starved.

## Findings

### F1 - the per-order PLE tables are never read (major)

`memlib.py` creates `self.ple = ModuleList(Embedding(order, d_e))` and
`self.ple_proj`, counts them in `table_params()` / `table_bytes()`, and
excludes them from active parameters - but `MemoryLM.memory()` reads
`self.embed(tk)` (the 256 x d token embedding), not `self.ple`. No other file
references them. Proved by randomising every PLE table weight in a small model
with real n-gram tables attached: **max logit difference 0.0** (65,536 changed
parameters, bit-identical output). At 50M these are 33,554,432 parameters /
67.1 MB of dead weight. The measured PLE gain therefore comes from the
count/probability-weighted next-byte embedding memory plus per-layer scalar
gates and `mem_out`, not from hashed per-order n-gram embedding tables. The
mechanism description in REPORT.md section 2 ("hashed 2/3-gram keys index host
table E_n") does not match the code. The result itself is not invalidated; its
attribution and name are.

### F2 - 2^20 buckets is adequate for collisions

Unique n-grams on a 1 MB slice (0.9 train) and their hashes at the two orders
used by `NgramTable.key()` (131-fold):

| Buckets | Order-2 collision frac. | Order-3 collision frac. |
|---|---|---|
| 2^16 | .0084 | **.1329** |
| 2^20 | .0084 | .0105 |

2^16 (the code default) collides 13.3% of trigrams; 2^20 collides 1.05%. The
2^20 choice is justified. It matters for the continuation store keys, and
would matter for real PLE tables, but those are inert (F1).

### F3 - table bytes are undercounted by half

The 50M PLE JSON records `table_bytes` 67,108,864 = 2 orders x 2^20 x 16 x
**2 bytes** (fp16) and also `counter_bytes` 67,108,864. Host memory for the arm
is therefore **134.2 MB**, not 67.1 MB; the report quotes only the first. The
PLE-table half is the inert half.

### F4 - protocol reproduced, with a parameter mismatch

From the nine `_s50.json` files: PLE 2.3793 / 2.3643 / 2.3552 (mean 2.3663, sd
.0122), dense 2.4521 / 2.4505 / 2.4502 (2.4510, .0010), dense2x 2.4827 / 2.4889
/ 2.4737 (2.4817, .0076). All reproduce the report to 4 dp. Every arm: 3
seeds, 400 steps x 32 x 128 = **1,638,400 tokens**. Flops/step 1449.8G / 1416.5G
/ 2424.1G. PLE active 53.53M vs dense 57.64M is a **+7.7% dense advantage**
(already caveated in the report); dense2x is 20 layers, 98.64M active, 1.67x
PLE FLOPs, not 2x. The 3% criterion is met at 3.456%, conservatively for PLE.

### F5 - no bpc leakage found

`train.py`: corpus cut 90/10, `train_data` first 90%, `val_data` last 10%;
`build_counts(train_data)` only; `eval_bpc(val_data)`. The recall curriculum is
built from `train_data`, which is correct for a memory task and irrelevant to
bpc. Caveats: the val set is ~300 KB and 20 eval batches are drawn from it
with replacement, so the bpc estimate covers a small effective sample and the
report gives sd across seeds but no interval.

### F6 - token starvation confirmed

1.64M tokens / 53.53M active = **0.0306 tokens/parameter**, 653x below the
Chinchilla 20 t/p point (0.15% of it). 50M PLE 2.3663 (sd .0122) vs 12.5M PLE
2.3646 (sd .0235) is a difference of .0017 with a standard error of ~.013 -
statistically indistinguishable. The report's own caveat ("extra width buys
nothing") is correct; this is a compute-efficiency result, not a scaling one.

## Measured / modeled / open

- **Measured:** F1 inertness, F2 collisions, F3 byte arithmetic from the JSON,
  F4 seed means and token counts, F5 split, F6 tokens/param.
- **Modeled:** none claimed; the token-starvation comparison uses the
  Chinchilla rule of thumb.
- **Open:** whether a PLE read path that actually uses per-order tables changes
  the bpc result; a parameter-exact dense control; confidence intervals on the
  bpc means; and a non-starved token budget.

## Sources

The prototype's five memory sources are all 2026 and within six months:
COUNT (arXiv 2610.20456), Engram (2601.07372), N-gram PLE (2612.13575),
Dynamic Engram (Zenodo 23803703), MobileMoE (2605.27358). A fresh Semantic
Scholar citation follow on 2612.13575 was attempted and returned HTTP 429
(rate limited) at audit time; the earlier follow on 2606.00093 succeeded and is
recorded in `jcal/REPORT.md`.

## Re-audit: the 4x-token runs (ddbb logs)

Artifacts in `/data/agent-work/wt-memory-100m/research/prototypes/memory-100m/results/`
(`train_ple_s{0,1}_tok.json`, `train_dense_s0_tok.json`, `train_dense_s0_tok4.json`,
logs `log_*_tok*.txt`, checkpoints). All arms 1600 steps x 4096 tokens = 6.55M
tokens (4x the 1.64M of the 50M run).

| arm | seed | active | table params | bpc |
|---|---|---|---|---|
| PLE (tok) | 0 | 53,530,890 | 33,554,432 | 2.271317 |
| PLE (tok) | 1 | 53,530,890 | 33,554,432 | 2.250490 |
| dense (tok4, matched) | 0 | 53,537,950 | 0 | 2.271466 |
| dense (tok, earlier) | 0 | 82,193,920 | 0 | 2.257275 |

- PLE mean 2.260903 (sd .014735). Matched dense 2.271466. Gain **0.47%**, bar
  3%: **NOT met**. PLE seed 0 vs matched dense is 2.271317 vs 2.271466, a tie
  (-0.007%). The earlier dense at 82.19M is better (2.257275) but at 53% more
  active parameters and 1.53x FLOPs (2019.998G vs 1449.793G per step), so it is
  not a matched control.
- Dense matching is good here: 53,537,950 vs 53,530,890 = +0.0132% (the 50M
  run's was +7.7%).
- **Table params are unused in these runs too.** Loading `ckpt_ple_s0_tok.pt`
  into the worktree's `MemoryLM` (all keys matched) and randomising every PLE
  table weight leaves logits unchanged: **max logit diff 0.0**. The arm is
  table-inert: its memory path is the probability-weighted token-embedding
  read + per-layer scalar gate + `mem_out`, not per-order n-gram tables. It is
  not strictly "gate-only" (the embedding read `m` is non-zero), but the
  33.55M table parameters contribute nothing.
- Table-byte correction: 67.1MB PLE (fp16, inert) + 67.1MB counter store =
  **134.2MB** host, not 67.1MB.
- Token budget: 6.55M tokens / 53.53M = 0.122 tokens/param, still 163x below
  the Chinchilla 20 t/p point.
- Dense seed 1 was unfinished at audit time (step 800, 2.317): not audited, no
  verdict from it.

## Provenance check on ckpt_ple_s0_tok.pt (closed)

Independent verification of ddbb's reload diagnosis. With the run's own config
(`gate_scalar=True`) the checkpoint reloads with **0 missing keys** and scores
**val bpc 2.2681** (empty tables, as saved) / 2.2823 (tables rebuilt from the
corpus), against the recorded 2.2713 - the difference is eval-window noise, not
a provenance failure. The 5.81 figure comes from reloading with
`gate_scalar=False`: the checkpoint's gate weights are `[1, 640]` (scalar)
while a channel-gate model expects `[640, 640]`, so a reload that filters
mismatched keys leaves 10 layers of gates at random init. In torch 2.15
`strict=False` raises on that size mismatch rather than silently skipping
(observed), so the 5.81 path must have filtered the keys. Fixed in commit
`ada4c6e8` ("Reload scalar-gate checkpoints correctly in eval_recall"). The
checkpoint also stores `tables: {}` - host tables are not saved and must be
rebuilt for any evaluation that wants the memory read.
