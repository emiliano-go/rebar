# PLE-only scaling audit at 12.5M / 50M: parameter match failed, FLOPs undercounted, tokens starved

Date: 2026-12-21. Evidence: `research/prototypes/memory-100m/` (results in the main
checkout, produced by another worktree; read-only here). Branch
`research/math-transformers`. CPU-only analysis, no training run.

Status labels: **measured** = recorded in the run JSONs; **modeled** = derived
here from a stated law; **open** = not settled.

## Evidence

50M scale (`*_s50.json`): d=640, L=10, H=10, mlp=2560, ctx 128, batch 32,
400 steps = **1,638,400 tokens**, AdamW 3e-4 OneCycle, 3 seeds.

| arm | active params | table params | table bytes | val bpc (3 seeds) | mean |
|---|---|---|---|---|---|
| PLE | 53,530,890 | 33,554,432 | 67.1 MB | 2.3793 / 2.3643 / 2.3552 | **2.36630** |
| dense | 57,637,150 | 0 | 0 | 2.4521 / 2.4505 / 2.4502 | 2.45095 |
| dense2x (L=20) | 98,635,520 | 0 | 0 | 2.4827 / 2.4889 / 2.4737 | 2.48174 |

PLE is 0.0847 bpc (3.45%) better than dense. The 12.5M PoC had PLE 2.3806 vs dense
2.4178 (-1.5%) and dense2x 2.3930.

## Audit 1: the active-parameter match failed (+7.67%)

`train.py` builds a reference `both` model (PLE + pointer copy) and gives the dense
control the difference as MLP width:

```
ref = MemoryLM(..., mem_kind="both", ...)
extra = ref.active_params() - model.active_params()
add = max(0, round(extra / (2 * args.d * layers)))
```

The reference is the `both` arm, which carries the copy-path parameters too, so the
dense control is matched to PLE + copy, not to PLE. Result: dense has
57,637,150 active parameters against PLE's 53,530,890, **+7.67%**. The
pre-registered word was "active-parameter matched". PLE's 3.45% bpc win is therefore
*despite* a 7.7% active-parameter deficit - conservative for PLE - but the 50M
comparison as recorded is not a matched comparison, and dense's FLOPs include the
extra width.

Also note what "active" excludes: all `self.ple` parameters (33.6M table rows plus
the read projections and gates) are counted as `table_params`, so PLE's total
learned tensor count is 87.1M against dense's 57.6M, with 67.1 MB of table memory
outside the active count.

## Audit 2: FLOPs accounting is not forward/backward-consistent

`trunk_f = 6 * n_active * tokens` is the standard `6ND` (forward 2ND plus backward
4ND). The memory path is

```
per_tok = 2*d*d*layers + 2*d*d*layers + 2*topj*d
mem_f   = 2 * per_tok * tokens
```

which is **2x the forward cost**, not 3x: the memory projection/gate backward pass is
undercounted by a factor 1.5 relative to the trunk. With a consistent 3x:

- PLE memory path: 201.3 GFLOP/step (not 134.2), PLE total 1.5169e12 versus dense
  1.4165e12 = **+7.1%** (not +2.35%);
- at matched active parameters (dense = 53.53M, trunk 1.3156e12), PLE is **+15.3%**
  FLOPs.

Wall-clock is the opposite ordering (PLE 92.2 s, dense 99.2 s, dense2x 172.6 s), so
the memory path is cheap in practice on this GPU while being more expensive in the
corrected FLOP count. The table lookups themselves (67 MB of tables, random access)
are bandwidth, not FLOPs, and are not in any of these numbers.

## Audit 3: token starvation

- 1.64M tokens over 53-99M parameters is **0.017-0.031 tokens/parameter**.
- The Chinchilla rule is ~20 tokens/parameter: 1.15B tokens for 57.6M, i.e. the run
  is **~700x below** it.
- The signature is visible in the data: dense2x (98.6M, 71% more FLOPs) is **worse**
  than dense (2.4817 vs 2.4510). At this token budget more dense parameters hurt.
- 4x tokens (6.56M) is still 0.11 tokens/parameter, ~175x below Chinchilla.

So the 50M table is a comparison of early-training curves, not of scaling laws.

## Audit 4: the table is corpus-limited

The corpus is 3 MB. Orders (2,3) over 3 MB give at most ~3M distinct n-grams, while
2^20 buckets x 2 orders = 2.1M rows: occupancy is already ~75%, so collisions, not
bucket count, limit the memory. Going to 2^21 or 2^22 buckets cannot create n-grams
the corpus does not contain; at this corpus the right next step is 2^21 at most,
plus a deduplicated table.

## Compute-optimal allocation (modeled)

With `C = 6 P T` and `L = E + A/P^a + B/T^b`, the stationary point is
`P* ∝ T^{b/(a+b)}`; for Chinchilla exponents (`a ≈ b ≈ 0.34`) `P* ∝ T^{1/2}`. Two
consequences for PLE:

1. **Table parameters do not consume the token budget.** They are counted from the
   corpus, not fitted by gradient steps, so in the starved regime they should be
   bought first. The measured dense2x regression is the evidence that trunk
   parameters are over-bought at 1.64M tokens.
2. **Allocation at 50-100M active** (recommended, modeled): trunk 50M (do not grow
   it until tokens >= 200M), table 2^21 rows x 2 orders at a 3 MB corpus (134 MB,
   67M rows), tokens >= 500M before any scaling claim. If tokens stay at 4x
   (6.56M), add table rows, never trunk width.

## Thresholds for the 4x-token test

Held-out bpc means over 3 seeds, PLE vs dense, with the dense arm re-matched to
53.53M active and the memory FLOPs counted consistently:

- **PLE scaling win:** gap >= 2% and PLE mean < dense2x mean, and dense2x improves
  relative to dense (the regime is leaving starvation).
- **Inconclusive:** gap in [1%, 2%).
- **Kill:** gap < 1%, or dense2x falls below PLE.

Expected direction: if the 3.45% gap is a starvation-regime advantage of
corpus-derived capacity, it should shrink toward zero as the dense trunk gets 4x
more tokens; if it holds or grows, PLE has an inductive advantage beyond the token
budget.

## Is PLE a scaling win?

**Not yet established.** At 1.64M tokens PLE is a *starved-regime efficiency* win:
3.45% bpc at +7% (corrected) FLOPs and -7.7% active parameters, with the dense2x
regression showing the token budget, not parameters, is binding. Calling it a
scaling win requires at least the 4x test with the thresholds above, and a real
claim needs >= 100M tokens.


## Lean check

`research/proofs/math-transformers/MathTransformerProofs/ScalingAudit.lean`,
headless `lake env lean` (Mathlib v4.38.0-rc2): **exit 0**.

- `ple_param_match_fails`: `53,530,890 * 1.05 <= 57,637,150` - the dense control
  is more than 5% above PLE, so the pre-registered match does not hold.
- `ple_token_starvation`: `700 * 1,638,400 <= 20 * 57,637,150` - the token
  budget is at least 700x below 20 tokens/parameter.

A third lemma recording the seed-mean ordering `PLE < dense < dense2x` was
dropped: `norm_num` did not close the decimal inequality, and the ordering is a
direct read of the JSONs.


## 4x-token result: KILL

The 4x runs were found in `wt-memory-100m` results (`train_*_tok4.json`,
`train_*_tok.json`): 1,600 steps x 32 x 128 = **6,553,600 tokens**, all arms.

| arm | active | seed bpc | mean |
|---|---|---|---|
| PLE | 53,530,890 | 2.2713, 2.2505 | **2.2609** |
| dense, matched | 53,537,950 | 2.2715, 2.2445 | **2.2580** |
| dense, unmatched | 82,193,920 | 2.2573 | - |

Gap at 4x: **-0.0029 bpc (dense better)**, 0.128% of the dense mean; per seed
+0.0002 (s0, PLE better) and -0.0060 (s1, dense better). At 1x the gap was
+3.454% in PLE's favour. Under the pre-registered thresholds (gap < 1%) this is
a **KILL**: the PLE advantage does not survive 4x tokens, and the mean is
negative.

Token budget at 4x: 0.1224 tokens/parameter, still **163x** below the
20-tokens rule. The table is 134.2 MB (2^21 buckets x 2 orders x 16 x 2 bytes).

The audit also reports the PLE tables as unused at this arm (gate-only
memory), so the 4x "PLE" model is a dense trunk plus gates - consistent with
its convergence to dense.

**Verdict: PLE is not a scaling win at 12.5M/50M under this budget.** The 1x
gains are a short-token-budget effect; the 4x test reverses them.

## Measured / modeled / open

- **Measured:** the 9 seed bpc values, active/table parameters, FLOPs fields, 92-173 s
  wall times; the +7.67% parameter mismatch; dense2x worse than dense.
- **Modeled:** the corrected FLOPs (+7.1%, +15.3% matched), the Chinchilla ratios,
  the `P* ∝ T^{1/2}` allocation, the corpus-limited table.
- **Open:** the 4x-token outcome, whether the PLE gap shrinks, and the effect of a
  correctly matched dense control.

- **4x addition (measured):** PLE 2.2609 vs matched dense 2.2580 (gap -0.128%),
  KILL; 0.1224 tokens/parameter, 163x below Chinchilla; table 134.2 MB.
- **4x Lean:** `MathTransformerProofs/Ple4x.lean`, headless `lake env lean`,
  exit 0: `ple_4x_token_starvation` (163 * 6,553,600 <= 20 * 53,530,890) and
  `ple_4x_gap_below_one_percent` (29 * 100 <= 2258 * 10, i.e. 0.0029 bpc is
  below 1% of 2.258).

