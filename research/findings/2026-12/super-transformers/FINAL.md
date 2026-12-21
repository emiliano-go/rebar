# Final synthesis: the transformer program for Rebar's 3.08M byte-level decoder

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. Everything below is CPU-only and
measured in this worktree or by the delegated tests under `research/testing/super-transformers/`.
Corpus at close: **4,965 arXiv records** (recent <= 6 months window plus citation-followed background),
**41 full-text deep reads**, **31 Lean proof files checked headless (exit 0)**.

## 1. Survivors

| Mechanism | Number | Status |
|---|---|---|
| Frontier-ordered grammar commit | repair **4.18 -> 0.02** bytes/16 at B=16; 21.4 -> 0.06 at B=32 | validated, grammar-safe by construction |
| Grammar masking of decode | masked EM **.625 = unmasked**; gold FSM coverage 95% | validated, free |
| Real-arm linear probes | family **.934 +- .016**, has_digit **.994 +- .005**, length .818 +- .024 (3 seeds; majorities .139/.601/.575) | validated |
| Conv byte stem | **-1.64%** PPL, 1-3% prefill | small positive |
| RoPE pair budget | 128 -> 64 pairs free (**-0.54%** PPL); reallocation worse; 6 pairs breaks long positions | small positive |
| Copy-draft speculation | **1.12-1.23x** (k=2-4), byte-exact parity | positive but regime-dependent |
| Sink/embedding precision | keeping `emb` fp32 halves int8 KL (**0.0040 -> 0.0019**) | partial |
| Block forward amortization | one B=16 call = **1.64x** a 1-byte call = **10.6x** cheaper than 16 calls; 2.4x bytes/s at B=16/R=2 | measured speed premise |
| Capacity-matched refinement head | **57.1%** committed vs AR 95.2% (passes its 55% bar) | promising, below AR |

## 2. Closures (each has a pre-registered criterion and a measured number)

| Direction | Closing number |
|---|---|
| MBP as a speed lever | 2-token forward 1.95x, 1.03x bytes/s (quality headroom: +0.048 nats) |
| LoopReBar | -0.08..+0.03% PPL at +0.63% params, 1.95x forward |
| SGAT-Pool | cosine .665 vs .842 control; <1.2% neurons used |
| FFN-Profile | sign reversed: middle-heavy ~0.28 nats worse at equal params |
| SpanDecode | BFCL argument EM 0/20 vs .900 baseline; fallback 48.7% |
| ContrastiveSelector (full-model InfoNCE) | r@1 .90 -> .10 |
| Post-hoc scorers | lookahead .410, layer fusion .430, MLP head .75, set encoder .80, all vs raw CE .90 |
| STaR self-training | -5.0 EM (selector), random control -10.8 |
| LoRA adaptation | r@1 1.0 -> 0.0 over 40 steps |
| Aux family probe | 4 trainable variants -2.5 to -5.0; detached control 0.0 |
| Contrastive decoding | unigram amateur .625->.450; degraded-context amateur .625->.000 |
| Block speculation, fast regime | **0.453x** unloaded vs 1.17-1.29x loaded |
| NgramMix as capability | CE -33% but greedy EM unchanged (.625 -> .625), 0% outputs changed |
| Block-trained parallel decoder | CE ratio **2.79x** (d64) and **5.70x** (d96) worse than AR |

## 3. BlockDiffuse parity and throughput

- **Parity:** exact in the stepper experiments - mask plumbing, state restore and commit state all max
  abs logit delta 0.0; batched verify parity 3.2e-5..3.7e-5 (f32 reassociation, same argmax).
- **Throughput:** forward amortization is real and large (10.6x at B=16), 2.4x bytes/s at B=16/R=2.
- **Quality:** BPB 4.5 at d64 and 4.1 at d96 versus AR 1.6 and 0.72 - the ratio *grows* with capacity.
- **Downstream:** 14-way family probe is at parity with AR across 3 seeds (ratios .885/1.217/1.000, mean
  1.027) despite the BPB gap - BPB is the wrong gate for the block objective, but it is not a better model.
- **Grammar:** raw block commits are mostly invalid; post-commit repair is valid but replaces
  8.95-13.3/16 bytes; frontier ordering removes the repair (0.02-0.06 bytes).

## 4. Real-arm probes and grammar masking

The shipped arm's last-position state linearly decodes the tool family at 93%, digit presence at 99% and
length at 82%, while free-running generation from the same state is weak (~9 nats CE). The representation
is ahead of the output interface - the premise behind every selection-first idea. Grammar masking is free
both at draft level (0% rounds cost, valid 11.4 vs accepted 4.1) and end to end (.625 = .625).

## 5. Speculation

Exact rollback in the Rust decoder is parity-perfect and gives 1.258x at k=32 under host load, but
**0.453x** on an unloaded host. Three replay/rollback implementations in Python all failed parity, and the
Lean proof `foldl_split` shows why: truncation is exact only for a pure fold state, which the stepper's
tile-granular state is not. The working form is the 1-byte verify (1.12-1.23x), and only under load.

## 6. What the program says

1. **The network is not the bottleneck.** 15+ mechanisms that rewire or rescore inside the 3M model came
   back null; the representation already carries the task (family 93%).
2. **The interface is the bottleneck.** The measured wins live in commit order, grammar masking, output
   space and selection - mechanisms that change what the model is asked to compute.
3. **Tiny-scale statistics dominate.** 22.6% shape spread, 52-point RL seed spread, 2.8-48.7pp KD spread:
   anything below 3 seeds and a pre-registered bar is noise.
4. **Capacity claims need capacity.** The refinement head went from 45.8% to 57.1% when it was given 4x
   parameters, and the block/AR CE ratio went from 2.79x to 5.70x when the model was given 2.7x.

## 7. Stand-down statement

No runnable direction in this program currently promises a massive gain: the survivors are small (1-2%
PPL, 1.2x speed under load, free validity) and every bold mechanism tested is closed with a number. The
one open thread with a measured positive is the block objective's downstream representation parity; it
needs a block-trained arm at Rebar's actual size, which is a training run outside this session's budget.
Standing down unless a new runnable direction appears.
