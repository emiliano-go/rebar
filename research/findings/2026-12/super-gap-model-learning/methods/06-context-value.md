# 06 - Context value saturates early, so context distillation has nothing to teach

**Confidence:** medium-high (two seeds agree, one corpus, 800 steps) - but the ordering is monotone and
agrees with the shipped arm's window curve.
**Promise for Rebar:** medium as a *closure*: it removes a whole family of proposals
(long-window teachers, context distillation, window growth) from the budget.

## Claim

If a longer attention window does not lower heldout loss at 3M, then no teacher with a
longer window can teach a short-window student anything it could not learn itself, and
context distillation is a null by construction. The measurement is the cheapest way to
close that family of ideas.

## Mechanism

Train the same byte-level model with causal windows of 32, 64, 128 and full (192 bytes on
this corpus), holding data, steps, seed and shape fixed, and compare heldout BPB. Any
teacher-student distillation gain is bounded by the teacher's own advantage over the
student's window; if that advantage is zero, the bound is zero.

## Evidence from the literature

- **Echo distillation (2612.10980)** - repeating a teacher prompt improves predictions,
  which is a context effect worth distilling *if* context has value.
- **Trading loops for layers (2612.26865)** - distillation across compute regimes works
  when the teacher differs in a dimension the student lacks.
- **How hybrid LMs use attention and state (2612.28608)** - attention drives exact
  retrieval; if retrieval beyond the window is not used, the window is not the constraint.
- **Local prior [M, super-transformers]** - the shipped arm's window curve is flat past
  128 bytes and 32 bytes already recover all but 0.08 nats.

## Prototype

`experiments/run.py window` on the repository's 20 MB byte corpus: d96/3L/4H, 800 steps,
batch 16 x 192 bytes, seed 0, BPB on the heldout 420 KB `val.bin`.

Command:
```
TORCH_THREADS=2 python run.py window --steps 800 --seeds 0
```

| Window | 32 | 64 | 128 | full (192) |
|---|---|---|---|---|
| val BPB, seed 0 | **2.2321** | 2.2479 | 2.2778 | 2.2855 |
| val BPB, seed 1 | **2.1651** | 2.1832 | 2.1931 | 2.1961 |
| mean | **2.1986** | 2.2156 | 2.2355 | 2.2408 |

Two seeds agree on the full ordering (the seed-0 to full gap is 0.053, seed 1 is 0.031).

Shorter is *better* at fixed steps, monotonically. That is either a real statement about
this corpus and model (local statistics dominate) or an optimization artifact (a longer
window is harder to fit in a fixed step budget). Either way the teacher advantage that
context distillation would exploit is not measured to exist.

## Falsifiable predictions

1. A long-window teacher's heldout BPB is within 0.02 of the 64-byte student's, so KD from
   it changes the student by less than the seed spread. Kill criterion: if the gap is
   < 0.02, close context distillation.
2. On a task whose answer is a long-range function of the input (passkey, multi-hop copy),
   the ordering reverses and distillation gains appear. If it does not, the model cannot
   use long context at all and the window is pure cost.
3. Window growth at fixed parameters costs decode time linearly with no loss benefit.

## Expected gain / risk

- Gain: avoids a training run and a teacher; redirects the context budget to memory.
- Risk: the 800-step comparison flatters short windows because they converge faster;
  at 5,000 steps the ordering could flatten or reverse. This is the main residual.

## Residual

- Two seeds, 800 steps, one corpus, one shape. A 3-seed, 3,000-step confirmation is the
  minimum before treating the ordering as a law.
- The corpus is documentation text (HTML/GLib docs), not general prose.
