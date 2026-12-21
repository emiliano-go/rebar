# 12 - Looped depth does not improve compositional generalisation at 1M

**Confidence:** medium-high for the negative (2 seeds, 3 arms, matched task).
**Promise for Rebar:** medium as a closure: the strongest recent looped-LM claim does not
transfer to this scale.

## Claim

Looped language models are reported to improve compositional tool calling (2608.18171,
BFCL/API-Bank). If looping is a cheap compositional capacity, then at equal parameters a
4-block stack applied twice (R=2) should beat the same 4-block stack applied once (R=1) on
out-of-distribution compositional depth, and should approach an 8-block model (2x params).
It does not: R=2 is the worst of the three.

## Mechanism

Shared-weight recurrence with a learned loop embedding added before the second pass:
`for r in range(R): if r: x = x + loop_emb; for block in blocks: x = block(x)`.
The parameter count is unchanged (+d for the loop embedding); compute is R times larger.

## Evidence from the literature

- **Looped LMs improve compositional tool calling (2608.18171)** - the claim under test.
- **Universal Transformers need memory (2604.21999)** - looped depth without memory tokens
  does not solve combinatorial tasks.
- **Causal latent workspace (2610.22796)** - looping needs an external workspace to beat
  anchored-loop controls.
- **Sibling `small-model-training/07`** - loops refine top-1 (42-68% raised, 3-22% changed)
  rather than adding reasoning steps.

## Prototype

`experiments/run.py stack-loop` on the RPN stack task, d128/4 heads/ffn512, 1,000 steps,
2 seeds, trained at depth <= 4 and evaluated at depth 4 (in-distribution) and depth 7 (OOD).
Teacher-forced (TF) per-byte accuracy over the answer region is the stable metric.

Command:
```
TORCH_THREADS=2 python run.py stack-loop --steps 1000 --seeds 0,1
```

| Arm | params | in-dist TF | OOD TF | in-dist EM | OOD EM |
|---|---|---|---|---|---|
| plain 4 blocks, R=1 | 1,082,496 | 33.8 / 33.6% | **33.2 / 28.5%** | 6.5 / 1.5% | 2.0 / 1.0% |
| looped 4 blocks, R=2 | 1,082,624 | 28.5 / 32.3% | **28.0 / 24.4%** | 0.5 / 2.0% | 0.0 / 0.5% |
| plain 8 blocks, R=1 | 2,132,096 | 32.4 / 33.3% | **30.2 / 27.7%** | 0.5 / 4.0% | 0.0 / 0.5% |
| looped 4 blocks, R=2 + prefix workspace (16 slots) | 1,135,872 | 27.7% | **22.6%** | 0.0% | 0.5% |
| plain 4 blocks + prefix workspace | 1,135,744 | 33.5% | **30.7%** | 5.0% | 0.0% |

Means: OOD TF 30.8 (plain4) > 29.0 (plain8) > 26.2 (loop4x2). Neither extra compute via
looping nor extra parameters via depth buys OOD composition here; looping is worst, and
its in-distribution TF is also lower.

The workspace arm tests the explanation that loops fail because they lack external state
(2610.22796). A causal prefix workspace of 16 latent slots - a running linear-attention
summary of the prefix, read between passes, proved causal in `lean/workspace_causal.lean`
- does not rescue looping: loop+workspace is 22.6% OOD TF, the worst arm, while the
workspace without looping is neutral (30.7% vs 30.8% for plain 4 blocks). Pre-registered
kill: loop+workspace must beat both loop and plain by more than one spread; it does not.
So at 1M, neither recurrence nor external state is the missing ingredient for
compositional depth.

## Falsifiable predictions

1. Looping helps only when a workspace/memory path is added (the 2610.22796 result):
   loop + workspace should beat both loop and plain by more than one spread.
2. The negative persists at 2,000 steps: loops refine what is already learned rather than
   acquiring new compositional steps.
3. On a task whose OOD axis is length (same operators, longer input) rather than depth,
   looping helps more, because iteration aligns with the axis.

## Modeled vs open

- **Measured:** the three-arm comparison above.
- **Open:** loop with a workspace, longer training, other OOD axes; the 2608.18171 result is
  at a much larger scale and a different task family.

## Residual

- Two seeds, 1,000 steps, one task, one shape; the 8-block arm is not compute-matched
  (it is 2x parameters but the same number of steps).
