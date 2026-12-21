# 01 - Organ-state supervision: the free labels must be hard ones

**Confidence:** medium for the negative on stack depth (one seed, one task, 1.08M model);
high that the mechanism needs a harder target before it can be judged.
**Promise for Rebar:** medium - the idea stays attractive because the labels are exact and free,
but the first measured version does not support it.

## Claim

A deterministic organ already computes exact intermediate state while it runs: the grammar
knows the stack and the expected nonterminal, the schema binder knows the next required slot,
the index knows the address. Training the network with an auxiliary head that predicts that
state at every byte is supervised learning with unlimited exact labels, and it costs nothing
at inference because the head is dropped. If representations are shaped to carry the state,
compositional generalisation should improve without a single extra parameter at serve time.

## Mechanism

For each byte position, the organ state `s_t` (stack depth, top value, nonterminal, slot
index) is recorded during data generation. The model gets a small linear head `s_hat_t =
W h_t` from each hidden state (or from one chosen layer), trained with
`L = L_ce + beta * L_state`. At inference the head is removed. The intended effect is a
representational prior: hidden states must linearly encode the state that the next decision
depends on, which is exactly what a probe would ask for.

## Evidence from the literature

- **Universal Transformers for circuit computations (2608.31067)** - a depth-tracking
  positional encoding, i.e. exact structural state injected at every position, is what makes
  a 280-parameter transformer solve parenthesised circuit evaluation with perfect length
  generalisation. The state, not the depth, is the capacity.
- **Waiting-state consistency (sibling `small-model-training/08`)** - two-hop supervision and
  waiting-state consistency extrapolate depth 1024x where plain loops collapse at 3.
- **Process vs outcome signals (sibling `reasoning-thinking/04`)** - process-level rewards can
  beat outcome-level ones, but the evidence is thin and single-seed.
- **Representation geometry (sibling `small-model-training/14`)** - probes recover 91.2%
  where the model answers 50%: internal state is often present long before behaviour is, so
  a state loss can shape what behaviour cannot yet express.

## Prototype

`experiments/run.py stack-aux` on the RPN stack task (byte-level, d128/4L/4H, 1,082,496
baseline parameters), trained on 12,000 generated programmes with maximum stack depth 4 and
evaluated on held-out programmes at the same depth (in-distribution) and at depth 7
(out-of-distribution). The auxiliary target is stack depth after every byte (10 classes,
weight 0.5). 1000 steps, AdamW, cosine schedule, batch 32 x 64 bytes; teacher-forced (TF)
per-byte accuracy over the answer region is reported because exact match is knife-edge at this scale.

Command:
```
TORCH_THREADS=1 python run.py stack-aux --steps 1000 --seeds 0,1
```

| Arm | in-dist EM | OOD EM | in-dist TF | OOD TF |
|---|---|---|---|---|
| baseline, seed 0 | 5.5% | 2.5% | 34.35% | 32.88% |
| baseline, seed 1 | 3.5% | 1.0% | 35.75% | 27.75% |
| depth-aux, seed 0 | 0.5% | 0.5% | 28.53% | 23.99% |
| depth-aux, seed 1 | not run (host saturation killed the run) | - | - | - |

The auxiliary depth loss converges fast (0.07 nats by step 700), which is the diagnosis:
stack depth is trivially decodable from the byte prefix itself, so the head has nothing to
teach the trunk. The measured cost - in-distribution exact match halved - is what a
competing gradient looks like when the auxiliary target is already solved by surface
statistics.

## Falsifiable predictions

1. A *hard* state target (top-of-stack value mod 10, or the organ's next expected
   nonterminal) improves OOD depth exactness by at least 1.5x over the baseline where
   depth supervision does not. Test: same harness, `aux_state` head over 11 classes
   (10 values + empty), two seeds.
2. The gain, if any, appears first in a linear probe of layer 2-3 (middle-heavy demand),
   not in layer 0 or 7.
3. Supervising the *trace* (the organ's full step sequence) beats supervising the state at
   one position, because a trace is a sequence of hard decisions (see
   `02-serialize-the-computation.md`).

## Expected gain / risk

- Gain if it works: +3-8 points of OOD exactness and better sample efficiency on
  grammar-bound tasks (intent parsing, tool-call arguments) at zero serve cost.
- Risk: the labels are free but *redundant*; the network already learns them from the CE
  loss, and the auxiliary term only reweights. The measured negative is the default
  outcome for easy state.
- Risk: an auxiliary head can dominate the trunk's gradient at small width; keep beta
  small or use a stop-gradient schedule.

## Residual

- One seed for the aux arm; the host was saturated by other jobs for most of the run.
- Only depth was tested; value and nonterminal targets are open.
- The RPN task may be too easy for the state signal to matter: a harder grammar with
  ambiguous parses is the better test bed.
