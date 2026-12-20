# 04 - Ledger closure is a proof object, not a status flag

**Claim.** An agent that accepts an answer because its plan ledger "looks complete" is
asserting, not verifying. Closure of an AND/OR obligation tree is decidable, and a
short-circuiting checker can be proved sound *and* work-bounded: if the checks at the leaves
are truthful, any accepted root is true, and the number of visited nodes never exceeds the
tree size. A ledger should therefore carry a closure certificate, not a status.

**Confidence.** High for the Lean result, medium for the transfer to BFCL (no Rebar run).

## Novelty versus prior work

- LedgerAgent ([2606.20529](https://arxiv.org/abs/2606.20529)) records observations in a
  ledger and has a deterministic controller verify environment-changing calls against
  recorded facts and policies; pass^1 35.8 to 51.3.
- Task-Decoupled Planning ([2601.07577](https://arxiv.org/abs/2601.07577)) decomposes into a
  DAG of subgoals with scoped contexts to prevent local errors from propagating.
- Contract2Tool ([2606.07904](https://arxiv.org/abs/2606.07904)) learns preconditions,
  effects, risk and cost; learned contracts reach 0.980 downstream success versus 0.990 for
  gold ones.
- Prefix Executability ([2610.40444](https://arxiv.org/abs/2610.40444)) shows final success
  hides non-executable prefixes, and that explicit pre-execution plan checking improves
  executable-prefix survival.
- OpenProver ([2607.09217](https://arxiv.org/abs/2607.09217)) closes the loop by having Lean
  check the generated proof.

Difference: the scanned work checks ledger entries against facts or measures prefix
executability empirically. This finding proves the *closure rule itself*: soundness of an
AND/OR checker with leaf certificates, together with a node-visit bound. That is the property
a 3M model needs, because it cannot be trusted to notice that a sub-obligation was never
discharged - but a checker can.

## Mechanism

An obligation is a binary tree:

```
Tree ::= leaf i | and2 l r | or2 l r
```

A check answers a leaf (`none` = no answer). `runW test k t` executes with `k` fuel,
short-circuits (a false left child of AND skips the right), and returns `(value, visited)`.
Accept iff the root returns `true`.

- **Soundness**: if every leaf answer is truthful, the returned value equals the truth value.
  So acceptance implies the root obligation holds, *whatever the model believed*.
- **Work bound**: visited nodes `≤ size t`, so the certificate costs no more than reading the
  tree once, and short-circuiting only reduces it.
- **Termination**: structural recursion on subtrees with fuel strictly decreasing.

The typed-ledger part (an obligation of demand type `count` cannot be discharged by a check of
type `preference`) is a design requirement layered on top: the tree is untyped in the proof,
and typing would be an additional soundness case, not a different theorem.

## Evidence

- Lean 4 (`research/proofs/reasoning`, `lake build` exit 0):
  - `runW_spec`: `runW test k t = some (b,w)` and truthful leaves imply
    `eval T t = b ∧ w ≤ size t` - soundness and work bound in one induction.
  - `run_sound`: the value-only projection is sound.
  - Axiom audit (`lake env lean Axioms.lean`): only `propext`, `Classical.choice`,
    `Quot.sound`.
- Rust: `research/prototypes/reasoning/demand-ledger` - 4 tests pass, `results/bench.md`.
  2000 tasks per cell, 5 leaves, binary AND/OR trees, budget = allowed leaf checks.
  - With perfect checks, **0 unsound accepts** in every policy and budget (the theorem,
    exercised), and tests never exceeded tree size.
  - Visited/size at budget 8 is 0.27-0.41 for all policies (short-circuiting is real).
  - Mass-ordered repair vs left-to-right solved rate: budget 1: .197 vs .139; budget 2:
    .325 vs .264; budget 3: .380 vs .378; budget 4: .428 vs .466; budget 6: .492 vs .505;
    budget 8: .512 vs .487. So the ordering helps at very small budgets and can hurt in
    the middle - it is not a free win.
  - With noisy checks (noise 0.25) unsound accepts appear: at budget 1, mass ordering
    accepts 26 false roots against 8 for left-to-right while solving more (.183 vs .130),
    so its unsound share of accepts is 12.4% against 5.8%. Better targeting also amplifies
    leaf lies. This is exactly the leaf-truthfulness caveat.

## Falsifiable predictions

1. On BFCL multi-turn, gating accepts on closure-checked roots reduces invalid calls to
   zero by construction; the measured effect should be a rise in multi-turn score of 2-5 pp,
   and no change on single-turn.
2. Short-circuit work is strictly below tree size whenever a failing obligation is found
   early; measured visited/size is 0.27-0.41 at budget 8 (confirmed), and the prediction for
   real traces is below 0.7.
3. If the closure check is added but the ledger still accepts untyped obligations, the error
   rate will not improve - the check is necessary, not sufficient.
4. If a model's self-reported plan completion is used instead of the checker, it will be
   overconfident on exactly the runs where a sub-obligation was silently dropped (the quiet
   failure of [2610.10062](https://arxiv.org/abs/2610.10062)).

## Expected effects on Rebar

- BFCL: +2 to +5 overall if the multi-turn section (one third of the official mean) moves
  6-15 pp. The mechanism is error prevention, not capability.
- LME: neutral for single-shot, positive for multi-session if the session table is an AND of
  per-session obligations.
- Measurement: "unsound accepts" becomes a countable, zero-by-construction quantity instead
  of a judge's opinion.

## Risks

- Leaf truthfulness is assumed. A ledger with a lying verifier is only as sound as its leaves
  (this is finding 02's admission problem, and [2609.35677](https://arxiv.org/abs/2609.35677)
  shows verifier errors are the binding constraint).
- The AND/OR model does not cover values, only truth; a count obligation needs arithmetic
  checks, which would be a separate leaf language.
- Fuel is per-branch, so the proof bounds span, not the total work of an expanding DAG; a
  shared sub-obligation cache would need a different argument.
- No empirical measurement at 3M parameters.

## Sources

- https://arxiv.org/abs/2606.20529, https://arxiv.org/abs/2601.07577,
  https://arxiv.org/abs/2606.07904, https://arxiv.org/abs/2610.40444,
  https://arxiv.org/abs/2607.09217, https://arxiv.org/abs/2610.10062,
  https://arxiv.org/abs/2609.35677
