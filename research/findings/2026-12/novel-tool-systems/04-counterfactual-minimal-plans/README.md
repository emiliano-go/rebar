# 04 - CMTP: counterfactual-minimal tool plans

**Status:** method write-up and Lean development `research/proofs/tool/Minimality.lean`
(1-minimality and pass bound). No Rust prototype.

## Claim

A tool plan should ship with a two-sided justification certificate: every call
is *necessary* (removing it makes the goal unreachable, by simulation) and
every goal atom is *covered* (some retained call establishes it). Redundant
calls and missing calls become checkable properties of the plan, not
post-hoc metrics.

## Novelty vs prior work

- **CAREFUL-Bench [2611.02978]** reports redundant reads, duplicate writes and
  surplus steps *after* a run; CMTP certifies minimality *before* execution.
- **CGAP [2610.41040]** guarantees the plan is executable, not that it is
  non-redundant.
- **EffectWorld [2610.35981]** has a replay verifier for effect safety; CMTP
  adds a counterfactual ablation test per call.
- Prior local finding `breakthrough-bfcl/04` established the exact-count
  multiset for parallel calls; CMTP is the complementary direction for
  sequential/multi-turn plans (no missing and no extra calls).
- Tool-pruning work (prior scan) prunes the *registry* before inference; CMTP
  prunes the *plan* after binding.

Novel combination: bidirectional certificate (necessity by ablation + coverage
by goal atoms) with a proved fixpoint property and a quadratic simulation
bound.

## Mechanism

Input: a simulator `exec : State -> Call -> Option State`, initial state `s0`,
goal predicate `sat`, plan `[c0..ck-1]`.

- `reaches p := (foldl exec s0 p).any sat`.
- `removable p i := reaches (p without i)`.
- `minimize p`: repeat full passes; in a pass, remove the first removable call
  and restart; if no call is removable, return `p`.
- Necessity certificate: for each retained `i`, `not (removable p i)`.
- Coverage certificate: for each goal atom `g` in `sat`, a retained call whose
  postcondition implies `g`.

The final pass is what makes the result 1-minimal even when `reaches` is
non-monotone (removing one call can enable another by removing a failing
precondition). The theorem is about the returned plan of a the algorithm that
only returns after a clean pass.

## Falsifiable predictions

| # | Prediction | Measurement |
|---|---|---|
| P1 | Every emitted plan is 1-minimal | exhaustive removal check |
| P2 | On deliberately over-complete plans, >= 15% of calls are removed | calls before/after |
| P3 | No goal atom loses coverage | coverage certificate check |
| P4 | Task success does not decrease after minimization | paired simulator runs |

P1 is proved for the algorithm; P2-P4 need a real planner and are not measured.

## Expected BFCL / LME effects

Fewer redundant calls helps the multi-turn checker indirectly (extra calls are
free in the official checker but cost steps and can corrupt state) and helps
irrelevance/multiple by reducing over-calling. Estimate **+0.5 to +1.5 pp
overall**, mostly multi-turn; the official checker already ignores pure
redundancy, so the direct gain is bounded. LME: fewer wasted retrieval calls,
+0.2 to +0.8 EM, unmeasured.

## Risks

- Greedy minimization is 1-minimal, not minimum-cardinality; it can be far from
  optimal. The claim must stay at 1-minimal.
- Non-monotone reachability makes "removable now" unstable; the clean final
  pass costs one extra full pass (still O(k^2) simulations).
- Ablation under a deterministic simulator ignores alternative valid paths:
  a call may be removable only because another call can do its job with
  different arguments (StateForge's reference-matching critique
  [2611.38108]).
- Coverage is syntactic unless the postcondition model is right.

## Lean development

`Minimality.lean` models goal reachability abstractly as `List Call -> Bool`,
defines index removal, a pass, and a fuelled minimiser, and proves:

- `pass_clean`: an unchanged pass means every single removal fails.
- `minimize_length_le`: minimisation never lengthens the plan.
- `minimize_fixpoint`: the returned plan is 1-minimal, with no monotonicity
  assumption on reachability.
- `runs_le`: at most k+1 passes for a plan of length k; each pass performs at
  most k simulations, so the total is O(k^2).

Compilation: `lean Minimality.lean`, exit 0, no `sorry`; axiom audit in
`research/proofs/tool/VERIFY.md`.
