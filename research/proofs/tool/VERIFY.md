# Verification record - Lean 4 proofs

Toolchain: `/home/eclipse/.elan/bin/lean` version 4.37.1, Lake 5.0.0-src.
No mathlib: only `Std` from the shipped toolchain.

Run from this directory:

```
lean CallMultiset.lean && lean Scheduling.lean && lean StateReplay.lean \
  && lean Repair.lean && lean Minimality.lean
echo $?   # 0
```

Each file was compiled individually in this session; every command exited 0
with no errors and no warnings. There is no `sorry` in any file (the only
occurrences of the word are in the header comments saying there is none).

## Axiom audit

`#print axioms` on every headline theorem reports only the standard Lean
axioms: `propext`, `Classical.choice`, `Quot.sound` (some theorems need
none or only `propext`). No `sorryAx`, no custom axioms.

| File | Headline theorems | Axioms reported |
|---|---|---|
| CallMultiset.lean | `certifies_count`, `certifies_no_extra`, `certifies_complete`, `countTool_perm` | propext, Classical.choice, Quot.sound |
| Scheduling.lean | `chain_deps_span`, `batchCount_le_sum`, `successors_length_le`, `parallel_single_batch` | propext, Classical.choice, Quot.sound |
| StateReplay.lean | `replay_append`, `rollback_preserves`, `failed_tail_rolls_back`, `budget_preserves`, `budgetWork_le` | propext, Classical.choice, Quot.sound |
| Repair.lean | `pathOk_sound`, `chain_last`, `any_absorbs`, `best_min`, `best_mem` | propext, Classical.choice |
| Minimality.lean | `pass_clean`, `minimize_length_le`, `minimize_fixpoint`, `runs_le` | propext, Classical.choice, Quot.sound (`minimize_length_le` depends on no axioms) |

## What is proved, and what is not

Proved: checker soundness and completeness for the exact call multiset;
order-invariance of multiset counting; the chain lower bound on parallel span;
span <= number of calls; per-expansion edge cost; deterministic replay and
prefix composition; rollback preservation; no partial commit of a failed batch;
budget preservation and a work bound; repair-path soundness and absorbing
`any`; minimum-cost repair selection; 1-minimality of the minimisation
fixpoint and its linear pass bound.

Not proved: that the Rust implementations refine these models; that the
synthetic benchmarks predict BFCL; optimality (minimum cardinality) of the
minimiser; monotonicity of goal reachability. The Rust prototypes are tested
separately (`cargo test`).
