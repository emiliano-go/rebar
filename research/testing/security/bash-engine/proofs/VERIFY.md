# Verification record - path confinement

Toolchain: `/home/eclipse/.elan/bin/lean` version 4.37.1 (x86_64 Linux,
commit 6be762c4), Lake 5.0.0-src. No mathlib: only the core library.

Run from this directory:

```
~/.elan/bin/lean Confinement.lean
echo $?   # 0
```

The file compiled in this session with exit code 0, no errors and no
warnings. There is no `sorry` in it.

## What is proved

| Theorem | Statement |
|---|---|
| `step_prefix` | one normalization step only appends, so the accumulator is a prefix of the result |
| `norm_prefix` | if `norm root rel = some p` then `root <+: p` - every resolved path is below the root |
| `norm_no_dotdot` | if the root has no `..` and `norm root rel = some p` then `p` has no `..` |
| `normPlan_prefix` | every path of a normalized multi-step plan is below the root |
| `normPlan_no_dotdot` | no path of a normalized plan contains `..` |

`step_no_dotdot` is the helper that carries the second invariant across one
step (the step either refuses `..`, skips `.`, or appends a component that is
not `..`).

The model is the lexical normalizer the engine uses before any filesystem
call. Symlink refusal is a run-time property of the `O_NOFOLLOW` dirfd walk
and is tested in `tests/test_engine.py` (`TestSymlinks`), not modelled here.

## Axiom audit

`#print axioms` on the headline theorems reports only the standard axiom:

```
'BashEngine.norm_prefix' depends on axioms: [propext]
'BashEngine.norm_no_dotdot' depends on axioms: [propext]
'BashEngine.step_prefix' depends on axioms: [propext]
'BashEngine.normPlan_prefix' depends on axioms: [propext, Classical.choice]
'BashEngine.normPlan_no_dotdot' depends on axioms: [propext, Classical.choice]
```

`Classical.choice` appears only in the list/option case analysis of the plan
theorems; there is no `sorryAx` and no custom axiom.

## What is not proved

- The Python implementation is not extracted from this model; the two are
  kept in agreement by the unit tests (`TestAdversarial.test_traversal`,
  `TestSymlinks`), not by a refinement proof.
- The run-time symlink walk, TOCTOU freedom of the dirfd protocol, and the
  journal/undo logic are outside this model. So is plan execution: the Lean
  model covers normalizing every step's path, not the shadow preview or the
  transactional rollback, which are tested in `tests/test_plan.py`.
