# 13 - Teacher distillation into a sub-100M memory-efficient model: blocker and runnable design

**Confidence:** high for the blocker (checked on this host), medium for the design.
**Promise for Rebar:** high if a PLE student checkpoint is made available; nothing can be
trained against it from this checkout today.

## Mandate

Distil a stronger local teacher into the 50M per-layer-embedding (PLE) architecture, and
find the optimal token budget. No external paid API, no secrets, no duplicate training of
another agent's arms.

## Exact blocker (checked 2026-12-21)

1. **No 50M PLE student checkpoint exists locally.** `/data/agent-work` has no PLE
   worktree (`ls -d /data/agent-work/*ple*` is empty) and `/data/ornith-byte` has no PLE
   checkpoint. The PLE scaling work is another agent's; I must not duplicate its arms.
2. **No loadable stronger teacher exists in this checkout.**
   - `/data/ornith-byte/rebar8_v6_clean.pt` is loadable with `model/loader.py`
     (3,079,826 parameters, the same architecture as the shipped arm), but it scores
     **9.4540 BPB** on the held-out documentation corpus (8 batches of 8 x 192 bytes,
     seed 0). That is near-uniform and far worse than the 467k-parameter students trained
     here (2.0 BPB), so it cannot teach them anything.
   - `/data/ornith-byte/dab_d384.pt` is a strong 19,153,408-parameter byte model
     (`arch: Loom6`, `d 384`, `layers 8`, `heads 12`, recorded `val_ce 0.9862`), but the
     Loom6 model code is not in this checkout (`grep -rl "class Loom"` over the repository
     finds nothing), so it cannot be instantiated without reimplementing it from the state
     dict.
   - `/data/ornith-byte/x39_notebook.pt` is 12,873,892 parameters, d256, with no recorded
     architecture metadata.

The check commands:
```
ls -d /data/agent-work/*ple*        # empty
grep -rl "class Loom" --include=*.py /home/eclipse/Documents/GitHub/rebar   # empty
```

## Runnable design (pre-registered, ready when a PLE checkpoint lands)

**Question.** How much of a stronger teacher's gain survives byte-clock distillation into
a PLE student, and how does it scale with the number of distilled bytes?

**Arms** (all share the student init, data order and evaluation):
- `S0`: student trained with CE only on B bytes.
- `S1`: student trained with CE + temperature-2 forward KL to the teacher on the same B bytes.
- `S2`: `S1` with top-64 teacher logits only (the byte-clock interface from the sibling
  `small-models-heads/10` finding, which is also the cheapest to cache).
- `T`: teacher alone, for the ceiling.

**Controls.** Same student shape across arms; the teacher's logits are precomputed once on
a fixed byte stream and cached (no teacher FLOPs in the loop); matched total bytes and
matched student optimizer steps. The CE-only arm gets the same bytes, so the comparison is
the *interface*, not more data.

**Token budget.** B in {1M, 4M, 16M, 64M} bytes with the student step count adjusted so
every arm sees the same number of bytes; report BPB as a function of B and fit
`BPB(B) = c + k B^-alpha` to locate the knee. Prediction from the local capacity results:
the knee is where the student's dense baseline stops improving, expected early (the 467k
student is at 1.56 BPB by 4,800 steps / ~19M bytes).

**Pre-registered gates** (doc-level held-out BPB, 3 seeds):
- keep `S1` if mean BPB `<=` `S0` mean - one seed spread;
- kill `S1` if `>=` `S0` mean (distillation does not help at this scale, matching the
  RL/self-distillation fragility evidence);
- `S2` is a Pareto question: equal BPB at <= 25% of the target storage.

**Metrics.** Held-out BPB (every contiguous 192-byte chunk), plus teacher-forced top-1
agreement with the teacher and student-to-teacher KL. Report per-seed values, not means
alone.

## Evidence from the literature

- **Harness-aware distillation for small agents (2610.02858)** - when the harness stays in
  place, the student only needs the abilities the harness cannot provide; distillation
  should target those.
- **Better harnesses, smaller models (2607.08938)** - small models in a frontier harness
  can match far larger ones on routine business tasks.
- **COGENT (2612.30374)** - co-evolves the privileged-information generator with student
  feedback for on-policy self-distillation.
- **Contrastive distillation (2612.30771)** - whether contrastive distillation helps
  depends on the student architecture, not only the teacher.
- **FactorEngram (2609.35578)** - factorized n-gram memory with basis-level gating is the
  PLE-side design to test the student against.
- **Byte-clock distillation (sibling `small-models-heads/10`)** - for a byte student,
  distil on the byte clock at subword endpoints with compact top-k targets.

## Coordination with PLE scaling

The PLE scaling agent owns the student architecture and its arms. I should not train a PLE
model. The non-duplicating split is: they provide the checkpoint and the architecture
code; this experiment provides the *distillation interface and token-budget curve*, run on
their checkpoint with their config, caching teacher logits offline. No arm of theirs is
repeated because none of these arms exists yet.

## Measured / modeled / open

- **Measured:** the local checkpoint inventory and parameter counts; the 3.08M arm's
  9.4540 BPB on the documentation corpus (so it is not a teacher); the corpus size.
- **Modeled:** the token-budget knee and the expected distillation gain (from the
  literature above, not measured here).
- **Open:** whether a PLE student exists at all on this host; whether the Loom6 teacher can
  be run; the actual BPB deltas.

## Residual

- The 50M PLE architecture is referenced from the mandate, not from a local artifact.
- The teacher inventory is limited to /data/ornith-byte; other agents' worktrees were not
  exhaustively searched for large checkpoints (882 directories).
- No new mathematical claim arose this cycle, so no new Lean file: the existing three
  (`engram_keys`, `ternary_qat`, `workspace_causal`) were re-checked and exit 0.
