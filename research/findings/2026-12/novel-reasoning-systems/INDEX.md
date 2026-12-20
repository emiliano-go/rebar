# Novel reasoning systems - December 2026

Third-order scan: 155 sources recorded from 44 web queries, 39 read deeply
(`papers-read.md`), crossed against the sibling scans under `research/findings/2026-12/`
(reasoning-thinking, agents-planning, breakthrough-lme, cross-domain), then reduced to
four findings that each have a machine-checked or measured result.

What is different from the sibling scans: those asked *what does the literature say*.
This one asks *what can be proved*. Every finding below either has a Lean 4 theorem or a
deterministic Rust benchmark (usually both), under
`research/proofs/reasoning/` and `research/prototypes/reasoning/`.

Ranked by promise x confidence for Rebar (3.08M byte-level model plus deterministic organs;
LME EM .2511 / F1 .3445, local judge .3532, independent judge sample 51.3%; BFCL official
26.97%).

| # | Finding | One-line claim | Machine-checked part | Promise | Confidence |
|---|---|---|---|---|---|
| [01](01-obligation-typed-allocation/README.md) | Obligation-typed certified allocation | Allocate checks over typed obligations; stop when no check can improve the Lagrangian bound | `stop_bound`, `stop_lagrangian`; Rust greedy-vs-DP, 0/18,160 stop violations | Very high | High (theory), medium (transfer) |
| [02](02-one-determinant-two-decisions/README.md) | One determinant, two decisions | `ad-bc` decides both capture-recapture bias direction and whether a second verifier is worth gating on, with opposite readings | `lp_bias`, `lp_bias_strict`, `lp_overestimates`, `gate_iff`; Rust on 120 real LME rows | High | High |
| [03](03-recall-certificate/README.md) | Recall certificate, not recall estimate | Pool recall is unidentifiable without an audit; a 5% audit recovers the size estimate and the bias sign | Rust simulation, 300 replicates x 15 cells; Lean sign theorems | High (measurement) | High (sim), medium (real pool) |
| [04](04-ledger-closure/README.md) | Ledger closure is a proof object | Accept only on a checked AND/OR closure; checker is sound and visits at most the tree size | `runW_spec`, `run_sound`; Rust 4 tests, 0 unsound accepts with perfect checks | High (BFCL) | High (proof), medium (transfer) |

## The composed system: a proof-carrying controller

The four parts are one loop, which is the actual proposal:

1. **Type the question** into obligations (demands: count, sum, supersede, preference,
   argument slot).
2. **Certify the pool** (03) before ranking it: audit until the recall interval excludes the
   target or the sign is known. Do not select over an uncertifiable pool.
3. **Allocate checks** (01) across obligations by certified marginal gain per cost, admitting
   a view only if its joint-error table passes the gate test (02).
4. **Close the ledger** (04): accept only when the AND/OR tree returns `true` with truthful
   leaves, and carry the visited-node bound as the cost.

Each step has a proof of the property it relies on, and each proof states its assumption
(conditional independence for 01, truthful leaves for 04, uniform audit frame for 03).

## Cross-paper patterns

1. **The verifier is the ceiling, and its error is correlated.** Nine judges are worth ~2
   independent votes ([2605.29800](https://arxiv.org/abs/2605.29800)); imperfect verifiers
   let reward rise while correctness falls ([2609.35677](https://arxiv.org/abs/2609.35677));
   best-of-N can get worse with more budget ([2610.34375](https://arxiv.org/html/2610.34375)).
   Every finding here prices a verifier instead of counting it.
2. **Selection beats generation at this scale, but selection is capped by the pool.**
   SLM top-k selection matches 8-path self-consistency ([2604.26940](https://arxiv.org/abs/2604.26940));
   majority voting can flip correct greedy answers to wrong in 3-10.5% of prompts
   ([2611.11201](https://arxiv.org/abs/2611.11201)). Hence 03 before 06-style ranking.
3. **Formal certificates are becoming practical for small components.** Lean-checked
   proving agents ([2607.09217](https://arxiv.org/abs/2607.09217)), PL metatheory at 90+/100
   tasks ([2612.24169](https://arxiv.org/abs/2612.24169)), seL4 at 51.67% on 660 theorems
   ([2602.08384](https://arxiv.org/abs/2602.08384)). The proofs here are small but complete:
   `lake build` exit 0, axiom audit clean.
4. **Submodularity is the shared language, with a known gap.** Greedy is near-optimal under
   cardinality and can be 51% off under other constraints
   ([2612.12148](https://arxiv.org/abs/2612.12148)); the separable case is exactly optimal
   here (300/300 in Rust). Use the proof to know which case you are in.

## Contradictions and tensions

- **Positive correlation helps certification and hurts admission** (02). The same
  `ad-bc > 0` makes LP conservative for the pool and makes the second view useless as a gate.
  A system cannot have both without paying for a more independent view.
- **The union bound is sound but can be vacuous.** At m=6 obligations with 5 views the
  certificate is negative in 16/100 random instances (01). More obligations make the *bound*
  worse while the true conjunction may be fine.
- **Audits are unbiased but expensive; LP is cheap but needs `d`.** The audit solves the
  identification problem and costs a fraction of the frame (03), but a pool-only pipeline
  cannot pay it, which is why the decision rule has to be explicit.
- **Short-circuiting saves work but makes the worst case the same.** The bound `w <= size`
  is tight only when nothing short-circuits (04).

## Executed evidence

- Rust, `research/prototypes/reasoning/`:
  - `cascade-alloc`: 5 tests pass; benchmarks B1-B5 in `results/bench.md` (allocation vs DP,
    stop-rule brute force, union-bound slack, real LME admission table).
  - `recall-cert`: 5 tests pass; 15-cell simulation in `results/bench.md`.
  - `demand-ledger`: 4 tests pass; 72-cell policy benchmark in `results/bench.md`.
- Lean 4, `research/proofs/reasoning/`: `lake build` exit 0 (13 jobs); 8 headline theorems;
  `lake env lean Axioms.lean` shows only `propext`, `Classical.choice`, `Quot.sound`; no
  `sorry`.

## Residual

- No Rebar model was run (no local model server in this session), so no LME/BFCL number was
  produced. Every effect size is transferred from larger-model results and is an upper bound.
- The 3.08M scale is outside the range of every paper read. Capacity cliffs (obligation
  extraction, calibration of per-view errors, ledger conditioning) arrive earlier than in
  the literature.
- The real-data admission table has 120 labelled cases with `d = 0` in both orders; the
  bootstrap probability for the local-first order is 0.648, not significant.
- The recall audit was measured only in simulation; no real pool with known gold was
  available.
- The adaptive audit scheduler in 03 is specified, not implemented.
- The typed-ledger discipline in 04 is a design requirement; the Lean theorem covers the
  untyped AND/OR closure.
- Papers were read via excerpts (abstract, results, limitations); full-text reading was
  limited to the sources where the excerpt tool returned intro/method text.
