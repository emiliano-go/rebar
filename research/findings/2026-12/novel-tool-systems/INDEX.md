# Novel tool systems - index

Research breakthrough scan on tool/function calling, multi-turn stateful tool
use, parallel and multi-call planning, live APIs, schema adaptation, and
tool-use data/harnesses. 2026-12-20. Outputs are research notes, prototypes and
proofs only: no product code was edited, no model server or GPU was used.

## Methods

| # | Method | Status | Artifact | Headline result | Est. BFCL overall |
|---|---|---|---|---|---|
| 1 | [WCCP: witness-carrying call plans](01-witness-carrying-call-plans/README.md) | Rust prototype + Lean | `research/prototypes/tool/wccp`, `CallMultiset.lean`, `Scheduling.lean` | success 74.1% -> 78.9%, 0 vs 461 invalid calls, 0 vs 151 unconfirmed destructive | +1.5 to +4.5 pp |
| 2 | [SSR: speculative state replay](02-speculative-state-replay/README.md) | Rust prototype + Lean | `research/prototypes/tool/ssr`, `StateReplay.lean` | success 26.5% -> 41.6%, 0 vs 6,983 leaked failed batches | +1.7 to +3.3 pp on top of replay |
| 3 | [SATR: typed schema repair](03-typed-schema-repair/README.md) | Lean | `Repair.lean` | repair-path soundness, absorbing `any`, min-cost selection | +1.7 to +3.3 pp (live) |
| 4 | [CMTP: counterfactual-minimal plans](04-counterfactual-minimal-plans/README.md) | Lean | `Minimality.lean` | 1-minimal fixpoint, <= k+1 passes, O(k^2) simulations | +0.5 to +1.5 pp |

Estimates use the official v3 aggregation `overall = mean(non_live, live,
multi_turn)` and are hypotheses transferred from related work, not measurements
on Rebar. The only measured numbers are the synthetic prototype benchmarks.

## Research base

- 22 arXiv query formulations; 9 completed before HTTP 429; **368 unique
  candidates** screened by title/abstract.
- 48 downloaded and digested; **34 read** (abstract + head + result/claim
  lines); **8 read deep** into mechanism sections.
- Prior findings under `../tool-calling`, `../breakthrough-bfcl`,
  `../agents-planning`, `../cross-domain` read first as context.
- Details and the full candidate list: [papers-read.md](papers-read.md).
  Cross-paper matrix and gap map: [synthesis.md](synthesis.md).

## Prototypes

`research/prototypes/tool/` - two offline Cargo projects, 15 unit tests total,
deterministic CPU benchmarks vs baselines (see the prototypes README).

## Proofs

`research/proofs/tool/` - five Lean 4 files, no mathlib, no `sorry`, all exit 0:

| File | Proves |
|---|---|
| `CallMultiset.lean` | checker soundness/completeness, order invariance |
| `Scheduling.lean` | chain span lower bound, span <= calls, per-node edge cost |
| `StateReplay.lean` | replay determinism/composition, rollback preservation, no partial commit, budget work bound |
| `Repair.lean` | repair-path soundness, absorbing `any`, min-cost choice |
| `Minimality.lean` | 1-minimal fixpoint, length monotonicity, linear pass bound |

Axiom audit and exact compile commands: `research/proofs/tool/VERIFY.md`.

## Novelty statement

Novelty is relative to the corpus scanned here and the prior findings
directories. WCCP combines whole-turn multiset exactness, dependency levels and
per-argument witnesses into one pre-execution certificate; SSR combines
speculative replay with all-or-nothing commit and bounded rollback; SATR treats
drift errors as typed constraints with a checked repair relation; CMTP certifies
both necessity and goal coverage of a plan. Individual ingredients have prior
art (CGAP, StateForge, StateAlign, CAREFUL, SchemaShield, EffectWorld, TwinCheck);
the systems are new combinations, not new primitives. No claim of absolute
priority is made.

## Residual

- No real BFCL run: every effect estimate is unmeasured. The next cheapest
  measurement is WCCP on a cached BFCL parallel subset (checker + count errors),
  then SSR on the official multi-turn simulator.
- Scale transfer to a 3.08M byte-level model is unverified; 2612.28037 and the
  prior scans suggest small models may not consume structured state at all.
- Certificate emission cost: the model must produce counts, spans and edges.
  A grammar-constrained header is a prerequisite, not part of this work.
- The Rust prototypes are not refined against the Lean models; the proofs are
  about the abstract algorithms.
- Discovery was rate-limited on 13 of 22 queries; MCP/state-machine/verifier
  clusters are covered mostly through prior findings.
