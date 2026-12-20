# Novel memory systems - index

Scan date: 2026-12-20. Scope: memory / retrieval / answer formation /
long-term-memory systems for Rebar, arXiv 2025-12-20 to 2026-12-20 with
foundational works. 289 papers recorded in [papers-read.md](papers-read.md),
50 read in depth. Outputs: four candidate systems, two Rust prototypes, two
Lean 4 proof files.

Ranked by expected value for Rebar (promise x confidence at 3.08M parameters),
not by paper prestige.

| # | Candidate | One-line claim | Built | Promise | Confidence |
|---|---|---|---|---|---|
| 1 | [02 - Support-typed revocation memory](02-revocation-typed-memory/README.md) | Revocation is support pruning, not deletion; the read path is noninterferent | Rust + Lean | High | High |
| 2 | [01 - Certified budgeted retrieval](01-certified-retrieval/README.md) | Return the exact set plus a checkable proof of what was not examined, under a byte budget | Rust + Lean | High | High |
| 3 | [03 - Certainty-gated memory](03-certainty-gated-memory/README.md) | Abstain only when the uncertainty is decision-critical | Specified | Medium-high | Medium |
| 4 | [04 - Use-time adjudication](04-use-time-adjudication/README.md) | A verifiable `(adopt, entity, version, scope)` tuple before answering | Specified | Medium-high | Medium |

## Why this ranking

1. **STRM (02)** attacks the largest measured error family - use-time and
   version failures - with a mechanism that needs no model training, and its
   prototype shows a clean 40/20/40 -> 0/0/0 improvement over writer deletion.
   Its support-set extraction cost is the main open risk.
2. **CBR (01)** is the cleanest measured win (54.8x fewer exact scores at k=10,
   zero certificate violations) but improves cost and auditability, not reader
   accuracy directly.
3. **CertGate (03)** has the strongest conceptual argument (decision-criticality
   as the abstention signal) but needs a criticality signal and calibration data
   that do not exist yet.
4. **UTAP (04)** is the most direct attack on version confusion but depends on
   structured output from a 3.08M model, which is unproven.

## Synthesis

Seven cross-paper conclusions are in the [overview README](README.md). The three
that matter most for Rebar's current numbers:

- **The pool is the certificate.** Rebar's 17.8% fused-pool gold recall and 0.7%
  answer-in-pool are unclassifiable without per-query bounds: a missing answer
  could be never-retrieved or pruned. CBR makes that distinction checkable.
- **Coverage .704 vs utilization .32 is an answer-status problem.** More
  evidence does not help if the reader cannot decide which version applies.
  STRM and UTAP target exactly that decision.
- **At 3.08M parameters, deterministic protocols beat learned memory policies.**
  The transferable half of the memory literature is typed records, support
  semantics and certificates, not RL over memory operations or activation
  steering.

## Residual

- No model run: no LME/BFCL measurement was produced. All expected effects are
  predictions with stated falsifiers.
- The scan is keyword-relevance sampled; 50 of 289 papers were read beyond the
  abstract.
- The Rust benchmarks use synthetic clustered data; certificate soundness is
  independent of the data, speedup is not.
- Lean models are abstractions with explicit hypotheses (sound bounds, support
  lists); see `research/proofs/memory/README.md` for which results are
  conditional.
