# Memory-organ scan - index

Scan date: 2026-12-19. Scope: long-horizon conversational and agent memory
architectures and organs, arXiv 2025-09 to 2026-12 with priority on 2026-09..
2026-12, plus foundational late-2025 work. 13 findings, each in its own folder
with `README.md`, `sources.md`, `experiments.md`.

## Ranked findings

| # | Finding | Promise | Confidence | Effort | Most likely to move |
|---|---|---|---|---|---|
| 1 | [10 - Coverage is the binding constraint](10-coverage-vs-utilization/README.md) | very high | high | low (instrumentation) | LME EM/F1 by directing investment |
| 2 | [01 - Authority is a hard gate, separate from utility](01-authority-separate-from-utility/README.md) | high | high | medium | LME knowledge-update/temporal, MAB CR |
| 3 | [02 - Explicit supersession lifecycle](02-supersession-lifecycle/README.md) | high | high | medium | state tracking, contradiction, multi-session |
| 4 | [05 - Measurement variance and audits](05-measurement-variance-and-audits/README.md) | very high | high | low-medium | trust in every other number |
| 5 | [03 - Verbatim substrate, structure beside it](03-verbatim-substrate-read-time-interpretation/README.md) | high | high on retention | medium | long-horizon robustness, reader upgrades |
| 6 | [07 - Fast judge gate (System 1)](07-fast-judge-gate/README.md) | high | high on split | medium | recall at fixed precision, latency |
| 7 | [13 - Abstention is its own organ](13-abstention-answerability/README.md) | high on slices | high | low-medium | LME abstention, LoCoMo Cat 5 |
| 8 | [04 - Equal-budget, baseline, denominator controls](04-equal-budget-and-baseline-controls/README.md) | high | high | low | prevents false wins |
| 9 | [06 - Set-level evidence selection](06-set-level-evidence-selection/README.md) | medium-high | high framing | medium-high | multi-session, temporal, tokens |
| 10 | [11 - Preference belief state](11-preference-belief-state/README.md) | medium-high | medium | medium | PersonaMem-style, preference slice |
| 11 | [12 - Segmentation, consolidation, cost](12-segmentation-consolidation-cost/README.md) | medium | medium | medium | storage/latency at near-equal accuracy |
| 12 | [08 - Multi-hop composition](08-multi-hop-composition/README.md) | medium-high | high on problem | high | MAB CR-MH, bridge/compare questions |
| 13 | [09 - Provenance-typed store invariants](09-provenance-typed-store-invariants/README.md) | medium (product), low (benchmark) | high | medium | deletion/privacy/audit, not scores |

`Promise` is expected metric effect for Rebar times implementability; it is a
judgment, not a measured quantity. `Confidence` is how well the cross-paper
evidence supports the claim.

## Three synthesis-level observations

1. **The strongest recurring split is access vs use.** Papers that decompose
   memory into coverage (did sufficient evidence arrive) and utilization (was it
   used) consistently find the coverage spread larger: MAB coverage 19-45% vs
   utilization 80-90% (2610.30755); path coverage 9.6-62.3% vs value coverage high
   (same); LoCoMo Cat 5 failures with gold turns present in 155/156 cases
   (2612.04831). This points Rebar's next effort at recall and retention, not
   prompt polish.

2. **Validity is a state, not a score.** The papers that make supersession,
   revocation, authority and conflict explicit and resolve them at query time
   beat systems that overwrite or append-only, and the effect can be as large as
   falling *below* no memory (TEPA 0.210 vs 0.309) or 100% -> 44.6% from one
   obsolete statement (2610.36308). Rebar's imprint already has supersession and
   validity windows; the gap is hard admission, propagation across hops, and an
   authority separate from ranking.

3. **Structure must sit beside the evidence, not replace it.** The information
   argument (Mnemon's DPI), the equal-budget failure of summary indexes
   (Proxiima), the strength of raw-history baselines (RAW-RAG, ReFind) and the
   successes of query-time relations (MemoryLACE) all point the same way:
   immutable verbatim records plus rebuildable indexes plus query-time
   interpretation.

## Residual gaps

- **State-space / recurrent memory** is represented only by LSTMem (and a
  linear-attention paper downloaded but not read); I did not find a strong
  2026-09..12 paper with measured long-horizon results that changes the picture.
  The survey's latent/parametric memory sections cover the classical references.
- **Benchmarks:** LongMemEval, PersonaMem-v2/v3 and MemBench were read;
  LoCoMo and BEAM original papers were not in reach of the searches in this
  session (they appear through systems that use them). Numbers attributed to
  them here come from the systems' own tables, which is how the literature
  usually reports them anyway.
- **Multi-agent / shared memory** was screened but not developed into a finding;
  the computer-architecture position paper (2603.10062) and MIRIX-2.0 suggest it
  deserves its own scan.
- **Security**: memory poisoning (GhostWriter, ShadowMerge) is noted as a risk,
  not analyzed. It is a full finding of its own.
- **Rebar-specific**: I did not run Rebar's model on any benchmark (no local
  model serving in scope). The one executed experiment is a CPU-only
  scale-invariance simulation in finding 01; everything else is a plan grounded in
  the papers' reported numbers.
