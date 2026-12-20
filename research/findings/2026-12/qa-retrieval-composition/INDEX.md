# QA / Retrieval / Composition / Verification findings - December 2026

Ranked by promise (expected effect on Rebar's LME/BFCL walls) and confidence
(how many independent papers support it). Each folder has `README.md`,
`sources.md` (IDs, dates, URLs, quoted numbers) and `experiments.md`.

| # | Finding | Promise | Confidence | Targets |
|---|---|---|---|---|
| [11](11-reader-view-compilation/) | Reader-view compilation: same evidence, different rendering changes answers by 3-42 points; standing rules block, claim bundles, IDs, per-message dates | High | High (5 papers) | preference, MS, temporal; answer reading |
| [06](06-temporal-version-grounding/) | Temporal grounding: version-aware index + date-conditioned retrieval + per-message dates + date normalizer | Very high | High (5 papers) | temporal, knowledge update |
| [08](08-verifier-strength-arbitration/) | Verifier strength/independence decides selection; symbolic checks when validity is decidable; self-verification loses | High | High (6 papers) | BFCL args, multi-sample repair |
| [04](04-retrieval-channels/) | Cheap extra channels over existing representations: token-level sparse matching, entity links, graph/spectral expansion | High (retrieval) | Medium-high (4 papers) | temporal, MS, multi-hop |
| [01](01-coverage-vs-utilization/) | Coverage is not utilization: measure both separately before attributing failures | High (diagnostic) | High (6 papers) | all |
| [03](03-source-normalized-budget/) | Normalize budget to source units; cap 2-3 rather than 1; set-valued gold | Medium-high | Medium-high (2 papers + local experiment) | MS, knowledge update |
| [02](02-set-level-selection-packing/) | Set-level joint scoring + expected-utility knapsack packing beats pointwise top-k | Medium-high | High (5 papers) | MS, temporal |
| [05](05-query-decomposition-expansion/) | Decompose into requirements, retrieve per requirement, select, expand once; train the sub-skill | Medium | Medium (4 papers) | multi-hop, temporal, preference |
| [07](07-preference-applicability/) | Preferences need applicability (setting/topic/target/goal) and a standing-rules renderer | Medium | Medium (4 papers) | preference, rubric |
| [13](13-atomic-fact-composition/) | Compose/verify at atomic-fact level while keeping clause structure; verify against source spans | Medium | Medium (5 papers) | composed answers, preference |
| [09](09-abstention-selective-risk/) | Abstention as selective risk over process features + counter-evidence probe, conformally calibrated | Medium | Medium (5 papers) | abstention, unanswerable |
| [10](10-judge-measurement-reliability/) | Judge variance (2-9 points) can exceed system deltas; floor-normalize, multi-judge, audit | High (eval) | High (7 papers) | measurement |
| [12](12-minimal-memory-ingestion/) | Keep raw append-only evidence; construction must earn its cost at matched tokens | High (decision) | High (6 papers) | answer reading, temporal |

## Suggested order of work

1. Instrument coverage vs utilization (01) on the next LME run - one day, decides everything else.
2. Reader-view compiler (11) and temporal versioning (06) - the two largest expected answer-side effects.
3. Deterministic verifier tier (08) for BFCL arguments.
4. Token-level retrieval channel (04) if coverage is the binding constraint.

## Residual

- No local GPU/model server was used; no LME predictions were available in the
  repo, so the only executed experiment is the source-normalization IR study in
  finding 03 (CPU, real corpus). Other experiments are specified plans.
- Papers read at abstract/result level only: 2606.00029, 2611.25705, 2612.05422.
- Preference benchmark paper 2603.23231 (PERMA) was fetched but not read.
