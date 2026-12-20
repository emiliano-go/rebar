# Cross-domain / transferable-mechanisms scan - index

Window: 2025-12-19 to 2026-12-19, prioritizing 2026-09..2026-12 plus foundational
late-2025. Compiled 2026-12-19. Outputs are research notes only; no product code was
edited.

Ranking is by expected value for Rebar (promise x confidence), not by paper
prestige. "Promise" is how much it could move LME/BFCL at 3.08M parameters;
"confidence" is how well the evidence supports the claim.

| Rank | Folder | One-line claim | Confidence | Promise | Expected LME | Expected BFCL |
|---|---|---|---|---|---|---|
| 1 | [01-token-addressable-memory](01-token-addressable-memory/README.md) | Fact recall lives in addressable KV, not recurrent state; load, not distance, destroys it | High | High | Large + | Moderate + |
| 2 | [04-verifier-guided-fusion](04-verifier-guided-fusion/README.md) | Guide with an imperfect verifier stochastically; deterministic beam loses to no guidance once the verifier is noisy | Medium-high | High | Small + | Large + |
| 3 | [02-byte-information-allocation](02-byte-information-allocation/README.md) | Bytes are a compute-allocation choice; spend layers at boundaries and pool the middle | High (model) / Medium (tasks) | High | Small + | Moderate + |
| 4 | [05-retrieve-vs-think-controller](05-retrieve-vs-think-controller/README.md) | Decide when to cross the evidence boundary; expose typed actions and gate prefixes | Medium | High | Moderate + | Large + |
| 5 | [07-tool-calling-eval-validity](07-tool-calling-eval-validity/README.md) | The tool-calling score is partly the evaluator: repeat runs, decompose, validate the scorer | High | High (prevents false optimization) | None | Measurement |
| 6 | [06-write-time-memory-revision](06-write-time-memory-revision/README.md) | Memory needs write-time conflict adjudication, provenance, cascading invalidation and taint | Medium | High | Moderate + | Small + |
| 7 | [09-fast-weight-attribution](09-fast-weight-attribution/README.md) | Prove the organ, not the training, caused the gain: on/off/read-only ablations | High | Medium (enabler) | None | None |
| 8 | [11-coordination-single-coordinator](11-coordination-single-coordinator/README.md) | One coordinator beats a team; specialists return typed artifacts; isolate the critic | Medium-high | Medium | Neutral | Moderate + |
| 9 | [08-editable-weight-organ](08-editable-weight-organ/README.md) | Closed-form edits work for tens of facts, collapse at hundreds; null-space preservation is required | Medium | Medium | Small-moderate + | Small + |
| 10 | [03-shared-cross-depth-memory](03-shared-cross-depth-memory/README.md) | One memory across depth beats per-layer private memory, if routing stays specialized | Medium | Medium | Small + | Moderate + |
| 11 | [12-judge-calibration-contamination](12-judge-calibration-contamination/README.md) | Calibrate the judge against nuisance directions; audit contamination per channel | High | Medium (measurement) | Measurement | Measurement |
| 12 | [10-routing-geometry](10-routing-geometry/README.md) | Route by centroid geometry; auxiliary balancing homogenizes router directions | Medium | Low-medium | Small + | Small + |
| 13 | [13-privacy-extraction-audit](13-privacy-extraction-audit/README.md) | Memorization is not extraction; audit both and delete from every derived store | High | Medium (safety) | None | None |
| 14 | [14-grounded-synthetic-data](14-grounded-synthetic-data/README.md) | Deterministic environments are the cheapest source of structured reasoning data | Medium | Medium | Small + | Moderate + |

## Cross-paper patterns

1. **Addressability beats compression for identity recall.** Linear-attention
   hybrids, KV-cache SoKs and memory surveys converge: recurrent/fixed state
   integrates context well and recalls exact facts badly. Token-addressable memory
   is cheap at 3M parameters - the constraint is interference and write quality,
   not bytes.
2. **Attribute gains before believing them.** TTT-aware training improved models
   while inference-time fast weights contributed ~0 (RULER TTT-Effect 0.0/0.1/0.0/-1.1);
   hybrids recovered <1% from recurrent state and >99% from KV. Every organ needs
   on/off/read-only ablations and a path-level intervention.
3. **Verification is an instrument that needs calibration.** The verifier/ judge
   helps only while its error is below the crossover (toy: beam falls below plain
   self-consistency at verifier noise ~1.0); tool-calling benchmarks show 18.5%
   evaluator-human disagreement and an 18.9-point repeat spread; a passing proof can
   be vacuous. Calibrate, repeat, and validate the scorer.
4. **Sharing memory across depth helps; sharing away specialization does not.**
   Shared fast weights gained 2.6/2.1 RULER over layer-private, but auxiliary
   balancing makes router directions ~3x more similar and a centroid router keeps
   purity without it.
5. **Write-time governance is the missing layer.** Implicit conflict caps the best
   model at 55.2%; injected content persists in memory for up to 46 hours; the
   survey's lifecycle says write-back needs provenance, conflict detection and
   versioning. Storage is solved; adjudication is not.
6. **Executable environments are the cheapest supervision.** Self-play search
   records from board games lifted math 24.1 -> 36.6 and held-out-game win rate
   15% -> 45%; a unanimous verification cascade turned self-generated data into
   +16.7/+11.1/+8.3 points. Rebar's Rust organs are such environments.

## Residual / what is not settled

- **Scale transfer.** Most papers are 100M-11B. Rebar is 3.08M; capacity cliffs
  (edits, slots, MoE) will arrive much sooner. Treat reported effect sizes as upper
  bounds, and re-measure every cliff locally.
- **Byte-level at equal FLOPs.** The byte advantage appears at equal parameters,
  not equal FLOPs; at 3M parameters the compute tax may dominate. This is the
  single biggest open question for the core model.
- **LME is not one capability.** The papers here measure long-context recall,
  memory updates, conflict resolution and multi-session state separately; Rebar's
  single EM number hides which one binds.
- **BFCL harness noise.** Rebar's 23.96% may be a few points off in either
  direction; do not tune mechanisms against a single run.
- **Access limits in this session:** the arXiv API was rate-limited (HTTP 429), so
  discovery used web search plus arXiv HTML pages; no GPU, no local model servers,
  so all experiments are numpy/stdlib CPU toys. Memory MCP was unavailable
  ("Connection closed"), so no prior-session memory was consulted; prior decisions
  were read from `research/REJECTED_ORGANS.md` and `research/FUSION_REJECTED.md`.
- **Not covered deeply:** RL algorithms (PPO/GRPO variants), speech/multimodal
  byte models, and long-form agent benchmarks beyond tool use. The self-play paper
  2609.30936 was read as an abstract only (no HTML full text).
