# Memorization is not extraction: audit the memory organ for both

Status: synthesis of 3 papers.
Themes: memory safety/ownership/privacy, unlearning, agent memory.

## Cross-paper findings

1. **DP bounds memorization but not all of extraction, and loss-based audits have
   blind spots.** `2608.27782` pins the exact DP constants for counterfactual
   memorization and adaptive extraction and shows they do not control each other.
   Under f-DP, adaptive extraction with list budget m succeeds with probability at
   most 1 - f(kappa); the bound is tight on a dense set of baselines. Min-entropy
   certifies the baseline distribution-free. For k >= 2 duplicated copies the naive
   k*epsilon bound is unattainable; the exact constant is a staircase attained by
   geometric noisy counting. Crucially, the two measures separate in the local
   score class used in practice: one mechanism is memorized yet unextractable,
   another is fully extractable yet invisible to every loss-based score. A
   reserved-trigger release is recovered verbatim from one prompt while deployed
   audits certify it clean - on billion-parameter models.
2. **Unlearning must be verified against extraction, not only loss.** `2611.03955`
   (PINT) minimizes statistical dependence (HSIC) between tokens to forget and the
   representations predicting them, with an upper bound relating the objective to
   Exact Memorization. It reports the strongest forgetting-utility trade-off across
   eight settings and is the only method making Gaussian poisons undetectable while
   keeping near-original utility; it scales to 70B. It notes poisoned examples can
   remain statistically detectable after unlearning.
3. **Memory governance covers derived representations.** `2610.21165` argues users
   must be able to see, correct and delete what is remembered, and that governance
   must extend from source text to summaries, embeddings, graph nodes and KV states.

## Implication for Rebar

Any memory organ that stores user text (LME sessions, tool outputs) must be
designed for deletion from the start:
- store by content hash with provenance, and keep a reverse index from derived
  representations to the source;
- never store raw secrets; redact at write time with Rust rules;
- audit with **extraction prompts** (verbatim continuation, divergence-style
  prompting) as well as loss/MI scores;
- verify unlearning with both extraction and a loss-based check, because they are
  not equivalent;
- scope reads per user/tenant, and treat tainted content as untrusted forever
  (see `06-write-time-memory-revision`).

Expected effect: safety and compliance, not accuracy. Risk: aggressive redaction
can remove useful evidence; keep a hashed shadow for auditability.

## Experiments

See experiments.md: an extraction audit harness (canary strings) and a deletion
test that checks every derived store.
