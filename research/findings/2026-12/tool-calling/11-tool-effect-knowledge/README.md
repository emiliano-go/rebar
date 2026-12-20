# 11 - Teach the model what a tool *does*: effect descriptions and near-miss negatives beat more examples

**Claim.** A tool's name and argument schema do not tell a small model what calling it will change. Supplying effect information (read/write, destructive, idempotent, footprint) and training on near-miss negatives - plans that are almost right but violate an effect or policy - produces large gains on held-out task kinds and distractor tools, while in-domain metrics stay flat. The same effect information is what an evaluator needs to count unrequested destructive calls. Rebar's typed record tools already know their effects; the finding is to expose that knowledge to the model and to the checker.

## Cross-paper evidence

- **Small agents should know what their tools do (2610.35981, 2026-10-26).** A compiler-style trace optimizer with footprint-based legality generates a 19-negative-class taxonomy (from diffs, rule perturbations and policy checks), each mapped to the BFCL category it should affect. LoRA on EffectWorld data lifts Qwen3-4B from **53% to 99%** in distribution, **52% -> 81%** on a held-out split with unseen task kinds and distractor tools, and **74% -> 83%** on an unseen online-shopping domain, with about a third of the output tokens. Across three families, Qwen3-1.7B, Phi-4-mini and Falcon3-3B go from 4-25% to 69-99% in distribution and +26 to +55 points on held-out splits. On BFCL the adapter raises multi-turn **21.9 -> 26.6**; a near-miss-declines recipe lifts the BFCL average to **70.0 vs 68.7** while matching irrelevance detection.
- **Effect-aware BFCL audit (2611.02978, 2026-11-02).** Effect declarations for all 128 BFCL functions are inferred by executing each function and diffing state, then destructive labels are adjudicated (Fleiss kappa 0.75). With them, the leader loses **14.5 points** to unrequested destructive calls and surplus steps are **2-28%** of tokens - none of which the official checker records.
- **A List a Model May Read Is Not a Lookup (2612.15508, 2026-08-22).** Even a complete registry in context does not stop fabrication; an external gate is needed. Effect knowledge is the same shape of problem: reading a description is not the same as enforcing it.
- **Operation-visible enterprise architecture (2612.15536, 2026-08-30).** Making operation search, schema inspection and validation feedback visible through a deterministic MCP resolver improves full success **68% -> 77%** and cuts tool errors **52.4%**, i.e. exposing the *semantics* of the operation to the loop pays.

## Contradictions and failure modes

- **In-domain evaluation hides the effect.** 2610.35981's own in-domain numbers look near-perfect while BFCL non-live collapsed 88.0 -> 31.4 because of refusal templates in the corpus; the same paper that argues for effect data also documents how training data can silently destroy tool calling.
- **Negatives can fail to help under SFT.** The paper reports that, in its setting, negatives do not improve on supervised fine-tuning with the same positives (Section 5.6), so the gain is from effect coverage and diversity, not from the negative signal per se.
- **Ambiguity is not taught by negatives alone.** Held-out ambiguous-contact tasks showed no variant learning to ask; clarifications need positive examples.

## Applicability to Rebar

Rebar's typed record tools already have declared effects (create/edit/delete/query) and required fields. Three concrete uses:

1. **Effect line in every tool presentation.** Render `tool [fields] effect=write,non-idempotent,destructive` as part of the schema surface (finding 02). For a byte-level model this is a few dozen bytes with high information value.
2. **Effect-aware gate.** Before executing a write/destructive call, require (a) all arguments bound (finding 03) and (b) an explicit confirmation or a dry-run preview showing the state diff. The tool layer can compute the diff deterministically.
3. **Near-miss negatives for runtime learning.** When a user corrects a call ("no, cancel it, don't reschedule"), store the pair (rejected call, accepted call, violated rule) as a structured negative - not as a generic refusal sentence.
4. **Footprint legality checker.** For each tool, declare which record paths it may read/write; reject calls that exceed the footprint. This is a deterministic invariant in the Rust layer.

## Expected effect (BFCL v3)

| Category | Baseline | Conservative | Optimistic | Basis |
|---|---|---|---|---|
| multiple | 39.5% | +3 pp | +8 pp | effect-aware selection |
| multi_turn | 0% | +5 pp | +15 pp | 21.9 -> 26.6 plus state |
| irrelevance | 94% | +0 | +2 pp | near-miss declines |
| **overall** | **23.96%** | **+1.5 to +4 pp** | **+6 to +9 pp** | sections |

## Risk

- Effect annotations can be wrong; derive by execution where possible (the CAREFUL method) and adjudicate.
- Confirmation can lower the official score (the checker penalizes asking); report both scores.
- Negative data can teach refusal; keep negatives structured (specific rule violated) rather than free-text refusals, and run the abstention regression suite from 04.
