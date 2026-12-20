# 12 - Review selectively: a cheap typed verifier first, a model reviewer only where the verifier is blind

**Claim.** Inference-time review helps tool calling, but an always-on LLM reviewer both fixes and introduces errors; the net benefit depends on how often it is called and on whether its output is typed. The best-evidenced configuration is a deterministic verifier that catches structural errors for free, plus a lightweight reviewer invoked only on ambiguous or irreversible calls. For Rebar this maps directly onto the rules-first architecture: the Rust layer is the first reviewer, and any model review should be a bounded second opinion.

## Cross-paper evidence

- **Reinforced Agent (2604.27233, 2026-04-29).** A reviewer checks provisional tool calls before execution. Best configuration: BFCL irrelevance **84.9% -> 90.4%** (+5.5), relevance **90.9% -> 92.5%** (+1.6), tau2-Bench **48.7% -> 55.8%** (+7.1); automated prompt optimization adds 1.5-2.8%. Helpfulness/harmfulness analysis: a reasoning-model reviewer (o3-mini) achieves a **3:1** benefit-to-risk ratio (36.8% helpfulness, 11.7% harmfulness), and reviewers "both fix and introduce errors, with harm on up to 14.2% of tasks".
- **Typed Plans, Lightweight Judges (2612.17231, 2026-12-10).** A 4B planner with typed plans and lightweight judges matches the reviewer system on BFCL Non-Live (**91.2 vs 91.8** relevance; GPT-4o alone is 90.9) while using **9.5x fewer reviewer calls**, producing **19x less harm** (0.6% vs 11.7%) and a **2.9x higher help:harm ratio** (9.1:1 vs 3.1:1); similar on TaskBench and tau2.
- **RGFC (2611.18622, 2026-09-17).** Repeated evaluator feedback improves some intrinsic grounding metrics but "produces smaller, less consistent gains in end-to-end F1" at substantially higher token cost - more feedback is not more capability.
- **Effect-aware audit (2611.02978, 2026-11-02).** A judge-free replay scorer reproduces BFCL on 800 reference trajectories and finds the failures a reviewer should target (destructive calls, duplicate writes, surplus steps), arguing for deterministic checking over LLM judging where possible.

## Contradictions and failure modes

- **Reviewers harm as well as help.** 11.7% harmfulness vs 36.8% helpfulness for a strong reviewer; always-on review is not free.
- **Feedback can be noise.** RGFC's intrinsic metrics improved while end-to-end F1 did not.
- **Judge-based evaluation is unstable.** Prefer replay/deterministic checks for anything countable.

## Applicability to Rebar

1. **Tier 0 - deterministic verifier (already partly present):** registry lookup, required fields, provenance, footprint, effect/confirmation. This should catch the majority of failures at zero model cost.
2. **Tier 1 - typed model reviewer:** only when Tier 0 returns `ambiguous` or the call is irreversible. The reviewer receives a *typed* question (`does tool X with args Y apply to request Z?`) and must return one of a fixed set of verdicts plus a reason code - never free-form advice.
3. **Tier 2 - human confirmation:** destructive calls with low confidence.
4. **Budget:** cap reviewer calls per task (e.g., 2) and log help/harm by verdict so the ratio is measurable.

## Expected effect (BFCL v3)

| Category | Baseline | Conservative | Optimistic | Basis |
|---|---|---|---|---|
| irrelevance | 94% | +0 | +2 pp | 84.9 -> 90.4 at lower base |
| multiple | 39.5% | +1 pp | +3 pp | relevance +1.6 |
| multi_turn | 0% | +3 pp | +8 pp | tau2 +7.1 |
| **overall** | **23.96%** | **+1 to +2 pp** | **+3 to +5 pp** | sections |

## Risk

- Reviewer harm can exceed its help if invoked on every call (11.7% harm).
- Latency and token cost multiply in multi-turn loops; cap and cache.
- A 3.08M model may not be a competent reviewer at all; the deterministic tier should carry the load, and any model review needs an A/B with harm accounting.
