# 04 - Withholding is a separate decision from uncertainty: gate on applicability, and make the registry a lookup

**Claim.** Whether a tool *applies* is a different signal from how *uncertain* the model is, and treating "no tool fits" as an uncertainty threshold misses most inappropriate calls. The better mechanism is an explicit applicability check against the registry, backed by a hard validation gate that can actually fail. Two further results constrain the design: putting the registry in context fixes over-refusal but not fabrication, and fine-tuning on refusal-style data can destroy abstention that the base model already had.

## Cross-paper evidence

- **T-Lens (2611.41747, 2026-11-30).** On BFCL v4 single-turn (3,035 official generations; 1,226 source groups; 5% blocking target, split-conformal), T-Lens stops **52%** of inappropriate calls at a 5% false-positive rate, versus **at most 37%** for label-free baselines. Component comparison at matched 5% blocking over 14 BFCL configurations: T-Lens **56.4 +/- 5.2**, entropy 41.4 +/- 4.1, U-Space 28.3 +/- 3.3, U-Lens 43.5 +/- 4.4, first-token entropy 25.7 +/- 3.2. On RelyToolBench and MetaTool it prevents **55%** and **17%** of inappropriate calls vs at most **23%** and **13%** for methods needing no extra model calls. Its interpretability analysis: rejections that name applicability are correct **76%** of the time, while entropy/uncertainty-only rejections are correct **51%**.
- **A List a Model May Read Is Not a Lookup (2612.15508, 2026-08-22).** On a deployed 41-tool registry: putting the complete registry in context with an explicit "this is exhaustive" statement removes false denial of real tools (**71% -> 0%** base; **76% -> 5%** domain fine-tune; p <= 2e-11) but leaves fabrication of non-existent tools statistically unchanged (**43% -> 54%**, p=0.14; **3% -> 5%**, p=0.72). Four rounds of contrastive SFT plus DPO make abstention on plausible fakes *worse*: base **43% [33,52]** vs fine-tuned **4-14%**, replicated on a separate 14B agent (**46%** base vs **0/109** fine-tuned). The paper's conclusion is architectural: a zero-training retrieval gate reached 100% with zero false-refusal cost.
- **Orthogonal scaling preprint (2612.11826, 2026-12-04).** Comparing published BFCL V4 leaderboard scores of 109 models: scaling Llama-3 1B -> 70B raises Python AST accuracy **75.0% -> 96.2%** yet degrades Live Irrelevance abstention **67.3% -> 40.38%**, with missing-parameter abstention at **14.50%**. Preliminary and not independently re-run, but consistent with the abstention/competence trade-off.
- **Reinforced Agent (2604.27233, 2026-04-29).** Inference-time reviewer feedback raises BFCL irrelevance detection **84.9% -> 90.4%** (+5.5), relevance **90.9% -> 92.5%**, and tau2-Bench **48.7% -> 55.8%** (+7.1), with automated prompt optimization adding 1.5-2.8%.
- **PA-Tool (2510.07248, 2025-10-08).** The MetaTool "Reliability" subtask - directly indicating that no suitable tool is available - gains up to +17.0 pp from schema renaming alone, showing that no-tool decisions are sensitive to how the options are presented.

## Contradictions and failure modes

- **Uncertainty is not applicability.** T-Lens's own decomposition shows entropy-only gating is far weaker, and the explainability analysis shows uncertainty-named rejections are right only half the time.
- **More capability can mean less abstention.** 67.3% -> 40.38% across a 70x scale range is a warning for any plan that assumes bigger/better tool use preserves refusal behavior.
- **Refusal training can backfire.** The 43% -> 4-14% collapse after SFT/DPO is one of the strongest negative results in this scan: data that looks like "teach it to refuse" can teach it not to.
- **The registry in context is not a validator.** The model reads the list but does not use it for the fabrication decision; only an external gate that rejects unknown names changed behavior.

## Applicability to Rebar

Rebar already refuses with named reasons and scores **95.4% irrelevance** on the local 240-case subset, so the goal here is *preservation plus fabrication control*, not a big irrelevance gain.

1. **`registry_lookup` (Rust hard gate).** Before any tool call is emitted, validate the name against the registry. Unknown name -> do not emit; return `tool_not_in_registry` with the nearest 3 candidates. This is the "make it a lookup" fix, and it is deterministic.
2. **`applicability` signal (rules first, model second).** Compute a deterministic applicability score from verb class + noun overlap + required-field satisfiability in the ledger. Only if that score is ambiguous, consult the model's hidden state (T-Lens-style) rather than output entropy. Withhold when applicability is low, not when the model is merely unsure.
3. **No refusal-style fine-tuning of the byte model.** Keep abstention in the rules layer; if the network is ever trained, include a matched control for abstention (see 09).
4. **Named reasons stay user-visible.** `no_tool_fits`, `tool_ambiguous`, `missing_parameter`, `access_denied` map onto the ask/retrieve/decline gate in 03.

## Expected effect (BFCL v3)

| Category | Baseline | Conservative | Optimistic | Basis |
|---|---|---|---|---|
| irrelevance | 94% | +0 | +2 pp | already high; T-Lens +52% prevention |
| live_irrelevance | low | +2 pp | +6 pp | T-Lens, MetaTool |
| multi_turn_miss_func | 0% | +5 pp | +15 pp | no-tool decisions |
| simple | 50% | -1 pp | +2 pp | over-refusal risk |
| **overall** | **23.96%** | **+1 to +3 pp** | **+4 to +6 pp** | sections |

Rebar's 12/400 non-routed tool-required cases (3.0%) are the current over-refusal budget; a gate should be tuned to keep that number flat or lower.

## Risk

- Over-refusal is the main danger: a stricter applicability gate could trade `simple` accuracy for `irrelevance`.
- Hidden-state signals require access to activations; Rebar's decoder exposes them, but the 3.08M model may not carry a reliable applicability direction - measure before relying on it.
- A hard lookup gate hides the model's fabrication rate from the metric; log rejected names to keep it visible.
