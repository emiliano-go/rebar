# Reasoning and thinking - cross-paper findings for Rebar

Scan date: 2026-12-19. Window: 2025-12-19 to 2026-12-19, prioritizing 2026-09..2026-12. 76 papers read in full text (arXiv HTML) and 3 at abstract level; 1,177 unique in-window candidates were ranked before selection. 14 findings, each in its own folder with `README.md`, `sources.md` and `experiments.md`.

Scope: multi-step reasoning and "thinking" - reasoning models, RLVR/GRPO/PPO, long chain-of-thought, latent reasoning, test-time compute, self-consistency and self-verification, process reward models, search/MCTS/beam/best-of-N, reflection/retry/planning, tool-augmented reasoning, reasoning distillation into small models, reasoning budgets/overthinking/faithfulness, and negative results.

**Read first for the recommendation:** [14-reasoning-organ-blueprint](14-reasoning-organ-blueprint/README.md) composes the ranked findings below into a concrete organ, head and planner proposal for Rebar. It is a synthesis (medium confidence), not an independent piece of evidence.

## Ranked findings

Ranking is by expected value for Rebar (promise x confidence), not by paper prestige. "Promise" is how much a finding could move LME/BFCL/robustness at 3.08M parameters; "confidence" is how well the cross-paper evidence supports the claim.

| Rank | Finding | One-line claim | Confidence | Promise | Targets |
|---|---|---|---|---|---|
| 1 | [03-verifier-quality-ceiling](03-verifier-quality-ceiling/README.md) | The verifier is the ceiling: a stronger checker turns samples into accuracy, a weaker one adds nothing and can install latent reward hacking | High | Very high | BFCL, LME, all selection |
| 2 | [01-selection-over-generation](01-selection-over-generation/README.md) | Spend compute on selection/allocation, not more votes; plain majority can be worse than one sample | High | High | reasoning accuracy at fixed work |
| 3 | [02-rlvr-sharpens-not-expands](02-rlvr-sharpens-not-expands/README.md) | RLVR mostly sharpens what the base already samples; it can lower pass@k and cannot fix unsampled errors | High | Very high | training decision |
| 4 | [06-decomposition-beats-depth](06-decomposition-beats-depth/README.md) | Serial composition comes from explicit decomposition and typed state, not from depth or recurrence | High | Very high | multi-hop, compound, BFCL multi-turn |
| 5 | [05-latent-reasoning-refines-not-composes](05-latent-reasoning-refines-not-composes/README.md) | Latent/looped computing refines a prediction and saves tokens; it does not compose intermediate facts | High | High (closes a direction) | decoder latency, reasoning |
| 6 | [04-process-vs-outcome-signals](04-process-vs-outcome-signals/README.md) | Process signals are for repair and low budgets; outcome signals win final selection; self-derived process signals are unreliable | Medium-high | High | plan repair, step selection |
| 7 | [09-tool-reasoning-before-and-after](09-tool-reasoning-before-and-after/README.md) | Tool use is reasoning before the call, binding, and recovery after it - not call frequency | High | Very high | BFCL arguments/multi-turn |
| 8 | [08-revision-and-stopping-are-heads](08-revision-and-stopping-are-heads/README.md) | Revise/stop is a tiny learned policy; imitation teaches *when*, outcome RL mostly shifts *how often* | Medium-high | High | latency, repair |
| 9 | [10-distillation-transfers-style](10-distillation-transfers-style/README.md) | Distillation transfers format before capability; on-policy and byte-clock targets are the honest levers | Medium-high | High | BPB, LME reading |
| 10 | [11-budget-paired-evaluation](11-budget-paired-evaluation/README.md) | Length is a cost to manage, not a target; reduce redundancy, not evidence, and evaluate stops paired | High | Medium-high | latency |
| 11 | [12-search-bookkeeping-allocation](12-search-bookkeeping-allocation/README.md) | Search width is not the lever: count semantic coverage, branch by influence, allocate by dispersion | Medium-high | High | plan retries, best-of-N |
| 12 | [07-cot-not-the-computation](07-cot-not-the-computation/README.md) | A trace is a monitorable artifact, not the computation; verify its claims, never trust it as explanation | High | High (measurement) | trace arm, RFT data |
| 13 | [13-small-model-evidence-standards](13-small-model-evidence-standards/README.md) | At small scale the default is null: seeds, paired tests, pass@k, format/content split, cross-family judges | High | High (prevents false wins) | every claim |
| 14 | [14-reasoning-organ-blueprint](14-reasoning-organ-blueprint/README.md) | The organ is a verified step controller: ledger + verifier bus + accept/repair/stop heads + bounded planner; train rules -> SFT -> byte-clock KD -> LoRA/OPD -> RL | Medium (synthesis) | Very high | all |

## Cross-paper patterns

1. **The verifier sets the ceiling, and its format is second order.** Four verified samples beat 64-sample voting; self-checking loses; a 31B process verifier is beaten by a corpus-counting baseline on pooled AUROC. Rebar's exact checks are its main reasoning asset (03, 01).

2. **RLVR is a sharpener/internalizer of search, not a capability creator.** Exact pass@k baselines show base models ahead at large k in some formats; RL curves are often recoverable by budgeted search over the base; group-relative learners get no gradient until a group is mixed. At 3M the practical question is pass@16 vs pass@1, not which RL variant (02).

3. **Latent depth refines; explicit steps compose.** Loops keep the top token 42-68% of the time and change it 3-22%; pretrained loops fail two-hop composition; latent channels can collapse to constants with no accuracy loss. Rebar's own recurrence retrofit matched plain at best (05, 06).

4. **Process signals help where they are grounded, early and locally.** They beat outcome signals at small budgets, lose at large ones under bias, and are complementary when built differently. Self-derived step signals (entropy, probes) correlate at most 0.246 with true step advantage (04, 03).

5. **A trace is not the computation, and monitorability is fragile.** Errors cascade but answers survive; answers are decodable at ~18% of the chain; length penalties cut monitorability by 35-39% while accuracy holds; output-only judges can hide biases from CoT and white-box monitors (07).

6. **Deciding, revising and stopping are small policies.** Imitation produces the split that separates flawed from sound states; outcome RL mostly shifts the revision rate. d+1 probes and decision-token heads are enough to cut 30% of steps (08).

7. **Tool competence lives at the interfaces.** Over-calling flips correct answers to incorrect; SFT tool depth does not survive outcome RL; pre-call reasoning does; recovery from bad observations must be trained; the whole loop must be in the rollout (09).

8. **Small-scale evidence is null-dominated.** A 52-point run spread, a no-gain baseline behind a +2.9 claim, style driving judge gains with AUC 1.000, and two failed pre-registered tests are all from the last three months. Five seeds and a paired test are the entry fee (13).

## Contradictions and tensions

- **PRMs help vs PRMs mislead.** Theory says outcome feedback wins at large budgets under a biased process model; fusion studies show a few points from complementary PRMs; audits show self-derived PRMs are near-useless. Resolution: *grounded, diverse, externally supervised* process signals help; self-derived ones do not. Rebar's deterministic checks are the former (04, 03).
- **More samples help vs more samples hurt.** Best-of-4 verified beats 64-vote majority, yet separate majority votes can underperform a single query and GRPO can lower pass@4096. Resolution: depends on verifier strength and on whether the sample distribution is peaked or heavy-tailed - measure pass@k first (01, 02).
- **Loops help vs loops do not compose.** Looped models help under a token budget and shorten CoT, but do not reuse intermediate facts for composition. Resolution: they are a compute-efficiency mechanism, not a reasoning-step mechanism (05).
- **CoT is unfaithful vs CoT is useful for monitoring.** Both are measured; faithfulness (does the trace reflect the computation) and monitorability (can a monitor detect the behavior) are separate properties with separate evidence (07).
- **RL expands vs RL sharpens.** One recipe gives both verdicts depending on output format; format determines how a sample is spent. Resolution: report both pass@1 and pass@k, and the format.

## How each finding is organized

`README.md` - claim, confidence, cross-paper evidence with numbers, synthesis, applicability to Rebar, expected gain/risk, open questions. `sources.md` - arXiv IDs, titles, dates, URLs, exact quoted numbers, reliability notes. `experiments.md` - concrete tests, datasets, metrics, controls and leakage checks, a cheap CPU pre-check where feasible.

## Residual

- No Rebar model server was used (explicitly out of scope), so no LME/BFCL measurement was produced. The only executed experiment is a ~70k-parameter CPU arithmetic study (one seed, ordering check), reported in finding 01 and referenced from 08 and 13; its numbers are not estimates of Rebar's effects.
- Most papers were read through abstract, introduction and the parts of results the finding needed; the central ones (verifier, RLVR, latent, PRM) had results sections read too. Two papers could not be read (arXiv HTML 404): 2612.28085 and 2612.24519.
- Several cited works are theory, position or governance papers; they are marked in each `sources.md` and never carry a finding alone.
- The blueprint (14) is a synthesis. Each component has its own evidence, but the combination has not been run, and the head interfaces at 3M are speculative until measured.
