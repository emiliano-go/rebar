# 08 - Training signal: assign credit at the segment and state level, and beware the single-turn RLVR blind spot

**Claim.** For multi-turn tool agents, the standard trajectory-level scalar advantage is mis-specified: it broadcasts summary-token gradients onto tool decisions, concentrates credit on the final write turn, and is blind to multi-turn pathologies when rollouts are single-turn. The recurring fixes are (a) segment-locked advantage over structured output segments, (b) training only at *critical states* where reward variation is action-dependent rather than continuation noise, (c) coverage-oriented dense rewards rather than clever targeting, and (d) multi-turn rollouts so that loop/reload failures are inside the reward. This finding is training-side: it matters for Rebar only if Rebar trains an adapter, organ scorer, or policy; it does not change inference behavior by itself.

## Cross-paper evidence

- **Coverage, not targeting (2609.02417, 2026-09-02).** Defines verifier information density `V_d = k/C` and shows terminal-state verifiers sit in a low-`V_d` regime (`k=1` in **98%** of real rollouts) while success needs a 5-8 step hard-prerequisite chain. On tau2-bench shared rollouts, a uniform dense reward beats sparse binary (**+0.079** gradable assert-support, sign 4/5 seeds, Wilcoxon p=0.003, bootstrap CI [+0.009,+0.149]; **+5.2 pp** official success), while concentrating the same advantage on progress turns or random turns is equally harmful - targeting is second-order. Ternary 3-level reward keeps **96%** of the gain. A benchmark census: BFCL V3's per-turn checker reaches only `V_d ≈ 0.4`, most terminal-verifier benchmarks `0.1-0.2`.
- **Critical-State RL (2609.24985, 2026-09-21).** Separates action-dependent reward variation from continuation noise with nested sampling, then trains at selected states with contextual-bandit updates. On BFCL v4, training selected turns improves performance (about **14 pp** on the missing-function task) while training alternative turns stays flat or worse, in a four-cell Gemma study.
- **SLCA-GRPO (2609.29050, 2026-09-24).** Mask-based segmentation locks advantage to structural segments (tool call vs summary text) within one policy. On a 7B backbone under matched budgets: **+2.53 pp** in-domain, **+1.36 pp** BFCL, **+9.15 pp** tau2-Bench vs GRPO, ToolPO and RLTR; +2.35 pp (3B) and +2.05 pp (8B) on Toucan.
- **When the Loop Closes (2612.11854, 2026-12-07).** A controlled null result: across **seven** RLVR objective formulations sharing one anchor, reward stack and budget, **no formulation improves over its SFT initialization beyond seed noise**. Telemetry explains it: on-policy importance ratios degenerate to unity, within-group reward variance collapses early, and the dominant evaluation failures (redundant-reload loops) never occur in single-turn rollouts. Raising rollout entropy extends the gradient-alive window but moves outcomes by nothing: "the bottleneck is information, not exploration". Executing the tool loop during rollout repairs the smallest model: the 2B anchor goes from **4.3%** to **58.7%** completion under multi-turn GRPO can match a 4B SFT agent. Two infrastructure incidents each masqueraded as **10-14 pp** "improvements".
- **RC-GRPO (2602.03025, 2026-02-03).** Reward-conditioned trajectory tokens injected in the prompt create within-group reward variation on purpose before GRPO, addressing the all-0/all-1 group collapse; reports improved BFCL v4 multi-turn over SFT+GRPO baselines.

## Contradictions and failure modes

- **RLVR may do nothing for small agents.** 2612.11854's null result is the strongest caution; 2609.29050 and 2609.24985 report gains, but on different backbones and often with different data/budgets. The difference is plausibly multi-turn rollouts and segment structure, not the objective name.
- **Reward density is not enough if targeting is wrong, and targeting is not enough if coverage is wrong.** 2609.02417's shuffled-credit control is the cleanest evidence that *concentration* is second-order.
- **Infrastructure noise can exceed algorithmic effect.** 10-14 pp from environment incidents vs small objective gaps means every ablation needs environment fingerprints.
- **Small-n ablations are underpowered.** See the power analysis below: at n=400, a 2 pp BFCL effect cannot be detected.

## Applicability to Rebar

Rebar's shipped arm is frozen (weights fixed, runtime learning as data), so this finding does not change BFCL inference. It applies if Rebar:

1. trains a small adapter or organ scorer (e.g., a tool-selection head or argument extractor) - then use segment-locked advantages and multi-turn rollouts;
2. builds a self-improvement loop over stored repairs - then the reward should be dense per turn and evaluated with process metrics (finding 06);
3. evaluates any training recipe - then require environment fingerprints, seed counts and paired statistics.

The one directly reusable idea for inference is the **critical-state diagnostic**: identify turns where the outcome hinges on one decision (e.g., ask vs execute) and spend rule complexity there, not uniformly.

## Expected effect (BFCL v3)

Inference-time: **0 pp**. Conditional on training a small adapter: +1 to +3 pp BFCL from segment-locked credit (SLCA +1.36), +2 to +5 pp from multi-turn rollout repair on the smallest agents (2612.11854's 4.3 -> 58.7 is a trajectory-completion metric, not BFCL), and up to +14 pp on missing-function if critical-state selection is used. Treat these as hypotheses, not additive.

## Risk

- RL on small models can degrade abstention and general capability (see 04 and 09); a matched control is mandatory.
- Compute cost: multi-turn rollouts with live environments are expensive; the PROVE-style stateful MCP servers (finding 09) are the cheaper alternative to real APIs.
- Overfitting the reward: the BFCL checker itself is mis-specified (finding 06), so an RL policy can learn to exploit it.
