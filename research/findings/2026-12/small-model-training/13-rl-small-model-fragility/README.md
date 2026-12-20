# 13 - RL on small models is fragile, and most measured gains are formatting

**Confidence:** high for the evaluation critique (30 runs, 10 seeds per method), medium for the recipe comparisons (mostly single-seed)
**Promise for Rebar:** high - it decides whether RL is worth any of Rebar's budget, and what must be measured if it is tried.

## Claim

Reinforcement learning with verifiable rewards changes small-model behavior, but the headline gains are
mostly not capability. Across 30 runs of a 1.5B model, run-to-run spread reached 52 points; 18 runs
degenerated into short responses; strict benchmark gains came from answer formatting (a format
instruction alone reproduced them), and most checkpoints had worse coverage (pass@64) than the base model.
Process rewards can help a 0.5B model more than outcome rewards, but the result is single-seed. Difficulty
curricula mostly confirm that hard samples do not help a model whose capacity is already saturated.
And which model benefits from RL at all is not predicted by pre-RL accuracy, pass@k or the share of
mixed-reward groups.

## Cross-paper evidence

- **What Standard Evaluation Misses in Small-Model RLVR (2612.04560)** - Qwen2.5-1.5B, 10 seeds each of PPO, GRPO and a DAPO-style variant on Countdown. Mean accuracy <5% -> 36.9-40.4%, "but runs of one method differed by up to 52 points"; 18 runs shortened early and averaged 26 points below the others; 7 had late entropy explosions. Strict GSM8K gains of 20-30 points came with no rise in flexible accuracy, and a format instruction alone produced a similar strict gain in the base model. With 64 samples per problem, 22 of 30 checkpoints solved fewer MATH-500 problems than the base model in any of five sampling runs. The same checkpoint scores 66.5% vs 73.3% on standard-prompt GSM8K but 16.1% vs 65.3% under the training prompt.
- **Reward Granularity in RLVR (2607.02869)** - Qwen2.5-0.5B, GRPO, GSM8K: process-only reward reaches 63.73% test accuracy vs 53.75% for outcome-only, a ~10-point gap; the best hybrid (0.9 process + 0.1 outcome) reaches 61.10%, while the low-process/high-outcome weighting (lambda=0.1) underperforms pure outcome, suggesting conflicting signals. Process-trained traces have higher step validity and lower chain-length deviation but are structurally inconsistent; outcome-trained traces are concise but derivation-prone. Single training run, no confidence intervals - the authors say so.
- **Limits of Difficulty Scaling (2604.06298)** - GRPO with LoRA on Qwen2.5 0.5B/1.5B/3B for GSM8K and MATH. Accuracy plateaus as difficulty rises (a capacity boundary): GRPO reshapes output preferences but does not reliably solve the hardest tier. Training only on easy L1-L3 matches the full L1-L5 dataset across tiers using ~45% of the steps; a size-matched random subset performs worse, so it is not just less data. Cross-dataset transfer: GSM8K-trained GRPO beats MATH-trained on MATH's numeric subset (44.6 vs 39.4/39.0 at 1.5B; 54.1 vs 50.4/51.2 at 3B), but the 0.5B model does not benefit (16.3 vs 22.1/20.2).
- **Successful Trajectories Are Not Enough (2612.11363)** - six ~30B models on an algebra benchmark. Mistral-Small-24B gains 28.57 points from RL while Qwen2.5-32B gains 3.40 and Qwen3-30B-A3B 2.13, despite the Qwen models starting with higher accuracy and coverage. Mixed-reward group share does not explain it (Qwen 62.1%/63.3% > Mistral 52.9%). Structured CoT supervision raises OOD accuracy a lot (20.06 for Qwen2.5, 13.69 for Qwen3) but adds little subsequent RL gain. The authors point to "coordination quality".

## Synthesis

The variance is the finding. At small scale, RL's measurable, robust effect is on format compliance and length behavior; the capability effect is at best model- and seed-dependent and needs pass@k to detect. Process rewards look promising but the evidence is thin. For a 3M model the prior should be that RLVR cannot teach new reasoning, and that any apparent gain must be checked against a format-only control and a pass@k control.

## Applicability to Rebar

- The realistic RL target for Rebar is BFCL-style tool-call formatting/argument validity, where a verifiable reward exists. Treat it as a formatting/alignment tool, not a reasoning tool.
- If RL is tried: use a format-only control, evaluate with pass@k, use at least 5 seeds, and report the run-to-run spread. Do not accept a single-run gain.
- The difficulty result says to train on easy, in-distribution tool calls; hard multi-hop samples are unlikely to help a 3M model.
- Process rewards for Rebar would need a step verifier (the verifier organ), which is deterministic and cheap - a better fit than an LLM judge.

## Expected gain / risk

- Gain: avoids spending Rebar's scarce tuning budget on RL that cannot help; focuses on grammar/verifier instead.
- Risk: the RL studies are on 0.5B-32B models; a 3M model may be so far below the threshold that RL is a no-op rather than fragile. Measure before investing.

## Open questions / contradictions

- Process-only beats outcome-only in one study, but no seeds; the RLVR evaluation study would predict that such a gap could be noise. Treat it as a hypothesis, not a result.
- Why some models are RL-responsive is unresolved; "coordination quality" is descriptive, not measured.
