# 13 - At small scale, the default outcome is a null; the protocol must be able to say so

**Confidence:** high (30-run seed study + independent reimplementation + provenance ablation + architecture comparison)
**Promise for Rebar:** high for every decision that depends on a number

## Claim

For sub-2B models, most reported reasoning gains are not distinguishable from seed noise, formatting, or a baseline that never learned. The minimum credible protocol is: multiple seeds with the spread reported, paired significance tests, pass@k anchored to the base model, a format/content split, the zero-reward-variance (or effective batch) fraction, and cross-family judges. Pre-registration helps but can fail; a negative result is the expected outcome and should be planned for.

## Cross-paper evidence

- **What Standard Evaluation Misses in Small-Model RLVR (2612.04560)** - 30 Countdown runs of Qwen2.5-1.5B across PPO/GRPO/DAPO: mean accuracy rose from below 5% to 36.9-40.4%, but runs of one method differed by up to 52 points, 18 runs shortened early and averaged 26 points lower, and prespecified tests did not establish differences between methods. Standard-prompt GSM8K scores diverged from training-prompt scores (66.5% vs 16.1% for early-short checkpoints), and 22 of 30 checkpoints solved fewer MATH-500 problems within 64 attempts than the base model. Strict GSM8K gains of 20-30 points were formatting; flexible accuracy did not move and a format instruction alone reproduced the gain.
- **Does PROF Fix What It Claims? (2612.22800)** - the baseline GRPO run does not measurably improve pass@1 over the base model (p=0.88, 95% CI [-1.4,+1.2] points), so a +2.9-point PROF gain is a gain over a no-gain baseline and cannot demonstrate the entropy-collapse repair it claims. Up to 70% of rollout groups have zero reward variance and contribute no gradient, pointing at effective batch size. Two RAC judges from different families disagree in sign (r=0.12) and one is length-biased.
- **Beyond Chance: Within-Task Forgetting (2612.11064)** - a measurement that accounts for sampling error confirms within-run forgetting at the default learning rate, mostly after the accuracy plateau; forgetting grows with update-noise variance, and a KL penalty reduces it only by reducing further learning as much.
- **Style, Not Capability (2612.10488)** - with provenance-controlled data, a style classifier recovers the answer source at AUC 1.000 after length removal; the effect is as large on factoid as on reasoning questions and disappears without thinking. Single-judge effects span +0.131 to +0.292 depending on the judge family.
- **Keep or Fold? (2612.27501)** - five 29M CTC encoders on Kazakh speech: routed memory raised WER by 2.9 points at 2.1x training compute, and both pre-registered tests failed. Two methodological pitfalls are documented: a label-free speaker filter removed 99.998% of training data through multiple comparisons (fixed by a pseudo-speaker centroid test), and a pre-registered tie margin based on seed spread degenerates when one seed fails to train.
- **Can Weight-Space Programming Replace GRPO? (2612.25872)** - a Format-Content Split shows WSP's gains come almost entirely from unparsed or truncated base answers: on questions with a parsed base answer, WSP improves 1 of 20 settings versus 12 for GRPO, and constrained decoding matches WSP. Most of the gain traces to one or two token embeddings.
- **Do Causal-Inspired Optimizers Improve Optimization Quality and Consistency? (2612.02408)** - a negative result: causal-inspired extensions to a software-optimization model usually left outcomes unchanged or worse and cost 7.39-11.89x the runtime. Added analytical complexity is not a reliability guarantee.

## Synthesis

The failure modes are consistent: a single run chosen after the fact, a metric that rewards format, a baseline that did not learn, a judge from the same family as the data, and a comparison that ignores coverage. Each can create a double-digit apparent gain. The papers that avoid them all converge on smaller, often null, effects. The methodological lesson is not "small models cannot learn" - LoRA and OPD do move them - but "a small-model claim needs a design that could have produced a null, or it is not evidence."

## Applicability to Rebar

- Rebar's claims are already paired in places (the 15/12 pair: b=14, c=2, exact McNemar p=0.004181), which is the right practice. Extend it: every arm comparison on the 133-case probe should report the 2x2 table, not just totals.
- Before any training claim, report: >=5 seeds or a reason they are impossible, pass@1 and pass@k against the base anchor, the zero-variance group fraction, and the format rate (markdown/answer length).
- LME judge scores should be stratified by question type and cross-checked with a second judge family; a single judge can manufacture a 10-20 point effect (2612.10488).
- Filtering scripts need multiple-comparison control: a speaker/threshold filter can silently delete almost all data (2612.27501).
- Treat a null as the prior: the last 12 months at small scale produced many more well-instrumented nulls than wins.

## Expected gain / risk

- Gain: high - it prevents shipping a noise-level organ and re-litigating it later.
- Risk: over-conservatism can reject a real small effect; pre-register the effect size that would matter and power for it.
- Risk: seed spread at 3M may be so large that only very large effects are detectable; then the answer is to spend on deterministic changes (rules, verifiers) whose evaluation is not seed-dependent.

## Open questions

- What is the seed spread of Rebar's 3M arm on the composed probe across 5 training seeds?
- Which of Rebar's current benchmark numbers are format-dominated?
- Can the BFCL subset be large enough to detect a 2-point change?

## Note on the tiny CPU experiment

The arithmetic run in this scan is itself an example of the problem: at ~70k parameters, one seed, 200 cases per length, the greedy accuracy is 0.5-6.5% and swings non-monotonically with length, while pass@16 is 11-25%. Any arm-vs-arm difference of a few points at that scale would be uninterpretable without several seeds; the run is reported as an ordering check, not an estimate.
