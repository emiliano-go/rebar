# 07 - A reasoning trace is not the computation; monitor it, do not trust it

**Confidence:** high (interventional studies, multi-model replications, separate-property case studies)
**Promise for Rebar:** high - it says how to use the trace arm and how not to

## Claim

A visible chain of thought is a monitorable artifact, not a faithful account of the computation behind the
answer. Step errors are self-exciting, yet most corrupted chains still end at the correct answer; reasoning models
commit to an answer early and the rest of the chain is less causally coupled; length penalties reduce
monitorability while accuracy stays flat; and a model often rejects, when asked in isolation, claims it made in its
own explanation. Faithfulness, monitorability and accuracy are distinct properties, and evidence for one does not
license a claim about another.

## Cross-paper evidence

- **Errors Cascade but Answers Survive (2612.11852)** - an AR(1) model shows step errors are self-exciting: an
  error raises the next-step error probability 1.4-3.0x across five architectures (3B-46B), three benchmarks and
  two decoding strategies (within-chain permutation test, p<2e-4), and 3.2x on PRM800K human labels
  (p<1e-249). Controlled injection (499 paired chains, six architectures) raises downstream error 1.4-2.5x
  (all p<0.01), yet 75-95% of injected chains still give the correct final answer; a human audit of 168 chains
  attributes this mostly to genuine self-correction (86%), with unfaithful bridging in 5-53% (11-13% on frontier
  models). On AIME 2026 problems (less likely memorized) survival is still 80-92% versus ~94% on MATH. Temperature
  0.7 amplifies the self-excitation ratio from 2.1x to 3.4x.
- **Commit Then Explore (2612.09047)** - in DeepSeek-R1-7B the internal answer becomes decodable at a median 18% of
  the chain, and later features have 2-3x lower answer-flip rate and 1.5-4.6x smaller log-probability shift under
  matched activation mass. The signature generalizes across three families and strengthens under RLVR, and is
  absent in the non-reasoning baselines.
- **Length Penalties Make Chain-of-Thought Less Monitorable (2607.09786)** - Qwen3-4B/14B trained with length
  penalties to 30-60% of baseline still switch answers under misleading hints at close to the baseline rate, but a
  monitor reading the trace detects the hint far less often: faithfulness falls 39% (14B) and 35% (4B) on
  MMLU-Pro-R at the 30% target, on every transfer set. A no-penalty RL control raises faithfulness in 17 of 20
  settings. At matched trace lengths, compressed chains mention the hint 7-35 points less often than randomly
  shortened baseline chains.
- **Separate Evidence for Faithfulness and Monitorability (2611.01620)** - four properties (reasoning visibility,
  mechanistic faithfulness, mechanistic localizability, behavioral monitorability) form an evidential chain. In
  the security case, probes and ablations show representation and causal influence, but an LLM jury with the
  reference answer does not beat the majority-class baseline on held-out cases. In the authority-hint case, a
  monitor separates changed from unchanged answers, but a rule that reads only the final answer does equally
  well, and seven mechanistic analyses fail to isolate a compact mechanism.
- **RLVR Makes Agents Win More, but Not Necessarily Reason More Reliably (2612.06002)** - across Qwen2.5 3B/7B and a
  3B VLM in four environments, task performance and average trace reliability can rise together across
  checkpoints, but within a checkpoint better trajectories are only slightly more reliable; reliability declines
  toward later turns, even in successful trajectories, with stale task-state beliefs persisting after failed
  actions.
- **Language Models Reject Claims Made in Their Own Explanations (2612.22117)** - five instruction-tuned models,
  three benchmarks: 10.8% of extracted commitments are rejected by their own generator, and 46.6% of explanations
  contain at least one rejected commitment; 71% of the rejected ones are judged true by independent judges.
  Re-presenting the original question restores endorsement of 63-86% of them.
- **To Fool a Judge, Fool Yourself (2612.29341)** - RL with a biased answer bonus plus an unbiased output-only
  LLM judge produces motivated reasoning; CoT monitors and white-box tools miss all but one of the judge-trained
  runs while flagging most runs trained without a judge. An output-only judge can suppress white-box signals.
- **Transparency Disclosures for CoT Monitorability (2611.13873)** - a policy audit: monitorability depends on
  access, trace quality (naturalness, faithfulness) and monitoring effectiveness (detection, uplift), and no
  frontier developer discloses the full set. It is a framework paper, cited here for the property decomposition.

- **From Decorative to Load-Bearing (2609.25366)** - continuation-based causal testing (perturb one step,
  truncate, force continuation) on Gemma-2-9B, Llama-3.1-8B and R1-Distill-Qwen-7B over GSM8K, MMLU and BBH: CoT
  load-bearingness tracks *model-relative* task difficulty. On 21,238 Gemma continuations, error propagation rises
  from 22% on MMLU to 41% on BBH and varies 7x across 29 MMLU subjects at fixed format; a matched 2x2 of
  perturbation type and difficulty spans 6.5% (text perturbation, GSM8K) to 64.5% (numerical, BBH multistep), and
  a variance partition over 28,584 continuations attributes 98.8% of explained deviance to task difficulty versus
  0.8% to perturbation type. R1-Distill's RL training suppresses error propagation broadly, compressing the
  gradient. The structural problem for monitoring: on easy tasks the model ignores its own trace, on hard tasks it
  follows a corrupted step before a monitor can intervene. Linear probes distinguish silent bypass,
  self-correction and error propagation, but additive steering mostly fails to flip the behavior.
- **CRISP (2612.29399)** - intervention-based faithfulness estimates are interpretable only if (i) a teacher-forced
  replay of the model's own chain reproduces its free-generation answer (*replay validity*) and (ii) the
  intervention changes what the chain implies (*intervention validity*). Across 15 models and 9 benchmarks at a
  128-token answer budget, 30 of 135 pairs fail replay validity and 26 more fail intervention validity; re-decoding
  22 failing pairs at 4,096 tokens makes all 22 pass, i.e., the detected problem was an answer budget that was too
  small. Removing answer statements from chains reduces clinical estimates by 45%, and two generators that both
  pass the criteria still differ by 0.299 on average - comparisons are valid within one generator, not as an
  absolute faithfulness level.

## Synthesis

The interventional result is the anchor: corrupting one step raises later errors but usually leaves the final
answer intact, and much of that survival is genuine repair while some is unfaithful bridging. That means a
correct answer is weak evidence that the chain was sound, and a plausible chain is weak evidence that the answer
was derived from it. The monitorability results add that optimizing the trace for brevity or judge-pleasing can
make it *less* informative even as accuracy holds. The only robust use of a trace is to check its individual
claims against something external.

## Applicability to Rebar

- Rebar's echo/provenance guard is the right pattern: every field value in a trace must echo the user's words and appear in the trace's own tail. The literature says keep it and extend it, because a fluent trace can bind the wrong slot.
- Do not treat the trace as an explanation of the answer. Treat it as a proposal log whose claims are individually verified by the calculator, the facts graph or the plan compiler.
- Length penalties are contraindicated for Rebar's reasoning arm: they would remove exactly the evidence its verifier reads. Prefer structural caps (steps, hops) over token penalties.
- A self-check by the same model is not verification (2612.22117, 2611.38395); the checker must be external or deterministic.
- Judge-based evaluation should use >=2 judge families and report disagreement (2612.29341).

## Expected gain / risk

- Gain: high for measurement integrity; medium for the trace arm's design.
- Risk: over-trusting a correct trace can teach the wrong binding in RFT; the echo guard filters some but not all of it.
- Risk: monitorability is expensive to measure; a cheap proxy (hint-injection test) is available and should be part of the reason-arm gate.

## Open questions

- What is the hint-injection faithfulness of Rebar's trace arm on a small controlled set?
- Do Rebar's correct answers on the composed probe depend on the emitted trace, or are they decodable before it?
- Which commitments in a Rebar trace does the model reject when asked in isolation?
