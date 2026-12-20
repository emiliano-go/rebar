# 06 - Decomposition, not depth, is what supplies serial composition

**Confidence:** high (controlled model comparisons + Rebar's own composed-task measurements)
**Promise for Rebar:** very high - it is the one mechanism with a measured large gain here

## Claim

Multi-step reasoning is limited by whether intermediate results are *composed*, and composition comes from
explicit decomposition into subproblems with typed intermediate state, each re-grounded in an observation.
Adding architectural depth or recurrence does not supply it: loops refine predictions and fail to reuse their own
intermediate facts. A model's ability to consolidate successful sub-traces is a property of how well it coordinates
subproblems, and this is only weakly improvable by post-training. At Rebar the measured evidence points the same
way: the jump from 26/133 to 87/133 came from per-clause decomposition, trace data and binding, while trained
recurrence bought nothing.

## Cross-paper evidence

- **Encode Alone, Compose Together (2612.13022)** - with three workers encoding documents independently, letting each compute only the first 8 of Qwen3-4B's 36 layers alone recovers 84% of the accuracy lost with fully independent caches on 730 HotpotQA bridge questions; half the benefit is gone by layers 10-14. The cost is structure-dependent: independent encoding costs about three times as much on bridge questions (one lookup decides the next) as on comparison questions. At 12 private layers the reader recalls every required operand and rule on 479 of 544 problems yet still answers 31 wrong; reasoning over the same memory corrects all 31. More tokens do not fix encoding-side loss: at full independence and 8,192 tokens the reader still gets 7.4% of fully recalled problems wrong against 0.2% for joint text.
- **Successful Trajectories Are Not Enough (2612.11363)** - on AlgeScope, a compositional abstract-algebra benchmark, Mistral-Small-24B gains 28.57 points from RL where Qwen2.5-32B gains 3.40 and Qwen3-30B-A3B 2.13, despite lower initial accuracy, pass@32 and OOD. Fewer than 10% of Qwen's initially low-success questions (1-2/8) reach 6/8 after RL, against 73.7% for Mistral. The authors attribute this to *coordination quality* - explicit structural dependencies between subproblems - and show that structurally enhanced CoT supervision raises pre-RL OOD accuracy by 20.06 and 13.69 points for Qwen2.5/Qwen3 but does not translate into RL gains.
- **Commit Then Explore (2612.09047)** - on DeepSeek-R1-7B the internal answer representation stabilizes at a median 10% of the reasoning chain and the answer is decodable at 18%; later reasoning activates more diverse features but has 2-3x lower answer-flip rate under matched activation mass. Longer chains are not continued refinement of the answer - a reason to prefer a small number of decisive, grounded steps over depth.
- **Duet-PRM (2612.02167)** - separating *plan reliability* from *step correctness* improves best-of-8 selection more than either score alone (63.4%, closing 14.0% of the majority-to-oracle gap versus 7.4%), and the split supports different repair actions (replan versus fix the step).
- **Architectural Post-Training (2612.02014)** - argues that parameter reweighting and harness adaptation leave the functional repertoire unchanged, and that inserting modules (a decision head, a looped core) into a frozen pretrained graph is a distinct and much cheaper axis than training a new architecture. The decision-head instantiation replaces a verbose chain with committed probabilities over a small action set.
- **Do Loops Count as Reasoning Steps? (2612.25599)** - extending the chain of thought raises reasoning accuracy more than adding loops at matched compute.

## Local evidence (Rebar)

`research/THINK.md`, composed-task probe (133 cases through the full pipeline):
- rules only 26/133; frozen 3M decoder plain 35/133; decoder split only (frozen) 37/133;
- trace-SFT arm 79/133 (81 voted); retrain-from-base arm 77 (78); continue-train arm 83 (85); gated arm5 87/133
  (compound 26/55, dependent 18/18, negation 20/20, single 23/40); arm6 91/133.

The typo'd-compound fix alone moved the composed probe from 14/16 to 16/16: the failure was that the rules splitter
could not see a misspelt second request, and decoding both halves before deciding fixed it. The gain is
decomposition, not deeper per-byte computation - frozen plain matched the think-trained arm on compounds.

`research/REASON_METHODS.md`: the checked plan policy (done criterion per step, bounded retry on a different
same-contract call, stop with a question) solved 11/12 reasoning-suite cases with 0 false answers versus 5/12 and 5
false answers for the baseline.

## Synthesis

The composition gap is not a recall gap and not a depth gap. A model can hold every fact and still combine them
wrongly (2612.13022), and a looped model can make the bridge entity decodable without being able to use it
(2612.17704, finding 05). What changes the result is a structure that makes each subproblem's output the next
one's input, with an explicit representation of what has been established. That is what a plan ledger is, and it is
why the plan-layer gains at Rebar are larger than any per-byte architectural gain.

## Applicability to Rebar

- Invest in the plan layer and its state ledger, not in depth or recurrence: required-call sets, typed slot
  dependencies, per-clause decoding, re-grounding every observation, and a refuse-at-the-cap rule.
- The dependent slice (18/18) is the proof: when step 2 needs step 1's value, explicit binding works and latent composition does not.
- Keep the observation contract strict: an empty or numberless tool result must not count as done (the checked policy's done criterion).
- Prefer a committed decision head over a long rationale when the action set is small (2612.02014), which matches Rebar's typed tool grammar.

## Expected gain / risk

- Gain: very high on composed and multi-turn cases; small on single turns.
- Risk: decomposition costs calls (the checked policy used 28 vs 21 calls, ~33% more) and can break dependent confirms if a compound is split too eagerly (measured: parts broke dependent confirms, whole broke compounds; the hybrid holds both).
- Risk: the remaining ceiling is compound decode quality (arm6 91/133, compound 30/55), which is a data-scale problem, not a gating problem.

## Open questions

- What is the compound-decode ceiling with more verified compound data at 3M?
- Can the plan compiler derive the required-call set from the registry without extra model calls?
- Does a typed plan ledger reduce the 60% wrong-argument share of BFCL failures?
