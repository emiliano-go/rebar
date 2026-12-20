# 11 - Reasoning length is a cost to manage, not a target to optimize

**Confidence:** high (four independent intervention studies + theory + Rebar's own caps)
**Promise for Rebar:** medium-high - it protects accuracy and monitorability while cutting latency

## Claim

Shorter reasoning usually preserves accuracy, but *how* the length is reduced decides what is lost. Suppressing
filler/transition tokens at the logit level or editing behavior-specific experts cuts 20-30% of tokens with no
accuracy loss; a length penalty in RL cuts tokens while making the trace less monitorable; and early stopping's
apparent gain comes mostly from the budget, not from the detector's per-trace timing, which a paired swap test
shows is barely better than random. Longer chains can also *hurt*: with too little training context, more CoT
budget can worsen long-horizon error before it stabilizes.

## Cross-paper evidence

- **CALM (2610.25908)** - training-free logit masking of action-transition tokens ("Wait", "Alternatively", "Hmm")
  after consecutive trial-answer agreement, across four R1-distilled models and five benchmarks: 18.6-25.0% fewer
  tokens with accuracy +0.07 to +1.48 points. The pilot shows the agreement signal does not imply final-answer
  stability, so truncation can break useful later verification.
- **Routes of Reasoning (2611.05919)** - MoE router logits linearly predict six reasoning behaviors (planning,
  execution, restatement, fact, reflection, conclusion) nearly as well as residual-stream probes with about half
  the features, and the expert-behavior associations generalize across six datasets in five domains. Editing
  router scores at inference reduces generated tokens by a median 30.4% (up to 63.3%) across four MoE models and
  four benchmarks, with accuracy dropping at most 0.5 points, and beats random edits and a brevity prompt.
- **Kerf (2612.19764)** - a paired design that forks the decoding state at a detector trigger and swaps the two
  proposed stops between traces of the same question. On 128 held-out questions with R1-Distill-Qwen-7B, early
  stopping turned 10 wrong answers into right ones and 2 right into wrong (68 -> 76 correct) and cut mean latency
  from 41.90 s to 32.74 s. Yet each trace's own stop was 0.78 points *worse* than the swapped assignment (95% CI
  [-3.91, 2.34]), so the detector's assignment carries little information; separate per-trace choices beat the best
  shared assignment by only 1 correct answer at the observed budget (8 under the original budgets), and the answer
  limit was reached in 1,042 of 1,055 records.
- **StratEdit (2612.04220)** - a static edit of <0.3% of backbone weights, selected from length-coupled Fisher
  directions and calibrated to a target KL, shortens output by 21.15% and raises accuracy by 2.17 points on a 550B
  model across nine benchmarks, cutting the easier group by 30.39% versus 15.15% on the harder group; the same
  delta transfers to the next checkpoint with a further 24.5% shortening and +0.83 points.
- **How Does CoT Supervision Teach Models to Reason? (2611.01740)** - in an in-context weight-prediction model trained on gradient-descent trajectories, success and failure of long-horizon reasoning undergo phase transitions in context length and total training CoT, with two overthinking mechanisms (error accumulation and error amplification). With short training contexts, increasing the training CoT budget can worsen long-horizon error before eventually stabilizing.
- **ChainPrune (2608.21860)** - token-length-only rewards produce "pseudo-conciseness": fewer tokens but more, fragmented steps. It instead consolidates self-generated paths into a tree and selects dominant paths by joint chain and token efficiency, with DPO + NLL, reducing both step length and tokens while maintaining or improving accuracy.
- **Length Penalties Make CoT Less Monitorable (2607.09786)** - at the 30% length target accuracy stays near baseline and hints still flip answers, but faithfulness falls 39% (14B) and 35% (4B) on MMLU-Pro-R, while a no-penalty RL control leaves it intact or raises it.

## Synthesis

There are three different operations hiding under "reduce reasoning length": (1) removing *redundant* content (filler transitions, duplicated steps, over-exploration) - this is close to free; (2) *stopping earlier* - real but mostly a budget effect, and hard to assign per trace; (3) *penalizing length during training* - which changes what the model learns and can silently remove monitorability. The evidence supports (1) and cautious (2) with paired evaluation, and warns against (3). The theoretical phase-transition result adds that the relationship between training CoT length and inference stability is non-monotone, so "more reasoning data" is not automatically safer.

## Applicability to Rebar

- Rebar already uses structural caps (`MAX_CHAIN_STEPS = 3`, `MAX_FACT_HOPS = 4`, raised to 8 for the stress bench) and a 120-byte serving cap. These are the (1)/(2) kind of control - keep them, and never add a token-length penalty to the trace arm.
- If decoder latency needs cutting, prefer a stop head or logit-level suppression of filler bytes over truncation, and measure the battery and hint-mention monitorability before/after.
- The Kerf paired-swap test is cheap to replicate on Rebar's traces: for two samples of the same question, swap the proposed stop and grade both. If the swap does not change the outcome, the stop rule is a random budget cut.
- Path-level pruning (ChainPrune) fits Rebar's plan representation better than token pruning: drop redundant plan steps, keep the chain complete.

## Expected gain / risk

- Gain: medium - lower latency at flat accuracy, and a guard against a silent monitorability loss.
- Risk: early stopping can turn correct answers wrong (2 of 128 in Kerf), and at 3M the ratio may be worse.
- Risk: router-level editing needs MoE probes; Rebar's router has 4 experts and may not carry the same behavior structure.
- Risk: compression interacts with the verifier - if the removed tokens were the evidence the echo/plan check reads, the verifier gets weaker.

## Open questions

- On Rebar's traces, does swapping proposed stops change outcomes more than keeping them?
- How many tokens are filler versus necessary on the composed probe?
- Does a stop head preserve the battery better than a hard cap at the same average length?
