# Availability is not influence

## Claim

Storing evidence and making it available is a different problem from making it
*determine* the answer. The utilization ceiling is an influence-allocation
problem: which memory items receive weight in the decision, not which items are
in the context. This holds for attention caches, for prompt context, and for
Rebar's candidate window. The corollary is that encoding fidelity, allocation
and supervision must be diagnosed separately; improving one cannot compensate
for another.

## Mechanism

- Reusable memory is encoded once and injected later, so the relation may be
  formed at a different time than it is used; relative influence then depends
  on keys, positions and the query, not on presence (EASE-KV).
- With stored states fixed, adding a signed per-memory bias to the attention
  logit changes only the competition between memories:
  `alpha_i / alpha_j` is multiplied by `exp(b_i - b_j)`. That intervention
  alone moved LME 31.2 -> 38.4 (EASE-KV).
- Encoding visibility matters independently: causal context during encoding
  beat matched block-diagonal encoding by 25.0 points on compositional
  accuracy, and inference-time bridging did not recover the lost relations.
- Controllability is not learnability: binary correctness produced informative
  within-query contrast for only 53.0% of groups, versus 73.6% with shaped
  reward. A policy cannot learn what the reward cannot distinguish.
- The same split recurs outside attention: parametric consolidation of sessions
  into a low-rank adapter (no gradient steps) plus a verbatim buffer beats
  either alone, and the adapter helps most exactly when the buffer misses the
  gold evidence (CLAM).
- Backpropagation-free test-time adaptation works by moving the query side or
  a prototype memory, not the corpus: prototype TTA 65.64 -> 69.38 on CLIP at
  92% speed (PTA), query-side residuals from reranker feedback (Q-REACT), and
  self-supervision by predicting the retrieved content (TTARAG).

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| 2611.11299 EASE-KV | Causal encoding +25.0 over block-diagonal; evidence-guided allocation 31.2 -> 38.4 LME (+7.2) with unchanged KV states; recency recovers 19.5 of a 20.9-point text-latent temporal gap; binary reward contrast 53.0% vs 73.6% shaped. |
| 2611.20759 CLAM | 2-7B models: +1 to +45 points over agentic baselines and +10 to +45 over gradient-based parametric methods; +12-15 accuracy when the episodic buffer misses gold evidence, +4-5 even with an oracle buffer; 3-151x less wall-clock than extraction systems. |
| 2604.21360 PTA | CLIP 65.64 -> 69.38 across 10 cross-domain benchmarks while keeping 92% of inference speed; cache-based TTA reaches 67.97 at 50% speed. |
| 2609.27688 Q-REACT | Eight ViDoRe V3 tasks and five backbones; reranker feedback amortized into a query-side low-rank transform with frozen encoders and index. |
| 2601.11443 TTARAG | Adapts LM parameters at inference by learning to predict the retrieved content in a specialized domain; gains across six domains. |
| 2608.11922 LODESTAR | Entropy selection fails because a misleading passage lowers entropy; the polarizer cuts misleading reads 30.3 -> 26.0. |

## Recurring pattern and effect sizes

- Allocation alone: +7.2 points (EASE-KV), comparable to a reader upgrade in
  other LME reports, with no new parameters in the answering model.
- Consolidation plus buffer: +12-15 when retrieval misses, +4-5 when it is
  perfect (CLAM): the parametric channel carries something the evidence channel
  cannot.
- Query-side adaptation: +3.7 points (PTA) with no corpus re-encoding.

## Contradictions and limits

- EASE-KV's best allocation is an oracle-evidence reference, not a deployable
  policy; learned policies transferred poorly.
- CLAM trains a hypernetwork; Rebar cannot train a large one on CPU, but the
  principle (fixed-size consolidation + verbatim buffer) can be instantiated
  with a small adapter or a deterministic summary.
- PTA and Q-REACT are vision/retrieval settings; transfer to text memory is
  analogical.
- Reward shaping can make a policy look better than the signal deserves;
  contrast resolution is necessary, not sufficient, for generalization.

## Transfer to Rebar

**Organ:** an influence ledger. Rebar already deterministically assembles
candidates from several channels. For each evidence source record: channel,
rank, view, whether it produced the emitted value, whether it was verified, and
its token cost. Estimate influence causally by leave-one-source-out replay:
drop the source, re-run the deterministic answer path, record whether the answer
flips. This is a CPU-only, model-free analogue of EASE-KV's signed bias.

**Expected effect:** identify the few sources that actually determine answers
(likely dates and ledger claims), then reallocate the candidate budget from
zero-influence sources to under-represented views. If the flip rate is
concentrated in one channel, the ceiling is in that channel's verifier, not in
retrieval breadth.

**Risks:** leave-one-out replay is expensive on 500 cases but trivial per case;
flips are discrete and need repeats; influence is not usefulness, since a
source can flip a wrong answer to another wrong answer.
