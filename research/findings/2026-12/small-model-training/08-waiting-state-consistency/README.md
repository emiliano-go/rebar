# 08 - Deep composition fails on waiting-state drift, and a label-free consistency loss fixes it

**Confidence:** medium-high (one strong controlled study at 25.6M-parameter scale, one supporting looped-memory study)
**Promise for Rebar:** medium - Rebar has few layers and no loops today, but if iterative organs or multi-step repair are added, this is the failure mode and the fix.

## Claim

A weight-shared looped transformer trained on shallow (two-hop) answers collapses as soon as it is asked
for a third hop. The collapse is not a missing atomic skill: single-step states still decode to the right
tokens. It is a representation-interface failure - hidden states for operations that are *waiting* (their
inputs have not arrived yet) drift across loops, so unexecuted operations are corrupted before they run.
A label-free objective that preserves waiting states, and contracts them around an unconstrained
execution frontier, restores compositional extrapolation by orders of magnitude. The threshold is a
read-tolerance condition: composition turns on when waiting drift and write error fall below the next
loop's read tolerance, and then the dynamics sit in a locally contractive basin.

## Cross-paper evidence

- **When Do Two Hops Suffice? (2612.15632)** - under 2-hop supervision, a standard full-causal loop fits
  two hops and "collapses to chance from depth three". With shallow execution alignment plus Waiting-State
  Consistency (Wait-CS), trained on 2-hop answers alone, the model reaches "100.00% accuracy through depth 1024 and 99.92% at
  depth 2048 (1024 times the maximum labeled depth)". Chain-of-thought, deeper cross-entropy, RL and
  previously published loop objectives all hit sharp depth walls. Read-tolerance probes show that
  generalizing and failing loops have essentially the same single-step read tolerance; deep composition
  turns on once waiting drift and write error fall below it. On 2048-hop fact chains, API models also
  decline (Gemini 3.8 Flash 25%, Claude Opus 5.5 5%, the latter largely refusals).
- **Light the Corners (2612.19736)** - plain loops suffer residual-state explosion: the spectral norm grows with each pass, and planning success falls. Slot memories with GRU updates, masked cross-attention pointers and layer-wise controllers stabilize the loop, gaining 1.5-4.3% success and remaining stable as horizon grows 5-20 or visual conditions shift. This is the architectural counterpart of Wait-CS: explicit control over what is retained across iterations.

## Synthesis

The two papers split the problem: 2612.15632 identifies *what* must be preserved (waiting operations)
and gives a label-free loss; 2612.19736 identifies *how* to preserve it structurally (slots + gates +
pointers). The shared claim is that naive looping accumulates uncontrolled state changes, and that the
fix is a constraint on the state transition, not more depth or more labels. The 1024x extrapolation from
2-hop labels is the strongest small-scale result in this scan.

## Applicability to Rebar

- Rebar's decoder is not looped, but its repair loop is iterative: propose, replay, validate, revise. The
  waiting-state failure maps onto partially filled tool calls and pending plan slots: fields that wait
  for a later span must not drift while earlier fields are processed. A consistency loss on pending-slot
  representations is a cheap add.
- If a looped or multi-pass decoder is tested, add Wait-CS (or a slot/controller variant) and evaluate at
  depths far beyond training; otherwise the depth wall at 3 hops will look like a capacity limit when it
  is a training-signal limit.
- The read-tolerance threshold gives an early-warning metric: measure waiting drift and write error, and
  predict whether deep composition will generalize before running the deep eval.

## Expected gain / risk

- Gain: if Rebar ever needs >2 chained operations inside the network, this is the difference between
  chance and usable. It is also a diagnostic that costs no labels.
- Risk: the result is on a synthetic permutation/navigation task with a small model; natural language and
  tool schemas may not have the same clean waiting semantics. The contractive basin may require careful
  normalization.

## Open questions / contradictions

- How to define "waiting" for a tool-call state (a field missing vs a field unknown) is an open design question.
- Wait-CS uses no answer labels but needs constructed states; whether those states can be generated from Rebar's own journal is untested.
