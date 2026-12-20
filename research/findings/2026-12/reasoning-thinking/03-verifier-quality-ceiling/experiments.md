# Experiments for 03-verifier-quality-ceiling

## Goal

Measure whether Rebar's existing deterministic verifiers are strong enough that selection among sampled traces
beats greedy decoding and majority voting, and at what verifier error rate that stops being true.

## Design

Four arms on the same sampled candidates, per benchmark:

- A: greedy trace (current default).
- B: majority vote over N sampled traces.
- C: exact-verifier-filtered first acceptance over N samples (calculator/facts/plan/echo all pass).
- D: exact-verifier-filtered then majority vote among accepted.

Then a verifier-error sweep: inject a false-positive rate epsilon in {0.05, 0.1, 0.2, 0.5} (accept a wrong trace
with probability epsilon) and re-run C/D. This is the 2612.10167/2612.01277 regime in miniature.

Benchmarks: `research/scripts/reason_eval.py` composed probe (133 cases, slices compound/dependent/negation/single)
and the 400-case BFCL subset with the official checker, plus the ToolCtl paraphrase battery as a regression gate.
N in {2,4,8,16}; at least 5 seeds for the sampling; paired tests.

Metrics: exact match / official BFCL overall, pass@N (oracle), accepted-wrong rate, verifier acceptance rate,
tokens or tool turns spent, and the fraction of prompts with zero correct samples.

## Procedure

1. Log per-case samples from the current arm at temperature 0.7-0.9, N=16, with the full trace and tool observations.
2. Score each sample with each verifier separately and with the conjunction; record which verifier fired.
3. Compute A-D offline on the same sample pool (no re-sampling between arms).
4. Inject epsilon false positives by flipping the verifier verdict on a random wrong sample; recompute C/D.
5. Repeat per benchmark and slice, then run the battery with the winning gate live.

## Controls and leakage

- Same sample pool for every arm; the only difference is the selector.
- Verifier thresholds fixed on a dev split, never on the test cases.
- Held-out BFCL questions; no test case in the trace-SFT mix.
- Stratify step-level metrics by position and corpus, and report a position-only baseline (the 2612.29403 control).
- Judge-based slices need >=2 judges from different families; report their disagreement.
- Log every accepted-wrong case with its trace for a manual audit.

## Cheap CPU pre-check (run for this scan)

A ~70k-parameter byte-level transformer trained on left-to-right arithmetic chains mod 100 (k=2,3), tested at
k=2..6, comparing greedy, pass@16, majority@16, exact-verifier@16 and noisy-verifier@16. It needs only CPU and is
reproducible with the script summarized in finding 01's `experiments.md`. Its purpose is to check the *ordering*
of the selectors, not to estimate Rebar's effect size.

## Expected outcome

If Rebar's verifiers are exact, C and D should dominate A and B at small N on cases with any sample diversity.
As epsilon rises, verifier selection should cross below majority voting once the verifier's accepted-wrong rate
exceeds the policy's own error rate - the same condition 2612.20932 states. A flat result across all arms would
mean the arm has no sample diversity to select from, in which case the next step is SFT data, not a selector.
