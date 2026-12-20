# Experiments for 01-selection-over-generation

## Goal

Decide whether Rebar's reasoning budget should be spent on more samples, adaptive stopping, or verifier-guided
selection, at the deployed budget of 1-5 attempts.

## Design

Offline replay over logged samples, no new decoding needed for the first stage:

- Arm G: greedy (current default).
- Arm V1: first-repeat stop, return the repeated answer (F2R).
- Arm V2: verifier-gated first repeat - stop only when the repeated answer passes the calculator/facts/plan check,
  otherwise continue to a cap of 8.
- Arm V3: best-of-5 by exact verifier (first accepted).
- Arm V4: majority of 5.
- Arm V5: verifier-filtered majority of 5.

Metrics: exact match on the 133-case composed probe and official BFCL overall on the 400-case subset; mean
samples consumed; accepted-wrong rate; per-slice results (compound, dependent, negation, single); and pass@16 as
an oracle ceiling. Paired McNemar for every arm against G, with BH correction over arms and slices.

## Procedure

1. Generate N=16 samples per prompt at temperature 0.7-0.9 with the current arm; store traces and tool logs.
2. Compute pass@16 per slice. If it is within noise of pass@1, stop: no selector can help.
3. Replay G, V1-V5 on the stored pool; each arm sees exactly the same samples.
4. For V1/V2, sweep the repeat cap m in {1,2,3,5} and the verifier gate on/off.
5. For the allocation question, simulate the batch setting: 200 prompts, one shared budget of B tokens, compare
   uniform N with the three-feature marginal-gain policy. Use the logged token lengths, not a cost model.

## Controls and leakage

- Same sample pool across arms; only the selection rule differs.
- Thresholds (repeat cap, verifier gate) chosen on a dev split of the probe, never on test.
- Report a random-selection arm that returns a random sample, to show what the sample pool alone provides.
- Do not tune on BFCL questions that are also in the trace-training mix.
- For set-valued outputs, compare the 1/2 threshold against theta_self on the same pool.

## Cheap CPU pre-check (executed for this scan)

A ~70k-parameter byte-level Transformer (2 layers, d=64, 4 heads, FF 128) trained on left-to-right
arithmetic chains mod 100, k in {2,3}, tested at k=2..6, 200 cases per length, N=16 samples at temperature 0.9,
one seed. Two arms: direct answer and chain-of-thought. CPU only, PyTorch 2.15 CPU build. This is an ordering
check, not an estimate of Rebar's effect: one seed and 200 cases per cell.

| k | direct greedy | direct maj@16 | direct pass@16 | CoT greedy | CoT maj@16 | CoT pass@16 |
|---|---|---|---|---|---|---|
| 2 (train) | 0.005 | 0.015 | 0.130 | 0.085 | 0.075 | 0.250 |
| 3 (train) | 0.020 | 0.010 | 0.115 | 0.065 | 0.055 | 0.250 |
| 4 | 0.065 | 0.070 | 0.255 | 0.040 | 0.035 | 0.185 |
| 5 | 0.035 | 0.030 | 0.240 | 0.020 | 0.045 | 0.180 |
| 6 | 0.015 | 0.020 | 0.140 | 0.020 | 0.030 | 0.205 |

What it shows:
- The correct answer is in the 16-sample pool 11.5-25.5% of the time while greedy gets 0.5-6.5%: the selection gap is
  an order of magnitude, and an exact verifier realizes pass@16 by construction (it is the oracle upper bound).
- Majority voting extracts almost none of that gap. It is below greedy in 3 of 5 direct cells and 4 of 5 CoT cells
  (slightly above in the others), consistent with the theory that plurality can amplify a weak model's errors.
- CoT training raises greedy accuracy at the trained lengths (0.085/0.065 vs 0.005/0.020) but not beyond them, and
  it does not change the selection picture.
- Greedy accuracy is non-monotone in k (direct: 0.5%, 2%, 6.5%, 3.5%, 1.5%), which is exactly the noise-dominated
  regime described in finding 13; no arm difference of a few points here should be believed without several seeds.

Script: plain PyTorch, no model server, no GPU. Training took 481 s for CoT and 407 s for direct on 4 CPU threads;
each length's 16-sample evaluation took 1-3 min.

## Expected outcome of the full replay

Given the measured +0-2 gain from voting, V1 should match or beat V4 at much lower cost, and V3 should be the
upper bound. If V3 does not beat G, the arm's samples contain no verified-correct alternative and the next step is
SFT data (or a better verifier), not a selector. If V1 beats V4, F2R-style stopping can replace the sample knob.
