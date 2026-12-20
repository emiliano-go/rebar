# Experiments for 08-revision-and-stopping-are-heads

## Goal

Find out whether a tiny head on Rebar's frozen decoder can decide accept / repair / stop better than the current rules, and what label source is needed.

## Design

- Baseline: current plan-loop rules (checked policy).
- Arm H0: rules + a d+1 logistic stop probe on the decoder hidden state (trained on reference step counts).
- Arm H1: rules + a decision head over {accept, repair-same-contract, stop-with-question} trained by imitation on logged turns.
- Arm H2: H1 trained with outcome labels from the exact verifier (the RL-like alternative).
- Arm H3: H1 with labels from the four outcome categories (correct stop, repair success, false stop, missed stop).
- Oracle: human/automated best action per turn (upper bound).

Metrics: composed-probe exact match; steps and tool calls; false stops; missed repairs; accuracy per call; battery and abstention suites. Report a paired comparison of each arm against the rules, and H1 vs H2 to test the imitation-vs-outcome claim.

## Procedure

1. Log 500 turns with the state, the action taken, the tool result, and whether a later step fixed an earlier error.
2. Label each turn with the four outcome categories deterministically from the final verified result.
3. Train the stop probe and the decision head on 70%, validate on 15%, test on 15% (by problem, not by turn).
4. Evaluate all arms on the same held-out turns, with the same tool budget.
5. For the Kerf control, swap the proposed stop between two traces of the same problem and compare the paired accuracy.

## Controls and leakage

- Split by problem, not by turn; no problem appears in both train and test.
- Reference step counts come from the solution, not from the model's own trace.
- Equal call budget across arms; if an arm uses fewer calls, report accuracy at matched calls.
- The exact verifier gates every stop: a stop that fails verification is a false stop.
- Report the seed spread over three head-training seeds.

## Cheap CPU pre-check

Extract the hidden state at each turn from a frozen decoder run (no training), fit a logistic regression to "answer is final" labels, and measure the held-out AUC. A d+1 probe is seconds of CPU. If the AUC is near 0.5, the head has no signal and the rules stay.

## Expected outcome

H1 and H3 should beat H2 on *when* (a better split) while H2 may beat them on raw accuracy at a fixed rate; H0 should save steps with a small accuracy cost. If no head beats the rules, the state representation at 3M is the limit, and the recommendation is to keep the deterministic policy.
