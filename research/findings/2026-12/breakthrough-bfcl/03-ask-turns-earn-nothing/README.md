# Ask turns earn nothing: the evaluator skips the turns that test missing information

**Claim.** In `multi_turn_miss_func` and `multi_turn_miss_param`, 21.5% of turns
have an empty gold call - the model is supposed to ask for a missing function or
parameter. The official v3 runner imports the irrelevance checker but its call
is commented out, so those turns are never scored: emitting nothing is a no-op,
and emitting a call is executed without being checked. Optimizing "good
questioning" is therefore wasted work under this evaluator.

## Mechanism

- `multi_turn_checker` executes the model's calls for an empty-gold turn so the
  simulator stays consistent, then `continue`s before the state and response
  checks.
- `multi_turn_irrelevance_checker`, which would require empty output on empty
  gold turns, is imported in `eval_runner.py` but its invocation is commented
  out (line 131 in bfcl_eval 2025.6.11).
- The scripted user cannot answer a question, so a textual clarification
  consumes the turn and gets no reply.

## Evidence

Measured on the official data (`/tmp/bfcl_scan/mt.py`):

| Category | Empty gold turns | Items with one |
|---|---|---|
| base | 3/745 (0.4%) | 2/200 |
| miss_func | 203/945 (21.5%) | 200/200 |
| miss_param | 203/945 (21.5%) | 200/200 |
| long_context | 3/745 (0.4%) | 2/200 |

Paper evidence:

- Asking Earns Nothing [2610.04429]: 223 should-ask twin pairs. gpt-5.4 calls on
  83.4% of complete turns and holds back on 78.0% of incomplete ones (80.7%
  decision accuracy, best of seven); the official leaderboard ranks it sixth.
  One added line telling it not to ask raises the official score by 13.5-23.5
  points on the should-ask categories and base twins while decision accuracy
  does not detectably change. The score tracks the push toward action, not the
  decision.
- CAREFUL-Bench [2611.02978]: 322 of 734 reference turns in the base category
  act destructively without confirmation, and an adapter trained to confirm
  lost about 1.5 BFCL multi-turn points for doing so.

## Why it matters for Rebar

At multi-turn 0 there is nothing to lose, and this is the cheapest structural
rule available: when a required argument has no resolvable value and no prior
observation supplies it, emit nothing rather than fabricate. That matches the
gold turn, keeps the simulator state unchanged, and avoids the only real cost -
a state divergence that fails the next turn's check. Do not spend capacity
generating clarification prose: it is not scored and cannot be answered.

## What transfers to 3M Rebar+rules, what does not

- Transfers: a deterministic "unresolved required parameter" gate that
  suppresses the call. It is exactly the kind of decision a rules layer can own.
- Transfers: scoring the item as a whole, not the turn - never trade a later
  turn's state for an unscored turn.
- Does not transfer: learned ask/act calibration, confirmation policies, or
  user-simulator interactions. They only matter on evaluators that score them.

**Confidence:** high (code and counts verified). **Effort:** S.
