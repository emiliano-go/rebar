# Experiments - ask turns

## E1 (MEASURED) Empty-gold turn census

`/tmp/bfcl_scan/mt.py` on the official data: 203/945 turns in each of
miss_func and miss_param, present in 100% of items; 3/745 in base and
long_context.

## E2 (VERIFIED IN CODE) Irrelevance checker is disabled

`grep -n multi_turn_irrelevance_checker` in `bfcl_eval`: imported at
`eval_runner.py:20`, call commented at line 131. The checker body would fail a
model that emits a call on an empty-gold turn, but it never runs.

## E3 (PROPOSED) Cost of guessing on ask turns

For each miss_param item, at the empty-gold turn inject one plausible wrong call
(e.g. the call from the complete twin with one argument removed or altered),
then continue replaying gold calls and run the official `state_checker` at the
next scored turn. Report the fraction of items that fail *because of* the
injected call. Prediction: most injected calls that mutate state fail the next
turn; read-only calls mostly do not. Decision value: proves that "emit
nothing" is strictly safer, and identifies which functions are safe to guess.

## E4 (PROPOSED) Suppression gate

Implement the rule "if a required argument has no value from user text, prior
observation or ledger, emit no call" and measure on the development subset:
turn-level suppression rate, missed real calls (turns where gold is non-empty
but a required arg is only implicitly derivable), and multi-turn delta. Cost:
rules only, no training.
