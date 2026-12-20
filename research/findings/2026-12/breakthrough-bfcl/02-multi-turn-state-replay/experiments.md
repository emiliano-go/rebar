# Experiments - multi-turn state replay

## E1 (MEASURED) Observation dependence of gold arguments

`/tmp/bfcl_scan/dep2.py`: for each item, execute the gold calls turn by turn
with `execute_multi_turn_func_call`, accumulate the returned strings, and for
each later gold argument check whether the value is absent from the user text
so far and present in the accumulated observations.

Result: 25.3-26.1% of scored turns and 53.5-55.0% of items depend on an
observation under exact matching. 12.1-13.4% of all gold args are
observation-derived.

## E2 (MEASURED) Multi-turn structure

`/tmp/bfcl_scan/mt.py`: 200 items per category, 3.7-4.7 turns/item, 1.23-1.64
calls/turn, max 34, 28-36% of turns multi-call.

## E3 (PROPOSED) Oracle-observation replay sanity check

Drive the official checker with a scripted policy that replays the gold calls
and is given the prior observations. Expected: 800/800 valid, proving the
driver/checker wiring is correct. Then replay the same calls with
observation-derived arguments replaced by a placeholder. Expected: failures
concentrate exactly at the first dependent turn of each item, reproducing the
54% bound. Decision value: separates harness wiring bugs from capability.
Cost: minutes of CPU, no model.

## E4 (PROPOSED) Observation formatting A/B

Once replay exists, compare raw simulator return strings with a typed
"state diff + last result" block on the 400-case development subset. Primary
metric: multi-turn category score; secondary: turns-to-first-error. Requires
model runs, so it is out of scope for this CPU-only pass.

## E5 (PROPOSED) Ledger coverage metric

For each multi-turn item, compute the fraction of gold argument values that
appear in (a) the user text, (b) the observation stream, (c) the state ledger
after normalization. Target: (b)+(c) covers >95% of values before spending on
model changes.
