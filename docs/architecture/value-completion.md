# Value completion

The call binder copies values out of a request. On BFCL a large share of gold
arguments has no literal alternative in the turn - about half of `simple`,
46% of `multiple` and 62% of `live_multiple` - and a copy-only path cannot
produce them: dates written as prose, numbers written as words or with a
unit, booleans stated as polarity, enum spellings, lists and nested objects
assembled from several mentions, and defaults the request leaves implicit.

`organ/value_completion.py` is the completion half of that decision. It is a
deterministic candidate generator plus a small learned gate, not a generative
head: every value it can emit is reconstructed from the request and the
argument's own JSON Schema, so a completed value is always checkable.

## API

| entry point | purpose |
|---|---|
| `generate_candidates(query, field, decl)` | every typed candidate for one argument, best first by heuristic |
| `ValueGate` / `gate_from_env()` | the learned (or built-in prior) scorer and its thresholds |
| `complete_call(query, call, specs, gate)` | one call completed; returns `(call, report)` |
| `complete_calls(query, calls, specs, gate)` | the harness entry point for a list of calls |

The BFCL harness calls it after the planner/binder and before the official
checker when `REBAR_VALUE_COMPLETION=1`.

## Candidate families

| family | what is read | examples |
|---|---|---|
| `date` / `time` | month names, ordinals, ISO/slash forms, day-of-year, relative `N days after DATE`, `9:00 p.m.` | `29th of September, 2028` -> `2028-09-29`; `333rd day of 2022` -> `2022-11-29` |
| `number` | digit and word numerals, magnitudes, currency, percent (figure and fraction), unit conversion when the schema names the target unit, small arithmetic (`sum of`, `average of`, `half of`, `X percent of Y`) | `four hundred and forty-one` -> `441`; `$1.2M` -> `1200000` |
| `boolean` | explicit truth words, polarity phrases and negation scope | `do not include` -> `false`; `leave out` -> `false`; `do show` -> `true` |
| `enum` | declared `enum`, choices quoted by the description, ordinal severity (`most severe` -> last), scale hints (`metric` -> `celsius`) | |
| `list` | bracketed literals, quoted runs, anchored enumerations, numeric ranges, each item coerced by `items` | `gazpacho, tacos, ramen and pancakes` |
| `object` | JSON/brace literals and anchored `field: value` pairs, member values coerced by their property schema | |
| `default` | the declared default when the request says nothing | |

Duplicates are merged by JSON value and every candidate is validated against
the schema's type, enum and container shape before it can be emitted.

## The gate

`ValueGate` is a logistic scorer over features that are visible at inference:
schema agreement, grounding in the request, distance to the argument's anchor
words, ambiguity and margin, description cues, temporal/money/fraction hints,
list shape, and comparison with the value already bound. The weights are
trained by `training/train_value_completion.py` on Savant/open schema pairs
with a **pairwise ranking loss** (the correct candidate should outrank the
wrong ones for the same argument), not plain classification. `eval_guard`
removes BFCL eval function names before any row is built; BFCL answers are
never training data.

The shipped weights are `organ/value_completion_weights.json`; without that
file the organ falls back to a conservative hand prior and still runs.

## Zero-loss contract

`complete_calls` never changes the call count, never renames a call, and
never removes an argument. It can:

1. add an argument that is absent, only when it is required (or, under a
   looser policy, an explicit default),
2. canonicalise an existing value's type (`"3"` -> `3`, `10cm` -> `cm` for a
   unit argument, `10%` -> `0.1` only for a fraction field),
3. repair an existing value only when a named rule pairs a *visible defect*
   with a better candidate: the value is the operation's own name, it extends
   the current value, it contradicts the enum, it is a percent where the field
   wants one, it is schema-invalid, or it is the unique exact enum match for a
   grounded mention.

Every repair is recorded in the per-row report (`added`, `replaced`,
`normalized`) so a run can be audited argument by argument.

## Measured BFCL AST (full categories, same harness and data)

| category | before | after | rows |
|---|---|---|---|
| simple (python) | 248/400 = 62.00% | 255/400 = 63.75% | +7 |
| multiple | 99/200 = 49.50% | 103/200 = 51.50% | +4 |
| live_multiple | 212/1053 = 20.13% | 221/1053 = 20.99% | +9 |

Every changed row was a win: no row that passed before failed after. At
argument granularity the official `possible_answer` alternatives show the
same direction (see `training/eval_value_completion_bfcl.py`).

## Limitations

- The exact-match metric couples arguments: fixing one argument only flips a
  row when every other argument in the call was already right. Most value
  errors live in rows with several other errors.
- Candidate generation covers deterministic normalisation well, but not
  world knowledge (`Apple` -> `AAPL`), paraphrases, or multi-hop arithmetic
  over a whole clause. Those remain unaddressable by this organ.
- The gate's ranking is trained on Savant phrasing; live BFCL requests are
  out of distribution, so its precision there is well below the held-out
  Savant number. The repair rules above were kept only where they measured
  zero row loss.
- Reaching 75/70 on non-live/live needs the binder's span assignment and the
  call-level errors (wrong function, wrong count) fixed too, not only values.
