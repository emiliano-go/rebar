# Round report

Generated 07/12/26 18:50 from on-disk artifacts only.

## Charts
- [frontier.svg](frontier.svg)  ![frontier.svg](frontier.svg)
- [captures.svg](captures.svg)  ![captures.svg](captures.svg)
- [capture_reasons.svg](capture_reasons.svg)  ![capture_reasons.svg](capture_reasons.svg)
- [gates.svg](gates.svg)  ![gates.svg](gates.svg)
- [topics.svg](topics.svg)  ![topics.svg](topics.svg)

## Neuron capacity

| variant | sites | bytes | CE | value norm | exact |
|---|---|---|---|---|---|
| single | 1 | 6 | 0.220 | 85.4 | hit |
| single | 1 | 8 | 0.705 | 90.9 | miss |
| single | 1 | 10 | 1.479 | 91.2 | miss |
| single | 1 | 12 | 2.030 | 83.4 | miss |
| single | 1 | 16 | 3.489 | 94.0 | miss |
| single | 1 | 24 | 3.617 | 105.9 | miss |
| single | 1 | 32 | 4.332 | 112.2 | miss |

## Headline results

- `transport_v2.log`: A 0.417 -> 0.000 -> 0.000 (base/damaged/keyed) | B 1.000 -> 0.500 -> 0.000
- `rzo.log`: base 3.5786 | adam 0.3888 (139 MiB) | rzo 36.3993 (56 MiB)

## Suite and bench numbers

- `battery_v3e.log`: recall 154/162, precision 17/18
- `transport_v2.log`: no countable line
- `rzo.log`: no countable line
- `arch_race_v1.log`: no countable line
- `suites2.log`: ACCESS-TEST 31/31, BASH-COMPOSITE-DONE 33/33, BASH-TEST-DONE 17/17, DIAGRAM-TEST 11/11, JOIN-TEST-DONE 12/12, PAIR-JOIN-TEST-DONE 11/11

## Capture journal

2 rows. Verdicts: copy_rejected 2. Reasons: no_value 2.

- `remind me what my wifi pasword is` -> copy_rejected (no_value)
- `remind me what my wifi pasword is` -> copy_rejected (no_value)

## Topics

Weight by group: decoder 232, tests 217, battery 214, neurons 212, grammar 114, capture 27.

Frequent terms: gate (194), tool (188), rebar (185), decoder (147), graft (141), test (138), docs (138), data (133), plan (133), battery (133), bfcl (123), never (121).

## Most recent record entries

- REBAR round 7 — the harness adaptation (DSH forked to REBAR) 07/12/26 ~16:30
- Round 7 (07/12/26) - live trace, web anaphora, v3e verdict
- Round: the auto-web switch becomes a real control (07/12/26)
- Round: the eight papers, tested rather than admired (07/12/26)
- Round 2: the transplant program closes empty (07/12/26)

## Checkpoints

- `x14_oracle2.pt` 76.4 MB
- `x14_surprise.pt` 76.4 MB
- `x14_surprise2.pt` 76.4 MB
- `x19_knn.pt` 76.4 MB
- `x19_knn2.pt` 76.4 MB
- `x19_knn3.pt` 76.4 MB
- `x36_win.pt` 50.7 MB
- `x39_notebook.pt` 51.6 MB
