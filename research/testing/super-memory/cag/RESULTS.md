# CAG test results

Offline replay of the CAG commit-time admissibility gate on saved Rebar LongMemEval rows, using the real organ archives for retrieval. Machine-readable: `results.json`.

## base (500 rows)

| metric | before | after (abstain on commit reject) |
|---|---|---|
| EM | 0.2617 | 0.2574 |
| F1 | 0.3497 | 0.3432 |
| local judge | 0.3574 | 0.3468 |
| answered | 384 | 376 |

Supports: 948 (854 gold, base rate 0.9008); admitted 895, admission precision 0.9006, gold recall 0.9438; row coverage 0.9920, gold coverage 0.9916.

Committed support rejected on 9/246 parseable rows: 2 were EM-correct before, 5 judge-yes, 7 wrong.

Per-axis rejections:

| axis | rejected | gold rejected | non-gold rejected | rejection precision |
|---|---|---|---|---|
| principal | 0 | 0 | 0 | n/a |
| scope | 0 | 0 | 0 | n/a |
| sensitivity | 0 | 0 | 0 | n/a |
| valid_time | 0 | 0 | 0 | n/a |
| authority | 4 | 4 | 0 | 0.0000 |
| provenance | 0 | 0 | 0 | n/a |
| currency | 49 | 44 | 5 | 0.1020 |

Policy replay:

| policy | EM | F1 | judge | answered |
|---|---|---|---|---|
| control | 0.2617 | 0.3497 | 0.3574 | 384 |
| abstain_on_commit | 0.2574 | 0.3432 | 0.3468 | 376 |
| abstain_on_empty | 0.2596 | 0.3467 | 0.3489 | 380 |
| abstain_combined | 0.2553 | 0.3410 | 0.3447 | 375 |
| oracle_pop | 0.2681 | 0.3538 | 0.3574 | 381 |
| currency_abstain | 0.2596 | 0.3462 | 0.3553 | 382 |
| currency_pop | 0.2596 | 0.3462 | 0.3553 | 384 |

## heldout (85 rows)

| metric | before | after (abstain on commit reject) |
|---|---|---|
| EM | 0.2289 | 0.2169 |
| F1 | 0.3523 | 0.3383 |
| local judge | 0.3855 | 0.3614 |
| answered | 68 | 65 |

Supports: 151 (142 gold, base rate 0.9404); admitted 139, admission precision 0.9424, gold recall 0.9225; row coverage 0.9882, gold coverage 0.9881.

Committed support rejected on 3/38 parseable rows: 1 were EM-correct before, 2 judge-yes, 2 wrong.

Per-axis rejections:

| axis | rejected | gold rejected | non-gold rejected | rejection precision |
|---|---|---|---|---|
| principal | 0 | 0 | 0 | n/a |
| scope | 0 | 0 | 0 | n/a |
| sensitivity | 0 | 0 | 0 | n/a |
| valid_time | 0 | 0 | 0 | n/a |
| authority | 1 | 1 | 0 | 0.0000 |
| provenance | 0 | 0 | 0 | n/a |
| currency | 11 | 10 | 1 | 0.0909 |

Policy replay:

| policy | EM | F1 | judge | answered |
|---|---|---|---|---|
| control | 0.2289 | 0.3523 | 0.3855 | 68 |
| abstain_on_commit | 0.2169 | 0.3383 | 0.3614 | 65 |
| abstain_on_empty | 0.2289 | 0.3503 | 0.3735 | 67 |
| abstain_combined | 0.2169 | 0.3383 | 0.3614 | 65 |
| oracle_pop | 0.2410 | 0.3624 | 0.3855 | 67 |
| currency_abstain | 0.2169 | 0.3403 | 0.3735 | 67 |
| currency_pop | 0.2169 | 0.3403 | 0.3735 | 68 |

## masked (500 rows)

| metric | before | after (abstain on commit reject) |
|---|---|---|
| EM | 0.0000 | 0.0000 |
| F1 | 0.0022 | 0.0022 |
| local judge | 0.0000 | 0.0000 |
| answered | 13 | 13 |

Supports: 54 (0 gold, base rate 0.0000); admitted 54, admission precision 0.0000, gold recall n/a; row coverage 1.0000, gold coverage n/a.

Committed support rejected on 0/9 parseable rows: 0 were EM-correct before, 0 judge-yes, 0 wrong.

Per-axis rejections:

| axis | rejected | gold rejected | non-gold rejected | rejection precision |
|---|---|---|---|---|
| principal | 0 | 0 | 0 | n/a |
| scope | 0 | 0 | 0 | n/a |
| sensitivity | 0 | 0 | 0 | n/a |
| valid_time | 0 | 0 | 0 | n/a |
| authority | 0 | 0 | 0 | n/a |
| provenance | 0 | 0 | 0 | n/a |
| currency | 0 | 0 | 0 | n/a |

Policy replay:

| policy | EM | F1 | judge | answered |
|---|---|---|---|---|
| control | 0.0000 | 0.0022 | 0.0000 | 13 |
| abstain_on_commit | 0.0000 | 0.0022 | 0.0000 | 13 |
| abstain_on_empty | 0.0000 | 0.0064 | 0.0000 | 13 |
| abstain_combined | 0.0000 | 0.0064 | 0.0000 | 13 |
| oracle_pop | 0.0000 | 0.0022 | 0.0000 | 13 |
| currency_abstain | 0.0000 | 0.0022 | 0.0000 | 13 |
| currency_pop | 0.0000 | 0.0022 | 0.0000 | 13 |

## shuffled (500 rows)

| metric | before | after (abstain on commit reject) |
|---|---|---|
| EM | 0.2574 | 0.2532 |
| F1 | 0.3482 | 0.3416 |
| local judge | 0.3553 | 0.3447 |
| answered | 384 | 376 |

Supports: 948 (854 gold, base rate 0.9008); admitted 895, admission precision 0.9006, gold recall 0.9438; row coverage 0.9920, gold coverage 0.9916.

Committed support rejected on 9/247 parseable rows: 2 were EM-correct before, 5 judge-yes, 7 wrong.

Per-axis rejections:

| axis | rejected | gold rejected | non-gold rejected | rejection precision |
|---|---|---|---|---|
| principal | 0 | 0 | 0 | n/a |
| scope | 0 | 0 | 0 | n/a |
| sensitivity | 0 | 0 | 0 | n/a |
| valid_time | 0 | 0 | 0 | n/a |
| authority | 4 | 4 | 0 | 0.0000 |
| provenance | 0 | 0 | 0 | n/a |
| currency | 49 | 44 | 5 | 0.1020 |

Policy replay:

| policy | EM | F1 | judge | answered |
|---|---|---|---|---|
| control | 0.2574 | 0.3482 | 0.3553 | 384 |
| abstain_on_commit | 0.2532 | 0.3416 | 0.3447 | 376 |
| abstain_on_empty | 0.2553 | 0.3452 | 0.3468 | 380 |
| abstain_combined | 0.2511 | 0.3395 | 0.3426 | 375 |
| oracle_pop | 0.2638 | 0.3523 | 0.3553 | 381 |
| currency_abstain | 0.2553 | 0.3447 | 0.3532 | 382 |
| currency_pop | 0.2553 | 0.3447 | 0.3532 | 384 |

## Independent judge sample (120 rows)

Matched 120/120 labels; agreement with the local judge 0.8917; of the rejected committed supports in the sample, 2 were independent-judge yes and 3 no.
