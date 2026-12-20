# ASC focused test on real Rebar saved LME rows

Engine head `e5449782`, 500 oracle cases (85 heldout), today 2026-12-20.

## 0. The flat policy is the engine's saved consolidation

Rebuilt `key: value` active sets against the saved per-case `imprint.json`: 13/60 rows exactly equal, 1204/1409 entries overlap.

Leakage control: poisoning `answer`, `answer_session_ids` and `has_answer` left the event log identical on 20/20 rows.

## 1. Mechanism test (P1/P2)

Queries are generated from each row's event log (entities with a change or a temporary aspect, 4 per row, 5 operators). Gold is computed from the full log, never from the LME label.

### baseline

| budget | op | n | flat | asc | asc-flat |
|---|---|---|---|---|---|
| 32 | current | 1302 | 0.1436 | 0.1367 | -0.0069 |
| 32 | count | 1302 | 0.0422 | 0.0791 | 0.0369 |
| 32 | count>1 | 730 | 0.0 | 0.0616 | 0.0616 |
| 32 | duration | 1302 | 0.129 | 0.172 | 0.043 |
| 32 | duration>0 | 221 | 0.0 | 0.0995 | 0.0995 |
| 32 | first | 1302 | 0.0422 | 0.063 | 0.0208 |
| 32 | single | 1302 | 0.1475 | 0.1359 | -0.0116 |
| 64 | current | 1302 | 0.2819 | 0.2212 | -0.0607 |
| 64 | count | 1302 | 0.1014 | 0.2127 | 0.1113 |
| 64 | count>1 | 730 | 0.0 | 0.2329 | 0.2329 |
| 64 | duration | 1302 | 0.2481 | 0.3218 | 0.0737 |
| 64 | duration>0 | 221 | 0.0 | 0.2127 | 0.2127 |
| 64 | first | 1302 | 0.1014 | 0.1029 | 0.0015 |
| 64 | single | 1302 | 0.2888 | 0.225 | -0.0638 |
| 128 | current | 1302 | 0.5215 | 0.3049 | -0.2166 |
| 128 | count | 1302 | 0.2227 | 0.4877 | 0.265 |
| 128 | count>1 | 730 | 0.0 | 0.5973 | 0.5973 |
| 128 | duration | 1302 | 0.4455 | 0.533 | 0.0875 |
| 128 | duration>0 | 221 | 0.0 | 0.3846 | 0.3846 |
| 128 | first | 1302 | 0.222 | 0.1813 | -0.0407 |
| 128 | single | 1302 | 0.5376 | 0.3095 | -0.2281 |
| 256 | current | 1302 | 0.7888 | 0.4816 | -0.3072 |
| 256 | count | 1302 | 0.3525 | 0.7742 | 0.4217 |
| 256 | count>1 | 730 | 0.0 | 0.8986 | 0.8986 |
| 256 | duration | 1302 | 0.672 | 0.7926 | 0.1206 |
| 256 | duration>0 | 221 | 0.0 | 0.6516 | 0.6516 |
| 256 | first | 1302 | 0.3525 | 0.3502 | -0.0023 |
| 256 | single | 1302 | 0.8065 | 0.4908 | -0.3157 |
| 512 | current | 1302 | 0.9432 | 0.735 | -0.2082 |
| 512 | count | 1302 | 0.4217 | 0.9432 | 0.5215 |
| 512 | count>1 | 730 | 0.0 | 0.9945 | 0.9945 |
| 512 | duration | 1302 | 0.8018 | 0.9439 | 0.1421 |
| 512 | duration>0 | 221 | 0.0 | 0.905 | 0.905 |
| 512 | first | 1302 | 0.4217 | 0.6152 | 0.1935 |
| 512 | single | 1302 | 0.9654 | 0.7396 | -0.2258 |
| 1024 | current | 1302 | 0.9739 | 0.9286 | -0.0453 |
| 1024 | count | 1302 | 0.4393 | 0.9962 | 0.5569 |
| 1024 | count>1 | 730 | 0.0 | 1.0 | 1.0 |
| 1024 | duration | 1302 | 0.8295 | 0.9962 | 0.1667 |
| 1024 | duration>0 | 221 | 0.0 | 0.991 | 0.991 |
| 1024 | first | 1302 | 0.4393 | 0.8671 | 0.4278 |
| 1024 | single | 1302 | 0.9992 | 0.9309 | -0.0683 |

### heldout

| budget | op | n | flat | asc | asc-flat |
|---|---|---|---|---|---|
| 32 | current | 223 | 0.1435 | 0.1211 | -0.0224 |
| 32 | count | 223 | 0.0448 | 0.0897 | 0.0449 |
| 32 | count>1 | 118 | 0.0 | 0.0932 | 0.0932 |
| 32 | duration | 223 | 0.1211 | 0.1749 | 0.0538 |
| 32 | duration>0 | 39 | 0.0 | 0.1282 | 0.1282 |
| 32 | first | 223 | 0.0448 | 0.0628 | 0.018 |
| 32 | single | 223 | 0.148 | 0.1166 | -0.0314 |
| 64 | current | 223 | 0.2825 | 0.2511 | -0.0314 |
| 64 | count | 223 | 0.1031 | 0.1973 | 0.0942 |
| 64 | count>1 | 118 | 0.0 | 0.2119 | 0.2119 |
| 64 | duration | 223 | 0.2511 | 0.3274 | 0.0763 |
| 64 | duration>0 | 39 | 0.0 | 0.2564 | 0.2564 |
| 64 | first | 223 | 0.1031 | 0.1031 | 0.0 |
| 64 | single | 223 | 0.2915 | 0.2646 | -0.0269 |
| 128 | current | 223 | 0.5291 | 0.3318 | -0.1973 |
| 128 | count | 223 | 0.2422 | 0.4753 | 0.2331 |
| 128 | count>1 | 118 | 0.0 | 0.5593 | 0.5593 |
| 128 | duration | 223 | 0.4574 | 0.5202 | 0.0628 |
| 128 | duration>0 | 39 | 0.0 | 0.4872 | 0.4872 |
| 128 | first | 223 | 0.2377 | 0.1883 | -0.0494 |
| 128 | single | 223 | 0.5516 | 0.3453 | -0.2063 |
| 256 | current | 223 | 0.7803 | 0.5022 | -0.2781 |
| 256 | count | 223 | 0.3722 | 0.7578 | 0.3856 |
| 256 | count>1 | 118 | 0.0 | 0.8729 | 0.8729 |
| 256 | duration | 223 | 0.6816 | 0.7668 | 0.0852 |
| 256 | duration>0 | 39 | 0.0 | 0.7436 | 0.7436 |
| 256 | first | 223 | 0.3677 | 0.3722 | 0.0045 |
| 256 | single | 223 | 0.8072 | 0.5067 | -0.3005 |
| 512 | current | 223 | 0.9417 | 0.722 | -0.2197 |
| 512 | count | 223 | 0.4529 | 0.9372 | 0.4843 |
| 512 | count>1 | 118 | 0.0 | 0.9915 | 0.9915 |
| 512 | duration | 223 | 0.7982 | 0.9417 | 0.1435 |
| 512 | duration>0 | 39 | 0.0 | 0.8718 | 0.8718 |
| 512 | first | 223 | 0.4484 | 0.6099 | 0.1615 |
| 512 | single | 223 | 0.9686 | 0.722 | -0.2466 |
| 1024 | current | 223 | 0.9686 | 0.9552 | -0.0134 |
| 1024 | count | 223 | 0.4709 | 0.9955 | 0.5246 |
| 1024 | count>1 | 118 | 0.0 | 1.0 | 1.0 |
| 1024 | duration | 223 | 0.8206 | 0.9955 | 0.1749 |
| 1024 | duration>0 | 39 | 0.0 | 0.9744 | 0.9744 |
| 1024 | first | 223 | 0.4664 | 0.8565 | 0.3901 |
| 1024 | single | 223 | 0.9955 | 0.9552 | -0.0403 |

### masked

| budget | op | n | flat | asc | asc-flat |
|---|---|---|---|---|---|
| 32 | current | 82 | 0.1707 | 0.1585 | -0.0122 |
| 32 | count | 82 | 0.0488 | 0.0488 | 0.0 |
| 32 | count>1 | 51 | 0.0 | 0.0196 | 0.0196 |
| 32 | duration | 82 | 0.1585 | 0.1951 | 0.0366 |
| 32 | duration>0 | 11 | 0.0 | 0.0909 | 0.0909 |
| 32 | first | 82 | 0.0488 | 0.0854 | 0.0366 |
| 32 | single | 82 | 0.1707 | 0.1585 | -0.0122 |
| 64 | current | 82 | 0.3171 | 0.2805 | -0.0366 |
| 64 | count | 82 | 0.1098 | 0.1951 | 0.0853 |
| 64 | count>1 | 51 | 0.0 | 0.1765 | 0.1765 |
| 64 | duration | 82 | 0.2927 | 0.3537 | 0.061 |
| 64 | duration>0 | 11 | 0.0 | 0.0909 | 0.0909 |
| 64 | first | 82 | 0.1098 | 0.1341 | 0.0243 |
| 64 | single | 82 | 0.3171 | 0.2805 | -0.0366 |
| 128 | current | 82 | 0.622 | 0.3171 | -0.3049 |
| 128 | count | 82 | 0.2317 | 0.4512 | 0.2195 |
| 128 | count>1 | 51 | 0.0 | 0.451 | 0.451 |
| 128 | duration | 82 | 0.5976 | 0.5488 | -0.0488 |
| 128 | duration>0 | 11 | 0.0 | 0.1818 | 0.1818 |
| 128 | first | 82 | 0.2317 | 0.1707 | -0.061 |
| 128 | single | 82 | 0.6463 | 0.3171 | -0.3292 |
| 256 | current | 82 | 0.8293 | 0.5366 | -0.2927 |
| 256 | count | 82 | 0.2927 | 0.7317 | 0.439 |
| 256 | count>1 | 51 | 0.0 | 0.8235 | 0.8235 |
| 256 | duration | 82 | 0.7805 | 0.7683 | -0.0122 |
| 256 | duration>0 | 11 | 0.0 | 0.3636 | 0.3636 |
| 256 | first | 82 | 0.2927 | 0.3659 | 0.0732 |
| 256 | single | 82 | 0.8537 | 0.5366 | -0.3171 |
| 512 | current | 82 | 0.9634 | 0.7805 | -0.1829 |
| 512 | count | 82 | 0.378 | 0.939 | 0.561 |
| 512 | count>1 | 51 | 0.0 | 1.0 | 1.0 |
| 512 | duration | 82 | 0.8659 | 0.939 | 0.0731 |
| 512 | duration>0 | 11 | 0.0 | 0.8182 | 0.8182 |
| 512 | first | 82 | 0.378 | 0.5366 | 0.1586 |
| 512 | single | 82 | 1.0 | 0.7805 | -0.2195 |
| 1024 | current | 82 | 0.9634 | 0.9512 | -0.0122 |
| 1024 | count | 82 | 0.378 | 1.0 | 0.622 |
| 1024 | count>1 | 51 | 0.0 | 1.0 | 1.0 |
| 1024 | duration | 82 | 0.8659 | 1.0 | 0.1341 |
| 1024 | duration>0 | 11 | 0.0 | 1.0 | 1.0 |
| 1024 | first | 82 | 0.378 | 0.8902 | 0.5122 |
| 1024 | single | 82 | 1.0 | 0.9512 | -0.0488 |

### shuffled

| budget | op | n | flat | asc | asc-flat |
|---|---|---|---|---|---|
| 32 | current | 1302 | 0.1413 | 0.1321 | -0.0092 |
| 32 | count | 1302 | 0.043 | 0.0806 | 0.0376 |
| 32 | count>1 | 730 | 0.0 | 0.0671 | 0.0671 |
| 32 | duration | 1302 | 0.1267 | 0.1651 | 0.0384 |
| 32 | duration>0 | 222 | 0.0 | 0.0991 | 0.0991 |
| 32 | first | 1302 | 0.043 | 0.063 | 0.02 |
| 32 | single | 1302 | 0.1452 | 0.1313 | -0.0139 |
| 64 | current | 1302 | 0.2842 | 0.222 | -0.0622 |
| 64 | count | 1302 | 0.1045 | 0.2197 | 0.1152 |
| 64 | count>1 | 730 | 0.0 | 0.2397 | 0.2397 |
| 64 | duration | 1302 | 0.2496 | 0.3226 | 0.073 |
| 64 | duration>0 | 222 | 0.0 | 0.2117 | 0.2117 |
| 64 | first | 1302 | 0.1045 | 0.1114 | 0.0069 |
| 64 | single | 1302 | 0.2903 | 0.2258 | -0.0645 |
| 128 | current | 1302 | 0.5161 | 0.3072 | -0.2089 |
| 128 | count | 1302 | 0.225 | 0.4923 | 0.2673 |
| 128 | count>1 | 730 | 0.0 | 0.6014 | 0.6014 |
| 128 | duration | 1302 | 0.4378 | 0.533 | 0.0952 |
| 128 | duration>0 | 222 | 0.0 | 0.3829 | 0.3829 |
| 128 | first | 1302 | 0.2243 | 0.1836 | -0.0407 |
| 128 | single | 1302 | 0.5315 | 0.3111 | -0.2204 |
| 256 | current | 1302 | 0.7857 | 0.477 | -0.3087 |
| 256 | count | 1302 | 0.351 | 0.7773 | 0.4263 |
| 256 | count>1 | 730 | 0.0 | 0.9 | 0.9 |
| 256 | duration | 1302 | 0.6659 | 0.7942 | 0.1283 |
| 256 | duration>0 | 222 | 0.0 | 0.6577 | 0.6577 |
| 256 | first | 1302 | 0.351 | 0.3472 | -0.0038 |
| 256 | single | 1302 | 0.8018 | 0.4846 | -0.3172 |
| 512 | current | 1302 | 0.9455 | 0.7373 | -0.2082 |
| 512 | count | 1302 | 0.4209 | 0.9478 | 0.5269 |
| 512 | count>1 | 730 | 0.0 | 0.9959 | 0.9959 |
| 512 | duration | 1302 | 0.8026 | 0.9478 | 0.1452 |
| 512 | duration>0 | 222 | 0.0 | 0.9054 | 0.9054 |
| 512 | first | 1302 | 0.4209 | 0.6121 | 0.1912 |
| 512 | single | 1302 | 0.9662 | 0.7412 | -0.225 |
| 1024 | current | 1302 | 0.9754 | 0.927 | -0.0484 |
| 1024 | count | 1302 | 0.4393 | 0.9962 | 0.5569 |
| 1024 | count>1 | 730 | 0.0 | 1.0 | 1.0 |
| 1024 | duration | 1302 | 0.8287 | 0.9962 | 0.1675 |
| 1024 | duration>0 | 222 | 0.0 | 0.991 | 0.991 |
| 1024 | first | 1302 | 0.4393 | 0.8725 | 0.4332 |
| 1024 | single | 1302 | 0.9992 | 0.9293 | -0.0699 |

### Leaf-share sensitivity (baseline, budget 256)

Share of the budget the summary layer may take; the rest is leaves.

| leaf share | op | n | flat | asc |
|---|---|---|---|---|
| 0.25 | count | 1302 | 0.3525 | 0.8372 |
| 0.25 | duration | 1302 | 0.672 | 0.8418 |
| 0.25 | single | 1302 | 0.8065 | 0.3295 |
| 0.5 | count | 1302 | 0.3525 | 0.7742 |
| 0.5 | duration | 1302 | 0.672 | 0.7926 |
| 0.5 | single | 1302 | 0.8065 | 0.4908 |
| 0.75 | count | 1302 | 0.3525 | 0.6682 |
| 0.75 | duration | 1302 | 0.672 | 0.7296 |
| 0.75 | single | 1302 | 0.8065 | 0.6252 |

### Reading the sweep

Flat -> ASC, baseline split:

- P1, count: B=256 0.352 -> 0.774 (+0.422); count>1 at B=256 0.000 -> 0.899 (+0.899). Flat can never be right on a multi-valued entity (it keeps one value); ASC's summary is right whenever the summary fits.
- P1, duration: B=256 0.672 -> 0.793 (+0.121); duration>0 at B=256 0.000 -> 0.652 (+0.652).
- P1, order: first at B=256 0.352 -> 0.350 (-0.002), at B=1024 0.439 -> 0.867 (+0.428).
- P2, single-hop: B=256 0.806 -> 0.491 (-0.316); B=1024 0.999 -> 0.931 (-0.068). The prediction is a tie; it is false at every budget tested: ASC keeps every event, about twice the entries flat keeps (one per entity), so at a matched cap its leaves are truncated first.
- current: B=256 0.789 -> 0.482 (-0.307); B=1024 0.974 -> 0.929 (-0.045). Same cause: the aspect-aware pick needs the leaf of the standing assertion, which may not have survived the budget.

The leaf-share sensitivity shows the trade is continuous: more leaves recover single-hop and cost count/duration. No share at B=256 makes ASC tie flat on single-hop, so the failure is the budget arithmetic, not one allocation choice.

## 2. Real questions (deterministic reader)

Question text only for the operator and the entity link; the value comes from the memory. EM/F1 are the harness's own normalised metrics; coverage is the share of rows where the reader produced an answer.

| split | type | n | covered | flat EM | asc EM | flat F1 | asc F1 |
|---|---|---|---|---|---|---|---|
| baseline | knowledge-update | 55 | 52 | 0.0 | 0.0 | 0.051 | 0.0386 |
| baseline | multi-session | 93 | 80 | 0.0 | 0.0 | 0.0236 | 0.0125 |
| baseline | single-session-assistant | 41 | 41 | 0.0244 | 0.0244 | 0.0751 | 0.0781 |
| baseline | single-session-preference | 14 | 14 | 0.0 | 0.0 | 0.0374 | 0.0348 |
| baseline | single-session-user | 40 | 40 | 0.0 | 0.0 | 0.0256 | 0.0203 |
| baseline | temporal-reasoning | 87 | 82 | 0.0 | 0.0 | 0.0117 | 0.0074 |
| heldout | knowledge-update | 5 | 4 | 0.0 | 0.0 | 0.1143 | 0.1143 |
| heldout | multi-session | 14 | 10 | 0.0 | 0.0 | 0.0024 | 0.0 |
| heldout | single-session-assistant | 7 | 7 | 0.0 | 0.0 | 0.0 | 0.0 |
| heldout | single-session-preference | 2 | 2 | 0.0 | 0.0 | 0.0385 | 0.0385 |
| heldout | single-session-user | 8 | 8 | 0.0 | 0.0 | 0.0139 | 0.0139 |
| heldout | temporal-reasoning | 15 | 14 | 0.0 | 0.0 | 0.0133 | 0.0111 |
| masked | multi-session | 7 | 6 | 0.0 | 0.0 | 0.0714 | 0.0714 |
| masked | temporal-reasoning | 6 | 5 | 0.0 | 0.0 | 0.0093 | 0.0 |
| shuffled | knowledge-update | 55 | 52 | 0.0 | 0.0 | 0.051 | 0.0386 |
| shuffled | multi-session | 93 | 79 | 0.0 | 0.0 | 0.0236 | 0.0125 |
| shuffled | single-session-assistant | 41 | 41 | 0.0244 | 0.0244 | 0.0751 | 0.0781 |
| shuffled | single-session-preference | 14 | 14 | 0.0 | 0.0 | 0.0374 | 0.0348 |
| shuffled | single-session-user | 40 | 40 | 0.0 | 0.0 | 0.0256 | 0.0203 |
| shuffled | temporal-reasoning | 87 | 82 | 0.0 | 0.0 | 0.0091 | 0.0093 |

## 3. Shape audit (P3)

Natural: flat entries that promote a completed event to current, drop change points or keep no interval, against aggregate errors. Injected: one entity summary corrupted per row, read blind vs fail-closed.

### natural

| bucket | n | wrong | abstain |
|---|---|---|---|
| aspect_promoted=1 | 376 | 0.1356 | 0.0 |
| changes_dropped=0 | 656 | 0.0899 | 0.0 |
| no_interval=1 | 792 | 0.1894 | 0.0 |
| aspect_promoted=0 | 1268 | 0.4188 | 0.0 |
| changes_dropped=1 | 988 | 0.5294 | 0.0 |
| no_interval=0 | 852 | 0.507 | 0.0 |

### injected

| bucket | n | wrong | abstain |
|---|---|---|---|
| tampered_no_audit | 240 | 0.2958 | 0.0 |
| tampered_audited | 240 | 0.0 | 0.0 |
| clean_control | 240 | 0.0 | 0.0 |

The injected control is the clean P3 test: trusting a corrupted summary is wrong on the same 240 queries where the fail-closed audit is wrong 0 times (it rejects the summary and falls back to leaves). The natural buckets are confounded by the operator mix - an entity with dropped change points is exactly the one asked count questions, where flat must be wrong - so only `changes_dropped` reads in the predicted direction.

## 4. Baseline context (saved runs, not this test)

| run | n | EM | F1 | F1 alt |
|---|---|---|---|---|
| sem-base | 500 | 0.251063829787234 | 0.34449706049281664 | 0.38047613461018864 |
| sem-final | 500 | 0.26170212765957446 | 0.34973804085847143 | 0.3857171149758434 |
| sem-final-held | 85 | 0.2289156626506024 | 0.3523029413752501 | 0.41197018176538197 |
| sem-masked | 500 | 0.0 | 0.002192134107027724 | 0.002192134107027724 |
| sem-shuffled | 500 | 0.2574468085106383 | 0.34822046474813584 | 0.3841995388655078 |

Independent judge sample: n=120, agreement with the local judge 0.8917, kappa 0.7845 (64 independent yes vs 55 local yes).

## 5. Residual

- The reader is a deterministic rule set, not Rebar's full answer path: absolute EM is a floor, and only the flat/ASC difference is read as the policy effect.
- The event extractor is the engine's own, so it misses claims the engine misses; ASC cannot preserve what was never a candidate.
- The aspect rule reads tense from one sentence; it is the same rule for both policies, so it cannot favour ASC, but it can be wrong on both.
- Summaries are budgeted 50/50 with leaves by default; the sensitivity table shows the split moves the crossover but no split recovers P2 at B=256.
- Matched budget is a matched cap, not matched usage: at B=1024 flat stores everything it has (mean 375 words) while ASC is still cap-bound (mean 792). At B<=256 both are cap-bound, so the negative P2 result is measured where the comparison is strictest.
- The validation reproduces 1204/1409 saved active entries (85%%): the saved store also holds the undated turn-teach path, which this harness does not rebuild.

## 6. Reproduce

```
cd /data/agent-work/wt-test-supermem-asc/research/testing/super-memory/asc
python3 asc_test.py                     # exit 0
python3 run_asc_test.py --sensitivity   # exit 0
```

CPU only, stdlib plus the checkout itself; no model, GPU or network. results.json holds every table above.
