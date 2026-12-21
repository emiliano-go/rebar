# S6 - proof-carrying memory stack end-to-end

Date 2026-12-20. Branch `research/supermem-s6`, worktree `/data/agent-work/wt-test-supermem-s6`.
Saved Rebar LME rows, CPU only, no model server, no GPU. Candidate answer = the saved engine prediction; stages certify or veto it, a veto abstains.

## Commands

```
cd research/testing/super-memory/s6 && python3 -m unittest test_stack   # exit 0
TMPDIR=/data/agent-work/tmp python3 research/testing/super-memory/s6/run_s6.py   # exit 0
TMPDIR=/data/agent-work/tmp python3 research/testing/super-memory/s6/run_s6_native.py   # exit 0
```

## Verdict

The stack does not compose into an answer gain. Every stack_4 row is also accepted by ASC, IIMT, CEA and OCMC (17/500 rows, 3.4% coverage, 52.9% judge precision): that precision is a certified improvement over the 29.8% baseline (JAME RSPI at 15% contamination [0.4286,0.6429] vs [0.1741,0.3506]) but it throws away 96.6% of the rows, and IIMT alone ranks correctness better (AUROC 0.634 at 73.8% coverage). The most precise certificate is CEA-full (111 rows, judge precision 1.000, AUROC 0.873), but it is definitional: its J level reads the same local judge label it is scored against and its P level reads the gold session ids; the gold-free CEA (A and S) is nearly vacuous (82.4% coverage, AUROC 0.482) and its binding level is J on 380/500 rows. On OCMC's own 50 hand-written obligation trees the single OCMC stage is the clear winner (EM 0.68 vs the saved prediction's 0.36 at 96% coverage, 0.708 EM among closed rows), and adding the other three certificates cuts coverage to 30% for +2.5 points of precision (EM 0.22). The individual gains are real but disjoint; conjunction cancels them, and no measured stack beats the best single component on EM, AUROC or cost-adjusted precision.

## baseline (n=500)

| arm | cov | EM all | F1 all | judge all | EM acc | judge acc | dEM vs base [95% CI] | AUROC(judge) |
|---|---|---|---|---|---|---|---|---|
| baseline | 100.0% | 0.224 | 0.311 | 0.298 | 0.224 | 0.298 | n/a | n/a |
| oracle_ceiling | 29.8% | 0.224 | 0.250 | 0.298 | 0.752 | 1.000 | +0.000 [+0.000,+0.000] | 1.000 |
| asc | 17.2% | 0.052 | 0.068 | 0.058 | 0.302 | 0.337 | -0.172 [-0.206,-0.140] | 0.516 |
| iimt | 73.8% | 0.212 | 0.287 | 0.276 | 0.287 | 0.374 | -0.012 [-0.022,-0.004] | 0.634 |
| cea | 82.4% | 0.194 | 0.263 | 0.238 | 0.235 | 0.289 | -0.030 [-0.046,-0.016] | 0.482 |
| cea_full | 22.2% | 0.178 | 0.196 | 0.222 | 0.802 | 1.000 | -0.046 [-0.066,-0.028] | 0.873 |
| ocmc | 23.2% | 0.098 | 0.111 | 0.104 | 0.422 | 0.448 | -0.126 [-0.156,-0.098] | 0.583 |
| ocmc_proof | 15.4% | 0.064 | 0.071 | 0.066 | 0.416 | 0.429 | -0.160 [-0.194,-0.130] | 0.548 |
| cea_iimt | 80.4% | 0.186 | 0.253 | 0.230 | 0.231 | 0.286 | -0.038 [-0.056,-0.022] | 0.477 |
| ocmc_iimt | 22.0% | 0.092 | 0.105 | 0.098 | 0.418 | 0.446 | -0.132 [-0.164,-0.104] | 0.578 |
| stack_any | 95.2% | 0.222 | 0.308 | 0.294 | 0.233 | 0.309 | -0.002 [-0.006,+0.000] | 0.525 |
| stack_2 | 64.2% | 0.188 | 0.247 | 0.224 | 0.293 | 0.349 | -0.036 [-0.052,-0.020] | 0.578 |
| stack_3 | 22.8% | 0.080 | 0.098 | 0.088 | 0.351 | 0.386 | -0.144 [-0.176,-0.114] | 0.548 |
| stack_4 | 3.4% | 0.018 | 0.019 | 0.018 | 0.529 | 0.529 | -0.206 [-0.242,-0.172] | 0.519 |
| no_asc | 17.8% | 0.086 | 0.098 | 0.090 | 0.483 | 0.506 | -0.138 [-0.170,-0.108] | 0.588 |
| no_iimt | 5.2% | 0.028 | 0.031 | 0.028 | 0.538 | 0.538 | -0.196 [-0.232,-0.162] | 0.530 |
| no_cea | 3.4% | 0.018 | 0.019 | 0.018 | 0.529 | 0.529 | -0.206 [-0.242,-0.172] | 0.519 |
| no_ocmc | 14.6% | 0.046 | 0.059 | 0.052 | 0.315 | 0.356 | -0.178 [-0.212,-0.146] | 0.520 |

Gate pass counts and reasons:

```
asc       86
iimt      369
cea       412
cea_full  111
ocmc      116
```

CEA-full first binding level: `{'A': 59, 'J': 380, 'P': 33, 'S': 28}`

Diagnostics: `{'asc_at_least_flat': 0.914, 'asc_retention': 0.2305, 'asc_shape_violations': 0.448, 'em_by_shape': {'clean': {'em': 0.2241, 'n': 348}, 'violated': {'em': 0.2237, 'n': 152}}, 'flat_retention': 0.2211, 'ocmc_closed': 116, 'ocmc_closed_unsound': 39, 'ocmc_proof': 77}`

JAME certificates at 15% contamination (judge target):

| arm | n | passes | point | RSPI | baseline RSPI | certified improvement |
|---|---|---|---|---|---|---|
| baseline | 500 | 149 | 0.2980 | [0.1741,0.3506] | [0.1741,0.3506] | False |
| oracle_ceiling | 149 | 149 | 1.0000 | [1.0000,1.0000] | [0.1741,0.3506] | True |
| asc | 86 | 29 | 0.3372 | [0.2192,0.3973] | [0.1741,0.3506] | False |
| iimt | 369 | 138 | 0.3740 | [0.2620,0.4409] | [0.1741,0.3506] | False |
| cea | 412 | 119 | 0.2888 | [0.1629,0.3400] | [0.1741,0.3506] | False |
| cea_full | 111 | 111 | 1.0000 | [1.0000,1.0000] | [0.1741,0.3506] | True |
| ocmc | 116 | 52 | 0.4483 | [0.3469,0.5306] | [0.1741,0.3506] | False |
| ocmc_proof | 77 | 33 | 0.4286 | [0.3231,0.5077] | [0.1741,0.3506] | False |
| cea_iimt | 402 | 115 | 0.2861 | [0.1584,0.3372] | [0.1741,0.3506] | False |
| ocmc_iimt | 110 | 49 | 0.4455 | [0.3441,0.5269] | [0.1741,0.3506] | False |
| stack_any | 476 | 147 | 0.3088 | [0.1856,0.3639] | [0.1741,0.3506] | False |
| stack_2 | 321 | 112 | 0.3489 | [0.2316,0.4118] | [0.1741,0.3506] | False |
| stack_3 | 114 | 44 | 0.3860 | [0.2708,0.4583] | [0.1741,0.3506] | False |
| stack_4 | 17 | 9 | 0.5294 | [0.4286,0.6429] | [0.1741,0.3506] | True |
| no_asc | 89 | 45 | 0.5056 | [0.4133,0.6000] | [0.1741,0.3506] | True |
| no_iimt | 26 | 14 | 0.5385 | [0.4545,0.6364] | [0.1741,0.3506] | True |
| no_cea | 17 | 9 | 0.5294 | [0.4286,0.6429] | [0.1741,0.3506] | True |
| no_ocmc | 73 | 26 | 0.3562 | [0.2419,0.4194] | [0.1741,0.3506] | False |

Leakage and cost:

```
future sessions in top-3   0.0000
tainted sessions in top-3  0.0000
outdated versions in top-3 0.0000
masked accepted            None
masked accepted + correct  None
mean row latency ms        315.9
p95 row latency ms         789.0
BAES modeled ms static     2476.40
BAES modeled ms BAES       1408.89
```

Failure cases:

```
asc_accepts_iimt_rejects         n=1
cea_full_accepts_cea_rejects     n=0
iimt_accepts_cea_full_rejects    n=266
ocmc_closed_unsound              n=39
stack3_accepts_wrong             n=70
stack3_rejects_right             n=105
```

## heldout (n=85)

| arm | cov | EM all | F1 all | judge all | EM acc | judge acc | dEM vs base [95% CI] | AUROC(judge) |
|---|---|---|---|---|---|---|---|---|
| baseline | 100.0% | 0.188 | 0.325 | 0.329 | 0.188 | 0.329 | n/a | n/a |
| oracle_ceiling | 32.9% | 0.188 | 0.246 | 0.329 | 0.571 | 1.000 | +0.000 [+0.000,+0.000] | 1.000 |
| asc | 14.1% | 0.047 | 0.064 | 0.047 | 0.333 | 0.333 | -0.141 [-0.212,-0.071] | 0.501 |
| iimt | 69.4% | 0.176 | 0.285 | 0.294 | 0.254 | 0.424 | -0.012 [-0.035,+0.000] | 0.648 |
| cea | 81.2% | 0.165 | 0.274 | 0.235 | 0.203 | 0.290 | -0.024 [-0.059,+0.000] | 0.427 |
| cea_full | 23.5% | 0.165 | 0.199 | 0.235 | 0.700 | 1.000 | -0.024 [-0.059,+0.000] | 0.857 |
| ocmc | 18.8% | 0.071 | 0.082 | 0.082 | 0.375 | 0.438 | -0.118 [-0.188,-0.059] | 0.546 |
| ocmc_proof | 10.6% | 0.035 | 0.035 | 0.035 | 0.333 | 0.333 | -0.153 [-0.235,-0.082] | 0.501 |
| cea_iimt | 78.8% | 0.153 | 0.259 | 0.224 | 0.194 | 0.284 | -0.035 [-0.082,+0.000] | 0.418 |
| ocmc_iimt | 18.8% | 0.071 | 0.082 | 0.082 | 0.375 | 0.438 | -0.118 [-0.188,-0.059] | 0.546 |
| stack_any | 95.3% | 0.176 | 0.313 | 0.318 | 0.185 | 0.333 | -0.012 [-0.035,+0.000] | 0.508 |
| stack_2 | 56.5% | 0.153 | 0.231 | 0.200 | 0.271 | 0.354 | -0.035 [-0.082,+0.000] | 0.532 |
| stack_3 | 18.8% | 0.059 | 0.076 | 0.059 | 0.312 | 0.312 | -0.129 [-0.200,-0.059] | 0.493 |
| stack_4 | 2.4% | 0.024 | 0.024 | 0.024 | 1.000 | 1.000 | -0.165 [-0.247,-0.094] | 0.536 |
| no_asc | 14.1% | 0.071 | 0.080 | 0.071 | 0.500 | 0.500 | -0.118 [-0.188,-0.059] | 0.554 |
| no_iimt | 3.5% | 0.024 | 0.026 | 0.024 | 0.667 | 0.667 | -0.165 [-0.247,-0.094] | 0.527 |
| no_cea | 2.4% | 0.024 | 0.024 | 0.024 | 1.000 | 1.000 | -0.165 [-0.247,-0.094] | 0.536 |
| no_ocmc | 12.9% | 0.047 | 0.064 | 0.047 | 0.364 | 0.364 | -0.141 [-0.212,-0.071] | 0.510 |

Gate pass counts and reasons:

```
asc       12
iimt      59
cea       69
cea_full  20
ocmc      16
```

CEA-full first binding level: `{'A': 9, 'J': 64, 'P': 5, 'S': 7}`

Diagnostics: `{'asc_at_least_flat': 0.9059, 'asc_retention': 0.1977, 'asc_shape_violations': 0.518, 'em_by_shape': {'clean': {'em': 0.1379, 'n': 58}, 'violated': {'em': 0.2963, 'n': 27}}, 'flat_retention': 0.1925, 'ocmc_closed': 16, 'ocmc_closed_unsound': 7, 'ocmc_proof': 9}`

JAME certificates at 15% contamination (judge target):

| arm | n | passes | point | RSPI | baseline RSPI | certified improvement |
|---|---|---|---|---|---|---|
| baseline | 85 | 28 | 0.3294 | [0.2083,0.3889] | [0.2083,0.3889] | False |
| oracle_ceiling | 28 | 28 | 1.0000 | [1.0000,1.0000] | [0.2083,0.3889] | True |
| asc | 12 | 4 | 0.3333 | [0.2000,0.4000] | [0.2083,0.3889] | False |
| iimt | 59 | 25 | 0.4237 | [0.3200,0.5000] | [0.2083,0.3889] | False |
| cea | 69 | 20 | 0.2899 | [0.1552,0.3448] | [0.2083,0.3889] | False |
| cea_full | 20 | 20 | 1.0000 | [1.0000,1.0000] | [0.2083,0.3889] | True |
| ocmc | 16 | 7 | 0.4375 | [0.3077,0.5385] | [0.2083,0.3889] | False |
| ocmc_proof | 9 | 3 | 0.3333 | [0.1429,0.4286] | [0.2083,0.3889] | False |
| cea_iimt | 67 | 19 | 0.2836 | [0.1429,0.3393] | [0.2083,0.3889] | False |
| ocmc_iimt | 16 | 7 | 0.4375 | [0.3077,0.5385] | [0.2083,0.3889] | False |
| stack_any | 81 | 27 | 0.3333 | [0.2059,0.3971] | [0.2083,0.3889] | False |
| stack_2 | 48 | 17 | 0.3542 | [0.2250,0.4250] | [0.2083,0.3889] | False |
| stack_3 | 16 | 5 | 0.3125 | [0.1538,0.3846] | [0.2083,0.3889] | False |
| stack_4 | 2 | 2 | 1.0000 | [1.0000,1.0000] | [0.2083,0.3889] | True |
| no_asc | 12 | 6 | 0.5000 | [0.4000,0.6000] | [0.2083,0.3889] | True |
| no_iimt | 3 | 2 | 0.6667 | [0.5000,1.0000] | [0.2083,0.3889] | True |
| no_cea | 2 | 2 | 1.0000 | [1.0000,1.0000] | [0.2083,0.3889] | True |
| no_ocmc | 11 | 4 | 0.3636 | [0.2222,0.4444] | [0.2083,0.3889] | False |

Leakage and cost:

```
future sessions in top-3   0.0000
tainted sessions in top-3  0.0000
outdated versions in top-3 0.0000
masked accepted            None
masked accepted + correct  None
mean row latency ms        308.9
p95 row latency ms         687.0
BAES modeled ms static     2357.74
BAES modeled ms BAES       1333.13
```

Failure cases:

```
asc_accepts_iimt_rejects         n=0
cea_full_accepts_cea_rejects     n=0
iimt_accepts_cea_full_rejects    n=42
ocmc_closed_unsound              n=7
stack3_accepts_wrong             n=11
stack3_rejects_right             n=23
```

## masked (n=500)

| arm | cov | EM all | F1 all | judge all | EM acc | judge acc | dEM vs base [95% CI] | AUROC(judge) |
|---|---|---|---|---|---|---|---|---|
| baseline | 100.0% | 0.224 | 0.311 | 0.298 | 0.224 | 0.298 | n/a | n/a |
| oracle_ceiling | 29.8% | 0.224 | 0.250 | 0.298 | 0.752 | 1.000 | +0.000 [+0.000,+0.000] | 1.000 |
| asc | 0.4% | 0.002 | 0.002 | 0.002 | 0.500 | 0.500 | -0.222 [-0.258,-0.186] | 0.502 |
| iimt | 4.6% | 0.006 | 0.011 | 0.010 | 0.130 | 0.217 | -0.218 [-0.256,-0.182] | 0.491 |
| cea | 5.8% | 0.006 | 0.010 | 0.008 | 0.103 | 0.138 | -0.218 [-0.256,-0.182] | 0.478 |
| cea_full | 0.8% | 0.006 | 0.007 | 0.008 | 0.750 | 1.000 | -0.218 [-0.256,-0.182] | 0.513 |
| ocmc | 1.0% | 0.002 | 0.003 | 0.002 | 0.200 | 0.200 | -0.222 [-0.258,-0.186] | 0.498 |
| ocmc_proof | 0.6% | 0.002 | 0.003 | 0.002 | 0.333 | 0.333 | -0.222 [-0.258,-0.186] | 0.500 |
| cea_iimt | 5.8% | 0.006 | 0.010 | 0.008 | 0.103 | 0.138 | -0.218 [-0.256,-0.182] | 0.478 |
| ocmc_iimt | 1.0% | 0.002 | 0.003 | 0.002 | 0.200 | 0.200 | -0.222 [-0.258,-0.186] | 0.498 |
| stack_any | 6.6% | 0.008 | 0.013 | 0.012 | 0.121 | 0.182 | -0.216 [-0.252,-0.180] | 0.482 |
| stack_2 | 3.8% | 0.004 | 0.008 | 0.006 | 0.105 | 0.158 | -0.220 [-0.256,-0.184] | 0.487 |
| stack_3 | 1.0% | 0.004 | 0.005 | 0.004 | 0.400 | 0.400 | -0.220 [-0.256,-0.184] | 0.502 |
| stack_4 | 0.0% | 0.000 | 0.000 | 0.000 | n/a | n/a | -0.224 [-0.262,-0.188] | 0.500 |
| no_asc | 0.8% | 0.002 | 0.003 | 0.002 | 0.250 | 0.250 | -0.222 [-0.258,-0.186] | 0.499 |
| no_iimt | 0.0% | 0.000 | 0.000 | 0.000 | n/a | n/a | -0.224 [-0.262,-0.188] | 0.500 |
| no_cea | 0.0% | 0.000 | 0.000 | 0.000 | n/a | n/a | -0.224 [-0.262,-0.188] | 0.500 |
| no_ocmc | 0.4% | 0.002 | 0.002 | 0.002 | 0.500 | 0.500 | -0.222 [-0.258,-0.186] | 0.502 |

Gate pass counts and reasons:

```
asc       2
iimt      23
cea       29
cea_full  4
ocmc      5
```

CEA-full first binding level: `{'A': 2, 'J': 27, 'P': 461, 'S': 10}`

Diagnostics: `{'asc_at_least_flat': 0.996, 'asc_retention': 0.0167, 'asc_shape_violations': 0.018, 'em_by_shape': {'clean': {'em': 0.2236, 'n': 492}, 'violated': {'em': 0.25, 'n': 8}}, 'flat_retention': 0.0117, 'ocmc_closed': 5, 'ocmc_closed_unsound': 2, 'ocmc_proof': 3}`

JAME certificates at 15% contamination (judge target):

| arm | n | passes | point | RSPI | baseline RSPI | certified improvement |
|---|---|---|---|---|---|---|
| baseline | 500 | 149 | 0.2980 | [0.1741,0.3506] | [0.1741,0.3506] | False |
| oracle_ceiling | 149 | 149 | 1.0000 | [1.0000,1.0000] | [0.1741,0.3506] | True |
| asc | 2 | 1 | 0.5000 | [0.0000,1.0000] | [0.1741,0.3506] | False |
| iimt | 23 | 5 | 0.2174 | [0.0526,0.2632] | [0.1741,0.3506] | False |
| cea | 29 | 4 | 0.1379 | [0.0000,0.1667] | [0.1741,0.3506] | False |
| cea_full | 4 | 4 | 1.0000 | [1.0000,1.0000] | [0.1741,0.3506] | True |
| ocmc | 5 | 1 | 0.2000 | [0.0000,0.2500] | [0.1741,0.3506] | False |
| ocmc_proof | 3 | 1 | 0.3333 | [0.0000,0.5000] | [0.1741,0.3506] | False |
| cea_iimt | 29 | 4 | 0.1379 | [0.0000,0.1667] | [0.1741,0.3506] | False |
| ocmc_iimt | 5 | 1 | 0.2000 | [0.0000,0.2500] | [0.1741,0.3506] | False |
| stack_any | 33 | 6 | 0.1818 | [0.0357,0.2143] | [0.1741,0.3506] | False |
| stack_2 | 19 | 3 | 0.1579 | [0.0000,0.1875] | [0.1741,0.3506] | False |
| stack_3 | 5 | 2 | 0.4000 | [0.2500,0.5000] | [0.1741,0.3506] | False |
| stack_4 | 0 | 0 | n/a | [0.0000,1.0000] | [0.1741,0.3506] | False |
| no_asc | 4 | 1 | 0.2500 | [0.0000,0.3333] | [0.1741,0.3506] | False |
| no_iimt | 0 | 0 | n/a | [0.0000,1.0000] | [0.1741,0.3506] | False |
| no_cea | 0 | 0 | n/a | [0.0000,1.0000] | [0.1741,0.3506] | False |
| no_ocmc | 2 | 1 | 0.5000 | [0.0000,1.0000] | [0.1741,0.3506] | False |

Leakage and cost:

```
future sessions in top-3   0.0000
tainted sessions in top-3  0.0000
outdated versions in top-3 0.0000
masked accepted            0
masked accepted + correct  0
mean row latency ms        18.3
p95 row latency ms         109.6
BAES modeled ms static     170.56
BAES modeled ms BAES       96.89
```

Failure cases:

```
asc_accepts_iimt_rejects         n=0
cea_full_accepts_cea_rejects     n=0
iimt_accepts_cea_full_rejects    n=20
ocmc_closed_unsound              n=2
stack3_accepts_wrong             n=3
stack3_rejects_right             n=147
```

## shuffled (n=500)

| arm | cov | EM all | F1 all | judge all | EM acc | judge acc | dEM vs base [95% CI] | AUROC(judge) |
|---|---|---|---|---|---|---|---|---|
| baseline | 100.0% | 0.224 | 0.311 | 0.298 | 0.224 | 0.298 | n/a | n/a |
| oracle_ceiling | 29.8% | 0.224 | 0.250 | 0.298 | 0.752 | 1.000 | +0.000 [+0.000,+0.000] | 1.000 |
| asc | 17.2% | 0.052 | 0.068 | 0.058 | 0.302 | 0.337 | -0.172 [-0.206,-0.140] | 0.516 |
| iimt | 73.8% | 0.212 | 0.287 | 0.276 | 0.287 | 0.374 | -0.012 [-0.022,-0.004] | 0.634 |
| cea | 82.4% | 0.194 | 0.263 | 0.238 | 0.235 | 0.289 | -0.030 [-0.046,-0.016] | 0.482 |
| cea_full | 22.2% | 0.178 | 0.196 | 0.222 | 0.802 | 1.000 | -0.046 [-0.066,-0.028] | 0.873 |
| ocmc | 23.2% | 0.098 | 0.111 | 0.104 | 0.422 | 0.448 | -0.126 [-0.156,-0.098] | 0.583 |
| ocmc_proof | 15.4% | 0.064 | 0.071 | 0.066 | 0.416 | 0.429 | -0.160 [-0.194,-0.130] | 0.548 |
| cea_iimt | 80.4% | 0.186 | 0.253 | 0.230 | 0.231 | 0.286 | -0.038 [-0.056,-0.022] | 0.477 |
| ocmc_iimt | 22.0% | 0.092 | 0.105 | 0.098 | 0.418 | 0.446 | -0.132 [-0.164,-0.104] | 0.578 |
| stack_any | 95.2% | 0.222 | 0.308 | 0.294 | 0.233 | 0.309 | -0.002 [-0.006,+0.000] | 0.525 |
| stack_2 | 64.2% | 0.188 | 0.247 | 0.224 | 0.293 | 0.349 | -0.036 [-0.052,-0.020] | 0.578 |
| stack_3 | 22.8% | 0.080 | 0.098 | 0.088 | 0.351 | 0.386 | -0.144 [-0.176,-0.114] | 0.548 |
| stack_4 | 3.4% | 0.018 | 0.019 | 0.018 | 0.529 | 0.529 | -0.206 [-0.242,-0.172] | 0.519 |
| no_asc | 17.8% | 0.086 | 0.098 | 0.090 | 0.483 | 0.506 | -0.138 [-0.170,-0.108] | 0.588 |
| no_iimt | 5.2% | 0.028 | 0.031 | 0.028 | 0.538 | 0.538 | -0.196 [-0.232,-0.162] | 0.530 |
| no_cea | 3.4% | 0.018 | 0.019 | 0.018 | 0.529 | 0.529 | -0.206 [-0.242,-0.172] | 0.519 |
| no_ocmc | 14.6% | 0.046 | 0.059 | 0.052 | 0.315 | 0.356 | -0.178 [-0.212,-0.146] | 0.520 |

Gate pass counts and reasons:

```
asc       86
iimt      369
cea       412
cea_full  111
ocmc      116
```

CEA-full first binding level: `{'A': 59, 'J': 380, 'P': 33, 'S': 28}`

Diagnostics: `{'asc_at_least_flat': 0.914, 'asc_retention': 0.2305, 'asc_shape_violations': 0.448, 'em_by_shape': {'clean': {'em': 0.2241, 'n': 348}, 'violated': {'em': 0.2237, 'n': 152}}, 'flat_retention': 0.2211, 'ocmc_closed': 116, 'ocmc_closed_unsound': 39, 'ocmc_proof': 77}`

JAME certificates at 15% contamination (judge target):

| arm | n | passes | point | RSPI | baseline RSPI | certified improvement |
|---|---|---|---|---|---|---|
| baseline | 500 | 149 | 0.2980 | [0.1741,0.3506] | [0.1741,0.3506] | False |
| oracle_ceiling | 149 | 149 | 1.0000 | [1.0000,1.0000] | [0.1741,0.3506] | True |
| asc | 86 | 29 | 0.3372 | [0.2192,0.3973] | [0.1741,0.3506] | False |
| iimt | 369 | 138 | 0.3740 | [0.2620,0.4409] | [0.1741,0.3506] | False |
| cea | 412 | 119 | 0.2888 | [0.1629,0.3400] | [0.1741,0.3506] | False |
| cea_full | 111 | 111 | 1.0000 | [1.0000,1.0000] | [0.1741,0.3506] | True |
| ocmc | 116 | 52 | 0.4483 | [0.3469,0.5306] | [0.1741,0.3506] | False |
| ocmc_proof | 77 | 33 | 0.4286 | [0.3231,0.5077] | [0.1741,0.3506] | False |
| cea_iimt | 402 | 115 | 0.2861 | [0.1584,0.3372] | [0.1741,0.3506] | False |
| ocmc_iimt | 110 | 49 | 0.4455 | [0.3441,0.5269] | [0.1741,0.3506] | False |
| stack_any | 476 | 147 | 0.3088 | [0.1856,0.3639] | [0.1741,0.3506] | False |
| stack_2 | 321 | 112 | 0.3489 | [0.2316,0.4118] | [0.1741,0.3506] | False |
| stack_3 | 114 | 44 | 0.3860 | [0.2708,0.4583] | [0.1741,0.3506] | False |
| stack_4 | 17 | 9 | 0.5294 | [0.4286,0.6429] | [0.1741,0.3506] | True |
| no_asc | 89 | 45 | 0.5056 | [0.4133,0.6000] | [0.1741,0.3506] | True |
| no_iimt | 26 | 14 | 0.5385 | [0.4545,0.6364] | [0.1741,0.3506] | True |
| no_cea | 17 | 9 | 0.5294 | [0.4286,0.6429] | [0.1741,0.3506] | True |
| no_ocmc | 73 | 26 | 0.3562 | [0.2419,0.4194] | [0.1741,0.3506] | False |

Leakage and cost:

```
future sessions in top-3   0.0000
tainted sessions in top-3  0.0000
outdated versions in top-3 0.0000
masked accepted            None
masked accepted + correct  None
mean row latency ms        311.6
p95 row latency ms         706.2
BAES modeled ms static     2476.40
BAES modeled ms BAES       1408.89
```

Failure cases:

```
asc_accepts_iimt_rejects         n=1
cea_full_accepts_cea_rejects     n=0
iimt_accepts_cea_full_rejects    n=266
ocmc_closed_unsound              n=39
stack3_accepts_wrong             n=70
stack3_rejects_right             n=105
```

## independent-judge 120 subset

| arm | cov | EM all | judge all | indep acc |
|---|---|---|---|---|
| baseline | 100.0% | 0.250 | 0.367 | 0.492 |
| oracle_ceiling | 36.7% | 0.250 | 0.367 | 0.977 |
| asc | 15.8% | 0.058 | 0.067 | 0.579 |
| iimt | 80.8% | 0.250 | 0.358 | 0.577 |
| cea | 70.8% | 0.175 | 0.233 | 0.447 |
| cea_full | 22.5% | 0.167 | 0.225 | 0.963 |
| ocmc | 20.0% | 0.083 | 0.092 | 0.458 |
| ocmc_proof | 17.5% | 0.075 | 0.075 | 0.476 |
| cea_iimt | 70.8% | 0.175 | 0.233 | 0.447 |
| ocmc_iimt | 17.5% | 0.067 | 0.075 | 0.429 |
| stack_any | 95.8% | 0.250 | 0.367 | 0.513 |
| stack_2 | 61.7% | 0.200 | 0.250 | 0.540 |
| stack_3 | 21.7% | 0.075 | 0.083 | 0.462 |
| stack_4 | 3.3% | 0.017 | 0.017 | 0.500 |
| no_asc | 15.8% | 0.067 | 0.075 | 0.474 |
| no_iimt | 3.3% | 0.017 | 0.017 | 0.500 |
| no_cea | 3.3% | 0.017 | 0.017 | 0.500 |
| no_ocmc | 10.8% | 0.033 | 0.042 | 0.462 |

## Paired condition shifts (baseline -> variant, same qid)

```
heldout
  stack_4    accept 2 -> 2  kept 1.000  leak-correct 2 (1.000)
  stack_3    accept 16 -> 16  kept 1.000  leak-correct 5 (0.312)
  iimt       accept 59 -> 59  kept 1.000  leak-correct 15 (0.254)
  cea_full   accept 20 -> 20  kept 1.000  leak-correct 14 (0.700)
  cea        accept 69 -> 69  kept 1.000  leak-correct 14 (0.203)
  ocmc       accept 16 -> 16  kept 1.000  leak-correct 6 (0.375)
masked
  stack_4    accept 17 -> 0  kept 0.000  leak-correct 0 (0.000)
  stack_3    accept 114 -> 5  kept 0.026  leak-correct 1 (0.009)
  iimt       accept 369 -> 23  kept 0.062  leak-correct 3 (0.008)
  cea_full   accept 111 -> 4  kept 0.027  leak-correct 2 (0.018)
  cea        accept 412 -> 29  kept 0.070  leak-correct 3 (0.007)
  ocmc       accept 116 -> 5  kept 0.043  leak-correct 1 (0.009)
shuffled
  stack_4    accept 17 -> 17  kept 1.000  leak-correct 9 (0.529)
  stack_3    accept 114 -> 114  kept 1.000  leak-correct 40 (0.351)
  iimt       accept 369 -> 369  kept 1.000  leak-correct 106 (0.287)
  cea_full   accept 111 -> 111  kept 1.000  leak-correct 89 (0.802)
  cea        accept 412 -> 412  kept 1.000  leak-correct 97 (0.235)
  ocmc       accept 116 -> 116  kept 1.000  leak-correct 49 (0.422)
```

## IIMT reconstruction check (n=120)

| mode | subset | arm | recall | outdated |
|---|---|---|---|---|
| coverage | multi (n=16) | flat | 1.0000 | 0.5000 |
| coverage | multi | iimt | 0.8125 | 0.0000 |
| coverage | single | flat | 1.0000 | 0.0000 |
| coverage | single | iimt | 1.0000 | 0.0000 |
| latest | multi (n=20) | flat | 1.0000 | 0.5000 |
| latest | multi | iimt | 1.0000 | 0.0000 |
| latest | single | flat | 1.0000 | 0.0000 |
| latest | single | iimt | 1.0000 | 0.0000 |

## Native OCMC 50-spec stack (`results_native.json`)

OCMC's own hand-written obligation trees (50 rows), with ASC/IIMT/CEA run around them. The answer is OCMC's `answer_from` when the ledger closes, else abstain. Priors are uniform (0.5) and the budget is 8: the cross-fitted priors belong to the individual run, not to the tree. `EM all` counts abstention as wrong; `EM acc` is among emitted answers; `T0-T2 acc` is JAME's equivalence tier among emitted answers.

| condition | arm | cov | EM all | EM acc | T0-T2 acc |
|---|---|---|---|---|---|
| baseline | saved prediction | 100.0% | 0.360 | 0.360 | 0.580 |
| baseline | OCMC alone | 96.0% | 0.680 | 0.708 | 0.833 |
| baseline | full stack | 30.0% | 0.220 | 0.733 | 0.867 |
| masked | saved prediction | 100.0% | 0.360 | 0.360 | 0.580 |
| masked | OCMC alone | 0.0% | 0.000 | n/a | n/a |
| masked | full stack | 0.0% | 0.000 | n/a | n/a |
| shuffled | saved prediction | 100.0% | 0.360 | 0.360 | 0.580 |
| shuffled | OCMC alone | 96.0% | 0.680 | 0.708 | 0.833 |
| shuffled | full stack | 30.0% | 0.220 | 0.733 | 0.867 |

OCMC on its intended obligations is the only arm in S6 that beats the saved prediction on EM (+32 points at 96% coverage). The other three certificates remove 70% of those rows and buy +2.5 points of EM among the survivors: the stack is a precision trade, not a gain.

## Residual

- One answer source only: the candidate is the saved engine prediction, so a gate can never raise EM_all above the baseline; it can only trade coverage for precision. The gain question is therefore answered on precision-at-coverage and AUROC, not on EM.
- The 500 rows are one variant ('baseline') of the saved run; masked and shuffled are engine-defined variants (longmemeval_run.make_variant) of the same cases, paired by qid.
- CEA's P level reads the gold session ids and its J level reads the saved judge/EM labels. Both are reported separately and CEA_full is labelled leaky; the stack uses only A and S.
- OCMC's specs are hand-written in its own test; the 500-row OCMC gate auto-builds obligations from question demands (rarest half of the content tokens must co-occur). The native 50-spec run is the OCMC stage as its author measured it.
- ASC's consolidated memory rarely agrees with the free-form engine answer (mean token match 0.005 in calibration), so the ASC certificate checks evidence retention and shape, not answer correctness; EM by shape violation is 0.2237 (violated) vs 0.2241 (clean), so the shape audit does not predict a wrong aggregate here.
- IIMT uses day-granular time, so the individual report's same-day future-session exclusions (7/120 rows) do not occur in this replication; the coverage-reconstruction recall drop reproduces qualitatively (multi recall 1.0000 latest vs 0.8125 coverage).
- Latency is wall-clock on a shared CPU host and is inflated by load; only relative numbers within this run are meaningful.
