# Copy grammar (C2) + verified canonicalizer (C4): validation on official BFCL rows and the real Rebar 3.08M arm

Research-only report, no product code, no scorer change, no test training.
CPU only (no GPU, no model server), nothing pushed, no main-branch edit, no
service restarted. Worktree:
`/data/agent-work/wt-test-bfcl-copygrammar`, branch
`research/bfcl-copy-grammar`, based on `master` `3f8ee54d`.
All code and results are in this directory; every command below was run from
the worktree root with

```
export TMPDIR=/data/agent-work/tmp
export BFCL_OFFICIAL_DATA=/data/agent-work/bfcl-venv/lib/python3.14/site-packages/bfcl_eval/data
export PYTHONPATH=$PWD:$PWD/tool_system:$PWD/core_py:$PWD/model
export REBAR_FASTPATH_LIB=/home/eclipse/Documents/GitHub/rebar/core-rs/target/release/librebar_core.so
export REBAR_MCP_HOME=/home/eclipse/Documents/GitHub/rebar-mcp
```

Paths in the table are shortened: `results/` is
`research/testing/bfcl/copy-grammar/results/`.

| command | exit | output |
|---|---|---|
| `/data/agent-work/bfcl-venv/bin/python research/prototypes/super-gap-bfcl-args-live/run_gap.py --category simple --out results/arm-simple.json` | 0 | simple 59.00% (236/400) |
| same, `--category multiple` | 0 | multiple 48.00% (96/200) |
| same, `--category parallel` | 0 | parallel 7.50% (15/200) |
| same, `--category parallel_multiple` | 0 | parallel_multiple 5.00% (10/200) |
| `/data/agent-work/bfcl-venv/bin/python span_study.py` | 0 | [results/span-study.json](results/span-study.json) |
| `/data/agent-work/bfcl-venv/bin/python arm_probe.py` | 0 | [results/arm-probe.json](results/arm-probe.json) |
| `/data/agent-work/bfcl-venv/bin/python canon_probe.py` | 0 | [results/canon-probe.json](results/canon-probe.json) |
| `PYTHONPATH=$PWD/model SAMPLE_EVERY=20 /data/agent-work/tmp/torchenv/bin/python pointer_data.py` | 0 | [results/pointer-data.npz](results/pointer-data.npz), 24 rows / 62 args |
| `/data/agent-work/tmp/torchenv/bin/python pointer_probe.py` | 0 | [results/pointer-probe.json](results/pointer-probe.json) |
| `/data/agent-work/bfcl-venv/bin/python project.py` | 0 | [results/projection.json](results/projection.json) |

The four arm scores reproduce the prior baseline exactly (59.00 / 48.00 /
7.50 / 5.00), so the arm is the same 3.08M checkpoint and the same official
checker (`bfcl-eval` 2025.6.11).

---

## 1. C2 representability of the gold arguments

Grammar tested, per gold alternative: `span` = the value is a substring of
the turn under the official checker's own string standardization
(`standardize_string`: lowercase, drop spaces and `,./-_*^`); `template` = the
value is a schema-derived literal (enum, default, boolean); `join` = a
concatenation of span/template parts appearing in that order in the turn;
`canon` = a *verified* canonicalizer ([transforms.py](transforms.py)) maps a
turn span to the value; `canon_weak` = the city gazetteer (world knowledge,
no witness); `free` = none.  The grammar never reads gold; alternatives are
compared after generation.  Six categories ship official possible answers;
live/multi-turn categories do not in this install (see residual).

| category | args | span | template | join | canon | weak | free | covered |
|---|---|---|---|---|---|---|---|---|
| simple | 1159 | 875 | 71 | 2 | 32 | 5 | 174 | 85.0% |
| multiple | 568 | 433 | 42 | 1 | 11 | 0 | 81 | 85.7% |
| parallel | 1480 | 1281 | 62 | 0 | 31 | 0 | 106 | 92.8% |
| parallel_multiple | 1606 | 1435 | 69 | 0 | 15 | 2 | 85 | 94.7% |
| java | 258 | 213 | 21 | 1 | 1 | 0 | 22 | 91.5% |
| javascript | 131 | 122 | 5 | 0 | 1 | 0 | 3 | 97.7% |
| **total** | **5202** | **4359 (83.79%)** | **270 (5.19%)** | **4 (0.08%)** | **91 (1.75%)** | **7 (0.13%)** | **471 (9.05%)** | **90.95%** |

The schema-derived template trie has **444 distinct entries** over these six
categories' schemas (868 enum, 286 default, 191 boolean declarations before
deduplication), so the trie is data, not parameters.

Residual (471 args, 9.05%): 166 integer, 139 string, 128 float, 16 `any`, 13
array and 9 others. They are computed numbers (interest, growth, unit conversions),
implicit constants and paraphrases - values that are not stated in the turn
in any form. The C2 prediction in the prior finding was ">= 95% reconstructible;
< 90% means the trie is the wrong output space": measured **90.95%**, above the
kill line (90%) but below the pass line (95%). Note numbers could always be emitted by a
digit template; this table deliberately counts only *grounded* representations.

## 2. The real arm: the bottleneck is span selection, not copying

Argument-level analysis of the four fresh arms (official equivalence rules;
[arm_probe.py](arm_probe.py)).  "Span" = the bound value is literally in the
turn.

| category | args | correct | span | invented | P(correct \| span) | P(correct \| invented) | gold covered | wrong but covered |
|---|---|---|---|---|---|---|---|---|
| simple | 1159 | 858 (74.0%) | 734 | 280 | 0.837 | 0.871 | 992 (85.6%) | 235 |
| multiple | 568 | 373 (65.7%) | 313 | 143 | 0.815 | 0.825 | 492 (86.6%) | 151 |
| parallel | 1480 | 542 (36.6%) | 995 | 217 | 0.426 | 0.544 | 1399 (94.5%) | 881 |
| parallel_multiple | 1606 | 394 (24.5%) | 730 | 129 | 0.458 | 0.465 | 1538 (95.8%) | 1154 |
| **total** | **4813** | **2167 (45.02%)** | **2772** | **769** | **0.587** | **0.702** | **4421 (91.9%)** | **2421 (91.5% of 2646 wrong)** |

This refutes the naive copy hypothesis: the arm's *invented* values are
correct more often (70.2%) than its copied spans (58.7%), and that ordering
holds in every category - narrowly in multiple (0.825 vs 0.815) and
parallel_multiple (0.465 vs 0.458), clearly in parallel (0.544 vs 0.426).
Copying is already
the majority behaviour (78.3% of emitted values are spans); the loss is that
the copied span is the wrong one.  Of the 747 wrong string-valued copies, 214
(28.6%) are boundary near-misses (one is a substring of the other) and 533
(71.4%) are an unrelated span - so selection dominates boundary precision
2.5:1, which is consistent with the prior finding that post-hoc snapping loses
rows.

A strict copy grammar is not free: of the arm's 540 correct *invented* values,
196 (36.3%) are not representable by the grammar at all (`invented_ok_free`),
134 are spans under the full grammar, 147 templates, 58 canon, 4 join, 1 weak.
So the alphabet change would forfeit at least 196/2167 = 9.0% of the currently
correct arguments unless the pointer/template path recovers them.

## 3. Frozen-head pointer pilot on the 3.08M arm

Data: 40 sampled official rows (every 20th) run through the shipped 3.08M arm
with `return_hidden=True`; 24 rows had literal-span gold arguments (62
arguments), and 42 survived word-boundary alignment (split by row: 24 train /
18 test, never an argument from both sides).  Prompt = the user turn alone; the query for an argument is a hashed
bag of its name/type/description projected by a learned `Wq`, so one forward
per row serves all its arguments.  Head = `q^T U V^T h_j` over word starts plus
a 6-way length head; params `64*128 + 2*128*rank + 128*6`.

| rank | params | start top-1 | top-5 | length | span EM |
|---|---|---|---|---|---|
| 1 | 9216 | **0.333** | **0.722** | 0.833 | **0.444** |
| 4 | 9984 | 0.389 | 0.667 | 0.778 | 0.111 |
| 16 | 13056 | 0.167 | 0.667 | 0.778 | 0.111 |
| 64 | 25344 | 0.167 | 0.389 | 0.778 | 0.111 |
| 128 | 41728 | 0.111 | 0.111 | 0.778 | 0.000 |

Chance start top-1 is 0.046 (mean 1/#word starts).  Training-size sweep at rank
1: 5 train args -> top-1 0.278 / EM 0.111, 13 -> 0.278 / 0.111, 24 -> 0.333 /
0.278.

Reading: there *is* linearly decodable pointer signal in the frozen states
(7.2x chance with 256 parameters in the bilinear map, 9216 including the query
projection and length head), but **more capacity overfits 24
training arguments** and the pilot is too small to establish an accuracy
level: span EM 0.444 has a Wilson 95% CI of [0.245, 0.662] (8/18), start top-1
0.333 is [0.163, 0.562] (6/18).  The prior SpanDecode probe's 93.97% was on a
different task and data, and nothing here reproduces it.  This is a
feasibility pilot, not a validated head.

## 4. C4: verified canonicalizers on gold alternatives

Each transform is total, carries a witness (round trip or shape) and never
reads gold.  Candidate set per argument = every distinct output of the
transform over the turn's spans; "hit" = at least one candidate is an accepted
alternative, "useful" = hit while no alternative was already a literal span,
"precision" = good / (good + bad) over the deduplicated candidate set
([canon_probe.py](canon_probe.py)).

| transform | args with candidates | hit | useful | good | precision |
|---|---|---|---|---|---|
| date -> ISO | 205 | 45 | 17 | 45 | 0.139 |
| currency -> ISO | 173 | 29 | 6 | 29 | 0.127 |
| number word -> int | 3833 | 111 | 34 | 111 | 0.024 |
| percent -> fraction | 17 | 1 | 1 | 1 | 0.042 |
| boolean word | 26 | 1 | 0 | 1 | 0.036 |
| time 12h -> 24h | 26 | 0 | 0 | 0 | 0.000 |
| math infix -> Python | 29 | 1 | 0 | 1 | 0.034 |
| city -> "City, ST" (WEAK) | 781 | 88 | 8 | 88 | 0.082 |

Even with deduplication the uniform precision is low: the transform fires on
many spans the pointer would never choose.  Precision is a *lower bound* for a
decoder (the pointer selects the source span first); the useful-column is the
real coverage: the verified transforms are the best representation for 91
gold arguments (1.75 pp of 5202) in the coverage study; under canon_probe's
stricter per-alternative "useful" accounting they cover 58, and the city
gazetteer 8.  Date, currency and number words supply almost all of it; time
and math supply none on this data.

## 5. Projected argument EM

`projected = (p_span * (span + canon + join) + p_template * template) / args`,
with the measured coverage from section 1 and the pointer pilot EM as
`p_span` ([project.py](project.py)):

| p_span | p_template | projected arg EM |
|---|---|---|
| 0.444 (pilot) | 0.90 | 0.427 |
| 0.444 (pilot) | 1.00 | 0.432 |
| 0.500 | 1.00 | 0.480 |
| 0.600 | 1.00 | 0.566 |
| 0.800 | 1.00 | 0.737 |
| 1.000 | 1.00 | 0.908 |

The arm's measured argument EM is **0.450** (2167/4813).  Break-even against it
is **p_span = 0.465** (with `p_template = 1`); the pilot's point estimate 0.444
is *below break-even* (projected -1.8 pp), and +10 pp needs p_span ~ 0.58.  The
perfect-selection oracle is 0.908, so the headroom is real but it lives
entirely in the pointer's accuracy.

## 6. Verdict

- **C2 representability: supported, marginally.** 90.95% of gold arguments fit
  span + schema template + verified canon without free bytes; the byte fallback
  is needed for 9.05%, just inside the prior <90% kill line. The alphabet is viable but
  does not meet its own >=95% target on BFCL.
- **C2 as an accuracy win: not supported by this pilot.** Selection, not
  copying, is the bottleneck (P(correct|invented) 0.702 > P(correct|span)
  0.587), the pointer pilot reaches EM 0.444 at 256 pointer params, and that is
  below the 0.465 break-even. Under the prior kill rule (<2 pp gain) the point
  estimate would kill it; with 18 test arguments the honest verdict is
  undecided, not dead.
- **C4: small but real.** Verified canonicalizers add 1.75 pp of grounded
  coverage with no row-losing transform measured, but they only pay if the
  pointer picks the right source span; their candidate-set precision is 2-14%.
- **What to fix first:** the pointer's span selection. Boundary repair is the
  wrong lever (only 28.6% of wrong copies are boundary errors and the prior
  snapping arm lost rows).

## 7. Residual / not run

- **Live categories** have no official `possible_answer` files in this
  install (`bfcl_eval/data/possible_answer/` ships only the non-live and
  multi-turn ones), so live gold coverage and live argument EM cannot be
  measured here without fetching data. The prior finding's live numbers
  cannot be reproduced from the data present in this environment now.
- **Multi-turn** was not run (different scoring path, no need for this
  question).
- **End-to-end training of the grammar was not run** (CPU-only; and no test
  training is allowed). The pointer pilot is frozen-state training on a row
  split, not a grammar-trained decoder.
- **The likelihood-scored span decoder was not run**: each 3.08M forward costs
  ~5-20 s on this heavily loaded CPU (load average 35-70), and ranking ~10^5
  candidate spans would take hours. The representation ceiling and the
  frozen-head pilot bound the same question more cheaply.
- The pointer prompt is the turn alone, not the harness's own prompt: the
  prompt is built inside the MCP tool server and the Rust fastpath does not
  expose hidden states, so the probe drives the Python 3.08M arm directly.
  Absolute accuracy would shift with the real prompt; the selection-vs-copy
  conclusion does not depend on it.
- The pointer pilot is small (18 test arguments); its CIs are in section 3.
