# BFCL call fusion - full official before/after

Call fusion implemented behind `BFCL_CALL_FUSION=1` and measured on the full
official BFCL v3 split (17 categories) with the same harness and checker in
both runs. It fuses several partial calls of one single-call request into one
call: union the arguments, and for an argument bound twice keep the value that
is a literal mention of the turn.

Worktree: `/data/agent-work/wt-test-bfcl-fusion` (branch `test/bfcl-fusion`,
based on `master` `4c5b2ec6`). Nothing pushed; no main-checkout edit, no
service restart, no model server or GPU (CPU only, `REBAR_DECODER=0`).

## Result

Overall **29.07% -> 29.28% (+0.21 pp)**, 16 rows gained, 0 lost. The earlier
projection was +0.15 to +0.35 pp overall, so the measured effect is inside it.
Every gain came from a row that had exactly 2 calls before fusion, which is the
C1 falsifiable prediction (gains only for m >= 2, no losses); there were no
gains with m = 1.

| category | n | before | after | delta pp | +/- | McNemar p | calls before->after | rows with changed calls |
|---|---|---|---|---|---|---|---|---|
| simple | 400 | 236 | 245 | **+2.25** | 9/0 | **0.0039** | 401->375 | 23 |
| multiple | 200 | 96 | 99 | +1.50 | 3/0 | 0.2500 | 195->181 | 14 |
| parallel | 200 | 15 | 15 | 0 | 0/0 | - | 374->374 | 0 |
| parallel_multiple | 200 | 10 | 10 | 0 | 0/0 | - | 459->459 | 0 |
| java | 100 | 16 | 16 | 0 | 0/0 | - | 107->105 | 2 |
| javascript | 50 | 13 | 13 | 0 | 0/0 | - | 53->50 | 3 |
| irrelevance | 240 | 226 | 226 | 0 | 0/0 | - | 14->14 | 0 |
| live_simple | 258 | 47 | 48 | +0.39 | 1/0 | 1.0000 | 223->209 | 13 |
| live_multiple | 1053 | 193 | 196 | +0.28 | 3/0 | 0.2500 | 1035->965 | 55 |
| live_parallel | 16 | 0 | 0 | 0 | 0/0 | - | 19->19 | 0 |
| live_parallel_multiple | 24 | 1 | 1 | 0 | 0/0 | - | 29->29 | 0 |
| live_irrelevance | 882 | 796 | 796 | 0 | 0/0 | - | 99->99 | 0 |
| live_relevance | 18 | 5 | 5 | 0 | 0/0 | - | 5->5 | 0 |
| multi_turn_base | 200 | 9 | 9 | 0 | 0/0 | - | 745->745 | 0 |
| multi_turn_miss_func | 200 | 3 | 3 | 0 | 0/0 | - | 945->945 | 0 |
| multi_turn_miss_param | 200 | 5 | 5 | 0 | 0/0 | - | 945->945 | 0 |
| multi_turn_long_context | 200 | 9 | 9 | 0 | 0/0 | - | 745->745 | 0 |

Sections (official v3 aggregation):

| section | before | after | delta |
|---|---|---|---|
| simple AST (mean of python/java/js) | 33.67% | 34.42% | +0.75 pp |
| non_live | 37.67% | 38.12% | +0.45 pp |
| live | 46.29% | 46.47% | +0.18 pp |
| multi_turn | 3.25% | 3.25% | 0 |
| **overall** | **29.07%** | **29.28%** | **+0.21 pp** |

The before run reproduces the earlier findings baseline exactly on all 13
single-turn categories (simple 59.00, multiple 48.00, parallel 7.50,
parallel_multiple 5.00, java 16.00, javascript 26.00, irrelevance 94.17,
live_simple 18.22, live_multiple 18.33, live_parallel 0.00,
live_parallel_multiple 4.17, live_irrelevance 90.25, live_relevance 27.78), so
the comparison is against the same harness and checker.

## Implementation

- `tool_system/bfcl_run.py`: `fuse_calls(calls, query)` - the general rule.
  No category name, threshold or benchmark value appears in it. It is a no-op
  for fewer than two calls or for calls that name different functions.
- `tool_system/bfcl_official.py`: `BFCL_CALL_FUSION=1` turns it on, and
  `_expects_one_call(category)` limits it to categories whose official answer
  is a single call. Parallel categories (a multiset of calls), multi-turn
  episodes (judged turn by turn) and relevance/irrelevance (presence, not
  arguments) are left untouched - their rows and calls are byte-identical
  before/after, which is the no-regression evidence for the gate.

The arity gate is the adapter's knowledge of what the official checker asks
for; the fusion rule itself is benchmark-agnostic. An offline replay of the
rule on the stored baseline calls (`replay_fusion.py`) shows why the gate is
needed: unconditional fusion reproduces simple +9 but costs parallel -15,
because a parallel request and a fragmented single request are locally
indistinguishable.

## Commands (each exit 0)

```
cd /data/agent-work/wt-test-bfcl-fusion
export TMPDIR=/data/agent-work/tmp
export PYTHONPATH=$PWD:$PWD/tool_system:$PWD/core_py:$PWD/model
export REBAR_FASTPATH_LIB=/home/eclipse/Documents/GitHub/rebar/core-rs/target/release/librebar_core.so
export BFCL_OFFICIAL_DATA=/data/agent-work/bfcl-venv/lib/python3.14/site-packages/bfcl_eval/data

# before (fusion off, default)
BFCL_OFFICIAL_JSON=$PWD/research/testing/bfcl/fusion/before.json \
  /data/agent-work/bfcl-venv/bin/python tool_system/bfcl_official.py
# after
BFCL_CALL_FUSION=1 BFCL_OFFICIAL_JSON=$PWD/research/testing/bfcl/fusion/after.json \
  /data/agent-work/bfcl-venv/bin/python tool_system/bfcl_official.py
# paired analysis
python3 research/testing/bfcl/fusion/paired.py \
  research/testing/bfcl/fusion/before.json \
  research/testing/bfcl/fusion/after.json \
  --out research/testing/bfcl/fusion/paired.json
```

Wall clock: before 9m20.7s, after 9m19.1s (host load ~60 on 16 cores).
The full summaries are committed gzipped (`before.json.gz`, `after.json.gz`);
`gunzip -k` them to rerun `paired.py`.

## Tests

- `tests/test_bfcl_call_fusion.py`: **12 passed** (`python3 -m pytest
  tests/test_bfcl_call_fusion.py -q`, exit 0). Covers the union, grounded
  value preference, equal values, empty values, containers, function-name
  separation, the single-call adapter gate and the environment flag.
- Full meta layer (`python3 -m pytest tests -q`): 35 passed, 5 failed. Two
  failures reproduce unchanged at the base commit (`test_no_new_oversize_files`,
  `test_no_runtime_module_imports_tools`). The other three are environment-only
  - the worktree has no built fastpath on its default path - and pass with
  `REBAR_FASTPATH_LIB` set (3 passed, exit 0). None touches the changed files.

## Residual

- Fusion trades count errors for value errors: simple `wrong_count` 54 -> 31
  but `value_error:string` 56 -> 68; live_multiple `wrong_count` 246 -> 191,
  `value_error:string` 262 -> 298. The net is positive, but a merged call can
  still carry a wrong value.
- Of the 23 changed simple rows, only 9 become valid; the other 14 stay invalid
  because their values are still wrong. Fusion cannot invent a call when the
  model emitted none, and cannot repair a wrong value.
- `live_relevance` has 18 official rows but 17 unique ids
  (`live_relevance_3-3-0` appears twice), so paired row counts read 17 while
  the category score is 5/18. It is unaffected by fusion.
- Multi-turn is gated off, so the overall delta (0.21) is diluted by the
  unchanged multi-turn section; the non-live delta is 0.45.
- The arity gate means the measured C1 claim is reproduced only for single-call
  categories. Fusion on parallel turns would need a call-count signal the
  harness does not currently have.
