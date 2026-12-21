# Pointer-copy memory in the LME / BFCL evaluation paths

Date 2026-12-21. Worktree `/data/agent-work/wt-wire-memory`, branch `wire-memory`,
base `0e3838c2`. CPU only, host load average 8-18 (other agents). No product
file, no service and no `main` branch was touched. Pre-registration:
[`PRE-REGISTER.md`](PRE-REGISTER.md) (row sets and target fixed before the
memory arm ran).

## Bottom line

**The pointer-copy memory does not transfer to LME or BFCL. Stay, do not ship.**

- LME, held-out n=85: EM 0.2169 -> 0.2169 (**+0.0000**), F1 0.3378 -> 0.3333
  (**-0.0045**). 3 rows changed, 0 helped, 1 lost F1.
- LME, all 500: EM 0.2362 -> 0.2340 (**-0.0022**), F1 0.3214 -> 0.3201
  (**-0.0013**). 12 rows changed, 0 helped, 1 hurt.
- BFCL official, all 17 categories: overall **29.07 -> 28.30 (-0.77 pp)**,
  non-live 37.67 -> 37.22, live 46.29 -> 44.42, multi-turn 3.25 -> 3.25.
- The pre-registered target (+5 EM/F1 LME, +2 pp BFCL) is **not met by either
  benchmark**, and the sign is negative wherever an effect exists.

The result is not a wiring bug: two offline ceiling probes over the same stores
find 0 rows (of 83) and 0 arguments (of 547) that the pointer could have fixed.
The organ fires and copies, but the text it copies is not the answer.

## What was wired

`tool_system/ptr_memory.py` (new): the pointer-copy organ as a library - the
same mechanism measured on the intent arm (`research/realarm-transfer/
external_memory.py`): exact n-gram recall over a byte store, longest-suffix
pointer, guard (match length / vote share / votes), OOV warning, and a logit
prior that copies the row instead of mutating it. It never reads a gold field.

`tool_system/longmemeval_run.py` (`REBAR_LME_PTRMEM=1`, default off): after the
tool server answers one LME case, the store is that case's own session
documents (the text it ingested), the answer is extended by the guarded
pointer, and the row records `ptrmem` = {applied, fallback, oov_warning,
coverage, items, fired, match, share, votes, base_pred, mem_pred}.

`tool_system/bfcl_official.py` (`REBAR_BFCL_PTRMEM=1`, default off): per
instance, the store is the user turn plus the offered functions' names,
descriptions and argument names; only string argument values are completed,
and the call structure (function name, argument names, non-string values) is
never changed.

Policy: the OOV warning is reported, never used to override. `REBAR_PTRMEM_
FALLBACK=warn` is the only override and it is off by default - measured, it
fires on 82% of LME rows and costs EM (below).

## Reproduced baselines (current harness, fixed row sets)

| bench | row set | result | task-quoted current |
|---|---|---|---|
| LME | heldout, n=85 (83 ans.) | EM .2169 F1 .3378 acc .2235 | - |
| LME | all 500 (470 ans.) | EM .2362 F1 .3214 acc .2440 | ~.2617 EM / .35 F1 |
| BFCL | all 17 categories | overall 29.07 (non-live 37.67, live 46.29, multi-turn 3.25) | ~29.28 overall, multi-turn 3.25% |

The BFCL multi-turn number matches the quoted one exactly. The LME full-set
number reproduces 2.5 EM below the quoted figure and BFCL overall 0.21 pp
below; both were recorded on an earlier worktree/library build, so the
per-benchmark baseline measured here is the reference for every delta below.

## Measured deltas (pointer organ on, same rows)

### LME

| row set | arm | EM | F1 | delta EM | delta F1 | rows changed | helped | hurt | OOV warn |
|---|---|---|---|---|---|---|---|---|---|
| heldout 85 | baseline | .2169 | .3378 | - | - | - | - | - | - |
| heldout 85 | ptr, fallback off | .2169 | .3333 | +.0000 | -.0045 | 3 | 0 | 1 (F1) | 70/85 = .824 |
| heldout 85 | ptr, fallback warn | .2048 | .3258 | -.0122 | -.0120 | 2 | 0 | 1 (EM) | .824 |
| all 500 | baseline | .2362 | .3214 | - | - | - | - | - | - |
| all 500 | ptr, fallback off | .2340 | .3201 | -.0022 | -.0013 | 12 | 0 | 1 | 395/500 = .790 |

The `warn` row is the OOV policy measured, not assumed: with the warning as an
override, 70 of 85 rows fall back and the one row that changes without a
warning is a correct answer extended into a wrong one
(`@jessica_poole_jewellery` -> `@jessica_poole_jewellery Plus`). That is why
the default keeps the memory answer and only reports the warning.

### BFCL official (all 17 categories, every instance)

| section | baseline | pointer | delta |
|---|---|---|---|
| non-live | 37.67 | 37.22 | -0.45 |
| live | 46.29 | 44.42 | -1.87 |
| multi-turn | 3.25 | 3.25 | 0.00 |
| **overall** | **29.07** | **28.30** | **-0.77** |

| category | base | ptr | delta |
|---|---|---|---|
| simple | 59.00 | 58.75 | -0.25 |
| multiple | 48.00 | 46.50 | -1.50 |
| javascript | 26.00 | 24.00 | -2.00 |
| live_simple | 18.22 | 14.73 | -3.49 |
| live_multiple | 18.33 | 15.19 | -3.14 |
| java, parallel, parallel_multiple, irrelevance, live_ir/relevance/parallel*, multi_turn_* | unchanged | unchanged | 0.00 |

245 of the 2284 single-turn rows that produced calls had at least one
argument changed, 418 of their 5130 string arguments changed, and 0 user turns triggered the OOV warning (the
function-document store is large enough to contain the query's words). No
multi-turn row changed: the multi-turn path produced no calls at all in either
arm (calls-in 0), so there is nothing for a memory to complete.

## Why: the ceiling is measured, not assumed

Two probes with no model runs (the store is the same one the wiring uses; the
gold is read only to score the probe):

1. **LME** (83 answerable heldout rows): extend the produced answer from the
   per-case document store with the guarded pointer. Guard (8, .5, 2): 3/83
   rows change, **0 helped**, F1 -0.0046. Looser guard (6, .3, 1): 25 rows
   change, 0 helped, 8 hurt. Filling an empty answer from the question tail:
   0 helped. Starting from the question alone: 18 hurt.
2. **BFCL simple** (547 string arguments against the official gold): 2 would
   change, **0 fixed**.

The organ's intent-arm gain came from copying *training-target* continuations
after recalling items by *prompt* n-grams. In LME/BFCL the only available store
is the context, and an answer or a call is not the continuation of an attested
context n-gram, so the pointer either abstains or appends template text. This
matches the super-memory synthesis (`research/findings/2026-12/super-memory/
30-final-synthesis-and-next-directions.md`): the LME wall is presence/binding/
verification, and pointer binding heads are in the closed list.

## Latency

- LME per case, comparable host load: median 1.688 s (flag off) -> 1.875 s
  (pointer), **+0.19 s (+11%)**; the full-500 medians (1.916 s vs 1.824 s) are
  inside host noise, so the overhead is small but not zero.
- Peak RSS per LME worker: 57 MB -> 167-199 MB (one pointer table per case).
- BFCL: the two full runs finished in the same few-minute window; no per-instance
  timing was separated from host noise.

## Tests and exits

| check | result | exit |
|---|---|---|
| `ptr_memory_test.py` (17 organ checks: guard, OOV, empty store, prior copy, determinism) | PTR-MEMORY-TESTS-PASS | 0 |
| `qa_bench_test.py` | 71 pass, 0 fail | 0 |
| `bfcl_official_test.py` | BFCL-OFFICIAL-TEST-OK | 0 |
| `bfcl_run_test.py` | BFCL-RUN-TEST-OK | 0 |
| flag-off equivalence: heldout rerun vs pre-edit baseline | 85/85 rows identical (pred, EM, F1, status), `ptrmem` empty | 0 |
| every benchmark run | 0 errors, 500/500 LME ingest ok, no timeouts | 0 |

## No leakage

The store is per-case material only: session documents (LME), user turn +
function specs (BFCL). The pointer table is built from that store at evaluation
time. No gold answer, `possible` answer list, or answer field is read to build
or score the memory; the row's gold is used only after the memory decision, by
the existing grader.

## What would be needed for a transfer

1. **A store of (prompt -> target) pairs from the decode's own distribution.**
   For LME that is question/answer supervision - i.e. the evaluation itself -
   so using it would be train-on-eval leakage. For BFCL the legitimate analogue
   is a memory of previous successful calls from real traffic, not the eval set.
2. **A decode hook in the Rust pick path.** The serving stepper picks inside
   `rb_step_pick` (`organ/decoder_rs_runtime.py:787`), so a Python-level logit
   prior cannot act in the serving loop; only the torch path exposes the raw row
   (`organ/decoder_decode.py:41`). Wiring the organ at the decode contract would
   need a `core-rs` hook - a product change, not a harness wiring.
3. **A real OOV detector.** The existing warning is a high-recall, low-precision
   report (82% of LME rows) and its fallback costs more than it saves.

## Recommendation

**Stay (do not ship).** Keep both flags off by default. The organ is retained as
an opt-in harness tool (`ptr_memory.py`) because it is cheap and measured, but it
must not be enabled in LME or BFCL, and no product hook should be added on this
evidence. Revisit only with (1)-(3) above.

## Status

- **Measured**: LME heldout and full-500, both arms; BFCL official all 17
  categories, both arms; offline ceilings; latency; OOV warning rates.
- **Modeled**: none.
- **Open**: a target-distribution store, a Rust decode hook, a real OOV detector.
- **Code**: `tool_system/ptr_memory.py`, `tool_system/ptr_memory_test.py`, and
  the two opt-in hooks. **No Lean**: the guard is an empirical threshold, not a
  theorem.

## Sources

Fresh scan 2026-12-21 (six-month window back to 2026-06-21):

- Looped Delta N-gram: Recitation as the Address of a Forward-Written N-gram
  Memory, arXiv 2612.24932 (Dec 2026) - https://arxiv.org/abs/2612.24932 -
  abstract fetched: n-gram memory written by forward passes and read by
  generation as the address, pulling stored continuations into the residual.
  Directly relevant: the readout depends on the generated address matching the
  stored phrasing, which is the condition LME/BFCL do not satisfy here.
- Background from the repository's existing scan (`research/realarm-transfer/
  SOURCES.md`): COUNT arXiv 2610.20456, N-gram PLE arXiv 2612.13575, Engram
  arXiv 2601.07372 (Jan 2026, outside the six-month window), Dynamic Engram
  Zenodo 23803703.
