# PCR - plan-compiled retrieval over the governed index, with a certificate

Date: 2026-12-20.  Candidate 3.3 of the super-memory synthesis
(`research/findings/2026-12/super-memory/README.md`), tested against the real
Rebar LME rows and engine.

The claim under test: compile the question into a typed plan over the same
schema that indexes memory, validate the plan against the index's
capabilities, execute it deterministically, and return an insufficiency
certificate when a condition cannot be satisfied.  The falsifiable prediction
in the README is that plan validity predicts EM on multi-condition questions,
conditional on condition-extraction accuracy (the toy crossover is at q~.85).

## Setup

| item | value |
|---|---|
| worktree | `/data/agent-work/wt-test-supermem-pcr` |
| branch | `research/supermem-pcr`, from `e5449782` (current `master`) |
| dataset | `/data/longmemeval/data/longmemeval_oracle.json`, sha256 `821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c` (the Dec-19 report recorded `cd8bec...`; the file changed since, so every baseline here was re-measured) |
| Rust artifacts (reused from the main checkout, CPU) | `librebar_core.so` `3353f140...`, `rebar-organ` `71f26c01...` |
| runtime | Python 3.14.10, 16 CPU, no GPU, no model server |

The engine runs in-process through the harness's local tool server; no server
was restarted, nothing was pushed, and `master` was not edited.

## What was implemented

* `organ/pcr.py` - the PCR prototype: demand grammar
  (`lookup`, `filter`, `join`, `aggregate`, `compare`, `preference`,
  `absence`), plan AST, capability validator over the ledger index, executor
  with set semantics, and the typed insufficiency certificate
  (`satisfied` / `partial` / `missing` with reasons).  It reads only the
  question and the archive ledger; a unit test asserts the certificate API has
  no gold/answer/qid parameter.
* `organ/fused_answer.py` - an optional `pcr` mode.  `REBAR_PCR_GATE=trace`
  records the certificate and changes no answer; `insufficient`,
  `unsupported` and `strict` let it refuse an answer.
* `organ/consumer/ledger.py` - one engine fix found while testing: see F1.
* `tool_system/pcr_test.py` - 18 unit checks (compiler, validator, absence,
  join, interval insufficiency, support, determinism, no-gold API).
* `research/testing/super-memory/pcr/pcr_offline_eval.py` and
  `analyze_pcr_trace.py` - the measurement scripts; all reports are in this
  directory.

## Findings

**F1. The governed index was silently empty in most engine turns; fixed.**
`LedgerIndex.from_dict` returned an empty index when the live object came from
the same module imported under a second name (`organ.consumer.ledger` vs the
flat `ledger`), because the strict `isinstance` check failed and the function
fell through to `cls()`.  Any consumer of `ctx["ledger"]` then saw an archive
with no entries.  On the same 120-row selection, `no_index` missing demands
fell from **90 to 2** after the fix; in a 20-row probe, 13/18 certificates saw
an empty index before and 0/19 after (mean 33.6 entries).  The fix alone leaves
the 120-row baseline unchanged in EM (.2920) and judge (.4867), F1 .3979 ->
.3994.

**F2. Retrieval quality is the part of PCR that works.**
Offline over all 500 saved rows, the plan's evidence entries hit the sessions
that carry answer turns far more often than the baseline answer's own
citations:

| measure (500 rows, 470 with gold sessions) | baseline cited evidence | PCR plan evidence |
|---|---|---|
| session precision (macro) | .489 | **.889** |
| session recall (macro) | .353 | **.776** |
| hit rate (>=1 gold session) | .489 | **.898** |

PCR retrieves more sessions per row (1.23 vs 0.58 on the 120 sample) and still
has much higher precision.  The intrinsic memory retrieval is not the
bottleneck; answer formation is (C7 in the synthesis).

**F3. Plan validity does not reliably predict EM.**
Offline 500: valid plans EM .2845 vs insufficient .1967 (right direction).
Offline 120: valid EM .317 vs insufficient .226.  But the split by condition
count is mixed: at k=1 valid .264 vs invalid .125; at k=2 .251 vs .184 (500)
and .250 vs .357 (120, reversed); at k=3 .362 vs .308.  On the engine trace
(120) the certificate verdict has no discriminative value at all: valid EM
.316 / judge .539 vs insufficient EM .333 / judge .519.  The README's
prediction is only weakly supported, and not at k=2.

**F4. Condition extraction is not the binding constraint.**
The proxy for extraction accuracy (the demand's entity shares content stems
with the gold evidence text) is .947 (852/900 demands) on the 500 rows and
.925 on the 120.  That is above the toy crossover q~.85, so by the simulation
the plan should win; it does not win enough to change answers (F3, F5).  The
limit is the executor/answer formation, not the operands.

**F5. The certificate is calibrated for the judge but not for EM, and not
for abstention.**
- Support verdict (answerable, 120 engine trace): `supported` judge .660,
  `unsupported` judge .318, `unknown` judge .833 (n=12) - the verdict carries
  real signal about judge credit.  EM is flat: .319 / .295 / .417.
- All 7 unanswerable rows in the 120 sample receive a *valid* certificate
  offline: the index has keys for their topic even when the asked fact is
  absent, so "no key" does not detect "not answerable".
- Missing reasons (500 offline): `insufficient_events` 61, `no_key` 51,
  `no_value` 49, `no_index` 7, `no_join_path` 3, `missing_operand` 1.  The
  fallback plan rate is .364 - over a third of questions are not recognised by
  the planner and become one topic lookup.

**F6. A refusal-only gate cannot raise EM on answerable rows, and measured
gates lose.**  On an answerable row an abstention scores 0 under the LME
protocol, so refusing a wrong answer is neutral and refusing a correct one is
a loss.  The only possible gain is on abstention rows.  Measured on the same
120 rows:

| condition | answerable EM | F1 | judge | overall acc | refusals | correct lost |
|---|---|---|---|---|---|---|
| baseline (120) | .2920 | .3994 | .4867 | .3000 | - | - |
| PCR trace (no-op check) | .2920 | .3994 | .4867 | .3000 | - | - |
| gate `insufficient` | .2212 | .3097 | .3717 | .2333 | 21 | 8 |
| gate `unsupported` | .1858 | .2451 | .3717 | .2333 | 38 | 13 |

The `unsupported` gate converts 4 abstention rows from wrong to correct, but
loses 13 correct answers; `insufficient` loses 8 and gains none.  Every type
is flat or worse.  On the 500 rows replayed from the offline certificates the
same holds: `insufficient` refuses 107 rows (86 wrong, 21 correct), all-row EM
.2170 vs .2617 and judge .2936 vs .3574; `strict` refuses 279 (200/79), EM
.0936, judge .1574.

**F7. No leakage, and no order sensitivity.**
- Masked variant (120, evidence sessions removed): baseline and PCR both score EM 0 on the 113 answerable rows, 0 leak-correct.  117 rows abstain before the answer policy, so PCR itself is only exercised on 3 rows - the probe passes, but mostly bypasses PCR.
- Shuffled variant (120): identical to baseline, EM .2920 / F1 .3994 / judge .4867; the PCR certificate distribution is unchanged (valid .75, support 47/49/12).  The ledger is order-insensitive.
- Held-out: the gate replay for `insufficient`/`unsupported` has acc delta 0 on the 19 held-out rows (EM falls, judge falls); the one gate with a positive all-row accuracy replay (`unsupported`, +.033) is driven by abstention rows; on the 19 held-out rows its accuracy replay is 0 while EM and judge still fall.

## Commands and exit codes

All from the worktree root unless noted.  `ENV` is
`REBAR_FASTPATH_LIB=<main checkout>/core-rs/target/release/librebar_core.so
REBAR_ORGAN_RS_BIN=<main checkout>/organ-rs/target/release/rebar-organ
TMPDIR=/data/agent-work/tmp`.

| # | command (abridged) | exit |
|---|---|---|
| 1 | `git worktree add -b research/supermem-pcr /data/agent-work/wt-test-supermem-pcr HEAD` | 0 |
| 2 | `ENV python3 tool_system/qa_bench.py --workers 6 --judge local --work /data/agent-work/tmp/pcr_base500 --out research/testing/super-memory/pcr/baseline_500_local.json` | 0 |
| 3 | `ENV python3 tool_system/qa_bench.py --sample 120 --workers 4 --judge local --work /data/agent-work/tmp/pcr_base120 --out research/testing/super-memory/pcr/baseline_120_local.json` | 0 |
| 4 | `ENV python3 tool_system/qa_bench.py --sample 120 --workers 4 --judge local --work /data/agent-work/tmp/pcr_fixbase120 --out research/testing/super-memory/pcr/baseline_fixed_120_local.json` (after the F1 fix) | 0 |
| 5 | `ENV REBAR_PCR_GATE=trace python3 tool_system/qa_bench.py --sample 120 --workers 4 --judge local --answer pcr --work /data/agent-work/tmp/pcr_trace120b --out research/testing/super-memory/pcr/pcr_trace_fixed_120.json` | 0 |
| 6 | `ENV REBAR_PCR_GATE=insufficient python3 tool_system/qa_bench.py --sample 120 --workers 4 --judge local --answer pcr --work /data/agent-work/tmp/pcr_gate_insuf120 --out research/testing/super-memory/pcr/pcr_gate_insufficient_120.json` | 0 |
| 7 | `ENV REBAR_PCR_GATE=unsupported python3 tool_system/qa_bench.py --sample 120 --workers 4 --judge local --answer pcr --work /data/agent-work/tmp/pcr_gate_unsup120 --out research/testing/super-memory/pcr/pcr_gate_unsupported_120.json` | 0 |
| 8 | `ENV python3 tool_system/qa_bench.py --sample 120 --variant masked --workers 4 --judge local --work /data/agent-work/tmp/pcr_maskbase120 --out research/testing/super-memory/pcr/baseline_masked_120_local.json` | 0 |
| 9 | `ENV REBAR_PCR_GATE=trace python3 tool_system/qa_bench.py --sample 120 --variant masked --workers 4 --judge local --answer pcr --work /data/agent-work/tmp/pcr_maskpcr120 --out research/testing/super-memory/pcr/pcr_trace_masked_120.json` | 0 |
| 10 | `ENV python3 tool_system/qa_bench.py --sample 120 --variant shuffled --workers 4 --judge local --work /data/agent-work/tmp/pcr_shufbase120 --out research/testing/super-memory/pcr/baseline_shuffled_120_local.json` | 0 |
| 11 | `ENV REBAR_PCR_GATE=trace python3 tool_system/qa_bench.py --sample 120 --variant shuffled --workers 4 --judge local --answer pcr --work /data/agent-work/tmp/pcr_shufpcr120 --out research/testing/super-memory/pcr/pcr_trace_shuffled_120.json` | 0 |
| 12 | `python3 research/testing/super-memory/pcr/pcr_offline_eval.py --report .../baseline_500_local.json --out .../offline_eval_500.json` | 0 |
| 13 | `python3 research/testing/super-memory/pcr/pcr_offline_eval.py --report .../baseline_120_local.json --out .../offline_eval_120.json` | 0 |
| 14 | `python3 research/testing/super-memory/pcr/analyze_pcr_trace.py trace --baseline .../baseline_fixed_120_local.json --trace .../pcr_trace_fixed_120.json --out .../analysis_trace_120.json` | 0 |
| 15 | `python3 research/testing/super-memory/pcr/analyze_pcr_trace.py gate --baseline .../baseline_fixed_120_local.json --gate .../pcr_gate_{insufficient,unsupported}_120.json --out .../analysis_gate_*_120.json` | 0 each |
| 16 | `python3 tool_system/pcr_test.py` | 0 (`PCR-OK`) |
| 17 | `python3 tool_system/fused_answer_test.py` | 0 (`FUSED-ANSWER-OK`) |
| 18 | `python3 tool_system/claims_test.py`, `plan_ledger_test.py`, `plan_state_test.py`, `organ/consumer/step_controller_test.py`, `consumer_plan_test.py`, `answer_select_test.py` | 0 each |

The full-500 baseline reproduces the brief's figures: **EM .2617, F1 .3487
(brief: ~.3497), local judge .3574** (168/470), overall accuracy .268.  The
120-row stratified sample is easier than the full set (EM .2920, judge .4867),
which is why every before/after comparison below is paired on the same 120
rows rather than against the 500-row headline.

The saved independent-judge labels for the 120 sample give, as context, 59/113
= .5221 for the independent judge, 55/113 = .4867 for the local proxy,
agreement .858, kappa .717.  The independent judge was not re-run: it is an
LLM and this session had no model server (CPU only).

## Leakage and compliance

- No answer lookup: `organ/pcr.py` takes the question and the ledger only; the
  certificate signature has no gold/answer/qid input (enforced by
  `pcr_test.py::test_no_gold_input`).  Gold is read by the measurement scripts
  after the certificate exists, to score it.
- No LME test training: nothing is trained; the compiler and executor are
  rule-based and deterministic.
- No scorer edits: `longmemeval_run.py`, `qa_bench.py`, `lme_judge.py` and
  `lme_report.py` are untouched.  EM/F1 and the local judge are the harness's
  own.
- No main edits, no pushes, no server restarts: all changes are on
  `research/supermem-pcr` in the worktree.

## Residual

- The 120-row sample is 24% of the set; per-type cells are n=20 and the local
  judge is a lexical proxy (kappa .717 against the independent labels), so
  judge deltas carry real uncertainty.  No independent LLM judge was run.
- The offline retrieval comparison uses session-level matching against
  `has_answer` turns.  Turn-level matching was not attempted: the ledger's
  turn index and the markdown turn header are not guaranteed to align, and a
  wrong alignment would look like a retrieval error.
- PCR's executor is a prototype: aggregate values had 0 exact match against
  gold on every op tried (count, interval, latest, list, order), so the
  executor is good enough to validate and retrieve but not to answer.  This is
  why no answer-candidate arm was wired in.
- The `no_index`/fallback rates depend on how the planner segments the
  question; .364 fallback means the plan grammar covers about two thirds of
  LME questions.
- The masked probe barely exercises PCR (117/120 rows abstain before the
  answer policy), so "no leak" there is mostly the harness's abstention, not
  proof about PCR's own reasoning.
- The `from_dict` fix changes the baseline that any future PCR comparison must
  use; the pre-fix numbers are kept above for the record.
