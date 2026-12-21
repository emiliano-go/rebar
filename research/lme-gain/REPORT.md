# LME gain, narrowed to exact retrieval / memory: reader arm

Date 2026-12-21. Worktree `/data/agent-work/wt-lme-gain` (branch `lme-gain`,
base `0e3838c2`), CPU only, no product edits, no pushes. Scope per the
delegating agent's correction: exact retrieval/memory, abstention,
zero-hallucination and latency; reasoning-style LME optimization is out.

## 1. Baseline reproduced (official harness, 500 oracle rows)

Harness: `tool_system/qa_bench.py` over `/data/longmemeval/data/longmemeval_oracle.json`
(read by `longmemeval_run.py`), `--workers 8`, exit 0.

```
REBAR_ORGAN_RS_BIN=.../organ-rs/target/release/rebar-organ \
REBAR_FASTPATH_LIB=.../core-rs/target/release/librebar_core.so \
TMPDIR=/data/agent-work/tmp .venv/bin/python tool_system/qa_bench.py \
  --workers 8 --work /data/agent-work/tmp/lme-gain-baseline \
  --out bench/lme-baseline.json
```

| metric | baseline |
|---|---|
| EM / F1 (470 answerable) | **.2362 / .3204** |
| EM / F1 against declared alt gold | .2830 / .3550 |
| overall acc (abstention counted) | .2420 |
| answered | 371 / 470 |
| contains-gold (evidence recall) | .2723 |
| abstention correct | 11 / 30 |
| answered on unanswerable | 19 / 30 |
| latency | median 1.181 s, p95 2.218 s, 653 s total |

Per type EM/F1: knowledge-update .514/.569 (n=72), multi-session .074/.101
(121), ss-assistant .161/.224 (56), ss-preference .000/.184 (30),
ss-user .500/.579 (64), temporal .189/.333 (127).

Diagnosis: answer precision is .299 (111 correct / 371 answered), so the
wrong-answer rate is 70%; the pool contains the gold for 27% of rows; and
on unanswerable rows the system answers 19/30. The saved earlier run
`/data/agent-work/lme-baseline3b.json` reproduces this shape (.2340/.3282).

## 2. Capability tested: attested span reader over verbatim memory

Mechanism (`tool_system/lme_reader.py`, no LME training, no gold/evidence
labels at inference):

1. evidence = turn-level TF-IDF retrieval over the case's own sessions,
   capped at 4000 characters (the budget of the saved ceiling report);
2. reader = pretrained extractive QA (`deepset/roberta-base-squad2`, SQuAD2,
   a general-QA model), best start+end span over each retrieved turn;
3. abstain = the span must beat the model's own null (CLS) score;
4. attest = the span is verbatim memory text, <= 12 tokens, not all
   stopwords, and not a substring of the question;
5. composition = the reader is consulted only when the pipeline produced no
   answer at all, so it can add answers but never overwrite one.

Integration: `longmemeval_run.run_case` calls the reader when
`REBAR_LME_READER=1`. Pre-registration: `PRE-REGISTER.md`.

## 3. Measured result (+1.91 EM, +3.04 F1, but abstention cost)

Official harness, same 500 rows, `--compare bench/lme-baseline.json`, exit 0:

| metric | baseline | +reader | delta |
|---|---|---|---|
| EM | .2362 | **.2553** | **+0.0191** |
| F1 | .3204 | **.3509** | **+0.0304** |
| EM alt | .2830 | .3021 | +0.0191 |
| F1 alt | .3550 | .3854 | +0.0304 |
| answered | 371 | 414 | +43 |
| contains-gold | .2723 | .2915 | +0.0192 |
| EM flips | - | gained 9, lost 0 | |
| abstention correct | 11/30 | **8/30** | **-3** |
| latency | 1.181 s median | 3.281 s median | 2.8x |

Per type EM delta: ss-user +.0625, temporal +.0236, ss-assistant +.0179,
multi-session +.0083, knowledge-update 0, preference 0. No type regressed.

Reader-filled rows: 46 answered, 9 correct, EM .196, F1 .311. The three
unanswerable rows the reader filled all had pipeline reason `no_record`
(true abstention 8/30; the harness summary printed 11/30 because the row's
status still said `abstain` - fixed in the worktree after this run by setting
`status = "reader"`).

Verdict: a real, non-regressive answer-recall gain, but **not material**
(below the pre-registered +5 EM) and **not zero-hallucination-safe**: it buys
+1.9 EM for -3 abstention and 2.8x latency. The gain is concentrated where a
value is a short verbatim span (single-session user/assistant, temporal),
and near-zero where the answer must be aggregated (multi-session +.008,
preference 0).

Judge agreement (local conservative proxy, the only judge available offline;
an approximation, not the official GPT-4o prompt), both runs judged offline
with `research/lme-gain/scripts/judge_saved.py`:

| run | judge acc (answerable) | kappa vs EM | overall kappa |
|---|---|---|---|
| baseline | .3362 | .7582 | .7141 |
| +reader | .3553 | .7670 | .7245 |

The proxy credits paraphrases EM cannot (judge .336 vs EM .236), and it
scores abstention 0.0 for both runs, so only the answerable column is
informative. It moves with EM (+1.91 judge points), so the direction of the
gain is not a grader artifact.

## 4. Exact-recall / precision readings (the requested metrics)

- Evidence recall (`contains_gold`): .2723 baseline; BM25 turn-4000 ceiling on
  the same data is .44 (saved `wt-lme-reader-model` ceiling report), so
  retrieval is not the binding limit - the reader is.
- Answer precision: .299 baseline; .290 with the reader (414 answered, 120
  correct). The reader's own filled rows are .196 precise.
- Wrong-answer rate: 70.1% baseline, 71.0% with the reader.
- Abstention: 11/30 correct baseline, 8/30 with the reader.

## 5. Negatives (measured, exact)

- **Verbatim suffix pointer-copy** (`research/lme-gain/probe_copy.py`): longest
  question suffix matched in session text, continuation voted and copied.
  13 s, 500 rows: coverage 44/500, EM .0020, F1 .0082. Question-suffix
  continuation is the wrong addressing for LME; it works on template commands,
  not on prose questions.
- **Attestation-gated abstention** (offline over the baseline rows, evidence
  text from `result.evidence`): keeping only answers attested verbatim in the
  cited evidence would keep 61 correct and 110 wrong answers while fixing
  only 7 of the 19 hallucinated unanswerable answers. Negative: attestation
  does not separate correct from wrong strongly enough (precision .36
  attested vs .23 unattested).

## 6. What capability is missing

The reader copies well but cannot *realize* an answer: it needs type-aware
selection (the asked attribute, a unit, a computed aggregate) and it cannot
aggregate across sessions. Multi-session EM stays near .08 and preference at
0. Retrieval is not the gap (BM25 already reaches .44 answer-present); the
gap is a reader that binds the question's attribute to a value and computes
counts/intervals, plus an abstention signal that knows when memory is silent.
That is a stronger semantic reader with aggregation, which is expensive
(greater model or substantial labeled training), not a cheap ranker.

## 7. Commands and exits

| command | exit |
|---|---|
| `qa_bench.py --limit 12` (smoke, no organ) | 0, 12/12 errors `routing requires the core-rs fastpath library` |
| `qa_bench.py --limit 12` (organ + fastpath) | 0, EM .4167 n=12 |
| `qa_bench.py --workers 8` (baseline) | 0 |
| `probe_copy.py` | 0 |
| `probe_reader.py` (minilm, full 500, before the attestation filter) | 0, standalone EM .1840 / F1 .2438 |
| `qa_bench.py --workers 8 REBAR_LME_READER=1` | 0 |

Environment: `REBAR_ORGAN_RS_BIN` and `REBAR_FASTPATH_LIB` are needed or every
case errors; transformers was installed to
`/data/agent-work/tmp/lme-gain-py` (PYTHONPATH) so the shared venv was not
modified.

## 8. Fresh scan (<= 6 months) and citations

One web scan on 2026-12-21 (two queries: extractive span reader for long
conversational memory; abstention on unanswerable memory questions) surfaced,
among others:

- *Knowing Why Not to Answer: Evaluating Diagnostic Abstention of Video
  Agents over Long Egocentric Recordings*, arXiv 2612.27759 (Dec 2026) -
  https://arxiv.org/html/2612.27759v1
- *Answering the Unanswerable*, arXiv 2610.26793 (Oct 2026) -
  https://export.arxiv.org/pdf/2610.26793
- *PERISCOPE: Extending Frozen Language Models Beyond Their Context
  Window*, arXiv 2610.04047 (Oct 2026) - https://browse-export.arxiv.org/pdf/2610.04047

These are pointers from the scan, not claims verified in full text here. The
reader itself is SQuAD2 (Rajpurkar et al., 2018), a general benchmark model,
not an LME-derived one.

## 9. Status

measured: baseline, reader-arm delta, abstention cost, latency, the two
negatives. modeled: none. open: a type-aware reader with aggregation and a
memory-silence abstention signal.
