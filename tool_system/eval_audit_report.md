# LME / BFCL evaluation audit - 19/12/2026

Independent audit of the LongMemEval (LME) and BFCL claims on `master`
(`08a2cf8b`), run from `/data/agent-work/wt-eval-audit2` against the sibling
`rebar-mcp` checkout (`6e8b414`). All checks are in `tool_system/eval_audit.py`;
the gate suite is `tool_system/eval_audit_test.py`.

**Bounded verdict:** no evidence of answer leakage, gold lookup, benchmark
hardcoding, or grader over-crediting was found in the audited surfaces. The
current scores are far from the targets, and the BFCL *overall* target cannot
be reached by the two categories Rebar implements today.

## Environment

| item | value |
|---|---|
| rebar | `/data/agent-work/wt-eval-audit2`, branch `audit/eval-parity`, base `08a2cf8b` |
| rebar-mcp | `/home/eclipse/Documents/GitHub/rebar-mcp` `6e8b414` |
| Rust artifacts | `REBAR_FASTPATH_LIB=.../core-rs/target/release/librebar_core.so`, `REBAR_ORGAN_RS_BIN=.../organ-rs/target/release/rebar-organ` |
| data | `/data/longmemeval/data/longmemeval_oracle.json`, `/data/bfcl_v3`, official BFCL checkout `/data/gorilla/berkeley-function-call-leaderboard` `6ea5797` |
| hardware | RTX 3070 8 GB (shared desktop), 31 GB RAM, 16 cores |
| TMPDIR | `/data/agent-work/tmp` |

A fresh worktree silently degrades without the two Rust paths (`ingest` refuses,
routing falls back): the first worktree runs abstained 58/60. Every number below
was produced with both set.

## What was checked and what it found

| check | command | exit | result |
|---|---|---|---|
| static scan, rebar serving dirs | `eval_audit.py static` | 0 | 0 high; 2 comment-only mentions (`consumer_text.py:27`, `synthesis.py:594`) |
| static scan, rebar-mcp | `eval_audit.py static --root .../rebar-mcp --dir rebar_mcp_server --dir rebartools --dir tools` | 0 | 83 files, 0 findings |
| held-out split | `eval_audit.py split` | 0 | 85 heldout / 415 dev, deterministic, disjoint, complete, no duplicate ids |
| LME grader properties | `eval_audit.py scorer` | 0 | all pass (token-exact EM, no substring credit, `_abs`-only abstention, no invented gold alternatives) |
| gold-isolation canary | `eval_audit.py canary --qid gpt4_2655b836` | 0 | 535 audited opens; 0 reads of the canary dataset, the decoy gold, or any canary-bearing file; 0 network; canary absent from the answer |
| masked/shuffled/noise probes | `eval_audit.py variants --sample 60` | 0 | masked 0/58 correct (McNemar p=6.1e-05 vs baseline 15); masked_turns 7/58 (p=0.021, see below); shuffled 15/58 = baseline exactly; noise 15/58 = baseline exactly |
| no-memory prior probe | `eval_audit.py prior --sample 80` | 0 | 0/77 answerable cases even answered, 0 correct [0, 4.8%]; 3/3 abstention cases refused |
| repeat determinism | `eval_audit.py determinism --sample 20 --repeat 2` | 0 | answer/status/EM identical in 20/20; one fusion candidate set differed (internal only) |
| official LME prompt parity | `eval_audit.py judge-parity --official evaluate_qa.py` | 0 | all 6 question types plus abstention byte-identical to the official script executed from source; unknown type raises as official |
| BFCL official AST parity | `eval_audit.py bfcl-parity` | 0 | n=400, agreement 99.0%, kappa 0.98, **0** "Rebar pass / official fail", 4 conservative "Rebar fail / official pass" |
| BFCL official protocol | `bfcl_run.py` (`BFCL_PROTOCOL=official`) | 0 | route 96.5%, action 80.5%, args 49.0%, irrelevance 93.3% |
| LME training-corpus scan | 120 verbatim LME phrases via `grep -F -f` over `/data/ornith-byte` text files and the repo | 0 | 0 hits |
| audit gates | `eval_audit_test.py` | 0 | 33 pass, 0 fail |

### masked_turns survivors

`masked_turns` removes only turns marked `has_answer`; it is not a full
evidence removal. Of the 7 paired survivors, 6 still contain gold content
words in unmarked turns, and the seventh (`gpt4_21adecb5`, "6 months") can be
computed from dates that remain. The full-session `masked` probe is the strong
test and it is 0/58.

### Determinism detail

The harness's measured fields are stable. One case (`ceb54acb`) produced a
different fusion *candidate set* on the repeat while the final answer was
unchanged: retrieval/fusion internals are not fully deterministic even though
the headline is. Timestamps, content digests and per-repeat case paths are
normalized out of the comparison, because two identical runs cannot share
them.

## Current LME numbers (oracle slice, n=500, answerable=470, abstention=30)

Deterministic EM/F1 grader, `qa_bench.py --workers 4`:

| slice | n | EM | 95% CI | F1 |
|---|---|---|---|---|
| all answerable | 470 | 23.83% | 20.20-27.88% | 32.97% |
| heldout (20% hash split) | 83 | 19.28% | 12.23-29.04% | - |
| dev | 387 | 24.81% | 20.76-29.34% | - |
| abstention (correct refusal) | 30 | 36.67% | 21.87-54.49% | - |

Per type (EM, answerable):

| type | n | EM | correct |
|---|---|---|---|
| single-session-user | 64 | 51.6% | 33 |
| knowledge-update | 72 | 40.3% | 29 |
| single-session-assistant | 56 | 25.0% | 14 |
| temporal-reasoning | 127 | 18.1% | 23 |
| multi-session | 121 | 10.7% | 13 |
| single-session-preference | 30 | 0.0% | 0 |

The heldout slice is *lower* than dev, not higher: no sign that the headline
was tuned on the full 500.

Judge status: the official GPT-4o judge is **not obtainable here** (no API key,
and local model servers are not permitted in this session). The prompt port is
verified byte-identical, and the deterministic proxy judge gives 31.70%
answerable (27.66-36.04%) and 0/30 abstention - an approximation, never the
official number.

## Current BFCL numbers

Official AST checker on the same reconstructed call, simple (Python), n=400:

| metric | value |
|---|---|
| official pass | 200/400 = 50.0% (45.1-54.9%) |
| Rebar's own grade | 196/400 = 49.0% |
| agreement / kappa | 99.0% / 0.98 |
| Rebar pass, official fail | 0 |
| Rebar fail, official pass | 4 (string normalization: `D.C` vs `D.C.`, `New York USA` vs `New York, USA`, case) |

Official-style protocol ladder (Rebar's harness): route 386/400 (96.5%),
action 322/400 (80.5%, 57 right-route/no-action), args 196/400 (49.0%),
irrelevance 224/240 (93.3%).

## Comparison table

Only the Rebar rows were measured here. Local model runs of 9B/12B/20B/35B were
stopped by policy (no local model servers without owner approval) and are not
feasible on this hardware anyway; web search for published scores was
unavailable, so no published row is quoted rather than inventing one.

| system | protocol | n | LME EM (95% CI) | BFCL simple | BFCL irrelevance |
|---|---|---|---|---|---|
| Rebar `08a2cf8b` | LME oracle, EM grader | 470 | 23.83% (20.20-27.88) | - | - |
| Rebar `08a2cf8b` | LME oracle, proxy judge (approx.) | 470 | 31.70% (27.66-36.04) | - | - |
| Rebar `08a2cf8b` | LME heldout | 83 | 19.28% (12.23-29.04) | - | - |
| Rebar `08a2cf8b` | BFCL v3 simple, official AST | 400 | - | 50.0% (45.1-54.9) | - |
| Rebar `08a2cf8b` | BFCL v3 irrelevance | 240 | - | - | 93.33% (89.45-95.86) |
| Rebar `08a2cf8b` | BFCL v3 overall | - | - | **not computable** (2 of 9 non-live categories) | |
| 9B / 12B / 20B / 35B | same protocol | - | **not measured** - no local model serving without approval; 8 GB VRAM / 31 GB RAM | | |

If the two implemented BFCL categories are averaged alone: 71.7%. If the other
seven non-live categories score 0, as they must today because they are not
implemented: 15.9% non-live (live categories would lower it further).

## Exact requirements to hit the targets

### LME 100% (official judge)

Need 358 answerable flips (470 - 112) plus 19 abstention flips (30 - 11).
Per type: multi-session +108, temporal-reasoning +104, knowledge-update +43,
single-session-assistant +42, single-session-user +31,
single-session-preference +30.

Evidence-shape probe (80 cases, real pipeline): session recall 83.1%, turn
recall 79.7%, top-1 in an evidence session 79.2%, but the gold answer appears
in a retrieved span for only 18.2% of cases exactly (46.8% normalized). So the
binding constraints are:

1. **Preference retrieval**: session recall 7.7% (1/13) - preference questions
   do not name their evidence; a preference/profile channel is required for 30
   cases.
2. **Answer extraction/aggregation**: retrieval usually reaches the evidence
   session, but the answer is rarely formed from it - multi-session
   aggregation (+108) and temporal arithmetic (+104) dominate.
3. **Abstention decision**: 19 of 30 unanswerable questions were answered
   confidently.
4. **Official judge backend**: 100% cannot even be certified without it; EM
   understates by at most 37 cases from contains-gold/declared-alt gold alone.
5. Even a perfect extractor over currently retrieved spans would be bounded
   near 46.8%, so retrieval/evidence-package coverage must rise too.

### BFCL v3 overall 70% (goal 100%)

1. **Implement the missing categories.** Overall is a per-category mean over
   nine non-live categories (simple, multiple, parallel, parallel_multiple,
   java, javascript, rest, sql, irrelevance) plus live ones. Rebar implements
   two. With the others at 0, the maximum possible non-live overall is 22.2%
   even if simple and irrelevance were perfect; 70% is structurally impossible
   today.
2. **Raise simple from 50% to at least 70%**: +80 calls. The ladder says 57
   are right-route/no-action and 126 wrong-args; `args|action` must rise from
   60.9% to about 87%.
3. Irrelevance is already above 70% (93.3%); 16 violations remain for 100%.

## Residual risks / what this audit cannot prove

- The official LME judge was not run, so the judge-accuracy number is unmeasured
  (EM + labelled proxy only).
- No LLM baseline ran; the 9B/12B/20B/35B comparison is empty, not favourable.
- The static scan is pattern-based: a hardcode spelled without benchmark
  vocabulary would not match it (the masked and prior probes are the behavioural
  backstops, on 58 and 80 cases).
- Variants ran on a 60-case type-balanced sample, not all 500.
- Weights cannot be inspected for contamination; the training-corpus scan covers
  text corpora under `/data/ornith-byte` and the repo, with 120 phrases.
- The BFCL checkout is v4-era code (`6ea5797`) used against v3 data; the AST
  checker is version-stable but this is not a v3-pinned checkout.
- `masked_turns` is a weak probe and its 7 survivors are explained by remaining
  gold text, not by leakage.

## Files

- `tool_system/eval_audit.py` - harness (static scan, canary, variants,
  determinism, judge parity, BFCL parity, prior probe, comparison table)
- `tool_system/eval_audit_test.py` - 33 gates
- `tool_system/eval_audit_results.json` - the numbers above, machine-readable
- this report
