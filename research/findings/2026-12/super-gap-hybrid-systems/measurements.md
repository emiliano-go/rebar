# Measurements, commands and exits

All commands were run CPU-only with `TMPDIR=/data/agent-work/tmp`, from
`/data/agent-work/wt-super-gap-hybrid` unless a `cd` says otherwise. The
interpreter is the primary checkout's venv
(`/home/eclipse/Documents/GitHub/rebar/.venv/bin/python`, Python 3.14.10,
torch 2.15.0+cpu) because a fresh worktree has no `.venv`. The shipped arm is
`models/rebar-intent-v3d.pt` (3,079,826 parameters, d128/8L/4H/hd32). Rust
artifacts reused from the primary checkout:
`core-rs/target/release/librebar_core.so` and
`organ-rs/target/release/rebar-organ`.

## Setup

| # | Command | Exit |
|---|---|---|
| 1 | `git worktree add /data/agent-work/wt-super-gap-hybrid -b research/super-gap-hybrid` | 0 |
| 2 | `mkdir -p .../research/findings/2026-12/super-gap-hybrid-systems .../research/prototypes/super-gap-hybrid-systems` | 0 |

## Literature harvest

| # | Command | Exit | Result |
|---|---|---|---|
| 3 | `python3 harvest_hybrid_papers.py` (in the prototype dir) | 0 | 18 queries, **453 unique records**, 259 from 2026, 110 from 2025; arXiv API rate-limited and retried with backoff |

Full table: [papers-read.md](papers-read.md). Overlap with the 4,715 ids in the
earlier repo notes: 62.

## BFCL - contract-carrying binder (candidate 2)

| # | Command | Exit | Result |
|---|---|---|---|
| 4 | `... run_bfcl_provenance.py --json results_repro.json` | 0 | reproduced the sibling test in 4.0 s: baseline 24/400, posthoc 16, fsm_strict 24, fsm_tolerant 24, fsm_tolerant_req 23; gold source coverage 289/416 admissible, 127 blocked |
| 5 | `... diag_gold_sources.py` | 0 | 1,156 gold args over 399 instances: case-normalisable 682, absent 383, multiword gap 91 |
| 6 | `CONTRACT_NUM_MODE=anchored ... run_bfcl_contract.py --json contract_results_anchored.json` | 0 | contract 47/400 = 11.8% |
| 7 | `CONTRACT_NUM_MODE=ordered ... run_bfcl_contract.py --json contract_results_ordered.json` | 0 | contract 54/400 = **13.5%**; arg recall 448/1156 = 38.8%; union with baseline 54 |

Environment for 4-7: `REBAR_FASTPATH_LIB=.../librebar_core.so`,
`REBAR_ORGAN_RS_BIN=.../rebar-organ`, `REBAR_DECODER=0`, `REBAR_CONSTRAIN=0`,
`REBAR_TOTEM=0`.

Policy table (400 simple instances):

| policy | args correct | executed | args given executed |
|---|---|---|---|
| baseline | 24 (6.0%) | 133 | 18.1% |
| post-hoc gate | 16 (4.0%) | 116 | 13.8% |
| provenance FSM, tolerant | 24 (6.0%) | 133 | 18.1% |
| contract, anchored numerics | 47 (11.8%) | 400 | 11.8% |
| contract, ordered numerics | 54 (13.5%) | 400 | 13.5% |
| text-grounded oracle (all gold args present) | 153/399 (38.3%) | 399 | 38.3% |

Certificate calibration, ordered mode:

| level | fields | hit rate |
|---|---|---|
| C0 anchor, string | 277 | 9.0% |
| C1 typed derivation | 343 | 42.3% |
| C2 ordered residual | 344 | 75.3% |
| C3 type default | 192 | 9.9% |

## LME - answer realisation (negative)

| # | Command | Exit | Result |
|---|---|---|---|
| 8 | `... lme_realize.py` | 0 | 470 answerable rows: EM .2830 -> **.2681**, F1 .3640 -> .3590; 13 rows changed, 3 gains, 10 losses |

Rules: strip interjection; for count/duration questions keep the first
quantity; for place questions drop a leading frame; strip a trailing clause and
quotes. The losses are "N days ago" -> "N days", "10-12 hours" -> "10",
"45 minutes each way" -> "45 minutes".

## LME - certificate audit

| # | Command | Exit | Result |
|---|---|---|---|
| 9 | `... lme_cert_audit.py` | 0 | see the table below |

Inputs: the 500 saved rows (`research/lme_llm_judge/qa_bench_main_full_local.json`),
their archives (`/data/agent-work/tmp/lme_qa_llm_judge_full/qa_XXXX/docs`), and
the 120 independent-judge labels (`research/lme_llm_judge/batches_pass1/labels_pass1.tsv`).
Tiers are pre-registered: T0 support in >=2 sessions + type match + no invented
number; T1 support in 1 session + type match + no invented; T2 type match, no
support; T3 type mismatch / invented / empty.

| tier | n | EM | judge |
|---|---|---|---|
| T0 | 57 | .351 | 2/5 = .40 |
| T1 | 153 | .405 | 23/39 = .59 |
| T2 | 45 | .133 | 14/19 = .74 |
| T3 | 215 | .112 | 20/50 = .40 |

Premise-independence cut: every supported row's supporting sessions had
max pairwise Jaccard <= 0.5, so the "correlated support" cell was empty - the
cut did not fire, which is itself a null for that operationalisation.

Demand type -> answer kind (top cells): entity->entity n=149 EM .329;
number->number n=96 EM .385; entity->empty n=42 EM .000; date->number n=37
EM .108; date->entity n=28 EM .107.

## LME - full 500-row run with multi-view enabled

| # | Command | Exit | Result |
|---|---|---|---|
| 10 | `REBAR_MULTIVIEW=1 REBAR_MULTIVIEW_TRACE=/data/agent-work/tmp/mv_trace.jsonl ... qa_bench.py --workers 4 --judge local --work /data/agent-work/tmp/lme_mv_hybrid --out mv_full.json` | 0 | EM .2660, F1 .3538, judge .3638 (171/470), answered 392, contains_gold .300, em_alt .3149 |
| 11 | `... analyze_mv_trace.py` | 0 | 426 joined answerable rows: pool recall .383, verified pool .366, base .312, selected .286, selection loss .096; max-authority selector .167, max-support .204, reader-only .312 |

The same command without `REBAR_MULTIVIEW` is the saved baseline:
EM .2617, F1 .3497, local judge .3574 (168/470), answered 384, contains_gold
.2723, em_alt .2830.

Multi-view summary: EM .2617 -> .2660, F1 .3497 -> .3538, judge .3574 -> .3638,
contains_gold .2723 -> .3000, em_alt .2830 -> .3149, answered 384 -> 392. The
supply gain is real (pool recall .178 -> .383) and the selection loss is real
(.312 base -> .286 selected on the trace subset); the net is small because they
nearly cancel.

Per-view candidate precision in the trace: reader .45 (n=259), synthesis .82
(n=11), state .28 (n=71), planned .25 (n=60), aggregate .18 (n=34), elapsed .15
(n=34), role .18 (n=94), ledger .04 (n=189), episodic .07 (n=15), consensus .00
(n=3).

## Paper reading

| Kind | Count |
|---|---|
| Inherited full-text deep reads (super scans) | 113 (36 + 38 + 39) |
| Abstract-level reads this pass | 18 |
| Executed test reports cross-read | 34 |
| Fresh arXiv records harvested this pass | 453 |
| Unique ids across the repo notes + this pass | ~5,100 |

No paper was read in full text in this pass; the full-text budget was spent by
the super scans whose findings are the inputs here.
