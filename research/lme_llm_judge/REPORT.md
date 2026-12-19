# Independent LLM judge for LongMemEval (current main)

Date: 2026-12-19.  Repo: `/home/eclipse/Documents/GitHub/rebar` at
`b3f1463c34f52738d22e3180335c516afa70edc7` (master, clean except pre-existing
untracked files).  Worktree: `/data/agent-work/wt-lme-llm-judge`, branch
`research/lme-llm-judge`.  Dataset: `/data/longmemeval/data/longmemeval_oracle.json`
(oracle slice, 500 cases), sha256 `cd8beca15b60b31f4fe823f7b637b38a040d8d4f066e163e3f8b7f915dfd953b`.

The judge here is **an independent LLM judge, not the official
gpt-4o-2024-08-06 judge**.  It is the session model
`subq-savant-1.4-free` running through DeepSeek Harness, judging the official
LongMemEval prompt text one case at a time.  No local model server, GPU,
llama.cpp, ollama or Qwen was used; no judge API credential exists on this
machine (checked by env var names only), so the LLM judge is the session model
itself, as directed.

## Headline

| Set | n | EM | F1 | abstention | local proxy (answerable) |
|---|---|---|---|---|---|
| full oracle, all 500 | 500 (470 answerable) | 0.2383 | 0.3307 | 11/30 | 149/470 = 0.3170 |
| heldout 85 | 85 (83 answerable) | 0.1928 | 0.3328 | 1/2 | 28/83 = 0.3373 |
| independent judge, stratified 120 | 120 (113 answerable) | 0.2655 | 0.3784 | 0/7 | 44/113 = 0.3894 |

Independent judge: **59/113 answerable = 0.5221** (95% Wilson CI 0.431-0.612),
0/7 abstention, 0 backend errors, 0 unjudged.  The sample is a type-balanced
120 of the 500 rows (20 per type, seed 0); 19 of the 120 fall in the heldout
split.  It is 24% of the set, so per-type numbers carry wide intervals
(n = 17-20 each).

## Answer rows: how they were produced

The pre-existing `.cache/bench/head/qa_bench.json` (Dec 15) was **not** usable:
its rows have no question text and the report has no `run_meta`, and its
answerable EM is 0.006.  Rows were regenerated at the current commit.

Rust artifacts are not built inside this worktree, so the run used the main
checkout's CPU builds (recorded hashes below):

```
REBAR_FASTPATH_LIB=/home/eclipse/Documents/GitHub/rebar/core-rs/target/release/librebar_core.so
REBAR_ORGAN_RS_BIN=/home/eclipse/Documents/GitHub/rebar/organ-rs/target/release/rebar-organ
TMPDIR=/data/agent-work/tmp
```

Commands and exit codes:

| # | Command (abridged) | Exit |
|---|---|---|
| 1 | `git worktree add -b research/lme-llm-judge /data/agent-work/wt-lme-llm-judge b3f1463c` | 0 |
| 2 | `python3 tool_system/qa_bench.py --workers 4 --judge local` (no Rust env) | 1: 499 rows errored, missing `librebar_core.so` / `rebar-organ` |
| 3 | same, with the two Rust env vars, `--work /data/agent-work/tmp/lme_qa_llm_judge_full --out research/lme_llm_judge/qa_bench_main_full_local.json` | 0 (579.8 s, 4 workers, 500/500 ingest ok) |
| 4 | `python3 tool_system/qa_bench.py --workers 4 --split heldout --judge local --out research/lme_llm_judge/qa_bench_main_heldout_local.json` | 0 |
| 5 | `lme_independent_judge.py prepare ... --sample 120 --batch-size 20 --seed 0` | 0 |
| 6 | `lme_independent_judge.py verify --prompt-sha256 batches_pass1/manifest.json` | 0 (120 labels match rows and prompt hashes) |
| 7 | `lme_independent_judge.py score ... --out results_pass1.json` | 0 |
| 8 | `lme_independent_judge.py prepare ... --from-labels ... --per-type 5 --seed 7 --pass 2` | 0 |
| 9 | `lme_independent_judge.py consistency --out consistency_pass1_pass2.json` | 0 |

Run metadata was checked in both reports: `schema lme-report/v1`,
`harness qa_bench`, the dataset sha256 above, `split all`/`heldout`,
`requested 500`/`85`, `variants ["baseline"]`, `repeat 1`, `seed 0`.
The first failed attempt is kept in the audit trail only as this note: it was
discarded by the successful rerun and no result file from it survives.

Artifact hashes (sha256):

- `librebar_core.so` `c739c6d39b5d088b6b336c3a1a35aac51415736c898b2be8066df4949d26e33a`
- `rebar-organ` `69c8e2ec4ddc9904dcdb514afc1f6fc94110793b36ed0cf68c6302b92a85ce91`
- full report `1808cba9df11575e8a26672f76200f06c8c27cd2ab60428a144f5f150c5b9dcf`
- heldout report `ebb71e67a009e8576e651b06d06eac819ca3695ee27c13bcad99664f6f012ee6`
- pass-1 manifest `3be24bd72ff834a05aef41c932d9076ca068159596a1c60aa3e08f9024a4165d`
- pass-2 manifest `20ca78e5ba2d6a4f00614e19ec5268545c0fd19cd1df9e23ce8c046fd75b8708`
- pass-1 labels `13be6c1fa744dfdb572c22bd9d0c627c836fe92e84e02aac3ee1bfa8da093cdb`
- pass-2 labels `11cfa96e35057af35c12f563bf3ea88440ebd53b362d1c059e989003787d03cf`

## Judge method and provenance

- Prompt text: the verbatim per-type templates in `tool_system/lme_judge.py`
  (`OFFICIAL_SOURCE`: xiaowu0162/LongMemEval `src/evaluation/evaluate_qa.py` at
  commit `9e0b455f4ef0e2ab8f2e582289761153549043fc`).  `lme_judge.py` sha256
  `b7b7f20f70d46670ccca8f5371e0f4959374095aa43482a4e83394852633e157`.
  Per-type prompt hashes are in each `manifest.json`; every judged case carries
  the sha256 of its exact filled prompt and every label was verified against it.
- Label vocabulary: yes/no per case; `error` is a first-class label that is
  excluded from denominators, never defaulted to no.  No errors occurred.
- Blinding: batch files contain only `qid`, `type`, `abst`, `prompt_sha256`,
  `prompt`.  EM, F1, proxy labels and the other pass's labels were not in the
  files while judging.
- Sample: type-stratified round-robin, 20 per type, seed 0, drawn from the
  baseline rows of the full-500 report.  Pass 2 re-judged 5 per type
  (30 cases, seed 7) in a shuffled order, in fresh blinded batches.
- The judge model's sampling is not user-controlled; determinism is measured,
  not assumed (repeat pass below).

## Per-type results (120-case sample)

| Type | n | Independent | EM | F1 | Local proxy |
|---|---|---|---|---|---|
| knowledge-update | 17 | 8/17 = 0.4706 | 0.4118 | 0.4118 | 7/17 = 0.4118 |
| multi-session | 19 | 4/19 = 0.2105 | 0.1579 | 0.1930 | 3/19 = 0.1579 |
| single-session-assistant | 20 | 12/20 = 0.6000 | 0.4000 | 0.5588 | 9/20 = 0.4500 |
| single-session-preference | 20 | 16/20 = 0.8000 | 0.0000 | 0.1938 | 12/20 = 0.6000 |
| single-session-user | 17 | 10/17 = 0.5882 | 0.5294 | 0.6353 | 9/17 = 0.5294 |
| temporal-reasoning | 20 | 9/20 = 0.4500 | 0.1500 | 0.3123 | 4/20 = 0.2000 |

All 30 EM-correct sample rows are judge-yes; 29 judge-yes rows have EM 0
(paraphrases or partial answers the official prompt accepts and EM cannot).
No row is EM-correct and judge-no.

## Agreement with the repo's local proxy judge

`local-conservative-v1` over the same 120 rows:

| Comparison | n | Agreement | Cohen's kappa |
|---|---|---|---|
| overall | 120 | 103/120 = 0.8583 | 0.7154 |
| answerable | 113 | - | 0.7020 |
| abstention | 7 | 7/7 | undefined: both raters said no to all 7 (the harness prints 1.0 for that degenerate case) |
| knowledge-update | 17 | 0.9412 | 0.8811 |
| multi-session | 19 | 0.9474 | 0.8257 |
| single-session-assistant | 20 | 0.8500 | 0.7059 |
| single-session-preference | 20 | 0.7000 | 0.3182 |
| single-session-user | 17 | 0.9412 | 0.8811 |
| temporal-reasoning | 20 | 0.7500 | 0.4681 |

Direction: both yes 43, both no 60, independent-yes/proxy-no **16**,
independent-no/proxy-yes **1**.  The proxy systematically under-credits; the
preference rubric is its weakest type.

Full-500 proxy context (from the repo report): proxy answerable 149/470
(0.3170), proxy abstention 0/30, proxy-vs-EM/refusal agreement 0.9040,
kappa 0.7584 (answerable 0.8053, abstention 0.0000).

Disagreement examples (judge yes, proxy no):

- `gpt4_74aed68e` temporal: gold `29 days. 30 days (including the last day) is also acceptable.`, pred `29 days`.  The proxy requires the whole gold string, so it can never pass this case.
- `d7c942c3` knowledge-update: gold `Yes.`, pred `actually using the same grocery list app as me now, so we can easily share lists`.  Semantic affirmation, no literal "yes".
- `ac031881` assistant: gold `The designation on your jumpsuit was 'LIV'.`, pred `Room LIV`.
- `488d3006` assistant: gold `The GR-90 trail.`, pred `GR-90`.
- `e9327a54` assistant: gold `The Sugar Factory at Icon Park.`, pred `Sugar Factory`.
- `545bd2b5` user: gold `2 hours`, pred `2`.

Reverse disagreement (judge no, proxy yes):

- `32260d93` preference: rubric asks for stand-up comedy specials on Netflix; the response talks about recording jokes and YouTube and never recommends a special, but the rubric proxy passed it.

## Preference rubric breakdown (20 sampled preference cases)

| Measure | Value |
|---|---|
| Independent judge yes | 16/20 = 0.80 |
| Local rubric proxy pass | 12/20 = 0.60 |
| Mean rubric coverage (local) | 0.525 |
| Criteria hit / total (local) | 13/28 |
| Local violations | 0 |

Cross-tab (rubric pass, judge): both yes 11, rubric pass but judge no 1
(`32260d93`), rubric fail but judge yes 5 (`195a1a1b`, `06f04340`,
`b6025781`, `b0479f84`, `06878be2`), both no 3.  The rubric proxy is more
conservative than the independent judge on the same answers.

## Repeat consistency

30 cases (5 per type), judged a second time in fresh blinded batches:
**30/30 identical, kappa 1.0000, 0 flips** (one-sided 95% upper bound on the
flip rate is about 10% by the rule of three).  This measures self-consistency
only; it is not inter-judge agreement.

## Abstention: a real discrepancy in how "correct" is counted

- Repo protocol (`ok`): abstention correct 11/30 on the full set, and all 11
  have an **empty** prediction.
- Local proxy judge: 0/30 yes.
- Independent judge: 0/7 yes on the sampled abstention rows.

Full-500 crosstab of `ok` vs proxy: 11 rows `ok=1, proxy=0` (all empty
answers), 19 rows `ok=0, proxy=0`.  The repo's abstention check therefore
credits silence, while the official judge prompt asks whether the model
*identified the question as unanswerable*.  The 11/30 number is what the
dataset protocol defines, but it should not be read as an LLM-judge
abstention score.  Nothing was changed in the scorer.

## Residual gaps

1. Not the official judge: absolute numbers are not comparable with published LongMemEval gpt-4o scores.
2. Sample, not census: 120/500 (24%), 20 per type; per-type CIs are wide (roughly ±0.2 at p=0.5, n=20).
3. One independent judge only: no inter-judge agreement, and the repeat pass covers 30 cases.
4. The judge sees question, gold and prediction only, not the memory sessions, so it cannot detect a correct-looking answer built on the wrong evidence.
5. The preference rubric is inherently subjective; judge and rubric proxy differ on 6/20 cases.
6. Answer rows come from one run each; no `--repeat` determinism run was made for this report.
7. The Rust binaries come from the main checkout's build (same commit, CPU-only), not a rebuild inside this worktree; hashes are recorded above.
8. No human adjudication of judge labels.

## Files

- `lme_independent_judge.py` - reusable prepare/score/consistency/verify harness.
- `qa_bench_main_full_local.json`, `qa_bench_main_heldout_local.json` (+ `.log`) - current-main answer rows with the local proxy.
- `batches_pass1/`, `batches_pass2/` - blinded prompts, manifests with prompt hashes, per-batch and combined TSV labels.
- `results_pass1.json`, `per_case_pass1.csv` - per-case labels with EM/F1, proxy label, rubric fields, prompt hash.
- `consistency_pass1_pass2.json` - repeat-pass comparison.
