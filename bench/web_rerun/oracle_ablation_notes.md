# Web IRCoT oracle and M0 notes

Date: 2026-12-25

## M-1: what the smoke rows showed

The first current-chain oracle on 3 base + 3 no-snippet rows was near zero
because the planner and intermediate QA picked wrong entities.  Examples:

- "produces expensive tea" -> `da hong pao` (tea, not country); the final
  question became "richest billionaire from the country da hong pao".
- Super Bowl halftime query -> `emanuel etchegaray` -> Argentina; the final
  question asked for an NFL team from Argentina.
- Nobel literature query -> `wikipedia` -> final question asked for the
  president of the university `wikipedia`.

The cached searches also showed the correct Wikipedia page was often present
but its snippet lacked the answer.  Base is therefore snippet-sensitive.

## Teacher-forced final-question smoke

With the correct final questions supplied, the same 3+3 rows produced:

| Metric | Value |
|---|---:|
| Any retrieved passage has gold | 5/6 |
| Ranked top-8 has gold | 5/6 |
| Candidate pool has gold | 5/6 |
| Current reader selected gold | 2/6 |

The remaining 1/6 retrieval miss was the no-snippet Yonsei president row.
This isolates the next work into planner/intermediate-entity repair and
reader/selector calibration, not search connectivity.

## M0 deterministic fixes implemented

1. Search with the natural subquestion/final question, not keyword-only
   content words.
2. Use the relative-clause antecedent as the target noun ("the country that
   produces tea" asks for the country).
3. Extend question-verb handling (`received`, `studied`, `graduated`,
   `got`).
4. Replace the antecedent+relative-clause phrase in the final question, and
   preserve parenthetical modifiers such as "according to Forbes".
5. Split title and snippet passages; do not feed title+snippet as one
   context.  Include all snippet hits (search_results default 10).
6. Lower the MiniLM no-answer margin default to 0.9 and normalize
   MiniLM's spaced hyphenation (`yoon dong - sup` -> `yoon dong-sup`).
7. Fetch a second batch of pages when QA finds no answer; remove the
   over-aggressive title filter that dropped valid snippet pages when the
   subject was a place.
8. Final heuristic fallback only above a confidence threshold, so truly
   empty evidence still abstains.

## Six-row smoke after M0

| Category | Primary | Official | Empty |
|---|---:|---:|---:|
| base | 3/3 | 3/3 | 0/3 |
| no-snippet | 1/3 | 1/3 | 0/3 |

Still open: no-snippet row 0 finds the gold candidate but the selector picks
the wrong candidate (or abstains); no-snippet row 2 misses the Yonsei page.
Those are the M1 selector/teacher-data targets.

## 20-row M0 sample

| Category | Primary | Official | Empty |
|---|---:|---:|---:|
| base | 7/20 | 7/20 | 0/20 |
| no-snippet | 3/20 | 3/20 | 0/20 |
| combined | 10/40 = 25% | 10/40 = 25% | 0% |

Current-chain oracle on the same 40 rows:

| Oracle stage | Rate |
|---|---:|
| any passage has gold | 40% |
| final passages have gold | 32.5% |
| ranked top-8 final has gold | 30% |
| candidate pool final has gold | 30% |

Even a perfect selector over the current chains caps at ~30%, so the next
bottleneck is the planner/query/intermediate-entity path.  The forced-final
smoke (correct final questions) reached 5/6 passage/candidate vs 2/6 selected,
so better decompositions are worth testing before training a selector.

## Teacher-forced final-question oracle (20 questions)

| Input | Passage any | Candidate final | Primary |
|---|---:|---:|---:|
| verbose teacher final question | 60.0% | 47.5% | 35.0% |
| concise teacher final question | 75.0% | 57.5% | 42.5% |

The concise questions clear the >70% passage gate.  The remaining gap is
conditioned on correct intermediates, not merely query wording.

## Selector trial (open HotpotQA only)

- Built 47 fetch-mode candidate-pool examples from 20 open teacher chains.
- 25 examples had the teacher label somewhere in the pool.
- QA baseline on usable examples: 24%; small MLP selector: 28.6% on 7 held-out.
- BFCL 6-row smoke with the selector slipped from 66.7% to 50%; the
  checkpoint stays behind `REBAR_WEB_SELECTOR=1` and is off by default.
- The selector cannot fix the 30% current-chain candidate ceiling; scale
  data and improve the chain first.

## Latest deterministic chain fixes

1. Merge adjacent relative-clause fragments so an embedded subject survives:
   "where the director of the movie that won ... studied?" -> resolve the
   director, then the university.
2. Run embedded-subject detection on the raw clause, not the cleaned focus.
3. Add templates for hospital/role/passive queries and reject predicate
   fragments ("won the Champions League") as subjects.
4. Preserve the main-clause verb when deleting resolved descriptors, e.g.
   keep "win" in "how many games did the NFL team ... win?".
5. Add `inaugurated`, `held`, `released`, `built` and related verbs to the
   question-verb set; add the verb set to head-noun filtering.
6. Extract `YYYY-MM-DD` hints from the whole question even when the format
   instruction is a separate sentence; complete a partial date with a
   supporting year or a unique year from the question and format as ISO.

## Latest 20-row sample

| Category | Primary | Official | Empty |
|---|---:|---:|---:|
| base | 11/20 = 55% | 11/20 = 55% | 0% |
| no-snippet | 6/20 = 30% | 6/20 = 30% | 0% |
| combined | 17/40 = 42.5% | 18/40 = 45% | 0% |

Current-chain oracle: passage 50%, candidate 45%.  The next target is nested
role/passive resolution; the teacher-forced concise ceiling is still 75%
passage / 57.5% candidate.

## Nested-role and winner-date fixes (latest)

- q7 passive relative ("university that was attended by the CEO of the
  Chinese company that released ...") now runs company -> CEO -> university
  -> founding year. The company step includes the antecedent modifier
  ("Chinese company"); title evidence gives DeepSeek; the final answer is
  **1897** in base and no-snippet.
- q19 winner-date chain now resolves Eurovision 2024 -> Switzerland ->
  most populous city -> Zurich -> **2023-02-12** in no-snippet.
  The search query is kept without the broad question-mark change; replaying
  all raw search hits lets the title-winner extractor find the exact winner.
- q0 person expansion now prefers the full candidate "Zhang Yiming";
  q2 base is restored to "Yoon Dong-Sup" after reverting the question-mark
  query change.
- Date candidates now include ISO dates and, for "last time" questions, reject
  the question's own time anchor and dates after it. Date selection uses all
  collected passages, then prefers the highest-scoring candidate.
- A high-scoring grounded span can override an unsupported MiniLM span on
  hops and finals; title winner/company evidence overrides it when present.

Evaluation caveat: `bench/web_cache` was populated by mixed live runs from
earlier code, so the cached sample can differ from live search. A clean
frozen cache is being built at `bench/web_cache_clean` from the current code.

## Controlled baseline and advisor gate

- Clean-cache 20-row baseline (`bench/web_cache_clean`): **35.0% primary**
  (passage 40%, candidate 37.5%). This is now the source of truth.
- RoBERTa-base-squad2 swap on the same cache: **22.5% primary** (passage
  35%). Do not adopt it; the MiniLM default is better in this pipeline.
- The m1f final questions still show the core gap: q5 resolves the building
  hop to "Thailand" instead of Magnolias Waterfront Residences; q8 resolves
  "Night Watch" instead of Jayne Anne Phillips; q11 resolves "Google Search
  Trends" instead of the actor/birthplace; q14 resolves the team to "Who".
  The final-question gap is largely intermediate entity/reader resolution.
- Advisor gate: no new heuristics without a clean-cache before/after diff;
  prioritize final-question/intermediate-entity resolution; keep selector RL
  off; add an out-of-BFCL regression slice (`bench/open_hotpotqa_eval.py`).

## General-question fallback and fresh numbers

- Added a direct one-search path for yes/no and explicit A-or-B questions,
  plus a final same-path fallback when the planned answer is empty or contains
  a wh-word placeholder.
- Open HotpotQA slice improved from **5.0% to 10.0% primary** (2/20), with
  empty rate still 15%. q0 "Were Scott Derrickson and Ed Wood of the same
  nationality?" now normalizes the QA span to `yes`.
- BFCL clean-cache 20-row after the fallback is still **35.0% primary**,
  passage 40%, candidate 37.5% — no BFCL regression, but no BFCL gain.
- Two subagents are generating open teacher chains for 50 new HotpotQA
  questions (`data/open_hotpotqa/dev_50.json`), to be used for the selector /
  reranker data path. No BFCL data is used.

## Selector data from new open teacher chains

- 50 open teacher chains produced 232 candidate-pool examples (both fetch and
  snippet modes): 145 usable (oracle candidate present), 62.5% oracle rate.
  Top heuristic baseline 19.3%; top-QA baseline 46.2%; QA-selected 44.8%.
- A pilot selector trained with 10 epochs supervised warm-start then
  outcome-reward PG reached **62.5% val accuracy** on 24 held-out examples
  (top-QA 50%, QA-selected 45.8%). With only 145 usable examples this is not
  enough to enable; it also has not been validated on BFCL or the open eval.
- Second 50 open questions are being turned into teacher chains by two more
  subagents (`data/open_hotpotqa/dev2_50.json`) to reach the >=300 usable
  example threshold. The selector stays disabled by default.

## Type-generic title evidence resolver

- `_title_winner_answer` now rejects wh-word candidates (the old q14 bug
  returned `Who` from the title `Who won Champions League final 2024?...`),
  accepts year evidence from the URL, recognizes winner phrases after a
  colon, and extracts person names from `Person | Award` titles.
- Every title answer now carries the title/snippet as a `Passage` evidence
  object instead of borrowing an unrelated QA passage.
- Clean-cache BFCL 20-row: **45.0% primary** (base 45%, no-snippet 45%),
  passage 47.5%, candidate 45%. Previous clean baseline was 35.0%.
- Targeted fixes: q8 base now returns **Black Tickets** via Jayne Anne
  Phillips; q14 base now returns **1947** via Real Madrid.
- Open HotpotQA remains **10.0% primary**, but empty answers dropped from
  15% to **0%** after the resolver.

## Superlative-list resolver and selector gate

- Added a generic superlative/list entity resolver for questions like
  "What is the tallest building ...?" and "Which company had the largest
  IPO ...?". It scans sentence-level ranking evidence and carries the
  supporting passage.
- Clean-cache BFCL reached **50.0% primary** (base 50%, no-snippet 50%),
  passage 50%, candidate 50%. q5 now returns Magnolias Waterfront Residences
  → 70 floors in both modes; q13 base is restored.
- q13 no-snippet still picks EQV Ventures instead of Lineage; the QA answer
  was correct in a direct probe, so the remaining issue is candidate
  override/ranking, not the title helper.
- 100 open teacher chains now yield **558 selector examples, 355 usable**
  (63.6% oracle). Selector validation is 55.4% vs top-QA 47.7%, but BFCL with
  the selector enabled fell to **27.5% primary** and open HotpotQA stayed at
  10%. The selector remains disabled by default; do not promote it.
- A person-action title resolver fixed q1's intermediate hop to Usher, but
  q1 no-snippet still ends at 10 wins instead of 7; the remaining issue is
  final numeric QA/ranking.

## Infobox reader and 60% no-snippet sample

- Added a conservative infobox field reader for founding-year and release-date
  questions. It reads explicit JSON/HTML infobox fields only; removing the
  generic prose fallback restored q7's 1897 answer.
- q13 no-snippet now resolves Lineage -> 2012 from the Lineage infobox;
  q16 no-snippet now resolves Black Ops 6 -> 2024-10-25 from the released
  field.
- Current 20-row clean sample: **55.0% combined primary**; no-snippet
  **12/20 = 60.0%**, base **10/20 = 50.0%**, empty 0%.
- A full 100-row no-snippet run is in progress at
  `bench/web_rerun/oracle_m2_full_nosnip_100.json` using
  `bench/web_cache_full`. Do not claim the benchmark target until it finishes.

## P0 grounded verbose card

- Added `organ/web_answer_packet.py`: deterministic AnswerPacket + readable
  card with a 2-sentence lead, quoted evidence bullets, cited sources,
  confidence, caveats, and a verification next step.
- `web_ircot` now defaults `result["value"]` to the card when evidence exists;
  `REBAR_WEB_ANSWER_STYLE=brief` restores the old short renderer.
- Card no-snippet 20-row check: **60.0% primary and 60.0% official**, identical
  to the short renderer. Evidence is quoted verbatim; no new factual claims.
- The longform pointer-copy style checkpoint was smoke-tested and rejected:
  output was repetitive and ungrammatical despite preserving the span. The
  deterministic card remains the default; do not enable that checkpoint.
- Full 100-row no-snippet run is still running; rows 20-35 are mostly failing,
  so the 20-row 60% sample is optimistic and the full target is not yet met.

## Held-out slice and reranker gate

- Stopped the full-100 run after row 40 (no complete full artifact).
- Added final-question tail detection for "did" questions and past-participle
  questions, narrowed to avoid first-20 regressions. q5 and q7 still pass.
- Rows 20-39 no-snippet after the tail fix: **5.0% primary (1/20), 10.0%
  official, 25.0% passage_any, 15.0% candidate_final**. The tail fix did not
  move the held-out slice.
- Built 1,694 open passage-reranker pairs from 100 teacher chains (19.2%
  positive) and trained a cross-encoder (val acc 0.742, AUC 0.841).
  Reranked rows 20-39 no-snippet: **5.0% primary, 15.0% candidate_final,
  5.0% empty**; no gain and an empty regression. The reranker stays disabled.
- Diagnostic conclusion: deterministic grammar fixes are capped; rows 20-39
  fail mainly because hops are missing or retrieval/reader selects the wrong
  answer. The 60% full-benchmark target is **not met**.
- First-20 no-snippet guard after the tail fix still holds: **60.0% primary
  and 60.0% official**; the reranker is off by default.

## Title/table evidence and learned planner

- Unconditionally adding title/table passages fixed some empty hops but
  regressed first-20 no-snippet from 60% to 50%; it was narrowed to an
  `_collect_aux` fallback used only when normal QA returns None. First-20 is
  back to **60.0%**; rows 20-39 stay at **5.0% primary**.
- Built 2,110 next-subquestion examples from 620 open/synthetic chains:
  100 open HotpotQA teacher chains, 120 subagent-generated synthetic chains,
  and 400 template chains. Trained T5-small (60.5M) for 4 epochs; validation
  exact-match **77.2%**. No BFCL rows were used.
- End-to-end learned-planner eval (teacher-free): rows 20-39 **10.0% last-hop
  primary**, 5.0% original-question primary; rows 0-19 **0.0%** primary.
  Row 36 is the only held-out win (Georgetown University), because the
  learned planner supplies the missing drug/company/CEO hops. The planner is
  **not enabled by default**; the deterministic default remains 60% on the
  first-20 guard.
- Trained a T5-small reader on 2,500 open HotpotQA train rows (validation
  exact-match 62.4%). On the missing-hop queries it predicted wrong but
  grounded spans (drug -> "Anti-HIV drug", movie -> "20th Century Stud",
  city -> "Belgium"), so the learned reader is also **not enabled**.
- Retrained the reader with sentence-level runtime-style lists (supporting
  sentences plus random noise): validation exact-match dropped to **47.2%**,
  and missing-hop outputs were still generic/wrong (drug -> "HIV", movie ->
  "IMDb", city -> "Belgium"). It stays disabled.
- A full 100-row no-snippet baseline was restarted with the deterministic
  default into `bench/web_rerun/oracle_m2_full_nosnip_100_complete.json`.
  This is the honest denominator required before reporting a blocker.
- Added DONE examples to the planner and retrained it:
  `learned_planner_done_20_40.json` gives **0.0% last-hop and 5.0%
  original-question primary** on rows 20-39, worse than the non-DONE planner
  (10%). The stop gate is not sufficient; both planner variants stay off.
- The full run is still running; through row 66 it is far below the 60% target.
- Full 100-row no-snippet result: **17.0% primary, 18.0% official, 3.0%
  empty, 28.0% passage_any, 26.0% passage_final, 18.0% candidate_final**.
  This is the honest baseline. The 60% target is not met; all learned
  components (selector, reranker, planner, reader) failed their held-out
  gates and remain disabled.

## Phase 3 decision-1 chunk ranker (SL + expert iteration)
- SL ranker (cross-encoder ms-marco MiniLM-L-6, 1 logit, 57k pairs from
  MuSiQue chains, val_acc 96.1 / AUC 0.993), opt-in REBAR_WEB_CHUNK_RANKER=1:
  dev rows 20-39 primary 5.0 (official 10.0), passage_any 35.0,
  candidate_final 15.0, top1 5.0, top3 5.0; guard rows 0-19 primary 55.0
  (row 4 flipped), passage_any 70, top1 25, top3 35, candidate 50.
  Gate NOT passed (dev candidate >=30, top3 >=25).
- Expert iteration on 100 held-out MuSiQue chains, live open-web loop:
  185 hops, 49 top-1 rewards (26%), 30 in-pool corrections, 4/100 chains
  final correct; 109 corrective pairs.
- Round-2 ranker (SL + 5x weighted round-2 pairs, val_acc 96.6 / AUC 0.994):
  dev identical to SL (primary 5.0, candidate 15.0, top1/top3 5.0);
  guard primary 55.0, passage_any 65, top1 30 (+5), top3 40 (+5),
  candidate 50. Ranking metrics improved on guard only; no primary gain on
  either slice. Ranker remains opt-in (not enabled by default).
