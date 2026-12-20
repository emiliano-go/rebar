# Finding 13 - outcome-credited prefix eviction: offline replay

Date: 2026-12-20. Branch `test/superdecode-outcome-eviction`,
worktree `/data/agent-work/wt-test-superdecode-evict`.
CPU-only offline replay; no model, server, GPU or network is used.

## What was replayed

- 500 LongMemEval rows from `research/lme_llm_judge/qa_bench_main_full_local.json`.
- Independent judge labels for 120 of them from
  `research/lme_llm_judge/results_pass1.json`.
- Value `v(row) = 1` when the answer is judged correct: the independent
  label where it exists, else the local proxy label scaled by the per-type
  agreement between the two judges (0.6818-0.9091). The confidence gate
  accepts an update only at `conf >= 0.75`.
- One row is one session chain. Every session of a row is an evidence
  session in this saved run (`n_sessions == len(answer_session_ids)`,
  `noise_sessions == 0`), so every page is on the answer's critical path.
- Page = 4096 bytes (the shipped prefix-cache page size). A row has
  `max(n_sessions, round(ingest_bytes / 4096))` pages split evenly over its
  sessions. The 500 chains are **3410 unique pages**, so 2000/3000 are tight
  and 6000 is ample.
- Trace: five epochs; rows advance in lockstep rounds, shuffled inside each
  round. Round `k <= S` ingests session `k` (re-reads the prefix through it);
  round `S + 1` asks the saved question, re-reads the full chain and observes
  the outcome. This keeps hundreds of chains live, which is what produces
  eviction pressure at 2000 pages.
- Five seeds (0-4). All numbers below are medians with [min-max] over seeds;
  the full per-run JSON is in [metrics.json](metrics.json).

Answer-preserved = every critical page resident before the answer turn.
Value-preserved = answer-preserved and the saved answer is judged correct.
Values are all-or-nothing per answer; `correct_page_frac` is the graded
fraction of critical pages resident on correct answers.

## Commands and exits

```
# 1. worktree + branch
TMPDIR=/data/agent-work/tmp git worktree add -b test/superdecode-outcome-eviction \
  /data/agent-work/wt-test-superdecode-evict master                      # exit 0

# 2. syntax
python3 -m py_compile research/testing/super-decode/outcome-eviction/replay.py  # exit 0

# 3. determinism (same config twice, epochs compared)
python3 - <<'PY'  ... replay.run(rows,'outcome',2000,0,epochs=2) twice ...
# printed: deterministic: outcome@2000 seed0 -> 313 16178 7878          # exit 0

# 4. full sweep, 12 policies x 3 capacities x 5 seeds x 5 epochs
TMPDIR=/data/agent-work/tmp python3 research/testing/super-decode/outcome-eviction/replay.py \
  --out research/testing/super-decode/outcome-eviction/metrics.json \
  --csv research/testing/super-decode/outcome-eviction/metrics.csv        # exit 0
```

Embedded checks (all true in [metrics.json](metrics.json)): no evictions at
6000 pages, every answer preserved at 6000, hits+misses counted, resident
pages never above capacity. Stdlib only (`argparse heapq json math os random
statistics sys collections`).

## Results

`prefill tok/answer` counts page misses x 4096 tokens (byte-level decoder)
per value-preserved answer; only ratios across policies are meaningful.
`correct/1k pages` is value-preserved answers per 1000 pages of capacity; it
compares policies at one capacity, not across capacities.

### 2000 pages (tight)

| policy | hit rate | answer-preserved | value-preserved | correct/1k pages | prefill tok/answer |
|---|---|---|---|---|---|
| lru | 0.361 | 0.453 | 0.473 | 194.0 | 946767 |
| lfu ("hit-max") | 0.512 | 0.340 | 0.408 | 167.5 | 836330 |
| grouped-lru | 0.345 | 0.420 | 0.419 | 172.0 | 1091198 |
| shortest-first (length oracle) | 0.421 | 0.729 | 0.817 | 335.0 | 495878 |
| random | 0.452 | 0.145 | 0.172 | 70.5 | 2230664 |
| outcome-ungrouped | 0.480 | 0.428 | 0.615 | 252.0 | 592148 |
| outcome-shuffled (null) | 0.594 | 0.608 | 0.604 | 247.5 | 471652 |
| outcome-local (credit from proxy only) | 0.591 | 0.640 | 0.950 | 389.5 | 301930 |
| **outcome** | **0.591** | **0.648** | **0.979** | **401.5** | **292673** |
| outcome-strict | 0.589 | 0.642 | 0.979 | 401.5 | 293464 |
| outcome-nogate | 0.601 | 0.632 | 0.978 | 401.0 | 286414 |
| oracle (true value) | 0.403 | 0.507 | 1.000 | 410.0 | 418017 |

Spread over five seeds: outcome value-preserved 0.979 [0.977-0.984], LRU
0.473 [0.435-0.477], shuffled 0.604 [0.567-0.610], shortest-first 0.817
[0.810-0.818]. Graded `correct_page_frac` at 2000: outcome 0.981,
shortest-first 0.818, shuffled 0.612, LRU 0.473, oracle 1.000.

### 3000 pages (tight)

| policy | hit rate | answer-preserved | value-preserved | correct/1k pages | prefill tok/answer |
|---|---|---|---|---|---|
| lru | 0.716 | 0.945 | 0.952 | 260.3 | 208368 |
| lfu | 0.783 | 0.749 | 0.857 | 234.3 | 178409 |
| grouped-lru | 0.689 | 0.833 | 0.816 | 223.0 | 266864 |
| shortest-first | 0.723 | 0.952 | 0.985 | 269.3 | 197359 |
| random | 0.760 | 0.529 | 0.579 | 158.3 | 290023 |
| outcome-ungrouped | 0.732 | 0.864 | 0.921 | 251.7 | 204171 |
| outcome-shuffled | 0.815 | 0.832 | 0.789 | 215.7 | 164928 |
| outcome-local | 0.811 | 0.834 | 0.982 | 268.3 | 135153 |
| **outcome** | **0.811** | **0.836** | **1.000** | **273.3** | **132446** |
| outcome-strict | 0.811 | 0.836 | 1.000 | 273.3 | 132356 |
| outcome-nogate | 0.813 | 0.841 | 1.000 | 273.3 | 130897 |
| oracle | 0.693 | 0.833 | 1.000 | 273.3 | 214815 |

### 6000 pages (ample)

Every policy is identical: hit rate 0.878, answer-preserved 1.000,
value-preserved 1.000, prefill 85167 tok/answer, **0 evictions**. The working
set (3410 pages) fits, so there is nothing to credit.

### Credit quality

- AUC of learned chain credit vs value: 0.972 in-sample; 0.877 [0.876-0.882]
  for `outcome-local` scored against the independent judge it never saw;
  0.474 [0.385-0.514] for shuffled credits.
- Learning curve at 2000 pages, value-preserved per epoch (median):
  outcome 0.896, 1.000, 1.000, 1.000, 1.000; shuffled 0.909, 0.543, 0.518,
  0.518, 0.524; LRU 0.488, 0.470, 0.439, 0.476, 0.488.
- Gate coverage: 377/500 rows pass (all 120 independently judged rows, plus
  257 proxy rows; temporal-reasoning 113 and preference 10 are excluded by
  their 0.727/0.682 agreement).
- Gating is neutral here: outcome 0.979 vs outcome-nogate 0.978 at 2000,
  both 1.000 at 3000. Strict leave-one-out credit is also within noise
  (0.979).

## Prediction verdicts

1. **Supported.** At 2000 pages value-preserved is 0.979 vs 0.473 for LRU;
   at 3000 it is 1.000 vs 0.952. Hit rate is also higher (0.591 vs 0.361;
   0.811 vs 0.716), so the gain does not rely on the "same hit rate" clause.
2. **Supported, partially.** Shuffled credits collapse the gain (0.604 vs
   0.979 at 2000; 0.789 vs 1.000 at 3000), but shuffled still beats LRU at
   2000 (0.604 vs 0.473): grouped eviction plus the exploration bonus carries
   about 0.13 of the 0.51 gain, credit carries the other 0.38.
3. **Supported.** At 3000 pages outcome preserves 0.836 of all answers vs
   0.945 for LRU, yet 1.000 of correct ones: it spends capacity on correct
   chains and drops rejected ones. Credit AUC 0.972 in-sample, 0.877 held-out.
4. **Supported.** At 6000 pages there are zero evictions and all policies
   coincide.

The finding's central claim holds: at fixed capacity, crediting pages by
answer outcome beats LRU and beats pure hit-maximisation. LFU is the clearest
counter-example to hit-count credit: at 2000 pages it beats LRU on hit
rate (0.512 vs 0.361) yet loses on value-preserved (0.408 vs 0.473), and only
random ranks below it on value.

## Residual

- **Residency is a proxy for preservation.** A cache miss re-prefills the
  page; it does not necessarily change the answer. With no model run allowed,
  correctness is the saved judge label, not a re-decode under eviction.
- **Value labels are mixed.** 120 rows have the independent judge, 380 have
  the local proxy. The held-out `outcome-local` variant (credit sees only the
  proxy) keeps 0.950/0.982 value-preserved, so the result is not solely an
  artifact of the better labels, but it is weaker than 0.979/1.000.
- **Chain length is a confound.** Correct chains are shorter (5.7 vs 7.37
  pages on average). A length-only oracle reaches 0.817 at 2000 and 0.985 at
  3000. The credit-specific margin over it is +16 pp at 2000 and +1.5 pp at
  3000, so at 3000 most of the gain is explained by length, not outcome.
- **The trace repeats the same 500 rows** over five epochs. Real session
  traffic has new sessions, temporal drift and popularity skew; none of that
  is modeled. No tenant caps are modeled either.
- **Page criticality is uniform** because this saved run has no noise
  sessions; eviction of non-evidence sessions is untested.
- Constants (`alpha=0.4`, decay 0.85/epoch, exploration 0.05, gate 0.75) were
  fixed once, not tuned. The strict and no-gate ablations differ by less than
  the seed spread, so this replay cannot distinguish credit update shapes.

## Reproduce

```
TMPDIR=/data/agent-work/tmp python3 \
  research/testing/super-decode/outcome-eviction/replay.py \
  --out research/testing/super-decode/outcome-eviction/metrics.json \
  --csv research/testing/super-decode/outcome-eviction/metrics.csv
```
