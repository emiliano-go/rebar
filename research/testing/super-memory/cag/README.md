# CAG on real Rebar LME rows - test report

**Verdict: CAG's hard admission gate does not pay on the saved LongMemEval
oracle slice.** The gate is nearly inert (895/948 supports admitted), its
admission precision equals the base rate (.9006 vs .9008), its two
non-vacuous axes reject mostly gold evidence, and every commit-time policy
loses EM/judge except the labelled oracle-pop upper bound (+.0064 EM /
+.0041 F1 / +0 judge). The coverage ledger is the part that works: it
reports exactly what was excluded and why, and it distinguishes exclusion
from non-retrieval.

The measurement instrument is exact: the replay reproduces the saved
full-500 run's EM, F1 and local-judge labels on **500/500 rows**
(`verify_saved.py`, exit 0). The reference run is
`/data/agent-work/lme-semantic-results/sem-final.json`: EM .2617, F1 .3497,
local judge .3574 on 470 answerable rows.

## What was built

- [`cag_gate.py`](cag_gate.py) - the CAG mechanism: query contract
  `{principal, purpose, intent, consumer_time}`, record eligibility
  `{principal, scope, sensitivity, valid_time, authority, provenance}`,
  hard-axis order followed by ranking, a commit check (support + answer
  shape + answer currency), and a coverage ledger.
- [`replay_cag.py`](replay_cag.py) - opens each case's real organ archive,
  runs the real Rust retrieval (`rebar-organ search`) with the question,
  collapses ranked sections to sessions, evaluates the gate **before reading
  any label**, then scores against the oracle's `has_answer` markers and
  replays answer policies with the harness's own `em_f1`/`gold_refs` and
  local judge.
- [`cag_gate_test.py`](cag_gate_test.py) - 12 tests: gate order, currency
  precision, authority presence, commit shape/currency, ledger, no leakage.
- [`results.json`](results.json) (all runs, per-row decisions and ledgers),
  [`RESULTS.md`](RESULTS.md) (generated tables),
  [`verify_saved.py`](verify_saved.py) (instrument check).

No answer lookup, no LME test training, no scorer edits. The only engine
call is read-only `search`; no engine source was changed.

## Base run (full 500, `sem-final.json`)

Before = saved row labels, exactly reproduced.

| metric | before | abstain on commit reject | oracle pop (bound) |
|---|---|---|---|
| EM | .2617 | .2574 ( - .0043) | .2681 (+ .0064) |
| F1 | .3497 | .3432 ( - .0065) | .3538 (+ .0041) |
| local judge | .3574 | .3468 ( - .0106) | .3574 (0) |
| answered | 384 | 376 | 381 |

Support admission over all 948 haystack sessions:

- 854 gold (90.08% base rate), 94 non-gold.
- Admitted 895: 806 gold, 89 non-gold. **Admission precision .9006**
  (base .9008), gold recall .9438, row coverage .9920, gold coverage .9916.
- Per axis, rejected supports (gold / non-gold):
  - `principal`, `scope`, `sensitivity`, `valid_time`, `provenance`: **0**.
    Every session precedes the question date, there is one principal, no
    secret shape matched, and provenance is complete. Four of CAG's axes
    are vacuous on this slice.
  - `authority`: 4 rejected, **4 gold**, 0 non-gold.
  - `currency`: 49 rejected, **44 gold**, 5 non-gold (rejection precision
    .102; the base non-gold rate is .099, so this is chance).
- Committed support was parseable on 246/500 rows (the answer path reports
  no single session for 254). Of the 9 committed supports rejected: 2 rows
  were EM-correct, 5 judge-yes, 7 wrong. Abstaining therefore removes more
  correct answers than wrong ones.
- Commit-currency alone flagged 3 answers: 1 EM-correct, 1 judge-yes, 2
  wrong. The `currency_abstain` policy gives .2596 EM / .3462 F1 / .3553
  judge.

## Hard pre-filter vs post-rank

`prefilter` (gate all supports, then rank survivors) and `postrank` (rank,
then pop to the first admissible) chose the same session on **500/500 rows**
at unlimited budget and at k=3; held-out 85/85. With 1-3 sessions per case
and 90% admissibility there is nothing for the gate order to change. The
unit test `test_prefilter_recovers_support_postrank_budget_drops` shows the
mechanism where a stale top-ranked session would crowd out an admissible one
at k=1, but the saved rows do not contain that situation.

## Held-out, masked, shuffled

- **Held-out (85 rows, `sem-final-held.json`):** before .2289 EM / .3523 F1
  / .3855 judge. Abstain-on-commit .2169 / .3383 / .3614 (-.0120 / -.0140 /
  -.0241); oracle pop .2410 / .3624 / .3855 (+.0121 / +.0101 / 0). Supports
  151, 142 gold (94.0%), admitted 139, precision .9424, recall .9225.
- **Masked (500 rows, evidence sessions removed):** before EM 0 / judge 0.
  Only 54 supports remain, **0 gold**, and the gate admits all 54 - it
  cannot detect that the needed evidence is absent. No leakage: 0 masked
  rows are answered correctly. `abstain_on_empty` raises the abstention
  judge to .7 only because 459 rows have an empty support pool (438
  answerable + 21 of the 30 abstention rows) and an explicit refusal is
  credited; it is not the gate recognizing masking.
- **Shuffled (500 rows):** before .2574 / .3482 / .3553; every one of the
  948 gate decisions agrees with the baseline (agreement 1.0). The gate reads
  record fields, not arrival order.

## Independent judge sample (120 rows)

The local judge agrees with the 120 independent labels on 89.17%
(107/120; independent yes 64, local yes 55), consistent with the recorded
kappa .74 on the full set. Of the committed supports the gate rejected
inside this sample (5), 2 were independent-judge **yes** and 3 **no**: a net
+1 wrong removed but 2 correct answers lost, so the utility depends on the
wrong-answer penalty.

## Commands and exit codes

```
git worktree add /data/agent-work/wt-test-supermem-cag -b research/supermem-cag
cd /data/agent-work/wt-test-supermem-cag/organ-rs && cargo build --release
#   Finished release profile, exit 0

cd research/testing/super-memory/cag
python3 -m pytest cag_gate_test.py -q
#   12 passed, exit 0
python3 replay_cag.py --runs base,heldout,masked,shuffled --workers 6
#   done base/heldout/masked/shuffled, exit 0 (about 82 s cold, 26 s warm)
python3 verify_saved.py
#   rows 500  mismatches {'em': 0, 'f1': 0, 'judge': 0}, exit 0
```

The retrieval cache is outside the repo (`/data/agent-work/cag-cache`); no
result depends on it (delete it and rerun).

## Leakage audit

- The decision path never reads `answer`, `answer_session_ids`,
  `has_answer`, `em`, `correct`, `judge_label` or the `_abs` suffix. Gold is
  consumed only in `ledger_record` and in the explicitly labelled
  `oracle_pop` bound.
- `test_no_gold_leakage_in_decisions` flips the gold labels and asserts the
  gate decisions, excluded set and support set are unchanged.
- The masked variant is the empirical probe: no masked case is answered
  correctly, so the saved rows carry no evidence leakage for CAG to exploit.
- The support pool comes from the real archive search; the gold label for
  scoring comes from turn markers, not from `answer_session_ids` (which the
  harness documents as imprecise in the oracle slice).

## Residual

- **Oracle slice only.** The saved rows are the oracle haystack (1-3
  sessions, 90% evidence). CAG is aimed at distractor-heavy memory, so this
  test bounds its value from above: with 90% gold supports, even perfect
  rejection gains at most 10 points of admission precision. The full LME
  haystack is not present on this machine.
- **Answer-path replay, not a rerun.** EM/F1/judge after are exact for the
  abstain policies (kept answers are unchanged, rejects become a refusal)
  and an upper bound for pop. An exact pop needs an engine rerun with the
  gate wired into the answer path.
- **Committed support is missing for 254/500 rows** (empty or null
  `result.source`); the commit check is only evaluated where the saved
  answer names a session.
- **Rule-based axes.** Intent/aspect, authority and supersession are
  lexical rules, not a learned classifier; a better eligibility estimator
  could change the precision, but the base-rate ceiling above still holds.
- **Local judge.** It is an approximation (agreement .89 with the 120
  independent labels), not the official GPT-4 judge.
- **No coverage-ledger benefit in EM.** The ledger is diagnostic; the
  benchmark does not reward saying what was excluded.
