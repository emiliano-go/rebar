# CEA (certified evidence admission) - offline test results

Candidate 08, `research/findings/2026-12/super-memory/08-certified-evidence-admission.md`.
Branch `test/supermem-cea`, worktree `/data/agent-work/wt-test-supermem-cea`.
CPU only, stdlib Python, no model server, no GPU.

**Verdict.** CEA accepts 6/120 rows (coverage 5.0%) at precision 1.0. The
pre-registered `+10 pts at coverage >= 25%` criterion is **not met by CEA**:
coverage never reaches 25% under the certificate (max 17.5% over the
threshold x judge grid, and at that point precision is 38.1%, i.e. -11.1 pts).
The judge level alone does meet it (36.7% coverage, +48.6 pts, bootstrap CI
[+39.4, +57.5]); the pool/admission/support conjunction is what removes the
coverage. Prediction 1 (most failures at S) is falsified: P is the first
failure on 69/120 rows, S on 10. Prediction 4 (pool-only audit frame
undercovers) is supported.

## Commands and exits

```
git worktree add /data/agent-work/wt-test-supermem-cea -b test/supermem-cea master   # exit 0
cd /data/agent-work/wt-test-supermem-cea
export TMPDIR=/data/agent-work/tmp
python3 research/testing/super-memory/cea/cea_test.py                                # exit 0, 8.2 s
sha256sum research/testing/super-memory/cea/results.json                            # exit 0
# 09462e2a35800080ece769eb7aad412c57279be89868521b015236af941b4102 (identical on rerun)
```

Outputs: `cea_test.py`, `results.json`, `per_row_120.csv`, `per_row_500.csv`, this report.

## Data

- `research/lme_llm_judge/qa_bench_main_full_local.json`: 500 saved rows (question,
  gold, pred, status, evidence chunks, session ids/dates, local judge label, EM/F1).
- `research/lme_llm_judge/per_case_pass1.csv`: the 120-row independent-judge sample
  (subset of the 500) with `indep_label`, `local_label`, rubric columns.
- Baseline on the 120: independent judge 59/120 = **0.4917**; EM 30/120 = **0.25**.
- Saved rows expose `n_sessions == len(answer_session_ids)` for all 500 rows, so the
  known gold universe is the haystack; P audits that universe.

## Certificate as implemented

Thresholds were fixed before the run: audit fraction q=0.25, 400 audit draws,
5-95 percentile interval, `tau_P=0.5`, coverage target 0.25, min delta 0.10,
5000 bootstrap draws, seed 20261220.

- **P (pool).** Pool = sessions in evidence chunks + `claim:Session` candidates +
  `result.source`. Audit = uniform sample of the haystack. Pool-only recall is the
  Chapman capture-recapture estimate `N_hat=(|R|+1)(k+1)/(m+1)-1`, `recall_hat=|R_gold|/N_hat`;
  the interval is the percentile spread over audit draws; determinant `a*d-b*c`
  records the bias sign. Certified iff interval low >= 0.5.
- **A (admission).** Axes: principal (user turn, or assistant turn for
  single-session-assistant), purpose (question class needs a matching record:
  preference cue, date/duration, update cue, absence), intent (expected answer shape
  is present in evidence), consumer time (all evidence session dates <= question date).
  Authority = principal role; currency = no future record. Unknown counts as failure.
- **S (support).** Question split into demands on `and`/`or`/`;`/sentences; a demand is
  supported when >=50% of its expanded content tokens occur in evidence (or its number
  does). Explicit gap = abstain status + abstention cue in the answer. Closure under
  AND/OR; empty frontier required.
- **J (judge).** T0 = exact/normalized match or EM; T1 = local judge yes; T2 = rubric
  pass with coverage >= 0.5 (500-row fallback: F1 >= 0.5 and contains_gold);
  T3 = otherwise. Certified at T0-T2.
- **Decision.** First failing level in P -> A -> S -> J order; accept only if none fail.

## Primary result (120 independent rows)

| metric | value |
|---|---|
| accepted | 6 / 120 |
| coverage | **0.05** |
| accepted precision (independent judge) | **1.0** (6/6) |
| baseline independent accuracy | 0.4917 |
| delta | **+0.5083** |
| accepted EM precision / EM baseline / delta | 0.8333 / 0.25 / +0.5833 |
| first-failure counts | P 69, A 28, S 10, J 7, accept 6 |

Bootstrap (5000 draws): **0 resamples reach coverage >= 25%**, so the conditional
delta CI at the target coverage is empty. Unconditional: coverage CI [0.0167, 0.0917],
delta CI [+0.4167, +0.60], 100% of draws positive.

### Which level removed the gold (120 rows)

| first failure | rows | independent-gold rows | share gold |
|---|---|---|---|
| P | 69 | 25 | 0.362 |
| A | 28 | **21** | **0.750** |
| S | 10 | 5 | 0.500 |
| J | 7 | 2 | 0.286 |

A is anti-calibrated: it removes 21 correct rows and 7 wrong ones. The A coverage
ledger on 120 (rows / independent-gold rows): purpose excluded 23/14, principal
excluded 6/4, intent excluded 2/1, consumer time excluded 0/0; the 53 rows with no
evidence are unknown on every axis (24 gold). Consumer time is vacuous on this
sample - no future-dated evidence exists, so the currency check never fires.

### Ablations (120 rows, precision against independent judge)

| gates kept | coverage | precision | delta |
|---|---|---|---|
| P | 0.425 | 0.6667 | +0.175 |
| A | 0.30 | 0.4444 | -0.0472 |
| S | 0.2833 | 0.4412 | -0.0505 |
| J | 0.3667 | 0.9773 | **+0.4856** |
| P+A | 0.1917 | 0.5652 | +0.0736 |
| P+A+S | 0.1083 | 0.6154 | +0.1237 |
| P+A+S+J (CEA) | 0.05 | 1.0 | +0.5083 |
| P+S+J | 0.0833 | 1.0 | +0.5083 |
| P+A+J | 0.0833 | 1.0 | +0.5083 |
| A+S+J | 0.05 | 1.0 | +0.5083 |

Bootstrap at coverage >= 25%: J-only delta CI **[+0.3944, +0.575]** (4987/5000
resamples kept, excludes zero); P-only **[+0.0737, +0.2826]** (4999/5000 kept,
lower bound below +10 pts); full CEA not estimable (0 kept).

### Threshold x judge grid (in-sample sensitivity)

`tau_P` in {0.1, 0.2, 0.25, 1/3, 0.4, 0.5, 0.6, 0.75} x J gate in {T0, T0T1, T0T1T2, any}.
Maximum coverage = **0.175** (tau <= 1/3, J any; 21 accepted, precision 0.381,
delta -0.1107). **No grid point meets both coverage >= 25% and delta >= +10 pts.**
The flat 5% sweep across `tau_P` is because A caps the pool-passing set: even P+A
alone is only 19.2% coverage at `tau_P=0.5`.

### J false-accept bound (120 rows)

T0 30 calls / 0 false accepts; T1 14 / 1; T2 0; T3 76. Accepted 44, false accepts 1,
rate 0.0227, exact 95% upper **0.1202**.

### P interval audit (prediction 4)

| set | frame | interval coverage | partial-recall coverage | certified | mean true / hat recall |
|---|---|---|---|---|---|
| 120 | known gold universe | 0.975 | 0.9565 (n=69) | 51 | 0.5167 / 0.5611 |
| 120 | pool itself | 0.8083 | **0.6667** (n=69) | 74 | 0.5167 / 0.6167 |
| 500 | known gold universe | 0.986 | 0.9809 (n=367) | 133 | 0.3976 / 0.4472 |
| 500 | pool itself | 0.72 | **0.6185** (n=367) | 273 | 0.3976 / 0.546 |

When the determinant is positive the estimate is optimistic in 100% of cases
(12/12 rows at 120 on the universe frame; 23/23 on the pool frame).

## Full-500 secondary

27 accepted, coverage 0.054. First failures: P 367, A 59, S 29, J 18, accept 27.
Target saved local judge label (circular for J): precision 1.0 vs baseline 0.298,
delta +0.702. Target EM: precision 0.8148 vs baseline 0.224, delta +0.5908.
Gold removed by first failure, judge target: P 79/367, A 32/59, S 11/29, J 0/18.

## Prediction verdicts

1. *Most certificate failures at S* - **falsified**. First failures: P 69 (57.5%),
   A 28, S 10 (8.3%), J 7. Any-level failure counts are S 86, A 84, J 76, P 69, but
   those are not independent of earlier failures. Per the finding's own routing, P
   dominating says the first-pass pool/manufacture priority is right and CEA adds less.
2. *Accepted precision >= all-rows + 10 pts at coverage >= 25%* - **not met**:
   coverage 5%, and no configuration tested reaches 25% coverage while keeping the
   lift. J alone meets it.
3. *Per-level binding predicts per-type error profile* - **weak/untested**: only 10 S
   binds. The one type with accepts, single-session-user, has S bind 1 and 5 accepts;
   knowledge-update, multi-session and temporal-reasoning have 0 accepts, dominated by
   P (18/20, 19/20, 17/20).
4. *Pool-only audit frame does not cover true recall* - **supported**: 66.7% vs 95.7%
   coverage on partial-recall rows (120) and 61.9% vs 98.1% (500), with the
   capture-recapture sign always optimistic when positive.

## Residual

- A's axes are proxies: the saved rows have no principal/authority annotation, so
  principal, purpose, intent and currency are deterministic metadata checks. A's
  anti-calibration may be an artifact of these proxies rather than of admission.
- S is lexical (no model allowed), so paraphrase support is missed; 50% of S binds
  were gold.
- J's T1 uses the local judge label; T2 rubric exists for only 20/120 rows; the
  false-accept bound is global, not per-row.
- The 500-row judge-target precision reuses the same local judge J consumes; the EM
  target is the non-circular number there.
- P audits the known gold universe; in deployment the frame is unknown and `d` is not
  observable, which is exactly the failure mode prediction 4 measures.
- 7/120 rows are abstentions; the independent judge scores them 0/7 correct, so the
  0.4917 baseline includes them.
