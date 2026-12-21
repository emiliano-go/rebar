# CAP/TSR on saved LME rows: measured test

Follow-up to `research/findings/2026-12/super-gap-lme-formation/` (INDEX, 02 CAP,
03 TSR). Worktree `/data/agent-work/wt-test-lme-captsr`, branch
`research/cap-tsr-lme`, base `2625118d`. Data:
`/data/longmemeval/data/longmemeval_oracle.json` (500 cases, evidence sessions),
sha256 `821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c`.
CPU only, no model server, no GPU, no LME test-time lookup, no scorer edit.
Commands, exits and environment are in [COMMANDS.md](COMMANDS.md).

Question: the typed multi-view pool reaches exact recall `.514`, but a
rule prior selects it at `r@25 .098`. Can a ranker that reads each candidate's
manufacture certificate (TSR) select it, and do typed programs with
certificates (CAP) add recall on multi-session/temporal cases?

## Verdict

- **The `.514` pool reproduces exactly** (`.514`, 1843.7 candidates/case). The
  rule-prior `r@25` is `.100` here vs `.098` in `frb_v3.json`: one case, from
  tie order (the base generator iterates a Python set of units, so its candidate
  order is not stable across processes).
- **TSR beats the rule prior at r@10/r@25; only the certificate-only model
  also beats it at top-1.** LOTO, strict labels, certificate-only features: `r@10 .190` (prior `.070`), `r@25 .268`
  (prior `.100`), `r@1 .066` (prior `.032`), MRR `.106` (prior `.048`).
  Heldout split: `.079 / .217 / .310`. TSR prediction 1 (`r@10 >= .25`) is
  **rejected**; the `.15` kill threshold is passed.
- **Mixing lexical features destroys top-1** (`r@1 .016` for the all-feature
  model while `r@10` stays `.124`): the certificate group is the useful one.
- **Under judge labels TSR does not reliably beat the prior**: best `r@10
  .356` (lexical-only) vs prior `.320`, `r@25 .444` vs `.368`, but `r@1 .136`
  vs `.202` and the all-feature model is below the prior at `r@10` (`.258`).
  The ranker is a strict-match selector, not a judge-EM selector.
- **TSR prediction 2 confirmed**: `authority` (+.046) and `op_demand` (+.044)
  are the top two permutation features. **Prediction 3 partial**: multi-session
  LOTO `r@10 .150` (exactly the threshold), user `.357`, temporal `.068` (below
  the prior's `.135`). **Prediction 4 rejected**: top-decile top-1 precision is
  `.000` at base rate `.536`.
- **CAP adds little on this generator**: exact recall `.514 -> .528`
  (+7 cases: temporal +6, multi-session +1) and judge recall `.634 -> .644`.
  The CAP-only values are `interval_extent_days` 4, `interval_extent_weeks` 2,
  `latest_diff_money` 1. On the CAP pool TSR `r@10` is `.134` vs `.124`
  (temporal `.098` vs `.068`, knowledge-update `.128` vs `.090`, multi-session
  `.143` vs `.150`). 905 new certified candidates over 500 cases cannot move
  selection.
- **CAP prediction 4 rejected**: removing certificate features costs 18%
  relative at `r@10` (`.124 -> .102`), not 30%; shuffling certificate columns
  *within case* leaves `r@10` nearly unchanged (`.132 -> .116` LOTO,
  `.197 -> .200` heldout). The certificate's marginal distribution helps; its
  per-candidate alignment is not what the ranker uses.
- **A pairwise RankNet variant is the better selector**: `r@1 .038` (all) /
  `.052` (certificate-only), `r@10 .118 / .130`, `r@25 .198 / .214`, and its
  shuffled-label control collapses to `.040` `r@10` - unlike the listwise
  model's `.138`, so part of the listwise gain is label-independent.

## 1. Pool: the `.514` pool and CAP's addition

`poolgen.py` is `frb.py` plus per-candidate provenance, a manufacture
certificate and CAP programs. The base views are unchanged; the base pool is
byte-for-byte the same generator. 500 cases, mean 1843.7 candidates.

| pool | n | mean cands | recall em | r@10 em | r@25 em | recall judge | r@25 judge |
|---|---|---|---|---|---|---|---|
| base | 500 | 1843.7 | 0.514 | 0.070 | 0.100 | 0.634 | 0.368 |
| cap | 500 | 1845.5 | 0.528 | 0.070 | 0.100 | 0.644 | 0.368 |

Per type (exact recall, em / judge):

| type | n | base em | cap em | base judge | cap judge |
|---|---|---|---|---|---|
| temporal-reasoning | 133 | 0.481 | **0.526** | 0.429 | 0.429 |
| multi-session | 133 | 0.564 | **0.571** | 0.602 | 0.609 |
| knowledge-update | 78 | 0.577 | 0.577 | 0.846 | 0.859 |
| single-session-user | 70 | 0.600 | 0.600 | 0.843 | 0.886 |
| single-session-assistant | 56 | 0.554 | 0.554 | 0.643 | 0.643 |
| single-session-preference | 30 | 0.000 | 0.000 | 0.633 | 0.633 |

The rule prior does not move at all: `r@10 .070`, `r@25 .100` for both pools,
because CAP's new values never enter its top 25.

## 2. TSR: typed selectability ranker

Features per candidate: rule prior, question-term overlap (raw and
length-normalized), length, expected-form match, operator/demand match,
operand authority, operand count, session spread, date spread, independent view
agreement, re-execution ok, residual obligations, view one-hots, aggregate flag,
unit match, recency. Linear scorer trained listwise (ListNet softmax per case,
Adam, 300 epochs, L2 1e-3), negatives half from the top of the rule prior and
half uniform, leave-one-type-out. `r@k` is over the **full** pool (921,831
candidates), not a subsample.

### 2.1 LOTO, base pool, strict labels

| variant | r@1 | r@5 | r@10 | r@25 | MRR |
|---|---|---|---|---|---|
| rule prior | 0.032 | 0.058 | 0.070 | 0.100 | 0.048 |
| TSR all | 0.016 | 0.066 | 0.124 | 0.216 | 0.050 |
| TSR no certificate | 0.020 | 0.058 | 0.102 | 0.188 | 0.046 |
| TSR lexical only | 0.018 | 0.076 | 0.134 | 0.244 | 0.054 |
| **TSR certificate only** | **0.066** | **0.134** | **0.190** | **0.268** | **0.106** |
| TSR no recompute | 0.012 | 0.088 | 0.150 | 0.212 | 0.052 |
| TSR no authority | 0.014 | 0.068 | 0.114 | 0.212 | 0.050 |
| TSR no agreement | 0.010 | 0.070 | 0.126 | 0.220 | 0.047 |
| TSR no op-demand | 0.008 | 0.056 | 0.112 | 0.208 | 0.043 |
| TSR shuffled labels | 0.012 | 0.078 | 0.138 | 0.208 | 0.045 |

Heldout (case-level 50/50 split, both directions): all `.031 / .123 / .213 /
.314`; certificate only `.079 / .157 / .217 / .310`; lexical only
`.023 / .114 / .175 / .279`; no certificate `.018 / .086 / .174 / .261`.

Judge labels (same pool, containment-judge target): prior `.202 / .296 / .320 /
.368`; TSR all `.020 / .066 / .258 / .376`; lexical only `.136 / .246 / .356 /
.444`; certificate only `.054 / .136 / .194 / .290`; shuffled `.110 / .188 /
.268 / .386`.

### 2.2 Certificate controls

| control | r@1 | r@10 | r@25 |
|---|---|---|---|
| base/em LOTO all | 0.018 | 0.132 | 0.218 |
| base/em LOTO certificate columns shuffled within case | 0.026 | 0.116 | 0.184 |
| base/em LOTO certificate only | 0.064 | 0.192 | 0.284 |
| base/em heldout all | 0.026 | 0.197 | 0.307 |
| base/em heldout certificate columns shuffled | 0.025 | 0.200 | 0.305 |

Re-running the same variant gives `r@10 .124` vs `.132` (negative-sampling RNG
order), so differences below ~.02 are not interpretable.

### 2.3 Per type (LOTO, all features, strict labels)

| type | n | base r@10 | base r@25 | cap r@10 | cap r@25 |
|---|---|---|---|---|---|
| multi-session | 133 | 0.150 | 0.323 | 0.143 | 0.308 |
| single-session-user | 70 | 0.357 | 0.400 | 0.343 | 0.414 |
| knowledge-update | 78 | 0.090 | 0.295 | 0.128 | 0.282 |
| temporal-reasoning | 133 | 0.068 | 0.083 | 0.098 | 0.128 |
| single-session-assistant | 56 | 0.018 | 0.054 | 0.018 | 0.036 |
| single-session-preference | 30 | 0.000 | 0.000 | 0.000 | 0.000 |

Certificate-only on the CAP pool: LOTO `r@1 .052 / r@10 .192 / r@25 .296`
(MRR `.097`), heldout `.076 / .227 / .316`.

### 2.4 Permutation importance and calibration (base/em)

r@10 drop when one feature column is shuffled: `authority` +.0460,
`op_demand` +.0440, `agreement` +.0280, `form_match` +.0220, `length` +.0200,
`prior` +.0180, `sess_spread` +.0140, `view_numeric` +.0140; negative:
`view_temporal` -.0280, `terms_norm` -.0140, `recency` -.0100.

Top-1 precision by top-score decile: decile 8 (n=23) `.087` at base rate `.609`;
decile 9 (n=75) `.000` at `.600`; decile 10 (n=56) `.000` at `.536`. The ranker
is not calibrated at the top.

### 2.5 Pairwise variant

RankNet logistic loss over positive/negative pairs, same features and folds:

| run | mask | r@1 | r@10 | r@25 | MRR |
|---|---|---|---|---|---|
| base/em | all | 0.038 | 0.118 | 0.198 | 0.064 |
| base/em | certificate only | 0.052 | 0.130 | 0.214 | 0.078 |
| base/em | shuffled labels | 0.000 | 0.040 | 0.092 | 0.014 |
| cap/em | all | 0.032 | 0.114 | 0.200 | 0.058 |
| cap/em | certificate only | 0.056 | 0.138 | 0.222 | 0.084 |
| cap/em | shuffled labels | 0.004 | 0.046 | 0.074 | 0.018 |

Heldout base/em: all `.041 / .088 / .144 / .234`; certificate only
`.057 / .102 / .137 / .230`.

## 3. CAP: typed programs, executor, certificates

Ledger atoms (`mention`, `number`, `state`) from the evidence turns; programs
enumerated from the question's typed demands (`count`, `sum`, `diff`, `latest`,
`order`, `list`, `interval`, `absence`); executor evaluates deterministically;
each value carries `{program_id, operand_ids, operator, value, unit,
reexecution_ok, residual}`. Program values join the pool only if their
canonical value is new.

| quantity | value |
|---|---|
| new certified candidates added | 905 over 500 cases |
| saved program candidates | 77 (all positives are saved) |
| of those, strict-positive / judge-positive | 9 / 21 |
| re-execution ok (saved program rows) | 1.000 |
| mean independent view agreement | 2.05 |
| residual obligations | mixed_authority 47, date_from_session 14, cross_session 11, no_support 5, mixed_unit 1 |
| CAP-only recall by type | temporal +6 cases, multi-session +1 |

The CAP-only hits come from `interval_extent_days` (4), `interval_extent_weeks`
(2) and `latest_diff_money` (1). Preference is still a total miss: no rubric
view exists in either pool.

## 4. The findings' predictions against measurement

| prediction | measured | verdict |
|---|---|---|
| TSR 1: LOTO `r@10 >= .25` | `.190` (cert only), `.124` (all) | rejected; `.15` kill threshold passed only by cert-only |
| TSR 2: op_demand and authority top-2 | +.044, +.046 | confirmed |
| TSR 3: multi-session transfer `r@10 >= .15` | `.150` | borderline (exactly at threshold) |
| TSR 4: top-decile precision >= 2x base | `.000` vs `.536` | rejected |
| CAP 1: CAP pool recall `>= .35` | `.528` pooled, CAP's own delta `+.014` | pooled number passes; CAP's contribution does not |
| CAP 4: removing certificates costs `>= 30%` relative r@10 | `-18%` (`.124 -> .102`); shuffle `-12%` (`.132 -> .116`) | rejected |

## 5. Residual

- Oracle retrieval: the LME oracle file contains only evidence sessions, so
  this measures formation and selection given the right sessions, not
  end-to-end LME.
- Labels are strict answer match and the repo's deterministic conservative
  judge, not the official LLM judge. On the 120 saved independent-judge rows
  the local judge agrees 85.8% with kappa .717, so judge-labelled numbers carry
  that error; strict-match numbers do not depend on the judge.
- The ranker is trained on LME-S rows in a research worktree. LOTO by question
  type and a case-level heldout split are reported; there is no model or
  scorer change and no test-time lookup. Per-type LOTO numbers have n=30-133.
- The ranker is linear with ~22 features over a pool of ~1.8k candidates/case;
  a nonlinear or pairwise reranker over a shortlist was only partly explored
  (2.5). Negative top-1 results are about this family of scorers.
- CAP's grammar is a small hand-built subset. The measured `+0.014` exact
  recall bounds this implementation, not the grammar idea; the certificate
  ablation (2.2) says the certificate's alignment is not being used.
- `r@k` is exact over the full pool; saved rows (`rows_*.jsonl.gz`, 32k rows
  each) keep all positives plus 50 sampled negatives per case, so view/op
  positive counts are exact but rates over negatives would not be.
- Preference (30 cases) is unmeasured: neither pool recalls any preference
  gold, and there is no rubric view.
