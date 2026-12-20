# OCM test on saved LongMemEval rows

Date 2026-12-20. Branch `research/supermem-ocm`, worktree
`/data/agent-work/wt-test-supermem-ocm`. Candidate source:
`research/findings/2026-12/super-memory/README.md` section 3.6, `INDEX.md` row 7.

OCM (outcome-credited memory) weights a memory by its leave-one-out
contribution to a correct answer, normalised per query and confidence-gated,
instead of by access count or similarity. The candidate's own sketch calls it
an **offline learning method over saved rows**, so this test replays saved rows;
it does not change inference and does not train or score LongMemEval.

## Data

| artifact | path | rows |
|---|---|---|
| full-500 saved rows (EM .2617 / F1 .3497 / local judge .3574) | `/data/agent-work/lme-semantic-results/sem-final.json` | 500 |
| held-out split | `sem-held.json` | 85 |
| masked probe | `sem-masked.json` | 500 |
| shuffled probe | `sem-shuffled.json` | 500 |
| independent judge labels | `judge_labels.tsv` | 120 |

Each row carries the fused candidate list (`source`, `value`, `score`,
`verified`), the saved prediction, the gold answer, the local judge label and
the EM/F1 score. The 85 held-out rows are the stable `heldout(qid)` split; the
remaining 415 rows are the credit-training set.

## Why the engine was not re-answered

A leave-one-out re-answer needs the engine to answer, and on current main it
does not reproduce the saved answers. An 8-question probe
(`qa_bench.py --qid ... --workers 1 --judge local`, exit 0) returned **0/8
answered, 8/8 abstain**, against saved rows that answered several of them.
Re-running the saved organ directly gave the same abstention. Without a
reliable full answer, the counterfactual "answer without memory m" is not
measurable at the answer level on this checkout, so the support-set proxy the
candidate document explicitly allows is used instead.

## Method (prototype `ocm.py`)

Memory set of a row = its fused candidates. Support of a candidate =
fraction of the gold answer's content tokens covered by the candidate value
(`graded`; `binary` is the local judge's exact token-subsequence contract).
Value of a set `V(A) = max support in A`. Leave-one-out contribution:

    delta(m) = V(C) - V(C \ {m})

which is non-zero only when `m` is the unique best support of the row. Credit
is per-query normalised (`delta - mean delta`), then `w += eta * normalised`,
with decay 1.0 and cap 5.0, stored per memory id and per feature key (source
kind, score bucket, verified, value-length bucket, session-mapped, rank
bucket, question type). The gate credits a row only when the local judge and
the independent judge agree (or, without an independent label, when the local
judge and EM agree).

Rankings compared on held-out rows: engine similarity (candidate score),
access count, value length, verified flag, and OCM
`score * (1 + gamma * w)` (gamma 0.5 unless stated). Metrics: support of the
top-1, recall@3 of positive-support candidates, NDCG, per-row AUC of the
ranking. CIs are paired row bootstraps, 1000 rounds, seed 0.

## Commands and exit codes

```
git worktree add /data/agent-work/wt-test-supermem-ocm -b research/supermem-ocm master   # exit 0
python3 ocm_test.py                                                                      # exit 0 (7 gates)
python3 ocm.py --rows .../sem-final.json --held .../sem-held.json \
  --masked .../sem-masked.json --shuffled .../sem-shuffled.json \
  --judge-labels .../judge_labels.tsv --support graded --out results-graded.json          # exit 0
python3 ocm.py ... --support binary --out results-binary.json                             # exit 0
python3 ocm.py ... --support graded --gamma {0.1,1,2,4} --out results-graded-g*.json      # exit 0 each
python3 tool_system/qa_bench.py --qid <8 qids> --workers 1 --judge local ...              # exit 0, 0/8 answered
```

## Before/after

### Held-out split (85 rows, 64 with candidates)

| ranking | top-1 | recall@3 | NDCG | AUC |
|---|---|---|---|---|
| similarity (before) | 0.1095 | 0.3125 | 0.4174 | 0.6867 |
| access count | 0.1098 | 0.3177 | 0.4194 | 0.7006 |
| **OCM gated (after)** | **0.1173** | **0.3333** | **0.4292** | **0.7715** |

Paired OCM - similarity: top-1 **+0.0078** [0.0000, 0.0234], recall@3
**+0.0208** [0.0052, 0.0417], NDCG **+0.0118** [0.0029, 0.0246].

### Leave-one-type-out (all 371 rows with candidates; train without the type, test on it)

| ranking | top-1 | recall@3 | NDCG | AUC |
|---|---|---|---|---|
| similarity (before) | 0.1338 | 0.2938 | 0.3761 | 0.5973 |
| access count | 0.1326 | 0.2965 | 0.3770 | 0.6085 |
| value length | 0.1307 | 0.3190 | 0.3929 | 0.7512 |
| **OCM gated (after)** | **0.1347** | **0.3064** | **0.3792** | **0.6442** |
| OCM without rank feature | 0.1373 | 0.3082 | 0.3819 | 0.6746 |
| OCM without session/claim features | 0.1347 | 0.3064 | 0.3792 | 0.6436 |

Paired OCM - similarity: top-1 **+0.0009** [0.0000, 0.0027], recall@3
**+0.0126** [0.0054, 0.0207], NDCG **+0.0031** [0.0007, 0.0061].

Paired length - similarity, same rows: top-1 -0.0031 [-0.0144, 0.0057],
recall@3 **+0.0252** [0.0135, 0.0386], NDCG **+0.0168** [0.0058, 0.0281].

The OCM gain is real but about **5x smaller than a one-line length
heuristic** on NDCG and 2x smaller on recall@3, and its top-1 gain is 0.0009
(0.33 rows out of 371).

### Strict judge contract (`binary` support)

Held-out paired OCM - similarity: top-1 0.0 [0, 0], recall@3 +0.0052
[0, 0.0156], NDCG +0.0007 [0, 0.0020]. Leave-one-type-out: top-1 0.0, recall@3
+0.0018 [0, 0.0045], NDCG +0.0003 [-0.0009, 0.0016]. Under the judge's own
containment contract the gain is not distinguishable from zero.

### Gating and sensitivity

- Gated and ungated OCM are identical on every evaluation metric, although
  their weight masses differ (3.47 vs 4.24): the gate filters rows but not the
  ordering they produce.
- Gamma 0.1/0.5/1/2/4: NDCG gain +0.0033/+0.0031/+0.0031/+0.0025/+0.0026;
  top-1 +0.0009 for 0.1-2 and +0.0006 at 4. The size does not depend on gamma.

## Leakage

1. **Session feature is a gold detector.** Every session-mapped candidate is a
   gold session: 148/148 over the 500 rows, 30/30 on held-out, 151/151 on
   shuffled, 6/6 on masked. `session=1` and `kind=claim` are therefore perfect
   gold-evidence markers, not utility estimates. Removing them leaves the OCM
   metric unchanged, so they do not explain the gain, but the credit table
   itself is contaminated and must not be read as "these memories helped".
2. **Id-level credit does not transfer.** 927 memory-id weights were learned;
   only 28/255 held-out candidate ids (11.0%) were seen in training. A
   per-memory weight table has almost no shared vocabulary across LongMemEval
   questions, because each question owns its own haystack.
3. **Masked probe is degenerate.** Only 3 held-out masked rows have candidates;
   similarity and OCM top-1 are both 0.0. Masked credit mass is 0.037 for gated
   and ungated alike, so the gate is not shown to suppress spurious credit.
4. **Permutation control.** With gold answers rotated across rows, OCM does not
   beat similarity: top-1 -0.0031 [-0.0094, 0.0], NDCG -0.0029 [-0.0166,
   0.0055]. The gain is tied to the real gold, not to a generic feature effect.
5. **Shuffled probe.** Weights learned on baseline rows give the same +0.0078
   top-1 on shuffled rows as on held-out (n=64), so the effect is not order
   memorisation.

## Verdict

**Supported only as a weak reranking signal, not as an EM-improving method.**
OCM beats similarity and access count on support-ranking metrics (NDCG
+0.0031, recall@3 +0.0126 in leave-one-type-out; both CIs exclude zero), but
top-1 support rises by 0.0009 (0.33 rows), the effect disappears under the
strict judge contract, and a length-only heuristic is several times stronger.
The +1 to +4 EM prediction is untested here: no model was run, so no EM number
is claimed. The mechanism's distinctive part (per-memory counterfactual credit)
cannot transfer across questions: 11% id overlap.

## Residual

- Support is a proxy, not a re-answered counterfactual. It scores a candidate
  value against the gold answer; it does not run the engine without that
  memory. The 8-question replay failure above is why.
- The local judge is a labelled approximation (`local-conservative-v1`), and
  the graded support metric rewards longer values by construction - which is
  exactly the artifact the length baseline exposes.
- The fused candidate list is capped (max 6 fields); 129/500 rows have no
  candidates and are excluded from ranking metrics.
- No model server, GPU or training was used; no LongMemEval test rows were
  trained on and the scorer was not edited.
- Engine changes: none. OCM is offline; the branch contains the prototype,
  the gates and these results only.
