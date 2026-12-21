# ASC-BV test - answer-space completion with band-batched verification

Candidate 14 of the super-memory third pass. Tested 20/12/2026 on
`test/supermem-ascbv` (worktree `/data/agent-work/wt-test-supermem-ascbv`,
branch from `master` f4de9d9e). CPU only, no model server, no GPU, no
LongMemEval training/lookup/scorer edits.

**Verdict: the enumeration branch does not pay off with the verifier that can
be run on this machine. Close it honestly.** The pairwise verifier proxy is
well above chance but far below the .5 top-1 bar, and injecting its scored
candidates into the saved multi-session pool lowers MS EM instead of raising
it. The random-score control never raises EM, so the selector is valid; the
problem is the verifier, not the injection harness.

## What is real, what is a proxy

- Real: the 500 saved LongMemEval oracle rows
  (`/data/agent-work/lme-semantic-results/sem-final.json`: question, saved
  prediction, gold, EM, per-type split, fused-answer pool) and the exact
  haystack session documents of each case
  (`/data/longmemeval/data/longmemeval_oracle.json`).
- Proxy: the pairwise verifier. A 3M-style pairwise render verifier cannot run
  here (no GPU, no model server). The test uses the cached
  `minishlab/potion-base-8M` static embedder on CPU, loaded with numpy only,
  as the semantic support matcher. This is a verifier proxy, not the 3M
  verifier.
- Not re-measured: row-packed decode cost. The `ceil(M/8)` sweep ratio is the
  mechanism's arithmetic, not a GPU measurement.

## Commands and exits

All commands run in `research/testing/super-memory/asc-bv/` with
`TMPDIR=/data/agent-work/tmp`.

```
python3 static_embed.py                                          # exit 0
python3 synth_count.py --tasks 400 --calib 100 --seed 0           # exit 0
python3 synth_count.py --tasks 400 --calib 100 --seed 1 --out synth_results_seed1.json  # exit 0
python3 synth_count.py --tasks 400 --calib 100 --seed 2 --out synth_results_seed2.json  # exit 0
python3 lme_inject.py --controls 200                              # exit 0
```

## 1. Synthetic count tasks (falsifiable evidence 2)

400 held-out tasks per seed, event logs generated independently of
LongMemEval, support sets with 70% recall, duplicated mentions, near-miss and
unrelated distractors, top-14 retrieval. Candidates are counts 0..12
(13 candidates, chance top-1 = .0769). The verifier sees question + support
sentences + candidate only.

| variant | top-1 (seed 0/1/2) | mean | MRR | pairwise |
|---|---|---|---|---|
| `emb` (pairwise support) | .352 / .360 / .330 | **.353** | .552 | **.844** |
| `emb_scaled` (calibrated count) | .370 / .323 / .343 | .345 | .552 | .843 |
| `lex` (lexical ablation) | .367 / .383 / .388 | **.383** | .567 | .850 |
| `prior` (evidence-blind) | .240 / .163 / .292 | .235 | .457 | .788 |
| `random` | .062 / .077 / .077 | .073 | .240 | .498 |
| `oracle` | 1.000 | 1.000 | 1.000 | 1.000 |

- The pairwise verifier beats chance (mean .353 vs .077, 4.6x) and the
  evidence-blind prior (.353 vs .235), and its pairwise accuracy is .844.
- It **fails the .5 top-1 bar** stated in finding 14. Calibrating the count
  scale does not close the gap (.345).
- The lexical ablation is not worse (.383), so the embedding semantics are
  not what carries the synthetic signal; the support-set cardinality is.

Band-batched verification (bands of 8, exact early exit because this verifier's
score is bounded by 0):

- mean candidate rows verified **8.01** of 13 (38% fewer), banded top-1 equals
  full top-1 on 400/400 tasks,
- sweeps `ceil(13/8)=2` vs 13 token-major = **6.5x** weight-traffic ratio
  (arithmetic from row packing, not measured).

## 2. Injection into the saved LME multi-session pool (evidence 3 and 4)

Baseline is the saved `sem-final` run, 133 multi-session rows:

- MS EM **.1128** over 133 rows (**.1240** over the 121 answerable, the
  harness convention used in the run summary),
- overall EM .2460 over 500 rows (.2617 over 470 answerable), per type:
  knowledge-update .4487, single-session-user .4714,
  single-session-assistant .2857, temporal-reasoning .1805, MS .1128,
  single-session-preference 0.0.

The finding's quoted MS baseline (.098) did not reproduce on these saved rows,
so every comparison below is within-run against .1128.

Verifier-only on the 56 addressable MS rows (numeric gold 0..12):

| | top-1 | pairwise |
|---|---|---|
| verifier (`sessions`, tau .35) | **.250** | **.696** |
| evidence-blind prior (mode 2) | .179 | - |
| chance (13 candidates) | .077 | .500 |

Injection (switch from the saved incumbent only on a verifier margin >= 2):

| | MS EM | overall EM | switches | wins | losses |
|---|---|---|---|---|---|
| baseline (keep incumbent) | **.1128** | **.2460** | 0 | 0 | 0 |
| verifier injection | .1053 | .2440 | 27 | 2 | 3 |
| delta | **-.0075** (-1 row) | -.0020 | | | |
| random-score control (200 permutations) | .0672 mean [p5 .0451, p95 .0977] | - | 38.9 mean | - | - |

- No other type changes: injection only touches multi-session rows.
- The verifier injection lowers MS EM. All 40 configurations in the sweep
  (2 signals x 5 taus x 4 margins) are below the .1128 baseline; best is
  .1053, worst .0451.
- Negative control passes: random scores raise EM in **0/200** runs
  (above the verifier injection in 5/200). The selector is not using
  something other than the candidate score.
- Oracle ceiling on the same 56 rows: MS EM .3008 (**+.1880**), so the pool
  has room; the verifier does not capture it.

## Why it fails

Distinct-session counts over the support set overcount (MAE ~2.5 against the
gold count) and have no sharp mode: top-1 .25, but pairwise .70 means the gold
is usually ranked above an individual alternative while some wrong candidate
still wins. A verifier whose top-1 is .25 cannot beat a saved selector whose
incumbent is already right on .16 of the addressable rows: the switch rule
trades 2 wins for 3 losses, and switches on non-addressable rows (rubric gold)
can only lose.

## Residual / limits

- The 3M pairwise render verifier is **untested**. Only a static-embedding
  proxy ran. A real model verifier could behave differently; this test cannot
  say.
- The tau/margin values are a sensitivity sweep, not a trained choice. The
  primary configuration (sessions, tau .35, margin 2) uses the signal with the
  better verifier-only top-1 on real rows (.25 vs .00 for `events` at the same
  tau) and a conservative margin; the full 40-configuration sweep is reported
  because that signal choice touched the same rows.
- The band-batch sweep ratio is analytic; no decode hardware was exercised.
- No LongMemEval files, product code, or scorers were modified. All code is in
  this directory on `test/supermem-ascbv`.
