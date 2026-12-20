# IIMT test - interval-indexed memory with taint

Finding: `research/findings/2026-12/super-memory/09-interval-indexed-memory-taint.md`
Branch: `research/supermem-iimt` (worktree `/data/agent-work/wt-test-supermem-iimt`)
Date: 2026-12-20. Python 3.14.10, 16 CPUs, CPU only, no models/GPU/servers.

## Verdict

**Synthetic multi-version: PASS** (+16.2 recall points and -56.8 outdated points, both
bootstrap CIs exclude 0). **Synthetic single-version: PASS** (exact tie).
**120 saved LME rows: PASS under latest-wins version reconstruction** (outdated rate
90% lower, CI excludes 0; recall -5 points, CI includes 0), **FAIL under
answer-coverage reconstruction** (recall -25 points). Single-version LME rows tie the
simple date filter exactly (prediction 3 not violated).

The mechanism (three-clock stabbing + taint intersection) is verified. On saved LME
rows the only measured gain is fewer outdated versions; no recall gain was measured,
and recall can regress when a later session does not actually update the fact.

## What was built

`iimt.py` - stdlib-only semantics prototype:

1. `IntervalTreap`: array-backed stabbing treap keyed by `(lo, seq)`, max-high
   augmentation, deterministic splitmix64 priorities; `stab(t)` and `range_stab(a,b)`.
   One index per clock: event, ingest, taint.
2. `MemoryRecord`: payload/entity/attribute/value, `event_iv`, `ingest_iv`,
   `taint_ivs`, aspect (`standing`/`ongoing`/`completed`), authority, principal,
   source, provenance parent.
3. `MemoryIndex`: `current(T)` = event stab ∩ ingest stab − taint stab, then
   adjudication; `history`, `duration` (clipped, `inf` never wins), `count_changes`
   (adjudication boundaries); `revoke(seq, at)` propagates `[at, inf)` down the
   provenance DAG, monotone and amortized.
4. `close_superseded()`: closes a version's ingest interval at the first
   outranking version (authority, ingest, seq); losers are kept, never deleted.

`test_iimt.py` - 18 tests: treap stab/range-stab vs brute force over 3 seeds,
treap invariants, determinism, taint intersection and monotone propagation,
adjudication order and reasons, three-clock intersection, aspects, duration
clipping, change counting, supersession, and random query equivalence to a naive
reference implementation.

## Results

### Synthetic versions (`results/synthetic.json`, seeds 7/11/23)

300 multi-version + 300 single-version facts per run, 1,378 records/run, retrieval
budget 3, one shared BM25 scorer across arms. `iimt` ranks versions alive at the
consumer time; `iimt1` returns only the adjudicated winner; `flat` ranks every record;
`date` filters event start <= consumer time.

| subset | arm | recall | resolved | outdated | stale@1 | tainted |
|---|---|---|---|---|---|---|
| multi | flat | 0.838 | 0.855 | 0.568 | 0.834 | 0.075 |
| multi | date | 0.838 | 0.855 | 0.568 | 0.834 | 0.075 |
| multi | iimt | **1.000** | 1.000 | **0.000** | 0.255 | 0.000 |
| multi | iimt1 | 0.645 | 1.000 | 0.000 | 0.355 | 0.000 |
| single | flat/date/iimt | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |

- multi, iimt - flat: Δrecall **+0.162**, 95% CI [+0.121, +0.203]; Δoutdated
  **-0.568**, CI [-0.595, -0.540]; outdated reduction **100%**.
- single, iimt - flat: Δrecall 0.000, CI [0.000, 0.000]; Δoutdated 0.000,
  CI [0.000, 0.000] - exact tie.
- Adjudication reasons (run 0): `authority` n=110, winner != latest-gold 93.6%;
  `sole` n=449, 0.0%. The authority-first winner is often not the latest version,
  which is why winner-only `iimt1` loses recall while alive-set `iimt` does not.

### 120 saved LME rows (`results/lme120.json`)

Rows: `research/lme_llm_judge/per_case_pass1.csv` joined to
`results_pass1.json`; sessions from
`/data/longmemeval/data/longmemeval_oracle.json` (all 120 qids matched). Budget 2.
Two version reconstructions, because LongMemEval has no explicit supersession field:

- **latest**: a knowledge-update row's later session is the updated version.
- **coverage**: only sessions whose answer-token coverage is >= half the best are
  versions, and the best-covered, latest one is current.

| mode | subset | arm | recall | outdated | stale@1 |
|---|---|---|---|---|---|
| latest | multi (n=20) | flat | 1.000 | 0.500 | 0.550 |
| latest | multi | date | 0.950 | 0.525 | 0.550 |
| latest | multi | iimt | 0.950 | **0.050** | 0.050 |
| latest | single (n=100) | flat | 1.000 | 0.000 | 0.000 |
| latest | single | date/iimt | 0.960 | 0.000 | 0.020 |
| coverage | multi (n=16) | flat | 1.000 | 0.500 | 0.562 |
| coverage | multi | iimt | 0.750 | 0.250 | 0.250 |

- latest, multi, iimt - flat: Δrecall -0.050, CI [-0.150, +0.000]; Δoutdated
  **-0.450**, CI [-0.500, -0.350]; reduction **90%** -> pass on the outdated branch.
- coverage, multi, iimt - flat: Δrecall **-0.250**, CI [-0.500, -0.062]; Δoutdated
  -0.250, CI [-0.438, +0.000] (includes 0) -> fail.
- single, iimt - date (prediction 3): Δrecall 0.000, Δoutdated 0.000 -> exact tie.
  Against `flat` the date/IIMT arms lose 4 points because 7/120 rows have sessions
  timestamped later the same day than `question_date`; `flat` ignores time.
- Simulated revocation overlay (saved rows carry no taint metadata): outdated
  versions revoked at the consumer time. latest multi: flat tainted 0.500 ->
  iimt **0.000**, flat outdated 0.500 -> iimt **0.000**; all 120: 0.083 -> 0.000.
- Adjudication reasons: latest `sole` n=118 (IIMT recall miss 4.2%), `none` n=2
  (miss 100%, the future-same-day rows). No `authority`/`currency` conflicts because
  LongMemEval has no authority field and the ingest clock closes older versions.

### Stabbing latency (`results/synthetic.json` latency, min of 3 passes)

| n | stab | linear scan | speedup | visits/query | hits/query |
|---|---|---|---|---|---|
| 20,000 | 10.3 us | 1,033.0 us | 100.5x | 24.0 | 5.11 |
| 100,000 | 24.6 us | 6,535.3 us | 265.6x | 27.5 | 5.12 |

Absolute times vary by several times between runs on this shared host (earlier
runs: 44.2 us / 6,265.5 us at 20k and 29.0 us / 10,914.6 us at 100k); visits/query
are stable at 24.0 / 27.5, and the linear-scan ratio is the robust number.

### Taint intersection

Unit tests: taint is an interval, not a deletion (record survives, query before the
revocation still returns it); propagation taints the whole descendant subtree; a
second revocation does zero work (monotone, amortized); an untainted re-derivation
re-admits the fact. Synthetic: tainted fraction 0.075 -> 0.000 on multi-version
queries. LME overlay: 0.500 -> 0.000.

## Pass criteria

Criterion: on the multi-version subset, +5 recall points (CI lower > 0) **or** -50%
outdated (CI upper < 0); on the single-version subset, a tie.

| corpus | multi-version | single-version | verdict |
|---|---|---|---|
| synthetic | recall +0.162 CI [+0.121,+0.203]; outdated -100% CI [-0.595,-0.540] | exact tie | PASS |
| LME, latest | recall -0.050 CI [-0.150,0.000]; outdated -90% CI [-0.500,-0.350] | tie vs date | PASS (outdated) |
| LME, coverage | recall -0.250 CI [-0.500,-0.062]; outdated -50% CI [-0.438,0.000] | tie vs date | FAIL |

## Residual

1. No recall gain on LME: IIMT never beats flat on recall. Its only LME gain is that it
   returns fewer superseded versions.
2. Under answer-coverage reconstruction IIMT loses recall (-25 points): the ingest
   clock treats a later session as a supersession even when that session does not
   discuss the fact (3 rows: `2698e78f_abs`, `031748ae_abs`, `6a1eabeb`).
3. Winner-only adjudication is risky: synthetic `iimt1` recall 0.645 vs 1.000 for the
   alive-set arm; authority-first picked a non-latest winner in 93.6% of authority
   conflicts. The finding's lexicographic order (authority before currency) is the
   weak point.
4. Strict consumer-time stabbing excludes 7/120 rows' same-day later sessions; flat
   wins those by ignoring time. Using end-of-day consumer time would remove this.
5. LME saved rows have no authority, taint or explicit supersession metadata, so the
   LME taint result uses a simulated revocation and per-reason error for
   authority/currency conflicts (prediction 4) is only measurable on synthetic data.
6. Latency numbers are noisy on the shared host; visits/query are stable.

## Commands and exits

```bash
cd /data/agent-work/wt-test-supermem-iimt/research/testing/super-memory/iimt
TMPDIR=/data/agent-work/tmp bash run_all.sh
#   unittest  exit=0   (18 tests, OK)
#   synthetic exit=0
#   lme       exit=0
# run_all exit=0
```

Individual reruns: `python3 -m unittest -v test_iimt`,
`python3 bench_synthetic.py --out results --latency`,
`python3 bench_lme.py --out results`.

The raw `results/*.log` transcripts are local: the repository root `.gitignore`
ignores `*.log`. The committed evidence is `results/synthetic.json`,
`results/lme120.json` and this report.
