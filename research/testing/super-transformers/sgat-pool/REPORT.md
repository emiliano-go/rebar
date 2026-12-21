# SGAT-Pool on the Rebar 3.08M shipped arm - measured

Candidate 03 from `research/findings/2026-12/super-transformers/INDEX.md`:
"replace the 4-expert SwiGLU pool with many single-neuron linear experts,
product top-k, routed by a low-dim entropy/byte-class signal; recover the
pool's 790k params: PPL -2-5% at equal params, routing entropy up."

Worktree `/data/agent-work/wt-test-supertrans-sgat`, branch
`test/supertrans-sgat-pool`. CPU only, one thread, no model servers.
Arm: `models/rebar-intent-v3d.pt`, 3,079,826 params, pool 790,528.
Torch 2.15.0+cpu, Python 3.14.10.

**Verdict in one line: the many-small-expert pool at equal parameters does
*not* recover the shipped pool's function as well as an equal-parameter
SwiGLU control (cosine 0.665 vs 0.842), and its routing does not spread out -
under 1.2% of its 3,025 neurons are ever selected at k=8 (vs 4/4 experts for
the control). More
active neurons (k=32, k=128) close part of the gap (cosine 0.765, 0.797) and
spread usage (up to 21% of neurons), but the claimed PPL gain cannot be
confirmed on this arm without end-to-end retraining, which is not feasible
CPU-only here.**

## Setup

- The method document `methods/03-sgat-pool.md` referenced by the task does
  not exist in any checkout on this host (the committed findings directory
  holds only `INDEX.md`; verified with `git show --stat d9e0da0b` and a
  filesystem search). The candidate was reconstructed from the INDEX row and
  the sgatlin paper (arXiv 2606.07414, full text in
  `research/prototypes/super-transformers/data/text/`).
- Corpus (`make_corpus.py`): val = the 188 frozen paraphrase-battery intent
  items plus their gold targets (17,330 bytes, held out); train = 600 clean
  and messy canonical turns built with `intent_data.CANONICALS`/`messy` plus
  278k chars of repository prose. The repository's intent generator itself
  could not run here: its doorman scratch root was outside the served roots,
  the worktree lacked the Rust fastpath library, and three canonical targets
  failed verification - all environment, not model, failures.
- One thread: the host runs sibling agents' jobs, and OpenMP spinning made
  an 8-thread forward 45x slower than a 1-thread forward (measured 19.7s vs
  0.44s for one B=2 T=128 pass).

## 1. Baseline on the shipped arm (`probe_baseline.py`, 8x128 val bytes)

Next-byte CE 6.5970 nats (9.52 bits/byte).

Routing (top-2 selection share | mean gate mass | router entropy, nats of ln4=1.3863):

| layer | selection share e0..e3 | gate mass e0..e3 | H | H(top-2) |
|---|---|---|---|---|
| L0 | .496 .164 .179 .162 | .723 .078 .105 .093 | 1.1191 | .5564 |
| L1 | .011 .168 .367 .455 | .008 .148 .315 .529 | 1.2626 | .6521 |
| L2 | .108 .427 .095 .369 | .086 .500 .070 .344 | 1.1710 | .6183 |
| L3 | .026 .483 .066 .425 | .010 .539 .030 .422 | 1.0225 | .5474 |
| L4 | .020 .276 .352 .353 | .015 .265 .282 .439 | 1.0993 | .5984 |
| L5 | .024 .336 .358 .281 | .020 .257 .428 .296 | 1.0906 | .5940 |
| L6 | .020 .378 .486 .116 | .010 .242 .682 .066 | 0.9891 | .5383 |
| L7 | .464 .002 .499 .035 | .408 .001 .569 .022 | 0.8296 | .5842 |

Expert-off next-byte KL (nats), each expert alone at each layer:

| layer | e0 | e1 | e2 | e3 | whole pool off |
|---|---|---|---|---|---|
| L0 | .006765 | .000153 | .000195 | .000095 | .007321 |
| L1 | .000157 | .000525 | .000230 | .002150 | .003510 |
| L2 | .001243 | .001824 | .000071 | .002537 | .007713 |
| L3 | .000263 | .006935 | .000011 | .019345 | .026902 |
| L4 | .000010 | .001992 | .000635 | .030700 | .032612 |
| L5 | .000009 | .002453 | .005349 | .017255 | .026011 |
| L6 | .000006 | .002002 | .015737 | .001688 | .021259 |
| L7 | .003454 | .000000 | .006286 | .000362 | .010198 |

Pool output vs the residual it is added to: pool norm 0.13-0.53 against
residual norm 8.1-21.9, cosine -0.31 to +0.13. Time share of one forward
(`time_share.py`, B=4 T=128, medians of 7): 0.1129s live vs 0.0384s with the
pool zeroed, i.e. **66.0% of the CPU forward is the pool** (the host was
loaded; the ratio is the usable number).

Pool-off controls (`pool_off_control.py`, 32x128 val bytes):

| configuration | CE (nats) |
|---|---|
| shipped arm | 6.6376 |
| whole pool off, all layers | **4.8669** |
| layer off: L0 / L1 / L2 / L3 | 6.6314 / 6.5522 / 6.4576 / 6.1753 |
| layer off: L4 / L5 / L6 / L7 | 6.0514 / 6.2425 / 6.4752 / 6.5354 |
| untrained SGAT pool (790,450 params) | 4.8636 |

The shipped pool is net-harmful on this held-out corpus: removing it lowers
CE by 1.77 nats. This matters for reading every CE number below - a weaker
pool scores *better*, so CE is not a quality metric here.

## 2. Equal-parameter prototype (`sgat_experiment.py`)

Protocol: capture the shipped pool's input/output at all 8 blocks over 64
chunks of real intent bytes, train a replacement pool to match it (per-layer
relative MSE, 2,000 Adam steps, batch 256), then swap it back into the frozen
arm and measure held-out fit (32 chunks), next-byte KL/CE against the shipped
arm, routing usage and ablation KL. The backbone is never trained.

Parameter budgets (shipped pool = 790,528):

| variant | neurons | groups x m | active k | experts | router | total |
|---|---|---|---|---|---|---|
| swiglu4 (control) | 4 experts x h512 | - | 2 | 786,432 | 4,096 | 790,528 |
| sgat_entropy | 3,025 | 2 x 55 | 8 | 774,400 | 16,050 | 790,450 |
| sgat_hidden | 2,916 | 2 x 54 | 8 | 746,496 | 39,348 | 785,844 |
| sgat_flat | 2,996 | 1 x 2996 | 8 | 766,976 | 23,540 | 790,516 |

Held-out pool fit and next-byte agreement with the shipped arm:

| variant | rel MSE | cosine | KL (nats) | top-1 agree | CE |
|---|---|---|---|---|---|
| swiglu4 | 0.1791 | **0.8419** | **0.0471** | **0.9304** | 6.3115 |
| sgat_entropy | 0.3208 | 0.6651 | 0.1236 | 0.8833 | 5.9393 |
| sgat_hidden | 0.2542 | 0.7000 | 0.1161 | 0.8955 | 5.9659 |
| sgat_flat | 0.3604 | 0.5725 | 0.1340 | 0.8845 | 5.7403 |

Top-k sweep for the entropy router (same parameters, only the number of active
neurons changes; time 12.7s / 20.2s / 80.1s for 2,000 steps):

| k | rel MSE | cosine | used neurons L0/L3/L7 (of 3,025) | max usage share L0/L3/L7 |
|---|---|---|---|---|
| 8 | 0.3208 | 0.6651 | 22 / 35 / 28 | .125 / .120 / .113 |
| 32 | 0.2356 | 0.7651 | 106 / 125 / 169 | .031 / .023 / .026 |
| 128 | 0.2219 | 0.7975 | 409 / 636 / 541 | .008 / .007 / .007 |

Routing collapse, k=8 variants (selection share of the most-used neuron and
number of distinct neurons used over 4,096 held-out tokens):

| variant | used L0/L3/L7 | max share L0/L3/L7 | weight entropy L0/L3/L7 (max) |
|---|---|---|---|
| shipped 4-expert | 4 / 4 / 4 | .497 / .483 / .499 | 1.119 / 1.023 / 0.830 (1.386) |
| swiglu4 distilled | 4 / 4 / 4 | .447 / .395 / .499 | 0.637 / 0.648 / 0.562 (0.693) |
| sgat_entropy | 22 / 35 / 28 | .125 / .120 / .113 | 2.016 / 2.075 / 1.927 (2.079) |
| sgat_hidden | 75 / 131 / 88 | .094 / .089 / .070 | 2.029 / 2.064 / 2.038 (2.079) |
| sgat_flat | 13 / 20 / 24 | .125 / .125 / .125 | 1.903 / 2.056 / 1.792 (2.079) |

Ablation KL after the swap (nats): for the distilled SGAT pools, removing the
most-used 1% of neurons is the same as removing the pool (only ~30 neurons
are ever used), e.g. sgat_entropy L3 pool-off .1487 / top-1%-off .1486, L7
.1364 / .1364. At k=128 they separate: L3 .1309 / .0942. The control's four
experts are all load-bearing: L3 e0..e3 .0519 .0509 .0692 .0467, pool-off
.0834.

## 3. What the numbers say

1. **Routing collapse is not fixed by many small experts.** At the shipped
   pool's operating point the 4-expert router concentrates on 1-2 experts per
   layer; the SGAT pool concentrates on 22-35 of 3,025 neurons (k=8). Only
   raising k spreads usage (21% of neurons at k=128). The low-dim
   entropy/byte-class router is the most collapsed (22-35 used); the
   equal-parameter hidden-state router uses 75-131.
2. **Functional recovery is below the equal-parameter control.** The 4-expert
   SwiGLU control, reinitialised and distilled identically, reaches cosine
   0.842 / KL 0.047; the best SGAT variant at k=8 reaches 0.665 / 0.124.
   Even at k=128 SGAT reaches 0.797 / 0.094 and uses 4.2% of its neurons.
3. **The entropy router does not beat the hidden router at equal total
   parameters** (cosine 0.665 vs 0.700 with 0.6% fewer parameters for the
   hidden variant), and the flat top-k fits worse than the product top-k at
   k=8 (cosine 0.573 vs 0.665), so the product key does help over a flat
   key at equal parameters.
4. **The claimed PPL -2-5% is untested, not disproven.** On this arm the
   shipped pool is net-harmful (pool-off CE 4.87 vs 6.64), so post-swap CE
   rewards suppression rather than quality - SGAT's lower CE (5.94 vs 6.31)
   comes with a smaller output norm (0.69-0.88 of the teacher's vs 0.87-1.00
   for the control). A real PPL comparison needs end-to-end retraining at
   equal parameters, which this CPU-only session cannot do.

## Commands and exits

All run from the worktree; TMPDIR=/data/agent-work/tmp.

| command | exit |
|---|---|
| `git worktree add /data/agent-work/wt-test-supertrans-sgat -b test/supertrans-sgat-pool` | 0 |
| `python training/intent_data.py ...` (three attempts: doorman roots, missing `librebar_core.so`, canonical verify) | 1, 1, 1 |
| `python research/testing/super-transformers/sgat-pool/make_corpus.py` | 0 |
| `python .../probe_baseline.py` | 0 |
| `python .../pool_off_control.py` | 0 |
| `python .../time_share.py` | 0 |
| `python .../sgat_experiment.py --variants sgat_entropy,swiglu4,sgat_hidden,sgat_flat --steps 2000 --batch 256 --capture-chunks 64 --eval-chunks 32 --out sgat_results.json` | 0 |
| `python .../sgat_experiment.py --variants sgat_entropy_k32 ... --out sgat_k32.json` | 0 |
| `python .../sgat_experiment.py --variants sgat_entropy_k128 ... --out sgat_k128.json` | 0 (after fixing k>M) |

Raw numbers: `results/baseline_probe.json`, `results/pool_off_control.json`,
`results/time_share.json`, `results/sgat_results.json`, `results/sgat_k32.json`,
`results/sgat_k128.json`.

## Residual

- `methods/03-sgat-pool.md` was unavailable; the reconstruction (product key,
  k=8, entropy/byte-class features) is an interpretation, not the document.
- Distillation with a frozen backbone tests functional recovery and routing,
  not trained-from-scratch LM quality; no PPL claim is settled.
- One corpus, one seed, one arm. The val corpus is the frozen 188-item
  battery (intent family) and the train corpus mixes canonical turns with
  repository prose.
- Three of four SGAT variants sit 0.01-0.6% below the exact parameter budget
  because the product-key width is quantised (m^2 neurons); exact counts are
  in the table.
- Time-share and step times were measured while sibling agents loaded the
  host; ratios are reported, absolute seconds are indicative.
- No BFCL/LME/benchmark scoring: out of scope for a CPU-only pool probe.
