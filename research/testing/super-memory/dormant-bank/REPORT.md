# Dormant capacity bank - independent verification of finding 16

Date 2026-12-21. Verifies
[16-rejected-dormant-capacity-bank.md](../../../../findings/2026-12/super-memory/16-rejected-dormant-capacity-bank.md)
on the shipped Rebar 3.08M intent arm, CPU only.

**Verdict: the rejection stands, and two of its supporting numbers do not
reproduce.** Memory-style prompts do not produce a distinct routing regime,
the two dormant experts stay dormant, and expert-off KL is about ten times
below the finding's own "would change the verdict" bar of 0.1. The finding's
L7 entropy *increase* on memory prompts (+.095) is not reproduced: with 20
prompts per condition the L7 change is -.036 (p = .18). A numeric-prose
control and a punctuation swap show that the remaining small differences
track surface statistics, not memory content.

## Setup

| | |
|---|---|
| Arm | `/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt` |
| SHA-256 | `fe88fad2339a96f78661b7c51db7167a629b8c4c3c03e425e3428feeb12494fb` |
| Parameters | 3,079,826 total; pool 790,528 = 25.67% |
| Pool | 4 experts, top-2, shared by 8 layers; `w1` 4x128x1024, `w2` 4x512x128, routers 8x(4x128) |
| Graft gates | bank .9717, slow .9699, moe 1.0337, zp .9678 |
| Load check | `_load_report` empty (no missing/unexpected keys); probe pool reimplementation max abs logit diff **0.0** |
| Runtime | Python 3.14.10, torch 2.15.0+cpu, 8 threads, `CUDA_VISIBLE_DEVICES=""` |
| Worktree | `/data/agent-work/wt-test-supermem-dormant`, branch `test/supermem-dormant-bank`, base `f4de9d9e` |

Three prompt sets of 20 each, mean byte lengths 63.4 (ordinary prose), 67.45
(memory-style facts + question), 64.5 (numeric prose control: same digits and
short clauses, no fact to track). Entropy is the 4-way softmax entropy of the
router (max ln 4 = 1.386), averaged over every position and prompt; the
top-2-renormalised entropy (max ln 2) is in `results.json`.

## 1. Routing entropy: no memory regime

Mean over positions, 20 prompts per condition. `d(m-o)` is memory minus
ordinary, `d(m-n)` memory minus the numeric control; p is a two-sided
permutation test (4000 shuffles).

| Layer | Ordinary | Memory | Numeric | d(m-o) | p | d(m-n) | p |
|---|---|---|---|---|---|---|---|
| L0 | 1.2008 | 1.2126 | 1.2139 | +.0118 | .019 | -.0013 | .775 |
| L1 | 1.2063 | 1.2057 | 1.1946 | -.0005 | .943 | +.0111 | .077 |
| L2 | 1.1477 | 1.1527 | 1.1641 | +.0050 | .465 | -.0113 | .090 |
| L3 | 1.0530 | 1.0341 | 1.0594 | -.0189 | .059 | -.0253 | .009 |
| L4 | 1.1835 | 1.1552 | 1.1634 | -.0283 | <.001 | -.0082 | .255 |
| L5 | 1.2004 | 1.1789 | 1.1827 | -.0216 | .013 | -.0039 | .603 |
| L6 | 1.1310 | 1.0671 | 1.0735 | -.0639 | .001 | -.0064 | .737 |
| L7 | 0.8327 | 0.7967 | 0.8135 | -.0361 | .181 | -.0169 | .436 |

- Largest absolute memory-vs-ordinary change: **.0639 nats (L6)**; mean over
  layers **.0190**. Largest *increase* is **+.0118 (L0)**, not .095.
- Memory vs the numeric control: largest change **.0253 nats**, every layer
  under .03. Whatever moves the router is already moved by numeric prose.
- L7, the only layer the finding calls near-collapsed, is **0.7967** on memory
  prompts: below 0.9, far below the 1.2 that the finding says would change the
  verdict. Top-2 renormalised entropy moves by at most .034.

## 2. Expert usage: the dormant experts stay dormant

Top-1 expert counts at L7 over all positions (1268 ordinary, 1349 memory,
1290 numeric tokens):

| Condition | e0 | e1 | e2 | e3 | Participation ratio | Usage entropy |
|---|---|---|---|---|---|---|
| Ordinary | 459 (.362) | 1 (.001) | 807 (.636) | 1 (.001) | 1.865 | .667 |
| Memory | 621 (.460) | 3 (.002) | 725 (.537) | 0 (.000) | 1.997 | .704 |
| Numeric | 518 (.402) | 2 (.002) | 768 (.595) | 2 (.002) | 1.939 | .695 |

e1 and e3 never exceed 0.2% of positions in any condition (participation
ratio max 4). Memory prompts shift mass from e2 to e0 at L7; they do not wake
e1 or e3. At L6, e2 is 984/1268 ordinary and 1124/1349 memory; at L0 e0 is
1223/1268 and 1271/1349. The same two experts carry every condition.

## 3. Expert-off KL and CE

Each expert at each layer ablated (its contribution dropped, other top-k
weights not renormalised), full model logits as reference, KL over the 260-byte
next-byte distribution averaged over valid positions.

Max over the four experts, per layer:

| Layer | Ordinary KL | Memory KL | Numeric KL |
|---|---|---|---|
| L0 | .00498 | .00455 | .00454 |
| L1 | .00280 | .00300 | .00329 |
| L2 | .00338 | .00299 | .00325 |
| L3 | .00425 | .00542 | .00493 |
| L4 | .00409 | .00684 | .00772 |
| L5 | .00329 | .00488 | .00508 |
| L6 | .00397 | .00607 | .00737 |
| L7 | .00580 | **.00763** | **.00973** |

- Overall maximum **.00973** (L7, e2, numeric). Memory maximum **.00763**,
  ordinary **.00580**. The finding's falsifier is KL > .1: nothing is within
  a factor of 10.
- Mean KL over all 32 layer-expert pairs: .00156 ordinary, .00190 memory,
  .00207 numeric.
- Delta CE is mostly negative: mean -.028 nats/token ordinary, -.029 memory,
  -.038 numeric; range -.308 to +.026. Ablating one expert usually *lowers*
  next-byte CE on these prompts, i.e. the pool's contribution is neutral to
  mildly noisy here, not a load-bearing memory computation.

## 4. Redundancy of the 790k pool

| Measure | Value |
|---|---|
| Pairwise cosine, expert `w1` (flattened) | max abs **.008** |
| Pairwise cosine, expert `w2` | max abs **.008** |
| Effective rank (participation ratio of squared singular values) `w1` | 36.6, 98.0, 103.8, 97.2 of 128 |
| Effective rank `w2` | 24.7, 49.7, 52.6, 50.6 of 128 |
| Router singular values (all layers) | .476 - .947; no collapsed direction |
| Functional output cosine, off-diagonal | layer mean .102-.196, max .454 (L7) |

The expert *weights* are near-orthogonal, not copies: the redundancy is in
*usage* (two of four experts carry L7) and in the fact that each expert has
substantial rank, so there is plenty of capacity - it is simply not addressed
by anything. Expert 0 has the lowest effective rank (36.6 / 24.7).

## 5. Zero-training memory probe

A zero-training memory read from the pool would be a Hebbian write: store a
fact as `a_f` (expert input activation), read it at query time through
`a_q . a_f`. So I measured 20-way nearest-neighbour identity between a fact and
its query, chance 5%.

At the answer position (final token), per layer:

| Layer | Routing NN acc | Routing mean rank | Hidden-state NN acc | Hidden mean rank | Router JS, fact in context |
|---|---|---|---|---|---|
| L0 | .05 | 10.4 | .15 | 10.0 | .00009 |
| L1 | .05 | 10.5 | .05 | 10.0 | .00041 |
| L2 | .05 | 10.4 | .05 | 9.6 | .00033 |
| L3 | .05 | 10.5 | .05 | 9.6 | .00167 |
| L4 | .10 | 8.6 | .05 | 9.9 | .00127 |
| L5 | .05 | 10.4 | .05 | 9.9 | .00034 |
| L6 | .05 | 10.5 | .00 | 9.1 | .00573 |
| L7 | .05 | 10.5 | .05 | 10.3 | .00366 |

- Routing and even the residual stream are at chance for retrieving which fact
  a query refers to; putting the fact in context moves the router distribution
  by at most JS .0057 (L6).
- The probe is not broken: at the shared name token, where the identity really
  is present, hidden-state NN accuracy is .85-1.00 and expert activations
  .85-1.00 (chance .05). It is the transfer from a stored fact to the answer
  position that fails.

**Competence bound.** The arm cannot answer these synthetic queries: with the
fact in context the NLL of the correct value byte is 17.61 (18.22 without),
0/20 exact. So the addressing null cannot tell us whether a *trained* router
could separate memory; it only shows there is no zero-training address. The
`SharedPool` docstring's structural point - the pool holds no per-document
state, it is conditional capacity, not a clock or a memory - agrees.

## Reconciliation with finding 16

| Finding 16 | This run |
|---|---|
| L7 ordinary .785, memory .880, delta +.095 | .833, .797, delta **-.036** (p .18) |
| L7 "far from uniform" | .797, the lowest layer |
| "every other layer moves by less than .05" | max .064 (L6); mean .019 |
| expert-off change .001-.017 nats | KL .00004-.00973; CE -.308..+.026 |
| no distinct memory regime | reproduced, and it survives a numeric control |

Exact reproduction is impossible: finding 16's prompts are not in the repo.
The verdict does not depend on the L7 delta, and the added controls make the
negative stronger, not weaker.

## Residual

- The arm is out of distribution on all three prompt sets: CE 7.52 ordinary,
  7.30 memory, 8.37 numeric nats/token, all above ln 260 = 5.56. Routing
  measurements on OOD text may not describe in-distribution behaviour; the
  intent arm is built for constrained decoding, not free-running next-byte
  prediction.
- 20 prompts per condition, one arm, one checkpoint, one seed for the
  permutation test. Exact layer values are prompt-set dependent (finding 16's
  L1 was 1.019; this run 1.206).
- The "could still be repurposed with training" branch is untested and cannot
  be tested without training.
- The zero-training probe is bounded by arm competence (0/20 exact, NLL 17.6
  with the fact in context); it does not prove that a trained router could not
  separate memory operations.
- No GPU, no model server, no training, no weight edits, no product code.

## Commands and exits

```
git worktree add /data/agent-work/wt-test-supermem-dormant \
    -b test/supermem-dormant-bank master                       # exit 0, base f4de9d9e

cd /data/agent-work/wt-test-supermem-dormant
export TMPDIR=/data/agent-work/tmp CUDA_VISIBLE_DEVICES=""
export REBAR_INTENT_CKPT=/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt
export REBAR_THREADS=8

/home/eclipse/Documents/GitHub/rebar/.venv/bin/python \
  research/testing/super-memory/dormant-bank/dormant_bank_probe.py \
  --out research/testing/super-memory/dormant-bank/results.json     # exit 0

.../python research/testing/super-memory/dormant-bank/expert_address_probe.py  # exit 0
.../python research/testing/super-memory/dormant-bank/punctuation_control.py   # exit 0
.../python research/testing/super-memory/dormant-bank/answer_competence.py     # exit 0
```

The probe saves after each condition, so an interrupted run resumes from
`results.json` (`[cond] already in ..., skipped`).

## Artifacts

- `dormant_bank_probe.py` - entropy, usage, ablation, redundancy, addressing
- `expert_address_probe.py` - name-token activation addressing control
- `punctuation_control.py` - "." vs "?" on the same prompts
- `answer_competence.py` - can the arm use a fact in context at all
- Committed: `results.json`, `expert-address.json`,
  `punctuation-control.json`, `answer-competence.json`.
- Local only, gitignored `*.log`: `run.log` (the resume invocation - the
  conditions themselves were computed in the interrupted run it resumed),
  `punctuation-control.log`, `answer-competence.log`.
