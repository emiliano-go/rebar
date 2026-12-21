# Real-arm transfer + Rebar-Memory-100M POC

Date 2026-12-21. Worktree /data/agent-work/wt-realarm-transfer (branch
realarm-transfer, base d8c7bac0). CPU only, host load average 37-51 from other
agents throughout. No product edits, no pushes, no restarts.

## Bottom line

1. **Pointer-copy n-gram memory on the real 3M intent arm: replicated gain.**
   Heldout exact match 59.2% -> 71.8% on TEST (n=500), 55.8% -> 69.2% on the
   REST split (n=878), and 73.4% with a 4x smaller recall budget (k=2). No
   weights change. BPB is unchanged by construction (decode-only).
   Wrong-valid stays at 12-15% and is reported separately.
2. **Count-prior injection (COUNT as an additive logit prior) is negative on
   this arm**: dev EM 34% vs 59% baseline and BPB 0.294 vs 0.135.
3. **Rebar-Memory-100M POC: negative at the CPU scale that fits the timebox.**
   At 307k tokens, host-count memory reads gave val bpb 4.68 (channel gate) and
   4.47 (scalar gate, 150 steps) vs 3.09 dense (3.71 at 150). The 100M
   configuration is modeled, not trained, because measured CPU throughput is
   ~1,000 tokens/s at 3.2M active parameters on this shared host.

## 1. Real 3M arm: inference-time memory (measured)

Arm: `models/rebar-intent-v3d.pt`, 3,079,954 parameters, d128/8L/4h byte-level.
Heldout task: `/data/ornith-byte/intent/val.jsonl` (real intent rows).
Protocol (pre-registered in `PRE-REGISTER.md` before the runs): greedy byte
decode, exact match after `text_norm.normalise`, target-byte CE and
BPB = CE/ln2, wrong-valid = a different but canonical command.
Rows [0,100) tuned, [100,600) TEST, [600,1478) REST, val_oov.jsonl OOV.

| arm | rows | EM | wrong-valid | BPB |
|---|---|---|---|---|
| baseline TEST | 500 | 0.592 | 0.148 | 0.1314 |
| pointer memory TEST (beta=3, k=8) | 500 | **0.718** | 0.142 | 0.1314 |
| pointer memory TEST (beta=3, k=2) | 500 | **0.734** | 0.122 | 0.1314 |
| baseline REST | 878 | 0.558 | 0.150 | 0.1352 |
| pointer memory REST (beta=3, k=8) | 878 | **0.692** | 0.149 | 0.1352 |
| baseline OOV | 160 | 0.000 | 0.413 | 3.527 |
| pointer memory OOV (beta=3) | 160 | 0.000 | 0.450 | 3.527 |

Dev tuning (rows 0-99 only): baseline EM 0.59; pointer beta 1/3/5 = 0.64/0.70/0.69;
count alpha 0.5/2 = 0.55/0.34; count+pointer alpha 2 beta 3 = 0.45.
Count memory alone was negative at every alpha tried, so it was not carried to
TEST.

Reading: the gain is real and replicates on a second split and at a 4x smaller
recall budget, but it is a retrieval/copy gain: BPB (teacher-forced CE) does not
move, and OOV rows are not fixed (both arms 0% EM; the OOV set is a different
failure - BPB 3.53 means the arm cannot even model those targets, and the
pointer memory makes wrong-valid slightly worse there, 0.413 -> 0.450).
No seed replication is meaningful: decoding is deterministic, so the second
split is the replication.

Commands (each writes one JSON under `research/realarm-transfer/results/`):
```
PY=/home/eclipse/Documents/GitHub/rebar/.venv/bin/python
REBAR_EVAL_THREADS=1 OMP_NUM_THREADS=1 $PY research/realarm-transfer/memory_inject.py \
  eval --mode ptr --split test --beta 3 --out .../test-ptr-b3.json
```
Exit code 0 for every completed run; the first count-mode run exited 1 with
`ValueError: bytes must be in range(0, 256)` (EOT 256 passed to the byte
n-gram store) and was fixed by dropping the leading EOT before memory lookups.

## 2. LR decay (cosine vs constant)

Existing tiny-scale measurement (CLOSING.md, depth>=3: cosine better by
+0.0501/+0.0542/+0.0642 at 3/6/8 layers) was not re-run on the real arm: the
host's CPU was saturated by the two POC runs and the 3M evals. The real-arm
check is **open**, not negative. A `--lr-schedule cosine` flag was added to the
trainer in this worktree for that run (`training/intent_cli.py`,
`training/intent_prep.py`).

## 3. Rebar-Memory-100M POC

Design and pre-registration: `research/memory-lm/PRE-REGISTER.md`. Code:
`research/memory-lm/memlm.py` (backbone reused from the repo's tiny harness,
host count store + per-layer gated reads added). Corpus:
`/data/ornith-byte/corpus` (19.6 MB train bytes, 0.42 MB heldout); counts for
training come from the disjoint first half so the memory never counts the
tokens being trained on.

Measured (307,200 tokens per arm, d256/4L/4h/ffn512, seq128, batch 8, 300
steps, seed 0, CPU):

| arm | active params | val bpb @150 | val bpb @300 |
|---|---|---|---|
| dense | 2,689,280 | 3.7080 | **3.0873** |
| memory, channel gate (4 sites) | 3,214,596 (+19.5%) | 5.0396 | 4.6767 |
| memory, scalar gate (4 sites) | 3,214,596 | 4.4675 | not run |

- Host count table: **352.7 MB** for 9.8 MB of count corpus (orders 2-5,
  9 bytes per occurrence). The table is swapped per prompt with no weight
  change; the read adds 2*K*orders*d = 16k FLOPs/token (0.25% of the forward).
- Throughput: **~1,000 tokens/s** for the 3.2M arm alone (8 threads, seq 256);
  **~210 tokens/s** per arm with two runs concurrent and host load 37-51.
- Planted-fact recall (4-digit code in context, queried; n=12):
  dense **0.000** at 256/512/1024 context. The memory arm's recall run is
  invalid (the scalar-gate run overwrote the checkpoint before the recall
  loaded it, `RuntimeError: Error(s) in loading state_dict`), so no memory
  recall number is reported.

Reading: at this token budget the memory read **hurts** heldout bpc
(4.68 vs 3.09, and 5.04 vs 3.71 at 150 steps). A scalar gate is better than
channel gating at 150 steps (4.47 vs 5.04), which agrees with the design
guidance that scalar gates are the right small-scale default, but the memory
arm is still far behind dense. Recall is at the floor for dense, so the recall
gate is uninformative at this scale, not evidence for or against memory.

### The 100M configuration (modeled, not trained)

- d768, 12L, 12 heads (GQA 2), ffn 2048: backbone 85.1M active.
- Memory read at 8 sites, scalar/channel gates: +9.4M active -> **94.5M
  active**, inside the <=100M budget.
- Host tables are unbounded and separate from active params: 8 GiB
  embedding + 4 GiB pointer-copy tables (design report), or the measured
  count-store ratio (36 GB per 1 GB of counted text at orders 2-5).
- Inference 2*94.5M = 189 MFLOP/token; training 567 MFLOP/token. Memory read
  adds ~0.05 MFLOP/token.
- Latency: modeled by scaling the measured 3.2M CPU rate (~1,000 tok/s alone)
  by active-parameter ratio -> ~34 tok/s at 94.5M on this shared CPU host.
  **Not measured**: no 100M run was trained here.

### Hybrid Mamba-2 / attention / MoE (not run)

Requested ablation (pure attention vs Mamba-only vs ~85% Mamba-2/15% GQA+NoPE,
then + memory, then + fine-grained MoE) is **not run**. Blocker: CPU only, host
load 37-51, and a matched 3-arm comparison needs a Mamba-2 SSD block and MoE
implemented plus ~3x the compute already spent; measured throughput makes that
a multi-hour job. It is recorded as the next lever, not as a result. Design
input (not fetched here): NVIDIA Nemotron Cascade-3
(https://research.nvidia.com/labs/nemotron/nemotron-cascade-3/) and Super
(https://developer.nvidia.com/blog/introducing-nemotron-3-super-an-open-hybrid-mamba-transformer-moe-for-agentic-reasoning/).


## 4. Memory/PLE contradiction: controlled A/B (measured)

After the first POC (memory worse than dense), a coordinating-agent sweep reported
scalar-gated memory at BPB 0.4701 vs dense 0.7110. The exact config of that sweep
is not in my context or workspace (searched /data/agent-work for its numbers,
nothing found), so I controlled the factors I could: same harness, same corpus,
same tokens, same seed, scalar gate, orders, gate init.

d192/4L/4h/ffn384, seq128, batch8, 800 steps (819k tokens), seed 0, CPU:

| arm | gate | orders | val bpb |
|---|---|---|---|
| dense | - | - | **2.3011** |
| memory | scalar, init -2 | 2,3,4,5 | 4.1308 |
| memory | scalar, init -2 | 2,3,4 | 4.0522 |
| memory | scalar, init 0 | 2,3,4,5 | 4.3722 |

Every memory arm loses by ~1.75-2.07 bpb; a zero gate init is worse than -2,
and dropping the noisy order 5 helps slightly. This is consistent with the
resolved explanation from the other POC: the copy/count readout pays a text-BPB
tax, while its gain is on exact recall, not on text modelling.

### Math sweep reproduction and metric isolation

Copied `engram_alloc.py` (main, read-only source) into
`research/memory-lm/math-repro/` and ran it unchanged: **exact reproduction**
of the recorded sweep, same seeds and arms:
none 0.711, L1-scalar 0.5929, L8-scalar 0.4715, L8-chan 0.5032.

The dense 0.711 vs my 0.1314 is a metric difference, not a degraded trunk.
Isolated on the same 32 val windows: math construction (tile 1024) 0.711,
same construction with tile 64 0.6996, `intent_core.load_model` 0.6996. My
0.1314 was target-byte-only teacher-forced CE; 0.71 is all-byte CE over the
concatenated val stream, where the high-entropy messy prompt dominates. Both
are correct and not comparable. Math's PLE gain is measured with a **frozen
trunk and only the memory parameters training**; my A/B trains the whole model
from scratch in a tiny token budget. Different question, hence different sign.

Hash-order check (the bug class reported in the other POC): this count store
packs histories oldest-low and looks them up with the same function. Verified
on a toy string: after `the quick brown f` the only next-byte entry is `o`
(weight 0.5). No reversed-order bug here.

Planted-fact recall (n=8, code planted in context, exact 4-digit match): dense
0.000 and memory 0.000 at 256/512/1024 context. At this scale every arm is at
the floor, so recall neither supports nor rejects the memory readout - it is
unmeasurable here, not a negative. Two harness bugs found while rerunning it
are fixed: checkpoints now carry unique per-arm paths (the earlier run loaded a
checkpoint another run had overwritten), and the per-prompt count store is
built with the model's own orders (the s234 arm crashed with
`IndexError: index 3 is out of bounds for dimension 0 with size 3`).

The real 3M-arm pointer-copy win (+12.6/+13.4 EM) stands as the retrieval
result; the memory readout is not bpc-neutral yet, so no 10-20M/100M or hybrid
Mamba run is attempted.

## 6. External memory organ (guarded pointer copy, measured)

Pre-registration: `PRE-REGISTER-ORGAN.md` (written before the runs). Code:
`research/realarm-transfer/external_memory.py`. Arm and heldout sets as in
section 1; no weight changes. The organ adds a guard: inject only when match
length >= L, top-byte vote share >= Q, votes >= V, and (optionally) the byte is
in the model's top-M logits; otherwise abstain.

| config | split | EM | WV | fired | decode ms/row |
|---|---|---|---|---|---|
| baseline | DEV 100 | 0.590 | 0.160 | 0 | 430 |
| ptr k8, no guard | DEV 100 | **0.700** | 0.140 | 0.80 | 196 |
| ptr k8, guard L8 Q.5 V2 | DEV 100 | 0.680 | 0.140 | 0.77 | 319 |
| ptr k8, guard L8 Q.7 V2 top5 | DEV 100 | 0.640 | 0.150 | 0.73 | 219 |
| ptr k2, guard L8 Q.5 V2 top5 | DEV 100 | 0.630 | 0.160 | 0.73 | 377 |
| ptr k8, guard L8 Q.5 V2 | TEST 500 | 0.670 | 0.154 | 0.76 | 406 |
| ptr k8, guard L8 Q.5 V2 | OOV 160 | 0.000 | 0.431 | 0.95 | 544 |
| ptr k8, guard L8 Q.7 V2 top5 | OOV 160 | 0.000 | 0.456 | 0.96 | 502 |

Earlier unguarded heldout numbers (section 1): TEST EM 0.718 / WV 0.142,
REST 0.692 / 0.149, OOV 0.000 / 0.450, TEST k=2 0.734 / 0.122.

Verdict against the pre-registered target (+10 EM maintained, no WV
regression on any split): **partly met**. The unguarded organ keeps +12.6
(TEST) and +13.4 (REST) with WV flat or slightly better there, but OOV WV
regresses by +3.7 points (0.413 -> 0.450) and none of the tested guards fix it
- they cost 3-5 EM points and leave OOV WV at 0.431-0.456. Coverage is 1.0 on
every split, so recall is not the limit; the pointer fires on template n-grams
and copies a wrong-but-valid command when the value is OOV.

Product reading: usable as a retrieval aid with the pointer disabled (or
output flagged) when the prompt's value is not in the store; an OOV detector
is the missing piece (**open**). Latency: one dict lookup per byte plus a
per-row recall; measured 196-544 ms/row on a shared host and dominated by host
load, so the memory overhead is not separable from noise here (**measured,
noisy**). No Lean: the guard is an empirical threshold, not a theorem.


### OOV detector round (pre-registered in PRE-REGISTER-OOV.md): NEGATIVE

Detectors tested on DEV [0,100) only, k=2 default: A = pointer's 3-byte
continuation must be attested in the prompt; B = row-level fallback to the plain
arm when a prompt word is absent from the store's target vocabulary;
C = A+B; D = A plus pointer byte in the model's top-5.

| detector | DEV EM | DEV WV | OOV WV |
|---|---|---|---|
| k2 unguarded | .700 | .120 | .444 |
| A attest | .670 | .130 | .450 |
| B word fallback | .600 | .160 | (falls back on 96% of rows) |
| C A+B | .600 | .160 | - |
| D A + top-5 | .680 | .150 | .450 |

Baseline OOV WV is .413; no detector reaches it, and every detector loses DEV
EM (B and C lose 10 points because 96% of prompts contain a word the store's
targets never use). Attestation does not discriminate: the pointer's proposed
3-grams are template words that do appear in the prompt, so it keeps firing on
95.6% of OOV rows. The pre-registered target (TEST/REST EM >= +10 and OOV WV
<= .413) is **not met by any detector**.

Detector E (value-level, pre-registered in the addendum): at word-start
firings the proposed word must have difflib ratio >= 0.6 to a prompt word.
Measured: DEV EM .700 / WV .120, OOV WV .450, fired rate .79 / .981 - identical
to unguarded, i.e. the detector does not abstain where it was meant to. The
prediction (OOV WV <= .413) failed, so the OOV detector line is **closed**.

Recommendation: ship unguarded k=2 (TEST EM .734, WV .122; REST EM .6936,
WV .131, both better than baseline .592/.148 and .558/.150) with an explicit
OOV caveat; the value-level OOV
detector (entity/slot consistency, not template attestation) remains open.
## 7. Serving integration (adapter only, measured policy table)

`research/realarm-transfer/serving_organ.py` keeps the product contract
`decode(text) -> command` and returns the organ's command plus
`fallback_command`, `oov_warning`, `fired`, `coverage`, `latency_ms`. It does
not edit `organ/decoder.py` or any product file (the no-product-edits rule);
the product hook point is a call beside the existing decoder.

Warning rule (the only OOV heuristic left, used as a warning and not as a
detector): a prompt word (len >= 3) is absent from the store's target
vocabulary. Offline policy table from the saved per-row results (no model
runs, `serving_organ.py policy`):

| split | rows | warn rate | EM memory | EM auto-fallback | EM always-fallback | WV memory | WV auto-fallback | WV fallback |
|---|---|---|---|---|---|---|---|---|
| TEST | 500 | .966 | **.734** | .608 | .592 | .122 | .146 | .148 |
| REST | 878 | .969 | **.694** | .564 | .558 | .131 | .150 | .150 |
| OOV | 160 | .906 | .006 | .006 | .000 | .444 | **.413** | .413 |

Reading: the warning has high recall and low precision - it fires on 90.6% of
OOV rows but also 96.6-96.9% of normal rows, so **auto-fallback destroys the EM
gain** (+14.2 -> +1.6 on TEST). It is usable as a UI caveat ("value may be
outside the memory") and, if a caller chooses, as a WV-safe fallback: on OOV
that restores WV exactly to baseline .413. End-to-end latency measured on the
shared host: memory decode 0.68-0.74 s/row, with fallback 1.2-2.0 s/row
(second full decode). Coverage 1.0, fired .79-.98.

Coordination: no f367 serving worktree was visible in this workspace's
worktree list; the adapter touches no serving file, so it cannot duplicate or
conflict with service changes. Status: policy table and latency **measured**,
product hook **modeled**, specific OOV detector **open**.

## 5. Sources

`research/realarm-transfer/SOURCES.md` lists the fresh scan and the Semantic
Scholar citation follow with ids and dates. Primary reads (2026-12-21):
COUNT arXiv 2610.20456, N-gram PLE arXiv 2612.13575, Engram arXiv 2601.07372,
Dynamic Engram Zenodo 23803703. All are inside the six-month window except
Engram (Jan 2026). Citation follow from the two 2026-10/12 papers surfaced
2610.35985, 2610.31309, 2610.31646, 2610.21810, 2610.14921, 2610.12599,
2610.10533, 2606.08347, 2605.16893, 2602.03359 (all 2026).
