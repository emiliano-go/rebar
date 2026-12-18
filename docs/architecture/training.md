# Training

Training is the slow half of the Songe loop: journaled encounters become verified pairs, verified pairs fine-tune the arms, and arms are scored by the same gates that guard serving. Nothing trains on raw user text by default (synthetic pairs come from the registry and the battery); the only user text that can become training rows is opt-in capture journal repairs the gates accepted. No checkpoint should reach serving without passing the promotion gate (see below for how advisory that gate is inside `promote()` itself).

```text
 live turns (REBAR_CAPTURE=path.jsonl)
   -> core_py/capture.py record()          one row per decoder encounter
   -> capture.py export                    accepted repairs only, deduped {text, target}
   -> distill.rows()                       journal rows as decoder pairs
   -> training/train_intent.py             fine-tune with reach settings + run ledger
   -> battery + moments                    decide(): both gates must pass
   -> distill.promote(path)                pointer file updated, previous kept
   -> serving resolves: env -> pointer -> default
   -> distill.rollback()                   back to previous on any regression
```

## Capture: what gets recorded, and what never does

Abstentions that reach the decoder gates are data points (learned-repair replays, decoder-disabled or unavailable returns, decoder exceptions, and non-qualifying abstentions write no row): `core_py/capture.py:record(text, reason, verdict, proposal=None, replay=None, user=None)` appends one JSONL row:

```json
{"ts": 1765723200.123, "text": "add mlik to my shopping list", "reason": "no_subject", "verdict": "accepted", "proposal": "add milk to my shopping list", "user": "emiliano"}
```

| Verdict | Emitted when |
|---|---|
| `accepted` | The proposal passed every gate and replayed to a non-abstain result. |
| `rejected` | Replay still abstained after passing the copy gate. |
| `copy_rejected` | The copy gate refused the proposal (invented, dropped, or mangled user words). |
| `no_proposal` | No proposal, a proposal identical to the input, or a proposal below the confidence floor. |
| `contract_rejected` | The semantic contract refused the proposal: it did not align uniquely to an allowed-family template, or it lost a numeric/time/date token. |
| `name_disagreement` | The repair landed on a different known name than the one-slip name the words suggest; the turn asked first. |
| `cross_tool` | The words claim one tool and the proposal claims another: refused before execution with a `refused_pre_execution` replay record, or caught by the post-replay recheck, which captures the replayed result's status and tool instead. |

Rules that make the journal safe to learn from:

- Recording is **opt-in per deployment**: `REBAR_CAPTURE` names the file; unset means no rows. A capture file is training data about the user, so it is never a side effect of answering a question.
- The verdict set is closed. An unknown verdict raises in `record()` (a missing verdict once silently took live turns down), and a test pins the engine's literals to the tuple.
- Write failures never break a turn: they log to stderr and return `None`, and a torn final line is skipped on read. An unknown verdict, by contrast, is a programming error raised to the caller before any write (a test pins the engine's literals to the tuple so it cannot drift silently).
- Rows carry `user` when known ("who, never what": consolidation counts distinct people, a row without the key contributes uses only).

Export (`capture.py export out.jsonl`, also `distill.rows()`):

```python
def export(out_path, p=None, accepted_only=True):
    """Turn captures into intent training rows, deduped on (text, target)."""
    rows, seen = [], set()
    for e in read(p):
        if accepted_only and e.get("verdict") != ACCEPTED:
            continue
        text = (e.get("text") or "").strip()
        tgt = (e.get("proposal") or "").strip()
        k = (text.lower(), tgt.lower())
        if k in seen or not text or not tgt:
            continue
        seen.add(k)
        rows.append({"text": text, "target": tgt})
```

Accepted-only is deliberate: the target is the proposal the person accepted, which is why only accepted rows are usable training signal; training refusals to abstain would teach the decoder to abstain on phrasings where abstention is already the behaviour.

## The promotion gate (`tool_system/distill.py`)

A candidate checkpoint replaces the serving decoder only on positive evidence from **both** gates:

```python
MIN_MOMENTS = 5

def decide(moment, incumbent, candidate):
    """Promote only on positive evidence from both gates: more wins than
    losses at your own moments, and no drop in recall or precision on
    the battery. Equal battery scores are allowed... a drop is not."""
    ...
    if measured < MIN_MOMENTS: ok = False     # too few measurable moments
    elif wins <= losses:       ok = False     # must win on your own turns
    for key in ("recall", "precision"):
        a, b = _rate(incumbent, key), _rate(candidate, key)
        if a is None or b is None: ok = False # a missing report vetoes
        elif b < a:                ok = False # any drop vetoes
```

- **Moments** are your own journaled turns replayed against incumbent and candidate: at least 5 measurable, strictly more wins than losses required.
- **Battery** reports are normalized across shapes (`hits` + `<key>_total`, `<key>_n`, or a bare ratio range-checked to [0,1]; tp/fp counts are not read); a missing recall or precision in either report vetoes, an equal score is allowed, a drop is not. This normalization exists because a fabricated-shape-only reader once vetoed every real report.
- `serve()` resolution order: environment (`REBAR_INTENT_CKPT`), then the promotion pointer, then the shipped `models/rebar-intent-v3d.pt`, then the legacy `/data/ornith-byte/rebar8_intent.pt`. The pointer file is `<data_root>/intent_ckpt.json`, written by `promote()`. The pointer records `{"ckpt", "previous", "since"}`, so `rollback()` swaps the pointer's current and previous entries (a one-level toggle) and refuses when there is no previous or it has vanished; `serve()` itself falls back to the default checkpoint silently when the pointer file is missing. `promote()` itself only checks that the path exists: the `decide()` gate is run by the promotion flow (the distill CLI `decide` command exits nonzero on refusal), not enforced inside `promote()`.

## The trainer (`training/train_intent.py`)

Defaults first (every value below is the argparse default in the current tree):

| Flag | Default | Meaning |
|---|---|---|
| `--steps` | 800 | Optimizer steps. |
| `--batch` | 8 | Sequences per step. |
| `--lr` | 1e-4 | Trunk learning rate. |
| `--seq` | 1024 | Packed stream length (bucket to the corpus maximum; see below). |
| `--seed` | 0 | Determinism seed. |
| `--ckpt` | `/data/ornith-byte/rebar8_v6_clean.pt` | Base checkpoint to fine-tune from. |
| `--out` | `/data/ornith-byte/rebar8_intent.pt` | Output checkpoint path. |
| `--data` | `/data/ornith-byte/intent` | Training pair directory. |
| `--window` | 128 | Exact attention reach in bytes. |
| `--carry` | 0 | Recurrent keys carried across tiles (0 means "same as window" downstream). |
| `--tile` | 0 | Tile size for the carry/summary machinery. |
| `--chunk` | 0 | Forward chunk size; the memory knob (see below). |
| `--sink` | `None` | Sink tiles at the join. |
| `--recon-weight` | 0.0 | Reconstruction (summary) loss weight; refused at launch if nothing can be reconstructed. |
| `--summary-tiles`, `--summary-rate`, `--summary-rates`, `--summary-ramp` | `None`, `None`, unset, 0 | Learned-compressor budget: how many summary tiles, at what compression rate (fixed, randomized per step, or ramped open over time). |
| `--pointer-head` | off | Build the pointer/copy head (see below). |
| `--ptr-aux-weight` | 0.0 | Weight on the direct pointer cross-entropy at known value-source positions; 0 means mixture-gradient only. |
| `--ptr-lr` | 0.0 | Pointer head learning rate; 0 resolves to 1e-3 when the pointer head is on. |
| `--ptr-only-steps` | 0 | Frozen-trunk warmup steps for a cold pointer head. |
| `--copy-ngram` | 0 | Hardwired induction bias width in trailing bytes (1 to 8). |
| `--detach-carry` | off | Detach carried state between chunks. |
| `--grad-ckpt` | off | Gradient checkpointing (recorded in the run record). |
| `--long`, `--long-share` | `""`, 0.5 | Long-document pool and its share of each batch. |
| `--value-only` | off | Score value bytes only in long documents. |
| `--no-val` | off | Skip validation passes (gate comparisons only). |
| `--val-every` | 400 | Steps between validation reports. |
| `--save-every` | **required** | Step-numbered checkpoints; enforced `0 < N < --steps` at parse time. |
| `--runlog` | `/data/ornith-byte/xctx/runs.jsonl` | Append-only run ledger. |
| `--tag` | `""` | Free-text run label (derived from `--out` basename when empty). |
| `--think-mode` | `off` | Inference-time thinking to train for (`naive`, `damped`, `damped_layer`, `loop`). |
| `--think-steps` | 1 | Sub-steps K at serving; with `--think-random`, the maximum sampled per step. |
| `--think-anchor` | 0.0 | Beta in `beta*g(x0)+(1-beta)*x_K`; 0 is pure damped Euler, 1 the plain pass. |
| `--think-lo` / `--think-hi` | -1 / -1 | Damped-layer window bounds; -1 keeps the quarter/half-depth defaults. |
| `--think-random` | off | Sample K per step weighted toward small K (K=1 is the identity path). |
| `--use_index` | off | Train with the persistent cross-stream index (recorded in the checkpoint when present). |
| `--no-deterministic` | off (determinism is the default) | Lets cuBLAS and the kernels pick their own reductions: faster, but two runs of one recipe stop being comparable. |
| `--device` | `auto` | `cuda` or `cpu` pinning. |

Checkpoint discipline is enforced at launch, not by convention: `--save-every` is mandatory and must satisfy `0 < N < --steps`, because a run that saves only at the end loses everything to one interruption, and that failure mode has already cost a night in this repository's history. A warning-only version of this rule existed first; the launch refusal replaced it.

Example long-context fine-tune (the shape of the current 32k pointer-aux run, shortened):

```bash
python training/train_intent.py \
  --ckpt /data/ornith-byte/xctx/s2r32k/s2r32k-w32768.pt \
  --out  /data/ornith-byte/xctx/s2r32k/s2r32k-ptraux.pt \
  --data /data/ornith-byte/intent \
  --steps 250 --batch 1 --seq 33792 --lr 1e-5 --seed 7 \
  --window 32768 --carry 32768 --tile 512 --summary-rate 2 \
  --pointer-head --ptr-lr 0.001 --ptr-aux-weight 1.0 \
  --grad-ckpt --chunk 4096 \
  --long /data/ornith-byte/longctx/v6-repeatmix --long-share 0.5 \
  --val-every 250 --save-every 50 --tag s2r32k-ptraux
```

Omitting the flag is an argparse required-argument error. Passing an explicit out-of-range value gets the custom refusal:

```text
train_intent.py: error: --save-every must be > 0 and < --steps (250), got 0:
0 saves only at the end and >= steps saves nothing mid-run
```

## Reach, chunking, and the memory bill

- **Window** is exact attention reach in bytes. The served model is trained at 128; wider windows are experiments, and every report carries the reach column so a shorter reach cannot read as the claim.
- **Carry** is recurrent state across tiles: carried keys plus, optionally, summary tiles standing in for the evicted middle. Compression counts as reach in the ladder accounting, so the trainer can buy window with a bank instead of quadratic attention.
- **Chunk** is the memory knob, found by measurement: a 32,768-byte step at the tile floor measured about 2.02 GB, and below one tile the chunk is refused rather than silently rounded. Gradient checkpointing trades roughly 30% recompute for the activation memory that retained scores would otherwise hold (the failure that OOMed an early 16k joint-chunk run).
- **Length bucketing** is the one big CPU lever: set `--seq` to the corpus maximum instead of a fixed 2048 (the trainer pads/truncates streams to exactly that length; there is no auto-bucketing. Measured <!--m:training.baseline_s_per_step-->0.95<!--/m--> s/step down to <!--m:training.seq512_s_per_example-->0.18<!--/m--> s/example-equivalent at seq 512 on the reference box). The GPU path adds batching for occupancy, bf16 autocast only together with compile (bf16 alone can be slower than fp32 from conversion overhead), and TF32 on Ampere+. Full measured tables are in [The model](model.md#training-speed-the-cpu-path-and-the-gpu-path).

## Loss discipline

- **Per-sample means.** `masked_loss` averages per-sample means, not per-token: a replayed short pair is scored on every position of its packed stream while a long document is scored on its answer bytes, and token-averaging would give the document about 3% of the gradient, making "the model cannot read" unfalsifiable. Per-sample averaging leaves the short-only recipe bit-identical (equal scored positions per sample).
- **Answer-only document loss** (`--value-only`): supervise only the target bytes read out of the document, not the sentence around them.
- **Pointer auxiliary loss** (`--ptr-aux-weight`): direct cross-entropy at known value-source positions, computed by `ptr_aux_term` only when a weight was asked for; a recipe that never asked is bit-identical to runs before the term existed. The head trains in its own optimizer group because at the trunk fine-tune rate its gradient is three orders below the trunk's and 2,400 steps leave it at initialization (measured on checkpoints); the probe that reached 99.6% trained it at 1e-3 with cosine decay to 0.1x:

```python
_trunk = [p for n, p in model.named_parameters() if not n.startswith("ptr_")]
opt = torch.optim.AdamW(
    [{"params": _trunk, "lr": a.lr},
     {"params": _ptr, "lr": model.ptr_lr, "weight_decay": 0.0}],   # ptr_lr defaults to 1e-3
    lr=a.lr)
opt_sched = torch.optim.lr_scheduler.LambdaLR(opt, [
    lambda _s: 1.0,
    lambda s: 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(s, a.steps) / max(1, a.steps)))])
```

- **Reconstruction terms are detached before printing**, and a reconstruction weight with nothing to reconstruct is refused at launch; a weight cannot be tuned against a number nobody printed, so every term's own magnitude is reported beside the loss.
- **Determinism** is a feature: fixed seed, argmax decoding, and a run record (written at launch and at end) carrying the recorded recipe subset (think settings, detach-carry, and use-index are not recorded fields, and no row-set digest is stored on the training record; the row fingerprint helper exists for eval rows), peak memory, seconds, last loss, validation scores, and the weights digest, so any two runs can be paired row for row (`reach_curve`) instead of compared by headline rates.

## Data

Every training pair is verified through the model before emission: the doorman is the arbiter of what counts as a canonical command. Cross-tool data derives specs (name-token claiming with substring guard, anchored fields) mirroring the bench runners exactly, so a registry template change regenerates its own training data. Intent data includes the PPS multi-typo ladder, passive and cleft frames, negation negatives, and multiword values. Long-document data (`--long`) mixes held-out documents scored on their answers, at a configurable share of each batch (`--long-share`, default 0.5).
## The run record

Every run appends two records to the run ledger (`--runlog`, default `/data/ornith-byte/xctx/runs.jsonl`): one at launch, one at end. The launch record carries the recipe it records (the flags above, the derived tag, `save_every` explicitly, because the cadence decides what a judgement of the run can consist of: without it the curve is a point and a crashed run leaves nothing). It also records which parameters started cold (`cold_params`: parameters this run began from initialization rather than from its base checkpoint, so a successor's new mechanism is not misread as a failed one when its reconstruction column plateaus), the base checkpoint's validation numbers (`base_val_ce`, `base_val_exact`) as the comparison floor, and the loss label (`per-sample` when long documents are in the mix, `positions` otherwise; the arithmetic is per-sample in both paths, only the record label differs). The end record adds measured outcomes beside the recipe: `peak_gb` (kept beside tile and chunk, because the binding constraint is which term limited memory, and a record without it leaves the next reader guessing), `seconds`, `last_loss`, final `val_ce`/`val_exact`, and `weights_sha256` of the written checkpoint. A run record is the unit the skill curve and pairing tools consume; think settings, detach-carry, and use-index are not recorded fields, and no row-set digest is stored on the training record (the fingerprint helper exists for eval rows).

## Frozen-trunk pointer warmup and think training

`--ptr-only-steps N` freezes the trunk for the first N steps when the pointer head is on: only `ptr_*` parameters train, then the trunk unfreezes (`_ptr_frozen` cleared once `step > ptr_only_steps`). It exists for the cold-head-on-warm-trunk case, where the head needs to reach alignment before trunk gradients start moving the representations it reads.

Think-mode training (`--think-mode`, `--think-steps`, `--think-random`, `--think-anchor`, `--think-lo`, `--think-hi`) trains for recurrent-depth serving: `naive` reapplies blocks plainly, `damped`/`damped_layer` use sub-stepped refinement (Chen et al. 2605.23872) optionally windowed to a layer range (defaults: quarter-depth start, half-depth end), `--think-random` samples the sub-step count K per sequence weighted toward small K (Huginn-style, Geiping et al. NeurIPS 2025, so one checkpoint serves every K it trained at), and `--think-anchor` interpolates the endpoint toward the plain pass. `off` is bit-identical to runs before the flags existed, which is the property that lets think experiments be priced against the serving arm without contaminating it.

## Scoring a checkpoint the way the product is scored

Validation (`val_pass`) reports CE, exact-match, and long-document CE over held-out rows, printed at step 0 as the base line (`step 0: val CE ... exact ... long CE ...`) and at every `--val-every` boundary plus the final step. The stage gate became a command that can fail (exit codes, not prose), and reach-curve tooling audits a run while it runs from its step checkpoints: a run whose only checkpoint is its final file is invisible to the curve mid-flight, which is the operational reason `--save-every` is mandatory at launch. Scoring refusals are explicit too: a run whose sink tiles the eval cannot model is refused by the scorer rather than scored wrong, and a truncation control is not treated as an illegal geometry.
## Long-document mixing, as implemented

With `--long <dir>`, the trainer loads two pools at startup: `long_pool(<dir>/train.jsonl, seq)` and the matching `val.jsonl`, each reporting how many examples fit the sequence length and how many were skipped for not fitting (`long pool: N examples from M rows (K did not fit SEQ bytes), val V, share S, loss whole target|value only`). Per row, `pick.random() < long_share` (default 0.5) takes a long row for that slot, otherwise a short stream row. Long rows carry a value mask; with `--value-only` only the target bytes read out of the document are supervised, otherwise the whole target is scored. The loss label written into the run record switches with the mix (`per-sample` with long rows, `positions` without); the arithmetic is per-sample either way, for the reason stated in [Loss discipline](#loss-discipline): token averaging would let a thousand-position packed short pair outvote a long document scored on tens of answer bytes.

## Validation and checkpoint contents

`val_pass` runs the held-out rows (short streams plus the long validation pool) and reports CE, exact, and long CE; the step-0 line is the base checkpoint's floor for the whole run (`step 0: val CE 1.073 exact 0.467, long CE 0.056` in one recorded run; that 0.467 does not reproduce from any current checkpoint or ledger row and is withdrawn, while the shipped arm measures <!--m:exactness.shipped_arm_exact_pct-->73.3<!--/m--> percent exact on the 300-row validation slice, 18/12/2026, and the fine-tune candidate <!--m:exactness.ft1_slice2_exact_pct-->88.7<!--/m-->), and the same line shape repeats at each `--val-every` boundary and at the final step. `checkpoint(step, path)` writes what a resume needs and says where it went: weights, the arm's live kwargs (the geometry the run actually used, never the base's stale kwargs, so an 8,192-byte run cannot be audited back as a 128-byte model), the step number, and a digest another run can be held against. Step-numbered files follow the pattern `<out with -step<N> inserted>` next to the final output name, which is what the skill curve reads while a run is still in flight.

Scoring refusals are part of the contract: a run whose sink tiles the eval cannot model is refused by the scorer instead of scored wrong, and a truncation control (a deliberately shortened reach) is a legal geometry for comparison, not an error. A curve point needs brackets in the log (start/end markers per eval) so a slow sweep and a wedged one differ in the record, not in someone's memory.
## Reading a run record

Every ledger row is one JSON object with the same shape at start and end (`kind: "start" | "end"`; keys the end row fills are present and `None` on the start row, so readers never crash on a live run and cannot mistake unfinished for finished):

```json
{"at": "2026-12-14T09:31:00-0300", "kind": "start", "tag": "s2r32k-ptraux",
 "out": "/data/ornith-byte/xctx/s2r32k/s2r32k-ptraux.pt",
 "base": "/data/ornith-byte/xctx/s2r32k/s2r32k-w32768.pt",
 "data": "/data/ornith-byte/intent", "steps": 250, "batch": 1, "seq": 33792,
 "lr": 1e-05, "seed": 7, "window": 32768, "carry": 32768, "tile": 512,
 "sink_tiles": 0, "summary_tiles": 0, "recon_weight": 0.0, "summary_rate": 2,
 "summary_rates": [], "copy_ngram": 0, "pointer_head": 1, "ptr_lr": 0.001,
 "ptr_aux_weight": 1.0, "ptr_only_steps": 0, "grad_ckpt": true,
 "summary_ramp": 0, "chunk": 4096, "long": "/data/ornith-byte/longctx/v6-repeatmix",
 "long_share": 0.5, "long_rows": 9600, "long_values_only": false,
 "loss": "per-sample", "device": "cuda", "deterministic": true,
 "val_every": 250, "save_every": 50, "cold_params": ["ptr_q", "ptr_k", "ptr_gate"],
 "base_val_ce": 1.073, "base_val_exact": 0.467,
 "peak_gb": null, "seconds": null, "last_loss": null,
 "val_ce": null, "val_exact": null, "weights_sha256": null}
```

(The example mirrors one recorded run's shape; the `at` timestamp and nulls are the start-row form.) Three fields carry the lessons of earlier misreads: `cold_params` (what started from initialization, so a new mechanism's plateau is not read as failure), `loss` mode (`per-sample` versus `positions`, because the first long run averaged over positions and gave the document path about three percent of the gradient invisibly), and `save_every` (the cadence that decides whether a judgement of the run can consist of anything beyond the final point). Pairing compares runs on identical row sets: a fingerprint of the exact rows a number was measured on travels with the record, because a score over normalized rows is not comparable with one over raw rows, and the pairing tool checks row identity, not just row count.

## What a stage judgement consists of

Stage verdicts are commands that can fail (nonzero exit), not prose in a report. The curve tooling (`reach_curve`, skill-curve suites) reads run records and step checkpoints to draw accuracy against reach: window, carry, summary budget, and chunk each get a column, and a point that dies takes its own row down with it instead of the table. Two scorer refusals recur: a run whose sink tiles the eval cannot model is refused (its geometry is outside what the scorer can express), while a truncation control (the same checkpoint scored at a deliberately shorter reach) is a legal comparison point, not an error. Compression counts as reach in these tables, so a run can buy window with summary tiles and the ladder can price the trade; a report that cannot say which compressor produced it is treated as no evidence at all.
## Checkpoint contents, exactly (`checkpoint(step, path)`)

```python
arm = dict(kw)                                   # live geometry overrides loaded kwargs
arm["window"] = model.window
arm["carry"] = getattr(model, "carry", model.win_kv)
arm["win_kv"] = model.win_kv
arm["tile"] = model.tile
arm["detach_carry"] = bool(getattr(model, "detach_carry", False))
state = {"model": model.state_dict(), "arm_kw": arm, "steps": a.steps,
         "base": a.ckpt, "step": step}
if a.use_index:
    state["index_state"] = {"table": ..., "seen": ..., "fp": ..., "pos": ..., "age": ...}
state["weights_sha256"] = weights_sha256(model)
torch.save(state, path)
print("saved %s at step %d (weights %s)" % (path, step, digest[:16]))
```

Three traps are encoded here. First, `arm_kw` starts from the run's kwargs and then **overrides window/carry/win_kv/tile from the live model**: a run that widens the window and writes back the kwargs it loaded produces a checkpoint claiming 128, and serving loads the claim, so the widened run would be audited and served as a 128-byte model. Second, trace format is detected from the data itself (first 200 lines of `train.jsonl` containing `" >> "` sets `arm["trace_format"] = 1`), because the format changes serving (grammar constraint stays off until the marker; both decode loops apply that hand-off through `_trace_handoff`) and must travel with the arm, not with an env var nobody remembers setting. Third, think configuration is recorded on the arm the same way (`arm["think"] = {mode, steps, anchor, random}`, plus `lo`/`hi` when they were set explicitly; serving otherwise falls back to the v6 quarter/half-depth defaults) when think mode is not off. Step files are named by `step_path`: `run.pt` becomes `run-step400.pt`, so a long run's steps never collide with the final output name.

## Intent data pipeline (`training/intent_data.py`)

Pairs are generated, not transcribed:

| Stage | Function | Role |
|---|---|---|
| Filler insertion | `fill(t, rng)` | Insert a filler word into an already-filled canonical (value instantiation happens inline in the generator). |
| Messification | `messy(base, rng)` | `_typo_first`, `_typo_value`, `_reorder`, `_pps` (multi-typo ladder), `_passive_cleft`: one-typo slips, value typos, argument reordering, passive/cleft frames. |
| Verification | `verify_combo(canon, kw)` | The filled canonical must still route/parse as intended (doorman check) before it becomes a pair; unverifiable fills are dropped, not shipped. |
| Cache key | `verify_key(canon, kw)` | Computes the verification cache key only; it performs no routing check. |
| Normalization | `norm_date`, `norm_time`, `_date_class`, `_time_class`, `_sub` | Feed verifier expectations (dates/times normalized for comparison; `_sub` is subset matching). Targets themselves are the raw fills. |
| Trace prefix | `trace_prefix(canon, kw)` | Builds the optional derivation prefix for trace-format targets (`derivation >> command`). |
| Self-check | `check_canonicals()` | Every battery template parses under one fixed fill, checked at data generation time only (the trainer does not run it). |

Cross-tool data derives specs from the registry (name-token claiming with substring guard, anchored fields) mirroring the bench runners exactly, so a registry template change regenerates its own training data. That derivation lives in `training/decoder_data.py`, not in `intent_data.py`. Exported capture rows (`{"text", "target"}`) join the same stream shape, which is why the Songe export needs no glue code: capture rows are already intent-data rows.
## The training loop, step by step

`_train_loop` reshuffles the short-stream order whenever the pointer reaches the end of the permutation (`torch.randperm`, seeded by torch's generator, which the recipe's `--seed` controls). Each step:

1. **Batch assembly.** `batch` short streams are sliced from the permutation as a `(batch, seq)` long tensor.
2. **Long mixing.** When a long pool exists, each row independently draws `pick.random() < long_share` (default 0.5, `pick` seeded `seed + 2`): long rows replace the short row wholesale (ids, loss mask, and pointer-aux targets together), never a second loss loop. With no `--long`, the mask is all ones and the arithmetic is exactly the pre-long recipe.
3. **Pointer warmup.** With `--ptr-only-steps N`, only `ptr_*` parameters carry gradients for the first N steps (trunk frozen, hidden state detached via `_ptr_detach_h`); at step N+1 the trunk unfreezes all parameters and prints `pointer warmup done at step <current step>: trunk unfrozen` on the first step past the warmup (step N+1 for `--ptr-only-steps N`).
4. **Per-step schedules.** Summary tiles follow `summary_schedule(step, cap, ramp)` when a ramp is set (otherwise the geometry's number stands, keeping earlier rungs' arithmetic bit-identical), the compression rate is sampled per step from `--summary-rates` when given (Activation-Beacon style: one checkpoint serves every rate it trained at, and the seeded `pick` makes the ratio sequence part of the reproducible recipe), and think K is sampled per step under `--think-random` with weights favouring small K (`[mx + 1 - k]`, K=1 the identity path).
5. **Loss.** Chunked path delegates to `chunked_loss(model, batch, mask, chunk, pidx)`; the full-forward path composes `masked_loss + recon_term + ptr_aux_term` explicitly (each term `None` when its weight is zero or it has no supervised positions, so unasked recipes stay bit-identical).
6. **Cadence.** Every 50 steps the step loss (plus reconstruction magnitudes with counts) prints with elapsed seconds; at `--save-every` multiples a step checkpoint writes; at `--val-every` boundaries and the final step, validation runs and reports.

Determinism note: `pick` (seed + 2) drives long-row draws, rate sampling, and think-K sampling from one stream, in that fixed per-step order, so a recorded seed reproduces the exact mixing sequence of a run, which the pairing tooling relies on when it compares row sets.

## Validation, exactly

`val_pass` pins think_steps (and naive n_passes) to the **serving** K for the measurement (a val number that moves with the training sampler cannot be compared across steps), then restores them. It scores: cross-entropy over the first 100 validation rows (packed single-example rows, next-byte loss, chunked forward under `no_grad` with the training chunk size so val does not hit a wall training avoided); exact-match decode over the first 30 rows via `decode_once`, comparing canonical tails only (both sides split on the last `" >> "`, so trace-format and plain targets score the same contract: the replayed proposal); and long CE over the first 40 long validation rows under their masks (`NaN` when no long pool exists, and `report` prints without the long clause in that case). Full decode accuracy over the whole validation set is deliberately **not** run per checkpoint (per-byte re-prefill decode is too slow); it is measured once after training by the eval harness. Think settings are restored after validation and the model returns to train mode, so validation never perturbs the sampler state a later comparison depends on.
## Loss composition, exactly

```python
# training/train_intent.py:masked_loss (verbatim core)
got = F.cross_entropy(logits[:, :-1].reshape(-1, 260).float(),
                      ids[:, 1:].reshape(-1), reduction="none")
got = got.view(ids.shape[0], -1)
weight = mask.float()
per_sample = (got * weight).sum(dim=1) / weight.sum(dim=1).clamp(min=1)
return per_sample.mean()
```

The docstring records why: a replayed short pair is scored on every one of its thousand-odd packed positions while a long document is scored on the thirty-five bytes of its answer, so position-averaging gives the document about three percent of the gradient and makes "the model cannot read" unfalsifiable (the recipe would have decided it before the model was asked). Per-sample means give each sample the same weight, and leave the short-only recipe bit-identical (equal scored positions per sample), which a gate holds.

`chunked_loss` reproduces that arithmetic with the forward cut into graph boundaries. The measured reason: the peak of a step is 17 to 40 MB for every tile of graph it holds, so 8,192 bytes in one call dies at 7 GiB where the same window cut into 1,024-byte pieces costs 0.78 GB. Near-neutrality is measured, not asserted (the trainer help records one-call 4.465889 against 4.451546 cut at 128 and 4.449511 at 256 at seq 512, about 0.3% more reach from the cut, and states the neutral-by-construction claim was wrong): per-sample reach (`mask.sum(dim=1)`) is counted **before** the model runs, each chunk covering `[at, to)` scores targets `at+1..to` through all of its logits (every target exactly once, no overlap), each chunk contributes its share of the same per-sample mean, and backward runs per chunk so no chunk's graph outlives its own share. `chunked_logits` is the matching inference-side cut used by validation.

The chunked path joins recon/aux into each chunk's backward the same way, but its returned total is cross-entropy shares only, so the reported loss column never silently includes the extra terms. The full-forward path composes three terms explicitly: `masked_loss` (or the chunked equivalent), plus `recon_term` when a reconstruction weight is set (detached parts reported with counts), plus `ptr_aux_term` when `--ptr-aux-weight` is nonzero (direct pointer CE at known value-source positions, `None` when no supervised positions exist, so unasked recipes stay bit-identical). The printed loss column stays cross-entropy for comparability across runs; the reconstruction magnitude prints beside it with its position count, because a weight cannot be tuned against a number nobody printed.
## chunked_loss: the memory contract in full

```python
# training/train_intent.py:chunked_loss (docstring, verbatim substance)
"""One step's loss with the forward cut into graph boundaries.
A window is not a call. The peak of a step is 17-40 MB for every tile of
graph it holds, so 8,192 bytes in one call dies at 7 GiB where the same
window cut into 1,024-byte pieces costs 0.78 GB. The cut is worth having
only if it is loss-neutral, so this reproduces masked_loss rather than
approximating it..."""
```

Mechanics that make it loss-neutral rather than loss-close:

- Per-sample reach (mask sums) is counted **before** the model runs, so chunk shares are computed against the same denominators `masked_loss` uses.
- Logits at position p predict byte p+1, so a chunk covering `[at, to)` scores targets `at+1..to` through **all** of its logits, and the next chunk starts at `to`: every target scored exactly once, no overlap, no gap. The final in-window byte is scored as a target from the previous position's logit in both paths; only a byte after the window has no scorer.
- Backward runs per chunk, so no chunk's graph outlives its own share; peak memory tracks one chunk's graph plus retained state, not the whole window's.
- Inference side (`chunked_logits`) applies the same cut with `no_grad`, which is what validation uses so a val window does not hit the wall the training step avoided.

When `--chunk` is 0 the full-forward path runs instead (one call, explicit term composition). The choice is recorded in the run record (`chunk` field beside `tile` and `peak_gb`), because two runs that differ in chunking are not comparable by headline loss alone if the memory term bound differently.

## summary_schedule: the ramp rule

```python
def summary_schedule(step, cap, ramp=0):
    cap = int(cap or 0)
    if cap <= 0:
        return 0                      # a zero cap stays zero, never a carried empty slot
    ramp = int(ramp or 0)
    if ramp <= 0 or step >= ramp:
        return cap                    # no ramp asked: the cap, unchanged from step 1
    grown = 1 + (cap - 1) * max(0, int(step) - 1) // max(1, ramp - 1)
    ...
```

The rationale is recorded in the docstring (Proteus): a static bottleneck lets early bytes sit in the state before the compressor can write anything worth carrying, so the budget is held tight while it learns and opened afterwards at no extra cost. The schedule only applies when a ramp was asked for; unasked runs keep the exact arithmetic every earlier rung was measured with. Combined with per-step rate sampling (`summary_rates`), one checkpoint can serve every (tiles, rate) combination it trained under, which is what makes the reach ladder in [Inference tiers](tiers.md) priceable from a single run's checkpoints.
