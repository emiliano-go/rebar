# The model

What the file is, what it does, and how to load it yourself.

## The download

| | |
|---|---|
| File | `rebar-intent-v3d.pt` |
| Where | the `v0.1.0` release of [`emiliano-go/rebar`](https://github.com/emiliano-go/rebar/releases). No release was published when this page was checked (19/12/26); a development checkout carries the arm at `models/rebar-intent-v3d.pt`, which is the file these numbers describe. |
| Size | <!--m:model.checkpoint_bytes-->12,364,092<!--/m--> bytes |
| sha256 | `fe88fad2339a96f78661b7c51db7167a629b8c4c3c03e425e3428feeb12494fb` |
| Parameters | <!--m:model.parameters-->3,079,826<!--/m--> (`model.parameters()`; the loader's `describe()` prints <!--m:model.state_elements-->3,079,954<!--/m--> state elements including buffers, which is why the demo header and the release table differ by <!--m:model.rope_buffer_values-->128<!--/m-->) |
| Licence | MIT, same as this repository |

The published arm is the intent decoder: the part that reads a messy request and proposes a canonical command. It is the only part of the system that has to be a neural network. The base language model it was fine-tuned from is not published yet, and you do not need it: the arm is a complete model.

## What it is

A byte-level transformer, not a token-level one. Its vocabulary allocates 260 ids (256 byte values plus EOT at id 256; the vocabulary is padded to 260, and only EOT is used as a control id in serving), so any input is valid input: accented names, emoji, code, a language it has never seen. There is nothing to tokenise, so there is nothing to get wrong at the boundary.

| Setting | Value |
|---|---|
| Width | <!--m:model.width-->128<!--/m--> |
| Layers | <!--m:model.layers-->8<!--/m--> |
| Heads | <!--m:model.heads-->4<!--/m-->, over the shipped arm's <!--m:window.attention.default_bytes-->128<!--/m-->-byte window |
| Feed-forward | SwiGLU, 4x, no biases |
| Position | rotary, on the fly |
| Memory | 4-level hierarchy with learned gates |
| Experts | one shared 4-expert pool (top-2 routing, per-layer routers) |
| Window | <!--m:window.attention.default_bytes-->128<!--/m--> bytes on the shipped arm (<!--m:window.attention.trained_bytes-->2,048<!--/m--> on the long profile), carried keys, per-tile causal mask |

## What it does, and what it refuses to do

Each setting above is a measurement instead of a preference: [why.md](../start-here/why-rebar.md) gives the number behind the window, the byte vocabulary and the size.

It proposes. That is the whole job. A proposal is a string like `add milk to my shopping list`, decoded under a grammar so it cannot emit a shape the pipeline does not understand. It then faces the floor, gate, and replay checks (the complete ordered funnel, including pre-replay near-name and claimed-tool checks, is in [The decoder](decoder.md)):

| Gate | What it enforces |
|---|---|
| Abstain | The rules answer everything they can; the network never replaces them |
| Constrain | Decode runs under a finite state machine, with strict UTF-8 continuation |
| Echo | Proposed values must copy your words: numbers exact, words within an edit distance |
| Replay | The proposal re-runs validators, confirm gates, access rules and the journal |

A proposal that fails any gate leaves the original refusal standing. That is why "it cannot make things up" is a property of the arrangement rather than a promise about the network.

## Limits, stated plainly

- One tool and one action per request. It is not a planner.
- Requests longer than <!--m:model.max_request_bytes-->120<!--/m--> bytes are out of scope and abstain.
- English command templates. Other languages work at the byte level but are not trained for.
- No multi-turn state. Each request is decoded alone.
- It will not invent a value to be helpful, which means it abstains more than a large model would. That is the trade.

## Load it yourself

```python
import sys
sys.path.insert(0, "model")
from loader import load_arm, describe

print(describe("models/rebar-intent-v3d.pt"))
model, ck = load_arm("models/rebar-intent-v3d.pt")  # builds from arm_kw incl. use_index=False for this arm

import torch
ids = torch.tensor([[b for b in b"add mlik to my shopping list"]])
with torch.no_grad():
    out = model(ids)
logits = out[0] if isinstance(out, tuple) else out   # Rebar6 returns a tuple
print(int(logits[0, -1].argmax()))   # the next byte
```

That is the raw model: next-byte prediction. For anything useful, go through `organ/decoder.py` (via the `tool_system/intent_decoder.py` shim), which adds the grammar, the copy gate and the replay, and is what the service actually calls.

```python
import sys
sys.path.insert(0, "tool_system")
import intent_decoder
print(intent_decoder.decode("add mlik to my shopping list"))
```

## Training speed: the CPU path and the GPU path

The model is <!--m:model.parameters|M1-->3.1M<!--/m--> parameters and byte-level, so training cost is per-byte and either path works; they differ in which levers apply. Measured 10/12/26 on the reference box (16 threads, seq 2048, batch 1 baseline <!--m:training.baseline_s_per_step-->0.95<!--/m-->s/step); these training figures are recorded from that run and were not re-measured on 17/12/2026:

**Slow path, CPU, universal.** fp32, no autocast, no compile (both measured catastrophic on CPU: bf16 autocast 187s/step emulated, torch.compile 39s/step). Batch does not help throughput (linear, already thread-saturated). The one big lever is **length bucketing**: fit `--seq` to the corpus maximum instead of a fixed 2048, at seq512 the same step costs <!--m:training.seq512_s_per_example-->0.18<!--/m-->s/example-equivalent (<!--m:training.seq512_examples_per_s-->5.6<!--/m--> seq/s vs <!--m:training.baseline_examples_per_s-->0.9<!--/m-->). Chunked loss (`--chunk 512`) or full forward are equivalent here; checkpointing off. Expect ~0.5-0.9s/step at bucketed lengths: a 4,000-step fine-tune is roughly an hour.

**Fast path, GPU.** Batch 8-32 at the bucketed seq (occupancy), bf16 autocast *with* torch.compile (bf16 alone can be slower than fp32 from conversion overhead; together 1.14-1.24× in production reports), TF32 matmul precision on Ampere+, gradient checkpointing off when activations fit (recompute costs ~30% FLOPs), full forward instead of per-chunk backward. Expected 2-3× over the naive batch-1/fp32/checkpointed baseline on a weak GPU. The trainer does not expose bf16/compile switches yet, adopt them only behind the cost-probe protocol in the decoder-generalization plan (§8): throughput arms × loss-parity gate on the target hardware.

Hardware-independent rules for both paths: bucket `--seq` to the corpus, keep rendered prompts terse (every byte is compute at byte level), and lengthen sequence length as a curriculum rather than starting at the maximum.

## Provenance

| | |
|---|---|
| Base | `rebar8_v6_clean.pt`, the <!--m:model.parameters|M1-->3.1M<!--/m--> byte model |
| Fine-tune | <!--m:training.finetune_steps-->4,000<!--/m--> steps on pairs of messy input and canonical command |
| Data | Generated from the tool registry and the battery, so a template change regenerates it |
| Gates on the frozen battery | <!--m:training.battery_recall-->169<!--/m--> of 170 recall, <!--m:training.battery_precision-->18<!--/m--> of 18 precision (see `tool_system/paraphrase_battery.py`) |
| Determinism | Argmax with no sampling, so the same input gives the same command |

## Where the numbers come from

Re-measured on 17/12/2026 (the Rust decoder high-water on 18/12/2026) on an AMD Ryzen 7 5800X (8 cores / 16 threads, up to 4.85 GHz, 32 GB RAM, Linux 7.3.5-arch1-1, CPython 3.14.10) with no GPU used: <!--m:memory.tier0_rss_mb-->46<!--/m--> MB resident for the rules layer (`footprint_test.py`), <!--m:memory.torch_import_mb-->232<!--/m--> MB for `import torch` alone and <!--m:memory.torch_ckpt_mb-->251<!--/m--> MB with the checkpoint (`footprint_test.py`), and <!--m:memory.rust_decoder_high_water_mb-->36<!--/m--> MB high-water for the Rust decoder (`throughput_test.py`). Earlier latency figures (1.2 ms for a routed request over 200 calls, about 200 ms for a repair decode over six texts) are recorded history and were not re-measured here.
## Grafts, the persistent index, and the v6 additions

The base shape above is `Rebar5`/`Rebar6` (`model/v6.py` over `model/v5.py`). Around the blocks sit **grafts**, each with a learned identity gate (`GraftGates`, `alpha_open`): the memory bank, the persistent index, the slow (carry) path, the MoE pool, and zero-point normalization (`zp`). A graft that is off contributes identity, and switching one on in training cannot change the shape of a checkpoint that loads without it, because gates are built for every graft the checkpoint actually carries.

- **PersistentIndex** (`model/v6.py`): a cross-stream table (default 2^18 slots, 1-way or 2-way set-associative) whose snapshots persist across training steps and stream boundaries, so reads can retrieve content written by earlier streams: the far-retrieval regime. A slot only counts as a hit when its stored fingerprint matches the query key (`pack_keys`: trailing 8- or 16-gram folded in base 261 (the 16-byte key mixes two base-261 8-gram folds via an avalanche mix) to stay injective past the 260-symbol vocabulary), so two colliding 8-grams cannot read each other's snapshots. The table also stores **position** per slot ("where, not just what"), because a span that can be re-read needs its offset, not only its vector. Training synthesizes retrieval events at log-uniform distances (64 to 8192 bytes, at least 30% beyond 2048) so far reads are exercised, not accidental. Serving doctrine for the shipped intent arm: train and infer with the index off for production answering; skill lives in weights, and the index exists for analysis.
- **Predictive-coding head**: `pc_head` with `k_ahead = 4` grades the bank readout on predicting four tiles ahead, forcing carried state to hold information forward instead of only reconstructing the past.
- **Sleep loop**: offline recurrent passes replay bank entries into the delta-rule memory levels (the fast weights), after which the bank is replayed (compression of the carry happens separately at the tile join, `compress_carry`); the levels are the persistent fast weights, the bank is the episode store.
- **Copy bias and pointer head** are described in [The decoder](decoder.md#the-pointer-head-and-the-copy-bias): `copy_beta` (learned scalar, init 30.0) for the hardwired induction bias, and `ptr_q`/`ptr_k`/`ptr_gate` with a zero-initialized gate (neutral 0.5 mix) plus a trained temperature (`ptr_temp`, init 8.0).

Loader pattern used for the arms:

```python
arm_kw = ck.get("arm_kw") or {}
kw = dict(levels=4, gdn2=True, use_index="index_state" in ck, exact_every=4,
          moe=True, zp=True, window=int(arm_kw.get("window", 128)))
for _k in ("levels", "gdn2", "exact_every", "moe", "zp", "tile"):
    if _k in arm_kw:
        kw[_k] = arm_kw[_k]
if int(arm_kw.get("pointer_head", 0) or 0):
    kw["pointer_head"] = 1        # built before load, or strict=False silently drops ptr_*
m = (Rebar7 if any(str(k).startswith("copy_gate.") for k in ck["model"]) else Rebar6)(
    d=int(arm_kw.get("d", 128)), layers=int(arm_kw.get("layers", 8)), **kw)
m.load_state_dict(ck["model"], strict=False)
for _n, _v in (ck.get("gates") or {}).items():   # trained graft gate values, by name
    if _n in m.gates.names:
        m.gates.open_(_n, value=_v)
```

`strict=False` is load-bearing, not sloppy: graft parameters exist exactly when the training configuration built them, so a checkpoint trained without the pointer head loads into a model built without one, and a checkpoint trained with it loads its `ptr_*` weights by name. Warm restarts that widen a model therefore build the new grafts (pointer, summary, copy) before loading, or the new weights would be silently re-initialized.
