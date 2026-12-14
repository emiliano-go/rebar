# The model

What the file is, what it does, and how to load it yourself.

## The download

| | |
|---|---|
| File | `rebar-intent-v3d.pt` |
| Where | [release v0.1.0](https://github.com/emiliano-go/rebar/releases/tag/v0.1.0) |
| Size | 12,364,092 bytes |
| sha256 | `fe88fad2339a96f78661b7c51db7167a629b8c4c3c03e425e3428feeb12494fb` |
| Parameters | 3,079,826 |
| Licence | MIT, same as this repository |

The published arm is the intent decoder: the part that reads a messy request
and proposes a canonical command. It is the only part of the system that has
to be a neural network. The base language model it was fine-tuned from is not
published yet, and you do not need it: the arm is a complete model.

## What it is

A byte-level transformer, not a token-level one. Its vocabulary is the 256
byte values plus a few control ids, so any input is valid input: accented
names, emoji, code, a language it has never seen. There is nothing to
tokenise, so there is nothing to get wrong at the boundary.

| Setting | Value |
|---|---|
| Width | 128 |
| Layers | 8 |
| Heads | 4, over a 128-byte window |
| Feed-forward | SwiGLU, 4x, no biases |
| Position | rotary, on the fly |
| Memory | 4-level hierarchy with learned gates |
| Experts | shared pool, one per layer |
| Window | 128 bytes, carried keys, no T x T mask |

## What it does, and what it refuses to do

Each setting above is a measurement instead of a preference: [why.md](../start-here/why-rebar.md)
gives the number behind the window, the byte vocabulary and the size.

It proposes. That is the whole job. A proposal is a string like
`add milk to my shopping list`, decoded under a grammar so it cannot emit a
shape the pipeline does not understand. It is then replayed through four
gates:

| Gate | What it enforces |
|---|---|
| Abstain | The rules answer everything they can; the network never replaces them |
| Constrain | Decode runs under a finite state machine, with strict UTF-8 continuation |
| Echo | Proposed values must copy your words: numbers exact, words within an edit distance |
| Replay | The proposal re-runs validators, confirm gates, access rules and the journal |

A proposal that fails any gate leaves the original refusal standing. That is
why "it cannot make things up" is a property of the arrangement rather than a
promise about the network.

## Limits, stated plainly

- One tool and one action per request. It is not a planner.
- Requests longer than 120 bytes are out of scope and abstain.
- English command templates. Other languages work at the byte level but are
  not trained for.
- No multi-turn state. Each request is decoded alone.
- It will not invent a value to be helpful, which means it abstains more than
  a large model would. That is the trade.

## Load it yourself

```python
import sys
sys.path.insert(0, "model")
from loader import load_arm, describe

print(describe("models/rebar-intent-v3d.pt"))
model, ck = load_arm("models/rebar-intent-v3d.pt")

import torch
ids = torch.tensor([[b for b in b"add mlik to my shopping list"]])
with torch.no_grad():
    logits = model(ids)
print(int(logits[0, -1].argmax()))   # the next byte
```

That is the raw model: next-byte prediction. For anything useful, go through
`organ/decoder.py` (via the `tool_system/intent_decoder.py` shim), which adds the grammar, the copy gate and the
replay, and is what the service actually calls.

```python
import sys
sys.path.insert(0, "tool_system")
import intent_decoder
print(intent_decoder.decode("add mlik to my shopping list"))
```

## Training speed: the CPU path and the GPU path

The model is 3.1M parameters and byte-level, so training cost is
per-byte and either path works; they differ in which levers apply.
Measured 10/12/26 on the reference box (16 threads, seq 2048,
batch 1 baseline 0.95s/step):

**Slow path, CPU, universal.** fp32, no autocast, no compile (both
measured catastrophic on CPU: bf16 autocast 187s/step emulated,
torch.compile 39s/step). Batch does not help throughput (linear,
already thread-saturated). The one big lever is **length bucketing**:
fit `--seq` to the corpus maximum instead of a fixed 2048, at
seq512 the same step costs 0.18s/example-equivalent (5.6 seq/s vs
0.9). Chunked loss (`--chunk 512`) or full forward are equivalent
here; checkpointing off. Expect ~0.5-0.9s/step at bucketed lengths:
a 4,000-step fine-tune is roughly an hour.

**Fast path, GPU.** Batch 8-32 at the bucketed seq (occupancy),
bf16 autocast *with* torch.compile (bf16 alone can be slower than
fp32 from conversion overhead; together 1.14-1.24× in production
reports), TF32 matmul precision on Ampere+, gradient checkpointing
off when activations fit (recompute costs ~30% FLOPs), full forward
instead of per-chunk backward. Expected 2-3× over the naive
batch-1/fp32/checkpointed baseline on a weak GPU. The trainer does
not expose bf16/compile switches yet, adopt them only behind the
cost-probe protocol in the decoder-generalization plan (§8):
throughput arms × loss-parity gate on the target hardware.

Hardware-independent rules for both paths: bucket `--seq` to the
corpus, keep rendered prompts terse (every byte is compute at byte
level), and lengthen sequence length as a curriculum rather than
starting at the maximum.

## Provenance

| | |
|---|---|
| Base | `rebar8_v6_clean`, the 3.1M byte model |
| Fine-tune | 4,000 steps on pairs of messy input and canonical command |
| Data | Generated from the tool registry and the battery, so a template change regenerates it |
| Gates at release | 159 of 170 recall, 18 of 18 precision on the frozen battery |
| Determinism | Argmax with no sampling, so the same input gives the same command |

## Where the numbers come from

Everything in the table above was measured on a Ryzen machine with no GPU:
1.2 ms for a routed request over 200 calls, about 200 ms for a repair decode
over six texts, 14.8 MB resident for the rules layer, and about 39 MB for the
decoder above a 518 MB PyTorch baseline.
