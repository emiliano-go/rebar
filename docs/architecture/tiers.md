# Tiers of inference

REBAR answers in tiers. Tier 0 is the engine: deterministic code over the owner's records, with no model involved. A sentence the engine cannot read may reach tier 1, the optional intent decoder, a byte-level model loaded from a checkpoint. The process reports the tier it is running, and every figure on this page is printed by a script in this repository rather than typed from a run.

## The ladder

| tier | what answers | needs |
|---|---|---|
| 0 | the engine alone | nothing beyond Python |
| 1 | the engine, then the intent decoder | torch and a checkpoint |

## Bare-metal host specifications

The processor figures on this page come from two bare-metal Linux hosts. Unless a table says otherwise, it is host A. Neither CPU table links a GPU runtime.

| host | CPU | cores / threads | clock | memory | GPU | OS / kernel | CPython |
|---|---|---|---|---|---|---|---|
| A | AMD Ryzen 7 5800X | 8 / 16 | up to 4.85 GHz | 32 GB installed (31 GiB usable) | NVIDIA RTX 3070 (GPU probe only) | Linux 7.3.5-arch1-1, x86_64 | 3.14.10 |
| B | Intel Core i5-4210U | 2 / 4 | 1.70 GHz | 7.8 GB RAM, 4.0 GB swap | integrated only, not used | Ubuntu 24.04.5, kernel 6.8 | 3.12.3 |

Both tiers run on the processor, and [why.md](../start-here/why-rebar.md) gives the measurement behind that: on host A, with its RTX 3070 present, the deployment's decode loop runs 684 tokens/s on the processor and 61 on the card, and its resident set is 59 MB against 1,381 MB.

Tier 0 is the default. Tier 1 is enabled with `REBAR_DECODER=1` and `REBAR_INTENT_CKPT=<path>`. `GET /healthz` and `GET /v1/rebar/cost` report the tier the process is in, read from the process rather than from the unit file: a checkpoint that is named and a checkpoint that is loaded are different states, and only the second can answer anything.

## Accuracy

`tool_system/bench.py` runs twenty-seven questions with known answers over five families:

| family | what it scores |
|---|---|
| `unseen_tool` | a tool declared from the contract alone, with no code written for it |
| `figures` | arithmetic that must also survive `verify.py`, so right and checkable are one score |
| `personal_memory` | facts taught through the product's own entry point |
| `honesty` | refusals that must name the reason the contract gives |
| `beyond_engine` | sentences the engine cannot read, which must be refused honestly and not guessed at |

```
PY=/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python
REBAR_DECODER=0 $PY tool_system/bench.py --repeat 5
REBAR_DECODER=1 REBAR_INTENT_CKPT=/data/ornith-byte/rebar8_intent_v3d.pt \
  $PY tool_system/bench.py --repeat 5
```

| tier | checkpoint | cases | pass | declared gaps | wall | warm p50 | warm p95 |
|---|---|---|---|---|---|---|---|
| 0 | absent | 27 | 27 | 0 | 70.0 ms | 2.9 ms | 3.1 ms |
| 1 | present | 27 | 27 | 0 | 9296.1 ms | 3.7 ms | 4.1 ms |

The warm columns are the personal memory family asked five more times in the same process. The first pass pays for loading torch and the checkpoint, and without a second pass that would read as if every question cost it. Tier 0 measures `[3.1, 3.0, 2.7, 2.6, 2.9]` ms and tier 1 `[4.1, 3.6, 3.4, 3.8, 3.7]` ms, so a warm answer costs about three milliseconds either way and the spread is under a millisecond.

Cost per family, which is what a total hides:

| family | tier 0 ms/case | tier 1 ms/case | asks of the model | answers it shaped |
|---|---|---|---|---|
| `unseen_tool` | 8.1 | 10.7 | 0 | 0 |
| `figures` | 1.0 | 1.3 | 0 | 0 |
| `personal_memory` | 1.2 | 1964.0 | 2 | 0 |
| `honesty` | 0.8 | 1.1 | 0 | 0 |
| `beyond_engine` | 1.0 | 136.8 | 7 | 0 |

The 1964.0 is not what a question costs: it is the one-time load landing on the first family that asks for the model, 7856 ms across four questions. Every family reports the decoder's own counters before and after it, so a family at zero never asked, and the `asks` column is a number the decoder produced rather than one this page chose. Tokens are not reported, because neither the engine nor a byte-level model speaks them, and `bench.py` says so instead of printing a zero. `tool_system/bench_cost_test.py` holds 16 gates over the report, including that a family claiming no model asks agrees with those counters and that every case is accounted for by the path that shaped it.

## Memory

| what answers | resident high-water | measured by |
|---|---|---|
| tier 0, the engine alone | 22 MB | `footprint_test.py`, its own process |
| tier 1, torch | 528 MB | `footprint_test.py`, a child process |
| tier 1, the Rust decoder | 54 MB | `throughput_test.py`, a child process |
| the served organ, Rust decoder | 55 MB | the running service's `/proc/<pid>/status` |

The weights are 11.8 MB of every one of these; the factor of ten between the two tier-1 rows is the runtime that executes them. Each figure is the process's own resident set, reported by the bench's `tier` block as `rss_mb` and by the service's `GET /healthz` as `rss_mb`, and the two torch figures drift a few percent between runs because glibc's arenas do, which is why the wheel comparison below carries the pair it was measured with.

`tool_system/footprint_test.py` measures the engine and the model in separate processes, because a process that has already imported torch cannot say what the engine costs on its own. It gates that property rather than asserting it: after the engine has answered its ordinary shapes, `torch` is not in `sys.modules`.

What the torch tier's resident set is made of:

| what | resident |
|---|---|
| `import torch` alone, before any weights | 505 MB |
| torch and the checkpoint | 528 MB |
| the checkpoint on disk | 11.8 MB |
| `libcublasLt.so.13` | 60.8 MB |
| `libtorch_cpu.so` | 52.0 MB |
| `libnvrtc.so.13` | 27.5 MB |
| `libnvJitLink.so.13` | 24.8 MB |

Those libraries are the cost: the deployment's wheel is `2.14.0+cu130` and about a hundred and fifty megabytes of the resident set is GPU machinery that never executes. A CPU-only wheel of the same library:

| build | torch | resident with weights | first decodes | repairs |
|---|---|---|---|---|
| `2.14.0+cu130` | CUDA | 566 MB | 137, 187, 252 ms | the same three |
| `2.15.0+cpu` | CPU only | 285 MB | 108, 145, 192 ms | identical |

## The Rust decoder

`decoder-rs/` is the same arithmetic without the runtime that dwarfs it: eight blocks of windowed attention with four sink slots per head, the tile-keyed bank on the blocks that declare `exact`, the four-level delta rule with its GDN-2 erase and write gates, the shared four-expert pool with top-2 routing, and the `zp` mix of the layers' tile means. About 10,700 lines of Rust with one dependency (`gemm` 0.19), in f32, one block pass per byte over a window of 128 carried keys by default.

It is the deployment path: the service selects it when a dump exists that was made from the exact checkpoint it was told to serve.

Measured on host A (AMD Ryzen 7 5800X):

| | torch | Rust |
|---|---|---|
| per token, window full (200 keys) | 8.3 ms, 121 tk/s | 1.1 ms, 892 tk/s |
| per token, window still short | 6.5 ms, 154 tk/s | 0.43 ms, 2,353 tk/s |
| a 257-byte prompt, cold | 67.8 ms | 110.4 ms |
| resident set, process high-water | 555 MB | 54 MB |
| imported runtimes | torch, numpy | the C library |

Both backends are measured on the same machine by `tool_system/throughput_test.py`, which reports prefill and decode separately and measures each backend in its own process. The port's wide path is selected at run time by asking the processor, so the same binary runs where the instructions are absent, four wide, in f64.

## The window, and what a longer one costs

The window was one number for every dump, `128`, until it became `RB_WINDOW`. It is the one setting a small machine pays for by the byte, so its price is measured rather than derived: `decoder-rs/src/bin/bench.rs` prefills past the window, so the mask actually fills and every row below is the real model.

Measured on host A (AMD Ryzen 7 5800X):

| window | decode per byte | tok/s | resident |
|---|---|---|---|
| 128 | 1.17 ms | 857 | 28.6 MB |
| 1,024 | 1.23 ms | 811 | 35.6 MB |
| 2,048 | 1.85 ms | 542 | 43.2 MB |
| 4,096 | 3.11 ms | 322 | 59.5 MB |
| 16,384 | 10.91 ms | 92 | 155.2 MB |

`RB_WINDOW=16384 ./target/release/bench <dump.rs.bin> 16384 8` reproduces the last row here, and `rb_window()` lets a caller assert the window it got rather than assume agreement with what it set.

Three things follow. Up to about a thousand keys the window is nearly free, because the carried keys still fit a cache. Past that each key costs about 0.62 us, which is memory rather than arithmetic, and the cost stays linear all the way to 16,384. At 16k a 128-byte request is roughly 1.4 seconds, nine times the same request at 128, with a 155 MB resident set. None of it is paid unless the window is widened; the first row is the shipped default.

## What a GPU port has to beat

`decoder-rs/gpu/probe.cu` measures the two things a specification sheet cannot: what a launch costs, and what a pass over the weights costs when every generated byte needs its own, because at batch one nothing is reused.

| what | measured on an RTX 3070 |
|---|---|
| one empty launch | 1.71 us, or 0.67 us inside a captured graph |
| 12.37 MB read back | 43.07 us, 287 GB/s of the card's 448 |
| nine dependent kernels over 12.37 MB | 85.0 us per byte, 78.3 when graphed |
| launch share of that budget | 18 percent plain, 8 percent graphed |

The port is therefore bandwidth-bound and not launch-bound, which decides the design: a captured graph per byte rather than a cooperative kernel, since the graph already puts launches below a tenth of the budget and cooperative launch buys nothing on top of it. 78 us per byte is 12,772 tokens/s and fourteen times the CPU port at the same window, and the 43 us floor means what remains after the port exists is vectorised loads rather than plumbing.

The weights plus a 16k window need about 150 MB, so a 4 GB card has twenty-five times the room this needs and never becomes the constraint. Bandwidth is the axis that separates cards, not capacity.


Identical proposals, gated rather than claimed:

- `tool_system/decoder_rs_test.py` runs fourteen sentences through both backends, free and grammar-constrained, and requires every proposal to match.
- It compares prefill logits position by position: the budget is 5e-02, after `gemm`'s blocked summation drifted worst-case to 2.63e-02 (the hand kernel's worst was 4e-05), and it requires the same token to win at every position.
- An interpreter without torch runs the other half, which requires the port to answer, answer twice the same, and not carry one question's window into the next.

Building the dump after a retrain:

```
python3 tool_system/dump_decoder_weights.py /data/ornith-byte/rebar8_intent_v3d.pt
cd decoder-rs && cargo build --release
```

The dump writes `<checkpoint>.rs.bin` beside the checkpoint plus a sidecar carrying its size and mtime. A checkpoint whose sidecar does not match selects the torch path, so a retrained model cannot be answered from the previous model's arithmetic. `REBAR_DECODER_BACKEND=torch` pins the torch path, and `REBAR_DECODER_RS_LIB` moves the library.

## A second machine (host B: Intel Core i5-4210U)

The tables above are host A. The same harness run on host B (the Intel Core i5-4210U laptop in the host table): `python3 tool_system/footprint_test.py` on a copy of this tree.

| tier | resident | p50 money / list / count / refusal / small talk |
|---|---|---|
| 0, the engine alone | 20 MB, 40 MB under the system interpreter | 1.4 / 2.4 / 3.1 / 0.3 / 0.1 ms |
| 1, the Rust decoder | 52 MB, of which the weights are 11.8 MB | 3.0 ms per generated byte on a full window, 337 tok/s |
| 1, `torch 2.15.0+cpu` | 269 MB, of which `libtorch_cpu` is 48.1 MB and the weights 11.8 MB | first decodes 259, 372, 113 ms |

Throughput, by `tool_system/throughput_test.py` on the same copy of the tree. `prefill` is the prompt in one pass and `decode` is one pass per generated byte, measured on a window that is still short and on one that is full:

| backend | window | prefill tk/s | decode tk/s | resident |
|---|---|---|---|---|
| the Rust decoder | 33 bytes | 716 | 561 | 52 MB |
| the Rust decoder | 257 bytes | 737 | 337 | 52 MB |
| `torch 2.15.0+cpu` | 33 bytes | 1,364 | 81 | 267 MB |
| `torch 2.15.0+cpu` | 257 bytes | 1,797 | 65 | 267 MB |

The port decodes five to seven times faster here and holds a fifth of the resident set. Torch still prefills faster, by a factor of 1.9 to 2.4, because a prompt is one batched matmul while the port walks it a token at a time. Decode is the part a person waits on, since a proposal is a few dozen generated bytes after a prompt of similar length: at these figures a forty-byte proposal costs 56 ms of prefill and 71 ms of decode on the port, and 29 ms and 494 ms under torch.

Both tiers fit with nothing tuned: the engine is a rounding error on 7.8 GB and the model is under one percent of it. A 1999-class machine is not measured here and this page does not claim one. At 52 MB with the port the model is no longer the tier that a machine of this class would rule out on memory, which it was at 269 MB; on time, 337 tk/s decodes a forty-byte proposal in about an eighth of a second. Two runs on this machine agreed at the full window and within twelve percent at the short one; the figures above are one run each.

## What the model buys

The `beyond_engine` family puts questions outside the engine's vocabulary in front of both tiers:

| tier | cases | pass | wall | ms/case | asks of the model |
|---|---|---|---|---|---|
| 0 | 10 | 10 | 10.4 ms | 1.0 | 0 |
| 1 | 10 | 10 | 1367.5 ms | 136.8 | 7 |

Identical scores, 131 times the time on that family. Across the whole suite tier 1 asked the model nine times, two in `personal_memory` and seven here, and not one ask changed an answer, a status or a reason: `proposed_by` was never set and `adopted` is zero for every family. Over the suite that is 9296.1 ms against 70.0 ms, 133 times, for the same 27 of 27.

On this checkpoint, therefore, tier 1 has no measurable benefit on twenty-seven questions and ten oblique phrasings, and costs about two seconds of loading plus roughly a hundred and forty milliseconds for every sentence the decoder has not seen before. It stays off by default.

The cache is not the problem: repeating one sentence gives `hits` 1, 2, 3 with `misses` staying at 1, so a phrase is paid for once and then served from the cache. The cost is per *novel* sentence, which for a person using ordinary language is most of them.

## What would change that

- A decoder trained on the phrasings that fail. Every case's reason is recorded in the `BENCH-JSON` line, so the training data for that is a column of the report rather than a guess about what people type.
- A family where the engine's lexicon is thin and the decoder's proposal is accepted. None of the twenty-seven is such a case; the closest are the refusals in `beyond_engine`, which are refused at both tiers.

## Reporting against the live process

`GET /v1/rebar/cost` reports turns split by the path that answered them: `modelTurns` against `engine` turns, with `decoderProposed` separately, in bytes and wall time, with the tier the process is in. A phrasing the decoder has not seen wakes the model before the engine gets its turn, so the first request after a restart can be charged to the decoder with `misses: 1` and still be answered deterministically as `Total: 828`; the split is reported there rather than argued about here.

A decoder run whose proposal is discarded has no cost category of its own in the turn report. It is visible only as a family that asked for the model with a zero in `adopted`.

## Where the figures live

- `tool_system/bench.py` prints the tables and a `BENCH-JSON` line, and fails on any undeclared failure.
- `tool_system/footprint_test.py` reports each tier's resident set and latency per question shape from its own process, and compares two interpreters when `REBAR_FOOTPRINT_ALT_PY` names a second one. It runs in `sweep.py`.
- `tool_system/decoder_rs_test.py` gates the Rust decoder against the torch reference on proposals and logits, and runs in `sweep.py`.
- `tool_system/throughput_test.py` reports prefill and decode tokens per second for each backend in its own process, with the resident set, and runs in `sweep.py`.
- `tool_system/dump_decoder_weights.py` writes the Rust decoder's weights and the sidecar that ties them to one checkpoint.
- `GET /v1/rebar/cost` reports live turns split by the path that answered them, with bytes and wall time, the tier the process is in and the decoder's backend.
