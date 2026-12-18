# Tiers of inference

REBAR answers in tiers. Tier 0 is the engine: deterministic code over the owner's records, with no model involved. A sentence the engine cannot read may reach tier 1, the optional intent decoder, a byte-level model loaded from a checkpoint. The process reports the tier it is running, and every figure on this page is printed by a script in this repository rather than typed from a run.

## The ladder

| tier | what answers | needs |
|---|---|---|
| 0 | the engine alone | nothing beyond Python |
| 1 | the engine, then the intent decoder | the Rust decoder and a checkpoint (torch only in the offline reference) |

## Bare-metal host specifications

The processor figures on this page come from two bare-metal Linux hosts. Unless a table says otherwise, it is host A. Neither CPU table links a GPU runtime.

| host | CPU | cores / threads | clock | memory | GPU | OS / kernel | CPython |
|---|---|---|---|---|---|---|---|
| A | AMD Ryzen 7 5800X | 8 / 16 | up to 4.85 GHz | 32 GB installed (31 GiB usable) | NVIDIA RTX 3070 (GPU probe only) | Linux 7.3.5-arch1-1, x86_64 | 3.14.10 |
| B | Intel Core i5-4210U | 2 / 4 | 1.70 GHz | 7.8 GB RAM, 4.0 GB swap | integrated only, not used | Ubuntu 24.04.5, kernel 6.8 | 3.12.3 |

Both tiers run on the processor, and [why.md](../start-here/why-rebar.md) gives the measurement behind that: on host A on 18/12/2026, `throughput_test.py` measured the served Rust decoder at <!--m:decode.rust.short_tok_s-->2,201.8<!--/m--> tokens/s (short window) and <!--m:decode.rust.full_tok_s-->1,850.4<!--/m--> tokens/s (full window), with a <!--m:memory.rust_decoder_high_water_mb-->36<!--/m--> MB resident high-water; the torch path measured <!--m:decode.torch.short_tok_s-->189.6<!--/m--> and <!--m:decode.torch.full_tok_s-->174.2<!--/m--> tokens/s at <!--m:memory.torch_decoder_high_water_mb-->277<!--/m--> MB (the torch figures are the ones recorded on 17/12/2026; torch is the offline reference and was not re-run). The RTX 3070 was not measured: `cuda not measured: RuntimeError: no CUDA device answers here`.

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
PY=/home/eclipse/Documents/GitHub/rebar/.venv/bin/python
REBAR_DECODER=0 $PY tool_system/bench.py --repeat 5
REBAR_DECODER=1 REBAR_INTENT_CKPT=/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt \
  $PY tool_system/bench.py --repeat 5
```

| tier | checkpoint | cases | pass | declared gaps | wall | warm p50 | warm p95 |
|---|---|---|---|---|---|---|---|
| 0 | absent | <!--m:bench.cases-->27<!--/m--> | <!--m:bench.pass_tier0-->27<!--/m--> | 0 | <!--m:bench.wall_ms_tier0-->224.1<!--/m--> ms | <!--m:bench.warm_p50_ms_tier0-->4.5<!--/m--> ms | <!--m:bench.warm_p95_ms_tier0-->5.1<!--/m--> ms |
| 1 | present | <!--m:bench.cases-->27<!--/m--> | <!--m:bench.pass_tier1-->27<!--/m--> | 0 | <!--m:bench.wall_ms_tier1-->274.4<!--/m--> ms | <!--m:bench.warm_p50_ms_tier1-->5.5<!--/m--> ms | <!--m:bench.warm_p95_ms_tier1-->6.3<!--/m--> ms |

The warm columns are the personal memory family asked five more times in the same process. The first pass pays for loading torch and the checkpoint, and without a second pass that would read as if every question cost it. Tier 0 measures `[4.5, 5.1, 4.9, 4.5, 4.3]` ms and tier 1 `[6.0, 6.3, 5.0, 4.9, 5.5]` ms, so a warm answer costs about five milliseconds either way and the spread is under two milliseconds.

Cost per family, which is what a total hides:

| family | tier 0 ms/case | tier 1 ms/case | asks of the model | answers it shaped |
|---|---|---|---|---|
| `unseen_tool` | <!--m:bench.family.unseen_tool.tier0_ms-->27.8<!--/m--> | <!--m:bench.family.unseen_tool.tier1_ms-->26.2<!--/m--> | 0 | 0 |
| `figures` | <!--m:bench.family.figures.tier0_ms-->3.3<!--/m--> | <!--m:bench.family.figures.tier1_ms-->3.0<!--/m--> | 0 | 0 |
| `personal_memory` | <!--m:bench.family.personal_memory.tier0_ms-->2.0<!--/m--> | <!--m:bench.family.personal_memory.tier1_ms-->4.6<!--/m--> | 0 | 0 |
| `honesty` | <!--m:bench.family.honesty.tier0_ms-->3.2<!--/m--> | <!--m:bench.family.honesty.tier1_ms-->3.8<!--/m--> | 0 | 0 |
| `beyond_engine` | <!--m:bench.family.beyond_engine.tier0_ms-->2.6<!--/m--> | <!--m:bench.family.beyond_engine.tier1_ms-->7.5<!--/m--> | 1 | 0 |

The 4.6 is not what a warm question costs: tier 1's `personal_memory` family paid the cold load in this run, <!--m:bench.personal_memory_cold_ms_tier1-->18.5<!--/m--> ms across four questions against <!--m:bench.personal_memory_cold_ms_tier0-->8.2<!--/m--> ms at tier 0, while the same family warm costs 5.5 ms p50. Every family reports the decoder's own counters before and after it, so a family at zero never asked, and the `asks` column is a number the decoder produced rather than one this page chose; the one ask in `beyond_engine` was refused by a gate (`model_adopted` 0, `model_discarded` 1). Tokens are not reported, because neither the engine nor a byte-level model speaks them, and `bench.py` says so instead of printing a zero. `tool_system/bench_cost_test.py` holds <!--m:bench.cost_gates-->16<!--/m--> gates over the report, including that a family claiming no model asks agrees with those counters and that every case is accounted for by the path that shaped it.

## Memory

| what answers | resident | measured by |
|---|---|---|
| tier 0, the engine alone | <!--m:memory.tier0_rss_mb-->46<!--/m--> MB | `footprint_test.py`, its own process (17/12/2026) |
| tier 1, torch | <!--m:memory.torch_ckpt_mb-->251<!--/m--> MB | `footprint_test.py`, a child process (17/12/2026) |
| tier 1, the Rust decoder | <!--m:memory.rust_decoder_high_water_mb-->36<!--/m--> MB | `throughput_test.py`, a child process (18/12/2026) |
| the served organ, Rust decoder | <!--m:memory.serving_organ_high_water_mb-->56.9<!--/m--> MB high-water, <!--m:memory.serving_organ_current_mb-->22.7<!--/m--> MB current | the running service's `/proc/<pid>/status` (17/12/2026; service not restarted) |

The weights are 11.8 MB of every one of these; the factor of about five to six between the two tier-1 rows is the runtime that executes them. Each figure is the process's own resident set, reported by the bench's `tier` block as `rss_mb` and by the service's `GET /healthz` as `rss_mb`, and the torch figures drift a few percent between runs because glibc's arenas do.

`tool_system/footprint_test.py` measures the engine and the model in separate processes, because a process that has already imported torch cannot say what the engine costs on its own. It gates that property rather than asserting it: after the engine has answered its ordinary shapes, `torch` is not in `sys.modules`.

What the torch tier's resident set is made of:

| what | resident (17/12/2026) |
|---|---|
| `import torch` alone, before any weights | 232 MB |
| torch and the checkpoint | 251 MB |
| the checkpoint on disk | 11.8 MB |
| `libtorch_cpu.so` | 48.1 MB |
| `libtorch_python.so` | 13.1 MB |
| `libpython3.14.so.1.0` | 5.5 MB |
| `libcrypto.so.3` | 3.0 MB |

Those libraries are the cost. This machine's interpreter has the CPU-only wheel `2.15.0+cpu`; the CUDA-wheel rows this section used to carry were recorded on 15/12/26 and are not re-measured here. A CPU-only wheel of the same library:

| build | torch | resident with weights | first decodes | status |
|---|---|---|---|---|
| `2.14.0+cu130` | CUDA | 566 MB | 137, 187, 252 ms | recorded 15/12/26, not re-measured |
| `2.15.0+cpu` | CPU only | 251 MB | 14.7, 19.3, 25.4 ms | measured 17/12/2026 |

## The Rust decoder

`decoder-rs/` is the same arithmetic without the runtime that dwarfs it: eight blocks of windowed attention with four sink slots per head, the tile-keyed bank on the blocks that declare `exact`, the four-level delta rule with its GDN-2 erase and write gates, the shared four-expert pool with top-2 routing, and the `zp` mix of the layers' tile means. About 11,400 lines of Rust (`find decoder-rs/src -name '*.rs' | xargs wc -l` on 17/12/2026) with one dependency (`gemm` 0.19), in f32, one block pass per byte over a window of 128 carried keys by default.

It is the deployment path: the service selects it when a dump exists that was made from the exact checkpoint it was told to serve.

Measured on host A (AMD Ryzen 7 5800X):

| | torch | Rust |
|---|---|---|
| per token, window full (200 keys) | <!--m:decoder.torch.ms_per_byte_full-->5.74<!--/m--> ms, <!--m:decode.torch.full_tok_s-->174.2<!--/m--> tk/s | <!--m:decoder.rust.ms_per_byte_full-->0.54<!--/m--> ms, <!--m:decode.rust.full_tok_s|0-->1,850<!--/m--> tk/s |
| per token, window still short | <!--m:decoder.torch.ms_per_byte_short-->5.28<!--/m--> ms, <!--m:decode.torch.short_tok_s-->189.6<!--/m--> tk/s | <!--m:decoder.rust.ms_per_byte_short-->0.45<!--/m--> ms, <!--m:decode.rust.short_tok_s|0-->2,202<!--/m--> tk/s |
| a 257-byte prompt, cold | <!--m:cold_start.prefill_257_torch_ms-->90.8<!--/m--> ms | <!--m:cold_start.prefill_257_rust_ms-->29.3<!--/m--> ms |
| resident set, process high-water | <!--m:memory.torch_decoder_high_water_mb-->277<!--/m--> MB | <!--m:memory.rust_decoder_high_water_mb-->36<!--/m--> MB |
| imported runtimes | torch, numpy | the C library |

Both backends are measured on the same machine by `tool_system/throughput_test.py`, which reports prefill and decode separately and measures each backend in its own process. The port's wide path is selected at run time by asking the processor, so the same binary runs where the instructions are absent, four wide, in f64.

## The window, and what a longer one costs

The **attention window** is a trained profile now: 2048 is the 2k arm (`reason_arm8w2048`) and the default; a missing 2k checkpoint or Rust dump is refused, never replaced by the 128 shipped arm. 128 remains an explicit override for an arm trained at 128. `REBAR_WINDOW_PROFILE` or the settings surface selects a profile explicitly. Rows above 2048 in the table below are experiments (`RB_WINDOW`), not trained profiles. The **document context window** (32k default, 16k selectable) is a separate retrieval budget and is not in this table at all.

It is the one setting a small machine pays for by the byte, so its price is measured rather than derived: `decoder-rs/src/bin/bench.rs` prefills past the window, so the mask actually fills and every row below is the real model.

Measured on host A (AMD Ryzen 7 5800X):

| window | decode per byte | tok/s | resident |
|---|---|---|---|
| 128 | <!--m:window.cost.w128.decode_ms-->0.530<!--/m--> ms | <!--m:window.cost.w128.tok_s-->1,887<!--/m--> | <!--m:window.cost.w128.rss_mb-->17.8<!--/m--> MB |
| 1,024 | <!--m:window.cost.w1024.decode_ms-->0.994<!--/m--> ms | <!--m:window.cost.w1024.tok_s-->1,006<!--/m--> | <!--m:window.cost.w1024.rss_mb-->24.3<!--/m--> MB |
| 2,048 | <!--m:window.cost.w2048.decode_ms-->1.643<!--/m--> ms | <!--m:window.cost.w2048.tok_s-->609<!--/m--> | <!--m:window.cost.w2048.rss_mb-->32.6<!--/m--> MB |
| 4,096 | <!--m:window.cost.w4096.decode_ms-->2.647<!--/m--> ms | <!--m:window.cost.w4096.tok_s-->378<!--/m--> | <!--m:window.cost.w4096.rss_mb-->48.4<!--/m--> MB |
| 16,384 | <!--m:window.cost.w16384.decode_ms-->9.803<!--/m--> ms | <!--m:window.cost.w16384.tok_s-->102<!--/m--> | <!--m:window.cost.w16384.rss_mb-->144.5<!--/m--> MB |

`RB_WINDOW=16384 ./target/release/bench <dump.rs.bin> 16384 8` reproduces the last row here, and `rb_window()` lets a caller assert the window it got rather than assume agreement with what it set.

The profile benchmark (`perf/bench_window_profiles.py`, 18/12/2026, RTX 3070 host, one 1 KB prompt and 16 generated bytes, each arm on its own validation set) measures the two trained reaches through the serving stack:

| attention profile | window | torch prefill | torch decode | Rust prefill | Rust decode | RSS | carried KV | exact |
|---|---|---|---|---|---|---|---|---|
| 128 | 128 | 330 ms | 5.3 ms | 137 ms | 0.5 ms | 579 MB | 1.1 MB | 3/4 |
| 2k | 2,048 | 376 ms | 7.2 ms | 129 ms | 1.0 ms | 622 MB | 16.8 MB | 3/4 |

The two exact columns are each arm on its own val file (intent val for 128, reason_long_v6 val for 2k), four rows each: they say an arm still answers at its reach, not that one arm beats the other. The carried KV is the ring the window implies (window x 128 x 8 layers x k+v x f32), and it is the number that grows with the reach: 16x from 128 to 2k.

The paired comparison that table cannot make - both arms on the same rows - is in [the attention quality report](../../research/results/2k_attention_quality_20261218.md). On the canonical command it scores the wider arm more exact on both validation sets (<!--m:window.2k.intent_exact_pct-->95.0<!--/m--> and <!--m:window.2k.reason_exact_pct-->88.5<!--/m--> percent), and on natural rows past a kilobyte it holds while the shipped arm does not. On the Rust serving loop, the path that deploys, a full-window decode costs <!--m:window.2k.rust_decode_ms-->1.23<!--/m--> ms per byte and <!--m:window.2k.rust_rss_mb-->47.6<!--/m--> MB resident.

Three things follow. Up to about a thousand keys the window is nearly free, because the carried keys still fit a cache. Past that each key costs about <!--m:window.cost.per_key_us-->0.57<!--/m--> us, which is memory rather than arithmetic, and the cost stays linear all the way to 16,384. At 16k, 128 decode bytes after the window is full cost roughly 1.25 seconds, eighteen times the same 128 bytes at a 128-key window, with a <!--m:window.cost.w16384.rss_mb|0-->144<!--/m--> MB resident set. None of it is paid unless the window is widened; the first row is the shipped default.

## What a GPU port has to beat

`decoder-rs/gpu/probe.cu` measures the two things a specification sheet cannot: what a launch costs, and what a pass over the weights costs when every generated byte needs its own, because at batch one nothing is reused.

Recorded on host A's RTX 3070 (documented 15/12/26) and not re-measured on 17/12/2026, because this interpreter's torch is CPU-only:

| what | measured on an RTX 3070 |
|---|---|
| one empty launch | <!--m:decoder.gpu.launch_us-->1.71<!--/m--> us, or <!--m:decoder.gpu.launch_graphed_us-->0.67<!--/m--> us inside a captured graph |
| 12.37 MB read back | <!--m:decoder.gpu.readback_us-->43.07<!--/m--> us, <!--m:decoder.gpu.readback_gbs-->287<!--/m--> GB/s of the card's <!--m:decoder.gpu.card_gbs-->448<!--/m--> |
| nine dependent kernels over 12.37 MB | <!--m:decoder.gpu.kernel_us_per_byte-->85.0<!--/m--> us per byte, <!--m:decoder.gpu.kernel_graphed_us_per_byte-->78.3<!--/m--> when graphed |
| launch share of that budget | <!--m:decoder.gpu.launch_share_pct-->18<!--/m--> percent plain, <!--m:decoder.gpu.launch_share_graphed_pct-->8<!--/m--> percent graphed |

In that recorded run the port is bandwidth-bound and not launch-bound, which decides the design: a captured graph per byte rather than a cooperative kernel, since the graph already puts launches below a tenth of the budget and cooperative launch buys nothing on top of it. 78 us per byte is <!--m:decoder.gpu.graphed_tok_s-->12,772<!--/m--> tokens/s and fourteen times the CPU port at the same window, and the 43 us floor means what remains after the port exists is vectorised loads rather than plumbing.

The recorded estimate is that the weights plus a 16k window need about 150 MB, so a 4 GB card has twenty-five times the room this needs and never becomes the constraint. Bandwidth is the axis that separates cards, not capacity.


Identical proposals, gated rather than claimed:

- `tool_system/decoder_rs_test.py` runs fourteen sentences through both backends, free and grammar-constrained, and requires every proposal to match.
- It compares prefill logits position by position: the budget is 5e-02, and on 17/12/2026 `gemm`'s blocked summation drifted worst-case to 2.86e-02, with the same token winning at every position.
- An interpreter without torch runs the other half, which requires the port to answer, answer twice the same, and not carry one question's window into the next.

Building the dump after a retrain:

```
python3 tool_system/dump_decoder_weights.py /data/ornith-byte/rebar8_intent_v3d.pt
cd decoder-rs && cargo build --release
```

The dump writes `<checkpoint>.rs.bin` beside the checkpoint plus a sidecar carrying its size and mtime. A checkpoint whose sidecar does not match selects the torch path, so a retrained model cannot be answered from the previous model's arithmetic. `REBAR_DECODER_BACKEND=torch` pins the torch path, and `REBAR_DECODER_RS_LIB` moves the library.

## A second machine (host B: Intel Core i5-4210U), recorded figures

The tables above are host A. The host B tables below were recorded on that laptop (documented 15/12/26) and were not re-measured on 17/12/2026. The same harness was run on host B (the Intel Core i5-4210U laptop in the host table): `python3 tool_system/footprint_test.py` on a copy of this tree.

| tier | resident | p50 money / list / count / refusal / small talk |
|---|---|---|
| 0, the engine alone | <!--m:memory.host_b.tier0_mb-->20<!--/m--> MB, 40 MB under the system interpreter | 1.4 / 2.4 / 3.1 / 0.3 / 0.1 ms |
| 1, the Rust decoder | <!--m:memory.host_b.rust_mb-->52<!--/m--> MB, of which the weights are <!--m:model.weights_mb-->11.8<!--/m--> MB | 3.0 ms per generated byte on a full window, <!--m:decode.host_b.rust_full_tok_s-->337<!--/m--> tok/s |
| 1, `torch 2.15.0+cpu` | <!--m:memory.host_b.torch_mb-->269<!--/m--> MB, of which `libtorch_cpu` is <!--m:memory.libtorch_cpu_mb-->48.1<!--/m--> MB and the weights <!--m:model.weights_mb-->11.8<!--/m--> MB | first decodes <!--m:cold_start.host_b.torch_decode_ms_1-->259<!--/m-->, <!--m:cold_start.host_b.torch_decode_ms_2-->372<!--/m-->, <!--m:cold_start.host_b.torch_decode_ms_3-->113<!--/m--> ms |

Throughput, by `tool_system/throughput_test.py` on the same copy of the tree. `prefill` is the prompt in one pass and `decode` is one pass per generated byte, measured on a window that is still short and on one that is full:

| backend | window | prefill tk/s | decode tk/s | resident |
|---|---|---|---|---|
| the Rust decoder | 33 bytes | <!--m:prefill.host_b.rust_33_tok_s-->716<!--/m--> | <!--m:decode.host_b.rust_short_tok_s-->561<!--/m--> | <!--m:memory.host_b.rust_mb-->52<!--/m--> MB |
| the Rust decoder | 257 bytes | <!--m:prefill.host_b.rust_257_tok_s-->737<!--/m--> | <!--m:decode.host_b.rust_full_tok_s-->337<!--/m--> | <!--m:memory.host_b.rust_mb-->52<!--/m--> MB |
| `torch 2.15.0+cpu` | 33 bytes | <!--m:prefill.host_b.torch_33_tok_s-->1,364<!--/m--> | <!--m:decode.host_b.torch_short_tok_s-->81<!--/m--> | <!--m:memory.host_b.torch_throughput_mb-->267<!--/m--> MB |
| `torch 2.15.0+cpu` | 257 bytes | <!--m:prefill.host_b.torch_257_tok_s-->1,797<!--/m--> | <!--m:decode.host_b.torch_full_tok_s-->65<!--/m--> | <!--m:memory.host_b.torch_throughput_mb-->267<!--/m--> MB |

The port decodes five to seven times faster here and holds a fifth of the resident set. Torch still prefills faster, by a factor of 1.9 to 2.4, because a prompt is one batched matmul while the port walks it a token at a time. Decode is the part a person waits on, since a proposal is a few dozen generated bytes after a prompt of similar length: at these figures a forty-byte proposal costs 56 ms of prefill and 71 ms of decode on the port, and 29 ms and 494 ms under torch.

Both tiers fit with nothing tuned: the engine is a rounding error on 7.8 GB and the model is under one percent of it. A 1999-class machine is not measured here and this page does not claim one. At 52 MB with the port the model is no longer the tier that a machine of this class would rule out on memory, which it was at 269 MB; on time, 337 tk/s decodes a forty-byte proposal in about an eighth of a second. Two runs on this machine agreed at the full window and within twelve percent at the short one; the figures above are one run each.

## What the model buys

The `beyond_engine` family puts questions outside the engine's vocabulary in front of both tiers:

| tier | cases | pass | wall | ms/case | asks of the model |
|---|---|---|---|---|---|
| 0 | <!--m:bench.beyond_engine_cases-->10<!--/m--> | 10 | <!--m:bench.beyond_engine_ms_tier0-->26.2<!--/m--> ms | 2.6 | 0 |
| 1 | <!--m:bench.beyond_engine_cases-->10<!--/m--> | 10 | <!--m:bench.beyond_engine_ms_tier1-->75.1<!--/m--> ms | 7.5 | 1 |

Identical scores, 2.9 times the time on that family. Across the whole suite tier 1 asked the model once, here, and it did not change an answer, a status or a reason: `proposed_by` was never set and `adopted` is zero for every family. Over the suite that is 274.4 ms against 224.1 ms, 1.22 times, for the same <!--m:bench.pass_tier0-->27<!--/m--> of 27.

On this checkpoint, therefore, tier 1 has no measurable benefit on twenty-seven questions and ten oblique phrasings, and costs 50.3 ms more wall in this run. It stays off by default.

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
