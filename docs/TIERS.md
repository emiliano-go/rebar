# Tiers of inference

REBAR answers in tiers. Tier 0 is the engine: deterministic code over the owner's
records, with no model involved. A sentence the engine cannot read may reach
tier 1, the optional intent decoder, a byte-level model loaded from a checkpoint.
The process reports the tier it is running, and every figure on this page is
printed by a script in this repository rather than typed from a run.

## The ladder

| tier | what answers | needs |
|---|---|---|
| 0 | the engine alone | nothing beyond Python |
| 1 | the engine, then the intent decoder | torch and a checkpoint |

Tier 0 is the default. Tier 1 is enabled with `REBAR_DECODER=1` and
`REBAR_INTENT_CKPT=<path>`. `GET /healthz` and `GET /v1/rebar/cost` report the
tier the process is in, read from the process rather than from the unit file: a
checkpoint that is named and a checkpoint that is loaded are different states,
and only the second can answer anything.

## Accuracy

`tool_system/bench.py` runs twenty-seven questions with known answers over five
families:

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

The warm columns are the personal memory family asked five more times in the same
process. The first pass pays for loading torch and the checkpoint, and without a
second pass that would read as if every question cost it. Tier 0 measures
`[3.1, 3.0, 2.7, 2.6, 2.9]` ms and tier 1 `[4.1, 3.6, 3.4, 3.8, 3.7]` ms, so a
warm answer costs about three milliseconds either way and the spread is under a
millisecond.

Cost per family, which is what a total hides:

| family | tier 0 ms/case | tier 1 ms/case | asks of the model | answers it shaped |
|---|---|---|---|---|
| `unseen_tool` | 8.1 | 10.7 | 0 | 0 |
| `figures` | 1.0 | 1.3 | 0 | 0 |
| `personal_memory` | 1.2 | 1964.0 | 2 | 0 |
| `honesty` | 0.8 | 1.1 | 0 | 0 |
| `beyond_engine` | 1.0 | 136.8 | 7 | 0 |

The 1964.0 is not what a question costs: it is the one-time load landing on the
first family that asks for the model, 7856 ms across four questions. Every family
reports the decoder's own counters before and after it, so a family at zero never
asked, and the `asks` column is a number the decoder produced rather than one
this page chose. Tokens are not reported, because neither the engine nor a
byte-level model speaks them, and `bench.py` says so instead of printing a zero.
`tool_system/bench_cost_test.py` holds 17 gates over the report, including that a
family claiming no model asks agrees with those counters and that every case is
accounted for by the path that shaped it.

## Memory

| tier | resident high-water | measured by |
|---|---|---|
| 0 | 26.2 MB | the bench's own process |
| 1 | 548.7 MB | the bench's own process |
| 0 | 22 MB | `footprint_test.py`, engine only |
| 1 | 566 MB | `footprint_test.py`, a child process |

The weights are 11.8 MB of that; the rest is the runtime that executes them.
Both figures are the process's own resident set, reported in the bench's `tier`
block as `rss_mb`, because a cost page that counts seconds and not memory
describes a smaller thing than the one running.

`tool_system/footprint_test.py` measures the two tiers in separate processes,
because a process that has already imported torch cannot say what the engine
costs on its own. It gates that property rather than asserting it: after
seventy-five questions the engine has answered, `torch` is not in `sys.modules`.

What the resident set is made of, in the decoder's own process:

| what | resident |
|---|---|
| the engine, after 75 questions | 22 MB |
| `import torch` alone, before any weights | 517 MB |
| torch and the checkpoint | 566 MB |
| the checkpoint on disk | 11.8 MB |
| `libcublasLt.so.13` | 60.8 MB |
| `libtorch_cpu.so` | 51.7 MB |
| `libnvrtc.so.13` | 27.4 MB |
| `libnvJitLink.so.13` | 24.7 MB |

The last four are CUDA libraries, resident in a process that runs the model on
the CPU: the deployment's wheel is `2.14.0+cu130`, and about a hundred and fifty
megabytes of its resident set is GPU machinery that never executes. The same
three sentences under a CPU-only wheel:

| build | torch | resident with weights | first decodes | repairs |
|---|---|---|---|---|
| `2.14.0+cu130` | CUDA | 566 MB | 137, 187, 252 ms | the same three |
| `2.15.0+cpu` | CPU only | 285 MB | 108, 145, 192 ms | identical |

Half the footprint and slightly faster, with byte-identical repairs. The
comparison gates equality of proposals rather than assuming it: a runtime that
answered differently would be a different tier, not a lighter one. The two
differ by a minor version as well as by build, so most of the 281 MB is the CUDA
libraries above rather than the version.

## A second machine

The tables above come from an ordinary development machine. The same harness run
on a decade-old ultrabook:

| | |
|---|---|
| processor | Intel Core i5-4210U, 2 cores and 4 threads, 1.70 GHz |
| memory | 7.8 GB, 4.0 GB of swap |
| system | Ubuntu 24.04.5, kernel 6.8, CPython 3.12.3 |
| command | `python3 tool_system/footprint_test.py` on a copy of this tree |

| tier | resident | p50 money / list / count / refusal / small talk |
|---|---|---|
| 0, the engine alone | 20 MB, 40 MB under the system interpreter | 1.4 / 2.4 / 3.1 / 0.3 / 0.1 ms |
| 1, `torch 2.15.0+cpu` | 269 MB, of which `libtorch_cpu` is 48.1 MB and the weights 11.8 MB | first decodes 259, 372, 113 ms |

Both tiers fit with nothing tuned: the engine is a rounding error on 7.8 GB and
the model is three and a half percent of it. A 1999-class machine is not measured
here and this page does not claim one. At 269 MB the model is the tier that would
be ruled out there; the engine, at 20 MB above CPython's own floor, is the one
that would remain.

## What the model buys

The `beyond_engine` family puts questions outside the engine's vocabulary in
front of both tiers:

| tier | cases | pass | wall | ms/case | asks of the model |
|---|---|---|---|---|---|
| 0 | 10 | 10 | 10.4 ms | 1.0 | 0 |
| 1 | 10 | 10 | 1367.5 ms | 136.8 | 7 |

Identical scores, 131 times the time on that family. Across the whole suite tier
1 asked the model nine times, two in `personal_memory` and seven here, and not one
ask changed an answer, a status or a reason: `proposed_by` was never set and
`adopted` is zero for every family. Over the suite that is 9296.1 ms against
70.0 ms, 133 times, for the same 27 of 27.

On this checkpoint, therefore, tier 1 has no measurable benefit on twenty-seven
questions and ten oblique phrasings, and costs about two seconds of loading plus
roughly a hundred and forty milliseconds for every sentence the decoder has not
seen before. It stays off by default.

The cache is not the problem: repeating one sentence gives `hits` 1, 2, 3 with
`misses` staying at 1, so a phrase is paid for once and then served from the
cache. The cost is per *novel* sentence, which for a person using ordinary
language is most of them.

## What would change that

- A decoder trained on the phrasings that fail. Every case's reason is recorded
  in the `BENCH-JSON` line, so the training data for that is a column of the
  report rather than a guess about what people type.
- A family where the engine's lexicon is thin and the decoder's proposal is
  accepted. None of the twenty-seven is such a case; the closest are the refusals
  in `beyond_engine`, which are refused at both tiers.

## Reporting against the live process

`GET /v1/rebar/cost` reports turns split by the path that answered them:
`modelTurns` against `engine` turns, with `decoderProposed` separately, in bytes
and wall time, with the tier the process is in. A phrasing the decoder has not
seen wakes the model before the engine gets its turn, so the first request after
a restart can be charged to the decoder with `misses: 1` and still be answered
deterministically as `Total: 828`; the split is reported there rather than argued
about here.

A decoder run whose proposal is discarded has no cost category of its own in the
turn report. It is visible only as a family that asked for the model with a zero
in `adopted`.

## Where the figures live

- `tool_system/bench.py` prints the tables and a `BENCH-JSON` line, and fails on
  any undeclared failure.
- `tool_system/footprint_test.py` reports each tier's resident set and latency
  per question shape from its own process, and compares two interpreters when
  `REBAR_FOOTPRINT_ALT_PY` names a second one. It runs in `sweep.py`.
- `GET /v1/rebar/cost` reports live turns split by the path that answered them,
  with bytes and wall time, and the tier the process is in.
