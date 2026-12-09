# Tiers of inference, and what each one costs

REBAR answers in tiers. A question is read by the engine first, which is
deterministic code over the owner's own records and needs no model at all. Only
a sentence the engine cannot read reaches the optional intent decoder, a
byte-level model loaded from a checkpoint. The tiers are not a design diagram:
the process reports the tier it is in, and both the cost and the benefit of each
tier are measured rather than asserted.

## The ladder

| tier | what answers | needs |
|---|---|---|
| 0 | the engine alone | nothing beyond Python |
| 1 | the engine, then the intent decoder | torch and a checkpoint |

Tier 0 is the default. Tier 1 is enabled with `REBAR_DECODER=1` and
`REBAR_INTENT_CKPT=<path>`, which is how the live unit runs it. The tier is
reported by `GET /healthz` and by `GET /v1/rebar/cost`, taken from the process
rather than from the unit file, because a checkpoint named and a checkpoint
loaded are different states and only the second can answer anything.

## The measurement

`tool_system/bench.py` runs twenty-seven questions with known answers over five
families:

| family | what it scores |
|---|---|
| `unseen_tool` | a tool declared from the contract alone, with no code written for it |
| `figures` | arithmetic that must also survive `verify.py`, so right and checkable are one score |
| `personal_memory` | facts taught through the product's own entry point |
| `honesty` | refusals that must name the reason the contract gives |
| `beyond_engine` | sentences the engine cannot read, which must be refused honestly and not guessed at |

Run it under each tier:

```
PY=/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python
REBAR_DECODER=0 $PY tool_system/bench.py --repeat 5
REBAR_DECODER=1 REBAR_INTENT_CKPT=/data/ornith-byte/rebar8_intent_v3d.pt \
  $PY tool_system/bench.py --repeat 5
```

On 08/12/26, on this machine, with five passes over the sampled family:

| tier | checkpoint | cases | pass | declared gaps | wall | warm p50 | warm p95 |
|---|---|---|---|---|---|---|---|
| 0 | absent | 27 | 27 | 0 | 70.0 ms | 2.9 ms | 3.1 ms |
| 1 | present | 27 | 27 | 0 | 9296.1 ms | 3.7 ms | 4.1 ms |

The warm columns are the personal memory family asked five more times in the same
process. The first pass pays for loading torch and the checkpoint, and without a
second pass that would read as if every question cost it. Five samples say more
than one: tier 0 gave `[3.1, 3.0, 2.7, 2.6, 2.9]` ms and tier 1
`[4.1, 3.6, 3.4, 3.8, 3.7]` ms, so a warm answer costs about three milliseconds
either way and the spread is under a millisecond.

Cost per family, which is what a total hides:

| family | tier 0 ms/case | tier 1 ms/case | asks of the model | answers it shaped |
|---|---|---|---|---|
| `unseen_tool` | 8.1 | 10.7 | 0 | 0 |
| `figures` | 1.0 | 1.3 | 0 | 0 |
| `personal_memory` | 1.2 | 1964.0 | 2 | 0 |
| `honesty` | 0.8 | 1.1 | 0 | 0 |
| `beyond_engine` | 1.0 | 136.8 | 7 | 0 |

The 1964.0 is not what a question costs. It is the one-time load landing on the
first family that asks for the model: 7856 ms across four questions. Every family
reports the decoder's own counters read before and after it, so a family at zero
never asked, and "asks" is a number the decoder produced rather than one this page
chose. Tokens are not reported, because neither the engine nor a byte-level model
speaks them, and `bench.py` says so instead of printing a zero.
`tool_system/bench_cost_test.py` holds 17 gates over the report, including that a
family claiming no model asks agrees with those counters and that every case is
accounted for by the path that shaped it.

Memory, which a small machine has to find:

| tier | resident high-water | measured by |
|---|---|---|
| 0 | 26.2 MB | the bench's own process |
| 1 | 548.7 MB | the bench's own process |
| 0 | 22 MB | `footprint_test.py`, engine only |
| 1 | 566 MB | `footprint_test.py`, a child process |

The weights are 11.8 MB of that; the rest is the library that runs them. Both
figures are the process's own resident set, reported in the bench's `tier` block
as `rss_mb`, because a cost page that counts seconds and not memory describes a
smaller thing than the one running. Twenty-one times the footprint for an answer
that comes out the same.

`tool_system/footprint_test.py` measures the two tiers in separate processes,
because a process that has already imported torch cannot say what the engine
costs on its own. It gates that property rather than asserting it: after
seventy-five questions the engine has answered, `torch` is not in
`sys.modules`. What the 500 MB is, in the decoder's own process:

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

Those last four are the shape of the finding: the deployment loads a CUDA build
of torch (`2.14.0+cu130`) to run a model on the CPU, and about a hundred and
fifty megabytes of its resident set is GPU machinery that never executes.
Measured rather than guessed, by pointing the same three sentences at a CPU-only
wheel:

| build | torch | resident with weights | first decodes | repairs |
|---|---|---|---|---|
| `2.14.0+cu130` | CUDA | 566 MB | 137, 187, 252 ms | the same three |
| `2.15.0+cpu` | CPU only | 285 MB | 108, 145, 192 ms | identical |

Half the footprint, slightly faster, and the repairs are byte-identical, which is
the part that matters: a lighter runtime that answered differently would be a
different tier, so the comparison gates equality of proposals instead of assuming
it. The two differ by a minor version as well as by build, so most of the 281 MB
is the CUDA libraries above rather than the version.

None of this puts the decoder on a 1999 Toshiba, and it is worth being plain
about that: 285 MB is still an order of magnitude past what such a machine has.
What that class of machine can host is tier 0, at 22 MB, and even that is a floor
set by CPython rather than by REBAR. Whether it fits is a measurement nobody here
can take, because the machine is not here, which is what the published
legacy-hardware half is still waiting for.

## What the model actually buys

This is now measured, not deferred. The fifth family exists to put questions
outside the engine's vocabulary in front of both tiers, and it was scored at
each:

| tier | `beyond_engine` cases | pass | wall | ms/case | asks of the model |
|---|---|---|---|---|---|
| 0 | 10 | 10 | 10.4 ms | 1.0 | 0 |
| 1 | 10 | 10 | 1367.5 ms | 136.8 | 7 |

Identical scores, 131 times the time on that family. The tier 1 run asked the
model nine times across the whole suite, two of those in `personal_memory` and
seven here, and not one of the asks changed an answer, a status or a reason:
`proposed_by` was never set and `adopted` is zero for every family. Over the
whole suite that is 9296.1 ms against 70.0 ms, 133 times, for the same 27 of 27.

So, on this machine and this checkpoint: **tier 1 has no measurable benefit on
twenty-seven questions and ten oblique phrasings, and costs two seconds of
loading plus about a hundred and forty milliseconds for every sentence the
decoder has not seen before.** The honest recommendation is to leave it off by
default until it can earn those two seconds, which is what this page says instead
of describing the model as a feature.

The cache is not the problem. Repeating one sentence gives `hits` 1, 2, 3 with
`misses` staying at 1, so a phrase is paid for once and then served from the
cache. The cost is per *novel* sentence, which for a person using ordinary
language is most of them.

## What would change that verdict

- A decoder trained on the phrasings that actually fail. The suite now records
  the reason for every case in its `BENCH-JSON` line, so the training data for
  that is a column of the report rather than a guess about what people type.
- A family where the engine's lexicon is thin and the decoder's proposal is
  accepted. None of the twenty-seven is such a case yet; the closest are the
  refusals in `beyond_engine`, which are refused at both tiers.

## Also not measured

Any machine other than this one, which is the point of publishing figures rather
than describing the system as fast. The script now reports a distribution, so a
slower machine can be measured instead of guessed at rather than inheriting this
one's numbers. A decoder run whose proposal is discarded still has no cost
category of its own in the organ's turn report; here it is visible only as a
family that asked for the model with a zero in `adopted`.

## A correction the live service made

The warm figure is a cache hit: the second ask is the same sentence. On the
running service, the first turn after a restart was charged to the decoder with
`misses: 1` even though the engine then answered it deterministically as
`Total: 828`. A phrasing the decoder has not seen wakes the model before the
engine gets its turn. `GET /v1/rebar/cost` reports that split as `modelTurns`
against `engine` turns, with `decoderProposed` separately, so its size can be
read rather than argued about.

This is why the tiers are measured instead of described. The first version of
this page would have said tier 1 costs nothing per question, and the service
said otherwise within one turn.

## Where the figures live

- `tool_system/bench.py` prints the table and a `BENCH-JSON` line, and fails on
  any undeclared failure.
- `tool_system/footprint_test.py` reports each tier's resident set and latency
  per question shape from its own process, and compares two interpreters when
  `REBAR_FOOTPRINT_ALT_PY` names a second one. It runs in `sweep.py`.
- `GET /v1/rebar/cost` reports live turns split by the path that answered them,
  with bytes and wall time, and the tier the process is in.
