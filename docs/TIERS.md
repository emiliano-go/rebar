# Tiers of inference, and what each one costs

REBAR answers in tiers. A question is read by the engine first, which is
deterministic code over the owner's own records and needs no model at all. Only
a sentence the engine cannot read reaches the optional intent decoder, a
byte-level model loaded from a checkpoint. The tiers are not a design diagram:
the process reports the tier it is in, and the cost of each tier is measured
rather than asserted.

## The ladder

| tier | what answers | needs | measured on this machine |
|---|---|---|---|
| 0 | the engine alone | nothing beyond Python | 34.5 ms for 17 questions |
| 1 | the engine, then the intent decoder | torch and a checkpoint | 1484.6 ms for the same 17 |

Tier 0 is the default. Tier 1 is enabled with `REBAR_DECODER=1` and
`REBAR_INTENT_CKPT=<path>`, which is how the live unit runs it. The tier is
reported by `GET /healthz` and by `GET /v1/rebar/cost`, taken from the process
rather than from the unit file, because a checkpoint named and a checkpoint
loaded are different states and only the second can answer anything.

## The measurement

`tool_system/bench.py` runs seventeen questions with known answers over four
families. Run it under each tier:

```
PY=/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python
REBAR_DECODER=0 $PY tool_system/bench.py
REBAR_DECODER=1 REBAR_INTENT_CKPT=/data/ornith-byte/rebar8_intent_v3d.pt \
  $PY tool_system/bench.py
```

On 08/12/26, on this machine:

| tier | checkpoint | cases | pass | declared gaps | wall | family asked twice |
|---|---|---|---|---|---|---|
| 0 | absent | 17 | 16 | 1 | 34.5 ms | 2.6 ms |
| 1 | absent | 17 | 16 | 1 | 1499.3 ms | 3.4 ms |
| 1 | present | 17 | 16 | 1 | 1484.6 ms | 3.1 ms |

The last column is the personal memory family asked a second time in the same
process. It is there because the first pass pays for loading torch and the
checkpoint, and without it the 1.45 s would read as if every question cost that.
It does not: a warm question costs about three milliseconds either way.

## What this says, and what it does not

Says: the model does not change a single score on these families. The same
sixteen cases pass, the same one is a declared gap, with the decoder off, on
with no checkpoint, and on with the checkpoint loaded. What tier 1 costs is a
one-time 1.45 s of loading and no measurable per-question penalty.

Does not say: that the model is useless. Every case here has a deterministic
expectation, so by construction they are all within the engine's reach; a
benchmark that the engine cannot pass would need questions outside its
vocabulary, and that is the fifth family, not written yet. Until it exists this
measures the cost of tier 1 and not its benefit.

Also not measured: any machine other than this one, which is the point of
publishing the figures rather than describing them as fast; a single cold and
warm sample per tier rather than a distribution; and the cost of a decoder run
whose proposal is discarded, which the cost report cannot see as its own
category.

## A correction the live service made

The warm figure above is a cache hit: the second ask is the same sentence. On the
running service, the first turn after a restart was charged to the decoder with
`misses: 1` even though the engine then answered it deterministically as
`Total: 828`. A phrasing the decoder has not seen wakes the model before the
engine gets its turn. So the per-question cost of tier 1 is not the three
milliseconds measured here; it depends on how often a sentence is new, which
this suite does not measure and which is likely the largest term for a person
using ordinary language. `GET /v1/rebar/cost` reports that split as
`modelTurns` against `engine` turns, and `decoderProposed` separately, so the
size of it can be read rather than argued about.

This is why the tiers are measured instead of described. The first version of
this page would have said tier 1 costs nothing per question, and the service
said otherwise within one turn.

## Where the figures live

- `tool_system/bench.py` prints the table and a `BENCH-JSON` line, and fails on
  any undeclared failure.
- `GET /v1/rebar/cost` reports live turns split by the path that answered them,
  with bytes and wall time, and the tier the process is in.
- [Where the review's work stands](ARCHITECTURE-REVIEW-PLAN.md) tracks this
  against the outside review.
