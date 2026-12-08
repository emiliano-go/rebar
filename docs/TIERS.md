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
REBAR_DECODER=0 $PY tool_system/bench.py
REBAR_DECODER=1 REBAR_INTENT_CKPT=/data/ornith-byte/rebar8_intent_v3d.pt \
  $PY tool_system/bench.py
```

On 08/12/26, on this machine:

| tier | checkpoint | cases | pass | declared gaps | wall | family asked twice |
|---|---|---|---|---|---|---|
| 0 | absent | 27 | 26 | 1 | 44.5 ms | 2.6 ms |
| 1 | declared, not present | 27 | 26 | 1 | 2279.1 ms | 3.7 ms |
| 1 | present | 27 | 26 | 1 | 2235.5 ms | 2.8 ms |

The last column is the personal memory family asked a second time in the same
process. It is there because the first pass pays for loading torch and the
checkpoint, and without it the two seconds would read as if every question cost
that. It does not: a warm question costs about three milliseconds either way.

## What the model actually buys

This is now measured, not deferred. The fifth family exists to put questions
outside the engine's vocabulary in front of both tiers, and it was scored at
each:

| tier | `beyond_engine` cases | pass | wall |
|---|---|---|---|
| 0 | 10 | 10 | 11.1 ms |
| 1 | 10 | 10 | 743.3 ms |

Identical scores, 67 times the time. The tier 1 run reported the decoder's own
counters as `misses: 9, hits: 2` across the whole suite, so on ten novel
sentences the model was run nine times, and not one of those runs changed an
answer, a status or a reason. `proposed_by` was never set.

So, on this machine and this checkpoint: **tier 1 has no measurable benefit on
twenty-seven questions and ten oblique phrasings, and costs two seconds of
loading plus about eighty milliseconds for every sentence the decoder has not
seen before.** The honest recommendation is to leave it off by default until it
can earn those two seconds, which is what this page says instead of describing
the model as a feature.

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
than describing the system as fast; a single cold and warm sample per tier
rather than a distribution; and a decoder run whose proposal is discarded as its
own cost category, which the cost report cannot see separately. It is visible
only through the counters above.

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
- `GET /v1/rebar/cost` reports live turns split by the path that answered them,
  with bytes and wall time, and the tier the process is in.
- [Where the review's work stands](ARCHITECTURE-REVIEW-PLAN.md) tracks this
  against the outside review.
