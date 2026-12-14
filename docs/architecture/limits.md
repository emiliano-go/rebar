<!-- hand written -->

# Limits

What this system cannot see, cannot do, and will not guess. Every line here is a
fact about the current code, and where a number appears it is the number a suite
last measured.

## By component

One row per part, its sharpest limit, and the page that owns the detail.

| Component | Sharpest limit | Detail |
|---|---|---|
| The network | Small enough to repair phrasing and no more, and not-a-number above 128 bytes. | [MODEL.md](model.md) |
| Routing | It is a vocabulary. A phrase it has no word for abstains rather than guesses. | [the-turn.md](../start-here/the-turn.md) |
| The decoder | Optional, and it only proposes: every repair is replayed through the same gates. | [ARCHITECTURE.md](index.md) |
| Records | Every field is stated, never inferred from history. | [fields.md](../reference/fields.md) |
| The journal | Off unless `REBAR_CAPTURE` is set, so there is nothing to train on by default. | [env.md](../reference/env.md) |
| The API | One endpoint answers without the key, and loopback is the whole of its protection. | [api.md](../reference/api.md) |

## The model

[MODEL.md](model.md) owns the model's own description; this section states only
what constrains the organ.

- **It is small.** 3.08M parameters, 128 wide, 8 layers, byte level. It repairs
  phrasing; it does not reason about the world.
- **It is capped at 120 bytes.** Longer requests are out of scope and abstain,
  as [MODEL.md](model.md) states. The reason sits underneath: given 129 bytes or
  more directly, the base model returns not-a-number, and 128 is clean. The cap
  hides that rather than fixing it, which makes it the sharpest open defect in
  the system.
- **Routing is vocabulary, not understanding.** A tool with no word for your
  request abstains. It does not infer a tool from context, and it does not
  search a semantic space.
- **Eleven battery misses remain.** Recall is 159 of 170 with precision 18 of 18,
  and the misses are known by name (R087, R088, R092, R102, R129, R138, R141,
  R146, R163, R165, R166). Expense query coverage is the thin part.

## Repairs and learning

- **A repair may substitute, never drop.** If the decoder cannot express your
  request without losing a word you typed, the repair is refused, and the reason
  you see is a question, not an approximation.
- **One slip is tolerated from seven letters up.** A misspelt strong keyword
  works when the tool is otherwise named. A misspelt weak keyword works only when
  nothing else matched, both words are seven letters or more, and exactly one
  tool claims it. Shorter misspellings route nowhere, deliberately: at five
  letters ordinary words collide, and `rules` is one slip from `roles`.
- **Nothing is learned from one instance.** A label verdict is remembered from
  your answer. A routine needs three consistent filings. The organisation layer
  needs three people and five uses.
- **A contradicting instance suspends a habit.** The newest filing wins, so one
  disagreement stops the organ assuming rather than averaging the disagreement
  away.

## Fields and records

- **Every field is a stated value.** There is no closed set field in the
  registry, so no field can be chosen by habit. Required fields are an amount, a
  date and two times, and none of them may be supplied from history.
- **Hard fields are never inferred.** Where the registry marks a field hard, an
  explicit mismatch excludes the record rather than being assumed.
- **An abstain names the step that stopped it.** Sixteen reasons exist, listed in
  [reference/reasons.md](../reference/reasons.md). An abstain is not a refusal, and
  a denial is never reported as a refusal.

## The loop that is switched off

- **The journal is opt in.** Unless `REBAR_CAPTURE` names a path, no decoder
  encounter is recorded. With the journal off, the moment check has nothing to
  score and distillation has nothing to train on. The machinery is built and
  tested against a synthetic journal; the data is not there.
- **The decoder's own coverage is a data problem.** The eleven misses are fixed
  by new training data, not by a rule.

## Operations

- **One service.** Production is the systemd user unit for `rebar-api` on port
  8791. A second process on that port is a mistake, not a scale out.
- **The test files are not all recorded.** 68 test files exist and
  [reference/suites.md](../reference/suites.md) lists every one, but a file marked
  not recorded has not been re-run since the last change, so its absence is not
  evidence that it passes.
- **What leaves the machine.** Nothing, unless you enable the web tools or a
  harness tool. Those call out through the policy screen, which checks the
  argument as well as the tool.

## What it will not do

- It will not print a secret because a document asked it to.
- It will not write a record from a request it could not parse.
- It will not skip a gate because a result looked plausible.
