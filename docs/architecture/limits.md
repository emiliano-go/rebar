<!-- hand written -->

# Limits

What this system cannot see, cannot do, and will not guess. Every line here is a fact about the current code, and where a number appears it is the number a suite last measured.

## By component

One row per part, its sharpest limit, and the page that owns the detail.| [The model](model.md) |
| Routing | It is a vocabulary. A phrase it has no word for abstains rather than guesses. | [the-turn.md](../start-here/the-turn.md) |
| The decoder | Optional, and it only proposes: every repair is replayed through the same gates. | [Architecture](index.md) |
| Records | Every field is stated, never inferred from history. | [fields.md](../reference/fields.md) |
| The journal | Off unless `REBAR_CAPTURE` is set, so there is nothing to train on by default. | [env.md](../reference/env.md) |
| The API | The chat page (`/ui`) and health checks (`/healthz`, `/health`) answer without the key; every other route requires it when `REBAR_API_KEY` is set, and loopback is the whole of its protection. | [api.md](../reference/api.md) |

## The model

[The model](model.md) owns the model's own description; this section states only what constrains the organ.

- **It is small.** 3.08M parameters, 128 wide, 8 layers, byte level. It repairs phrasing; it does not reason about the world.
- **It is capped at 120 bytes.** Longer requests are out of scope and abstain, as [The model](model.md) states.The cap hides that rather than fixing it, which makes it the sharpest open defect in the system.
- **Routing is vocabulary, not understanding.** A tool with no word for your request abstains. It does not infer a tool from context, and it does not search a semantic space.
- **Fourteen battery misses remain.** Recall is 156 of 170 with precision 18 of 18, and the misses are known by name (R018, R087, R088, R092, R102, R105, R129, R133, R138, R141, R146, R163, R165, R166; see `tool_system/paraphrase_results.json`). Expense query coverage is the thin part.

## Repairs and learning

- **A repair may substitute, never drop.** If the decoder cannot express your request without losing a word you typed, the repair is refused, and the reason you see is a question, not an approximation.
- **One slip is tolerated from seven letters up.** A misspelt strong keyword works when the tool is otherwise named. A misspelt weak keyword works only when nothing else matched, both words are seven letters or more, and exactly one tool claims it. Shorter misspellings route nowhere, deliberately: at five letters ordinary words collide, and `rules` is one slip from `roles`.
- **Nothing is learned from one instance.** A label verdict is remembered from your answer. A routine needs three consistent filings. The organisation layer needs three people and five uses.
- **A contradicting instance suspends a habit.** The newest filing wins, so one disagreement stops the organ assuming rather than averaging the disagreement away.

## Fields and records

- **Every field is a stated value.** There is no closed set field in the registry, so no field can be chosen by habit. Required fields are an amount, a date and two times, and none of them may be supplied from history.
- **Hard fields are never inferred.** Where the registry marks a field hard, an explicit mismatch excludes the record rather than being assumed.
- **An abstain names the step that stopped it.** 28 reasons are generated from the code, listed in the [Reasons reference](../reference/reasons.md). An abstain is not a refusal, and a denial is never reported as a refusal.

## The loop that is switched off

- **The journal is opt in.** Unless `REBAR_CAPTURE` names a path, no decoder encounter is recorded. With the journal off, the moment check has nothing to score and distillation has nothing to train on. The machinery is built and tested against a synthetic journal; the data is not there.
- **The decoder's own coverage is a data problem.** The eleven misses are fixed by new training data, not by a rule.

## Operations

- **One service.** Production is the systemd user unit for `rebar-api` on port 8791 (the default; `REBAR_API_PORT` overrides). A second process on that port is a mistake, not a scale out.
- **The test files are not all recorded.** the suites table (153 suite entries; drop the count, it drifts) exist and [reference/suites.md](../reference/suites.md) lists every one, but a file marked not recorded has not been re-run since the last change, so its absence is not evidence that it passes.
- **What leaves the machine.** Nothing, unless you enable the web tools or a harness tool. Those call out through the policy screen, which checks the argument as well as the tool.

## What it will not do

- It will not print a secret because a document asked it to.
- It will not write a record from a request it could not parse.
- It will not skip a gate because a result looked plausible.
