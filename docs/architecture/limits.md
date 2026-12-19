<!-- hand written -->

# Limits

What this system cannot see, cannot do, and will not guess. Every line here is a fact about the current code, and where a number appears it is the number a suite last measured.

## By component

One row per part, its sharpest limit, and the page that owns the detail.

| Part | Sharpest limit | Detail |
|---|---|---|
| The model | <!--m:model.parameters|M-->3.08M<!--/m--> parameters, byte level, a <!--m:window.attention.default_bytes-->128<!--/m-->-byte window on the shipped arm (<!--m:window.attention.trained_bytes-->2,048<!--/m--> on the default long profile): it repairs phrasing, it does not reason about the world. | [The model](model.md) |
| Routing | It is a vocabulary. A phrase it has no word for abstains rather than guesses. | [the-turn.md](../start-here/the-turn.md) |
| The decoder | Optional, and it only proposes: every repair is replayed through the same gates. | [Architecture](index.md) |
| Records | Every field is stated, never inferred from history. | [fields.md](../reference/fields.md) |
| The capture journal | Off unless `REBAR_CAPTURE` is set, so there is nothing for the moment check to score and nothing to train on by default. Record mutation journals (`journal_<tool>.jsonl`) are written on every create, edit and delete regardless. | [env.md](../reference/env.md) |
| The API | The chat pages (`/ui`, `/ui/aliases`) and health checks (`/healthz`, `/health`) answer without the key. Every other route needs a Bearer token, and with no key configured it refuses callers unless `REBAR_ALLOW_ANONYMOUS=1`; a loopback `Origin` only earns CORS headers, not access. Loopback plus the key is the whole of its protection, and anything else needs your own authentication in front. | [api.md](../reference/api.md) |

## The model

[The model](model.md) owns the model's own description; this section states only what constrains the organ.

- **It is small.** <!--m:model.parameters|M-->3.08M<!--/m--> parameters, <!--m:model.width-->128<!--/m--> wide, <!--m:model.layers-->8<!--/m--> layers, byte level. It repairs phrasing; it does not reason about the world.
- **It is capped at <!--m:model.max_request_bytes-->120<!--/m--> bytes.** Longer requests are out of scope and abstain, as [The model](model.md) states. The cap hides that rather than fixing it, which makes it the sharpest open defect in the system.
- **Routing is vocabulary, not understanding.** A tool with no word for your request abstains. It does not infer a tool from context, and it does not search a semantic space.
- **One battery miss remains.** Recall is <!--m:training.battery_recall-->169<!--/m--> of 170 with precision <!--m:training.battery_precision-->18<!--/m--> of 18, and the miss is R146 (a typo'd person name, `Mrco` for `Marco`; see `tool_system/paraphrase_battery.py`).

## Repairs and learning

- **A repair may substitute, never drop.** If the decoder cannot express your request without losing a word you typed, the repair is refused, and the reason you see is a question, not an approximation.
- **A slip counts only where something else already points at the tool.** One edit is tolerated on keywords of four letters or more when the tool is otherwise named. When nothing matched at all, the long fuzzy tier needs both the keyword and the token to be seven letters or more and exactly one tool to claim it; the short tier (4 to 6 letters) also needs a specific noun. Shorter misspellings route nowhere, deliberately: at five letters ordinary words collide, and `rules` is one slip from `roles`.
- **Nothing is learned from one instance.** A label verdict is remembered from your answer. A routine needs three consistent filings. The organisation layer needs three people and five uses.
- **A contradicting instance suspends a habit.** The newest filing wins, so one disagreement stops the organ assuming rather than averaging the disagreement away.

## Fields and records

- **Every field is a stated value.** There is no closed set field in the registry, so no field can be chosen by habit. Required fields are declared per tool (amounts, dates and times, titles, a recipient, a due date), and none of them may be supplied from history.
- **Hard fields are never inferred.** Where the registry marks a field hard, an explicit mismatch excludes the record rather than being assumed.
- **An abstain names the step that stopped it.** Every reason the code emits is generated into the [Reasons reference](../reference/reasons.md), which is the count to trust. An abstain is not a refusal, and a denial is never reported as a refusal.

## The loop that is switched off

- **The journal is opt in.** Unless `REBAR_CAPTURE` names a path, no decoder encounter is recorded. With the journal off, the moment check has nothing to score and distillation has nothing to train on. The machinery is built and tested against a synthetic journal; the data is not there.
- **The decoder's own coverage is a data problem.** The remaining misses are fixed by new training data, not by a rule.

## Operations

- **One service.** Production is the systemd user unit for `rebar-api` on port 8791 (the default; `REBAR_API_PORT` overrides). A second process on that port is a mistake, not a scale out.
- **The test files are not all recorded.** [reference/suites.md](../reference/suites.md) lists every suite, but a file marked not recorded has not been re-run since the last change, so its absence is not evidence that it passes.
- **What leaves the machine.** Nothing, unless you enable the web tools or a harness tool. Those call out through the policy screen, which checks the argument as well as the tool.

## What it will not do

- It will not print a secret because a document asked it to.
- It will not write a record from a request it could not parse.
- It will not skip a gate because a result looked plausible.
