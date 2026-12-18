<!-- hand written; the generated pages under reference/ carry their own banner -->

# Rebar

**A personal agent organ that answers only what it can name.**

Rebar is a small language model plus a deterministic tool system, running on your own machine against your own files. A request is routed by grammar and vocabulary, not by a model's opinion; a record is written only from words you actually said; and when the organ cannot answer it tells you which step stopped it instead of producing something plausible.

A model that learns at runtime is the short version. Every answer about your records is computed locally and nothing about them leaves the computer; the only requests that leave this machine are the ones you ask for, a page you asked it to fetch and a research run over the sources it finds.

It is an instrument, not an assistant. It will not fill in a value you did not state, will not print a secret because a document asked it to, and will not silently repair a request into a different one.

## Four ways in

- **Run it**: the [Quickstart](start-here/quickstart.md) gets a first answer in one command and lists what to do when it does not.
- **Understand it**: [The model](architecture/model.md) is the network, [Architecture](architecture/index.md) is the pipeline end to end, and the [Glossary](reference/glossary.md) defines every term once.
- **Look something up**: the [Reference](reference/index.md) is generated from the code, so it is the surface as it exists, not as it was documented.
- **Know where it stops**: [Limits](architecture/limits.md) states what the system cannot see or do.

## What a turn produces

- **A record**, in the archive of the tool that owns it, with the fields that tool declares and nothing invented.
- **Or an abstain**, carrying one of the reasons that name the step that stopped it. An abstain is never a refusal: `access_denied` is policy, `no_value` is a missing word, and they are different facts.
- **Or a question**, when two answers are plausible and only you can choose.
- **A journal row**, so the decision can be reviewed later and used as evidence about a future decoder.

## The guarantees, and the gate behind each

Every claim here is enforced by code that can fail, and the page names the gate rather than repeating the promise.

| Guarantee | Gate | Proven by |
|---|---|---|
| A repair may substitute a word but never drop one you typed | The copy gate runs both directions | `learn_test.py` case A27 |
| A refusal is never reported as a denial | The access path returns the reason it actually hit | `access_test.py` |
| Hostile text never reaches a tool | Injection probes over hostile phrasing | `injection_test.py` |
| Nothing is written without the fields a tool requires | `REQ_FIELDS` in the create path (`handle_exec.py`), also applied to plan steps | `plan_hard_test.py` |
| A harness tool call passes the argument policy, not just the tool policy | `mcp_client.allowed` screens arguments | `mcp_client_test.py` |
| A retrained decoder serves only if it earns it | Moments plus battery, both must hold | `distill_test.py` |
| Ambiguity abstains instead of guessing | Tie detection before any write | `holes_test.py` |
| The reference pages match the code | The generator's check mode | `gen_docs_test.py` |

## Where the truth lives

| Fact | Owner |
|---|---|
| Tools, fields, routing, records, labels, repairs, policy, routines | `core_py/` engine core here, plus `tools/` capabilities and `rebar_mcp_server/` in rebar-mcp, reached through the `ToolCtl` proxy at `tool_system/rebartools/tool_ctl.py` |
| What a harness tool call may do | `tool_system/mcp_client.py` |
| The HTTP surface and the turn path | `tool_system/rebar_api.py` |
| The operator command | `tool_system/rebar_cli.py` |
| The decoder and its checkpoint | `organ/decoder.py` (via the `tool_system/intent_decoder.py` shim) |
| Training pairs, the promotion gate and the pointer | `tool_system/distill.py` |
| The journal and its verdicts | `core_py/capture.py` |
| How production runs | the systemd unit for `rebar-api` |
| The last recorded suite numbers | `docs/_generated/measured.json` |
| The documented measurements | `docs/metrics.json`, rendered and drift-checked by `tool_system/gen_metrics.py` |

## How these docs stay true

The pages under `reference/` are rendered from the code by `tool_system/gen_docs.py`, and `gen_docs_test.py` fails when a page and the code disagree, so a stale table is a failing test rather than a thing a reader has to notice. The prose pages are hand written; the generated ones carry a banner saying so.

Style rules, enforced by the same suite: no em dashes, no double hyphens. Punctuation is plain: semicolons, colons, commas, parentheses, hyphens inside words.

## Go deeper

- [Quickstart](start-here/quickstart.md): install, first answer, the suites, removal.
- [Why rebar](start-here/why-rebar.md): the processor before the graphics card, the 128-byte window, the corpus on disk, why an answer cannot be invented, and why the memory figures are small.
- [A turn, end to end](start-here/the-turn.md): four real turns, and the four shapes an answer can take.
- [Architecture](architecture/index.md): the layers and every mechanism that crosses them, one page per mechanism.
- [Task guides](workflows/index.md): recording, changing, asking, and what an abstain is telling you.
- [Setup](setup/index.md): install rebar yourself (bootstrap, verification, state locations), then [integrate a harness](setup/harness-integration.md) (dsh-rebar worked example) and [configure](setup/configuration.md) it.
- [Operations](setup/operations.md): the unit, restarts, backups, and the order that catches a regression.
- [Reference](reference/index.md): tools and fields, abstain reasons, commands, settings, environment variables, the HTTP surface, and the test files.
- [Changelog](changelog.md): the commit history snapshot through 2026-12-14, day by day.
