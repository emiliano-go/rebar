<!-- description: REBAR is a small copy-first answer engine. It finds evidence in files, records, images, tools, or the web and copies the answer when it can support it; otherwise it abstains. -->

# REBAR

**A small model that finds evidence and copies the answer.**

REBAR is a local-first answer engine. It does not try to know everything in its
weights. It learns at runtime: it searches your files, your records, the web, or
a tool, and when it finds the evidence it copies the answer from it. If it
cannot find the evidence, it abstains and names the reason.

It is not a chatbot and not a general-purpose language model. The model is
small and limited on purpose. Its work is retrieval, selection, verification,
and copy-first output.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white&style=for-the-badge)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-10AC84?style=for-the-badge)](https://github.com/emiliano-go/rebar/blob/master/LICENSE)

## Three ways in

### Get started

Install REBAR, start the local server, and ask a question. You do not need to
understand the heads to get an answer.

- [Quickstart](start-here/quickstart.md)
- [What REBAR is](start-here/why-rebar.md)
- [A turn, end to end](start-here/the-turn.md)

### Understand the model

Learn what the learned parts do and how an answer is produced.

- [The Body](body/index.md): heads, organs, and organelles
- [Heads](body/heads.md)
- [Organs and organelles](body/organs.md)
- [The model](architecture/model.md)

### Run and extend it

Connect the HTTP API, an MCP harness, or the UI; then read the reference for the
exact surfaces.

- [Setup](setup/index.md)
- [HTTP API](reference/api.md)
- [Reference](reference/index.md)
- [Contributing](contributing/index.md)

## How it answers

1. **Route the request.** Decide whether it is a document question, a web
   question, an image, a claim, a memory lookup, or a tool call.
2. **Gather evidence.** Search files, read documents and images, query the web,
   or call a tool.
3. **Decide.** Heads rank the evidence, point to a span, check the answer type,
   and verify support.
4. **Copy or abstain.** The answer is copied from the evidence, not composed
   from memory. Missing or unsupported evidence becomes an abstention.

REBAR's contract is simple: **small model + good evidence + correct selection =
copied answer; no evidence = no answer.**

## What it produces

- **Answers** with the evidence they came from.
- **Tool calls** with arguments bound from the request and the tool schema.
- **Verification results** for claims against supplied evidence.
- **Named abstentions** when the evidence or the required argument is missing.

Every answer is either grounded in evidence or says what stopped it. A quiet
answer is not a promise about everything the model cannot see; the
[limits](architecture/limits.md) page states those boundaries.

## The body

REBAR has three kinds of parts:

- **Heads** are learned components that make narrow judgments.
- **Organs** own a job end to end and gather the evidence.
- **Organelles** are the smaller machinery inside an organ.

See [The Body](body/index.md) for the map. The model is not one network and not
one weight file; it is the active heads and organs working through the
production path.

## Go deeper

- [Runtime learning](start-here/learns-at-runtime.md): why the weights stay
  fixed while the workspace gets sharper.
- [Songe sleep cycle](start-here/songe-loop.md): optional offline adaptation.
- [Architecture](architecture/index.md): the pipeline and the repository map.
- [Web research](architecture/web-reasoning.md): how multi-hop web questions
  are read.
- [Reference](reference/index.md): API, CLI, settings, environment, and
  abstention reasons.

## Contributing and project resources

- [Contributing](contributing/index.md)
- [Testing](contributing/testing.md)
- [Changelog](https://github.com/emiliano-go/rebar/blob/master/CHANGELOG.md) · [License](https://github.com/emiliano-go/rebar/blob/master/LICENSE)
