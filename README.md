# REBAR

**A small model that finds evidence and copies the answer.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white&style=for-the-badge)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-10AC84?style=for-the-badge)](https://github.com/emiliano-go/rebar/blob/master/LICENSE)

REBAR is a local-first answer engine. It does not try to know everything in its
weights. It learns at runtime: it searches your files, your records, the web, or
a tool, and when it finds the evidence it copies the answer from it. If it
cannot find the evidence, it abstains and says why.

It is not a chatbot and not a general-purpose language model. It is an answer
engine built around retrieval, selection, verification, and copy-first output.
The model is not trying to sound smart. It is trying to be correct.

## What it produces

- Answers with the evidence they came from.
- Tool calls with arguments bound from the request and the tool schema.
- Verification results for claims against supplied evidence.
- Named abstentions when the evidence or required argument is missing.

## How it answers

1. **Route the request.** Decide whether this is a document question, a web
   question, an image, a claim, a memory lookup, or a tool call.
2. **Gather evidence.** Search files, read documents and images, query the web,
   or call a tool. Keep the passages and values that can support an answer.
3. **Decide.** Heads rank the evidence, point to a span, check the answer type,
   and verify support.
4. **Copy or abstain.** The answer is copied from the evidence, not composed
   from memory. Missing or unsupported evidence becomes an abstention.

REBAR's contract is simple: **small model + good evidence + correct selection =
copied answer; no evidence = no answer.**

## Architecture

There are three kinds of parts to know: **heads**, **organs**, and
**organelles**.

- **Heads** are the learned parts. Each makes one narrow judgment: which
  evidence matters, which span answers the question, which tool to call, which
  argument fills a slot, or whether the evidence supports the answer. A head
  proposes; an organ decides.
- **Organs** own a job end to end. They gather and shape the evidence the heads
  work on: web research, document and visual reading, structured data,
  verification, and execution and memory.
- **Organelles** are the smaller machinery inside an organ: the query composer,
  the evidence extractor, the answer selector, the grid/KV reader, the
  OCR-quality gate, and the verification gate.

The model is not one network and not one weight file. It is the active heads
and organs working through the production path.

## Quickstart

REBAR requires Python 3.10 or newer. The bootstrap script creates the local
environment and installs dependencies.

```bash
git clone https://github.com/emiliano-go/rebar.git
cd rebar
./scripts/bootstrap.sh

export REBAR_API_KEY=dev-secret
.venv/bin/python tool_system/rebar_api.py
```

Then ask a question:

```bash
curl -s -H "Authorization: Bearer $REBAR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"question": "What was the Q3 cloud spend?", "top_k": 5}' \
  http://127.0.0.1:8791/v1/rebar/ask
```

The [Quickstart](https://rebar.emiliano-go.com/start-here/quickstart/) covers
the HTTP API, `rebar-code` MCP, the `dsh-rebar` UI, and the vision endpoint.

## Documentation

- [Overview](https://rebar.emiliano-go.com/): what REBAR is and how it answers
- [Quickstart](https://rebar.emiliano-go.com/start-here/quickstart/): install, run, and connect it
- [The Body](https://rebar.emiliano-go.com/body/): heads, organs, and organelles
- [Architecture](https://rebar.emiliano-go.com/architecture/): the model and the pipeline
- [Reference](https://rebar.emiliano-go.com/reference/): API, CLI, settings, environment, and reasons
- [Contributing](https://rebar.emiliano-go.com/contributing/): development, tests, and releases

## Contributing

Contributions are welcome. Start with the
[Contributing](https://rebar.emiliano-go.com/contributing/) guide for the
development setup, test commands, and release process.

## License

MIT
