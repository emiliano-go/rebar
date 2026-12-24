<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/rebar-logo-dark.svg">
    <img src="docs/rebar-logo.svg" alt="REBAR" width="380" height="152">
  </picture>
</p>

<h1 align="center">REBAR</h1>

<p align="center">
  <em>A small model that finds evidence and copies the answer.</em>
</p>

<p align="center">
  <a href="https://rebar.emiliano-go.com/">
    <img src="https://img.shields.io/badge/Docs-rebar.emiliano-go.com-2C7BE5?style=for-the-badge&logo=readthedocs&logoColor=white" alt="Documentation">
  </a>
  <a href="https://www.python.org/downloads/">
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white&style=for-the-badge" alt="Python">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-10AC84?style=for-the-badge" alt="License">
  </a>
</p>

---

REBAR is deliberately small and limited. It does not try to know everything in its weights. It learns at runtime: it searches your files, your records, the web, or a tool, and when it finds the evidence it copies the answer from it. If it cannot find the evidence, it abstains and says why.

It is not a chatbot and not a general-purpose language model. It is an answer engine built around retrieval, selection, verification, and copy-first output. The model is not trying to sound smart. It is trying to be correct.

## How it answers

1. **Route the request.** Decide whether this is a document question, a web question, an image, a claim, a memory lookup, or a tool call.
2. **Gather evidence.** Search files, read documents and images, query the web, or call a tool. Keep the passages and values that can support an answer.
3. **Decide.** Heads rank the evidence, point to a span, check the answer type, and verify support.
4. **Copy the answer.** The answer is copied from the evidence, not composed from memory. If the evidence is missing or unsupported, REBAR says it cannot answer.

## Architecture

There are only three words to know: **heads**, **organs**, and **organelles**.

### Heads

Heads are the learned parts. Each head makes one narrow judgment: which evidence matters, which span answers the question, which tool to call, which argument fills a slot, or whether the evidence supports the answer. REBAR's heads include the discriminative core (ranking, span selection, verification, abstention), the pointer-copy head, vision and OCR heads, and tool-use heads. A head proposes; an organ decides.

### Organs

Organs own a job end to end. They gather and shape the evidence the heads work on. The main organs are web research, document and visual reading, structured data, verification, and execution and memory. An organ can answer without a head, but a head never replaces an organ's gates.

### Organelles

Organelles are the smaller machines inside an organ: the query composer, the hypothesis graph, the evidence extractor, the answer selector, the grid/KV reader, the OCR-quality gate, the verification gate. They are where most of the work happens.

## Quickstart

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

The [Quickstart](https://rebar.emiliano-go.com/start-here/quickstart/) covers the HTTP API, `rebar-code` MCP, the `dsh-rebar` UI, and the vision endpoint.

## Documentation

- [Overview](https://rebar.emiliano-go.com/): what REBAR is and how it answers
- [Quickstart](https://rebar.emiliano-go.com/start-here/quickstart/): install, run, and connect it
- [The Body](https://rebar.emiliano-go.com/body/): heads, organs, and organelles
- [Architecture](https://rebar.emiliano-go.com/architecture/): the model and the pipeline
- [Reference](https://rebar.emiliano-go.com/reference/): API, CLI, settings, environment, and reasons
- [Contributing](https://rebar.emiliano-go.com/contributing/): development, tests, and releases

## License

MIT
