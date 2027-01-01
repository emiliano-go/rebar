<!-- description: Install REBAR, start the local CPU + RAM server, and run grounded question answering, verification, reranking, and visual queries. -->

# Quickstart

Install REBAR, start the local server on CPU and RAM, and run your first query.

## Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.10+ | Runs `big_loop.py`, organs, API, and test suites. |
| Rust (`cargo`) | Builds `decoder-rs` (CQ3/CQ4 + `llguidance`), `organ-rs`, and `core-rs`. |
| Tesseract | Required for OCR in the vision endpoint. |
| Linux / macOS | Windows works through WSL. |

A GPU is not required. REBAR runs natively on CPU and RAM.

## 1. Install

```bash
git clone https://github.com/emiliano-go/rebar.git
cd rebar
./scripts/bootstrap.sh
```

`bootstrap.sh` creates `.venv`, installs the Python dependencies, and builds the Rust crates (`decoder-rs`, `organ-rs`, `core-rs`). It is safe to re-run; completed steps are skipped.

## 2. Start the server

```bash
export REBAR_API_KEY=dev-secret
.venv/bin/python tool_system/rebar_api.py
```

The server binds to `127.0.0.1:8791` by default. Set `REBAR_API_PORT` to change the port, or `REBAR_ALLOW_ANONYMOUS=1` for keyless local mode.

REBAR starts as a blank slate with MCP-only external tools. Connect external tools through `tool_system/rebar_mcp.py` as needed.

## 3. Ask a question

```bash
# Health check (no auth)
curl -s http://127.0.0.1:8791/health

# Grounded question answering
curl -s -H "Authorization: Bearer $REBAR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"question": "What was the total Q3 cloud spend?", "top_k": 5}' \
  http://127.0.0.1:8791/v1/rebar/ask
```

Every answer is bound to `State.known` in `TurnGraph` via the Graph-Bound Writer (`jepa_writer.py`, `decoder-rs`) or returns a named abstention reason.

### Verify a claim

```bash
curl -s -H "Authorization: Bearer $REBAR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "claim": "The failover SLA is 30 seconds.",
    "evidence": ["Database failover completes within 30 seconds under normal load."]
  }' \
  http://127.0.0.1:8791/v1/rebar/verify
```

### Rerank passages

```bash
curl -s -H "Authorization: Bearer $REBAR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "database failover SLA",
    "passages": [
      "Database failover completes within 30 seconds.",
      "Weekly team standup is on Mondays."
    ]
  }' \
  http://127.0.0.1:8791/v1/rebar/rerank
```

### Read an image

```bash
curl -s -H "Authorization: Bearer $REBAR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "image_path": "/path/to/receipt.png",
    "question": "What is the total amount?"
  }' \
  http://127.0.0.1:8791/v1/rebar/vision
```

### OpenAI-compatible chat

```bash
curl -s -H "Authorization: Bearer $REBAR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "rebar",
    "messages": [{"role": "user", "content": "how much did I spend on coffee?"}]
  }' \
  http://127.0.0.1:8791/v1/chat/completions
```

## 4. Connect a harness

- **`rebar-code` MCP server**: connect an IDE or agent harness over stdio with `tool_system/rebar_mcp.py`. See [Harness integration](../setup/harness-integration.md).
- **`dsh-rebar` UI**: launch the local Concrete dashboard against `http://127.0.0.1:8791`.

## 5. Check the install

```bash
.venv/bin/python run_suites.py
```

Suites use isolated data roots and do not modify user records. A suite that needs a weight or optional service this machine does not have is reported as skipped, not failed.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `HTTP 401` on `/v1/*` | Send `Authorization: Bearer $REBAR_API_KEY`, or set `REBAR_ALLOW_ANONYMOUS=1` for local mode. |
| Rust crate load error | Run `./scripts/bootstrap.sh` with `cargo` on `PATH`. |
| OCR returns empty | Install the `tesseract` binary; low-confidence OCR abstains. |
| `could not create .venv` | Install `python3-venv` on Debian/Ubuntu. |

**Next:** [A turn, end to end](the-turn.md), or [Setup](../setup/index.md) for configuration and operation.
