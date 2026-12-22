# Quickstart

Install REBAR, start the local HTTP server, and run grounded Q&A, verification, reranking, and visual queries on CPU.

## Prerequisites

| Requirement | Minimum | Notes |
|---|---|---|
| Python | 3.10+ | Used for API server, orchestration, and offline training |
| Rust (`cargo`) | Stable | Builds zero-PyTorch `decoder-rs` and `organ-rs` crates |
| OS | Linux / macOS | Windows supported via WSL |
| GPU | Not required | CPU-first serving (`decoder-rs` Cactus CQ2/CQ3/CQ4); GPU optional for 5th Head (`84 ms` vs `152 ms` CPU) |
| Tesseract | Optional | Required for verify-first OCR in `/v1/rebar/vision` |

## 1. Install and Build

```bash
git clone https://github.com/emiliano-go/rebar.git
cd rebar
bash scripts/bootstrap.sh
```

`bootstrap.sh` creates `.venv`, installs Python dependencies, and compiles the Rust crates (`organ-rs`, `decoder-rs`). Nothing is installed system-wide.

## 2. Start the HTTP Server

```bash
export REBAR_API_KEY=dev-secret
.venv/bin/python tool_system/rebar_api.py
```

By default, the server binds to `127.0.0.1:8791`. Set `REBAR_API_PORT` to change the port, or `REBAR_ALLOW_ANONYMOUS=1` for keyless single-user local mode.

## 3. Run API Requests

### Health & Capabilities

```bash
# Unauthenticated liveness check
curl -s http://127.0.0.1:8791/health

# Installed tools, active model tiers, and feature flags
curl -s -H "Authorization: Bearer $REBAR_API_KEY" \
  http://127.0.0.1:8791/v1/rebar/capabilities
```

### Grounded Q&A (`/v1/rebar/ask`)

```bash
curl -s -H "Authorization: Bearer $REBAR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What was the total Q3 cloud spend?",
    "top_k": 5
  }' \
  http://127.0.0.1:8791/v1/rebar/ask
```

### Claim Verification (`/v1/rebar/verify`)

```bash
curl -s -H "Authorization: Bearer $REBAR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "claim": "The failover SLA is 30 seconds.",
    "evidence": ["Database failover completes within 30 seconds under normal load."]
  }' \
  http://127.0.0.1:8791/v1/rebar/verify
```

### Passage Reranking (`/v1/rebar/rerank`)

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

### Visual Query (`/v1/rebar/vision`)

Runs Apache-2.0 `SigLIP 2` (`25 MB` CQ2 / `37 MB` CQ3), `0 MB` `left`/`center`/`right` spatial grid, and verify-first Tesseract OCR:

```bash
curl -s -H "Authorization: Bearer $REBAR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "image_path": "/path/to/receipt.png",
    "question": "What is the total amount?"
  }' \
  http://127.0.0.1:8791/v1/rebar/vision
```

### OpenAI-Compatible Chat (`/v1/chat/completions`)

```bash
curl -s -H "Authorization: Bearer $REBAR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "rebar",
    "messages": [{"role": "user", "content": "how much did I spend on coffee?"}]
  }' \
  http://127.0.0.1:8791/v1/chat/completions
```

## 4. Connect Tooling

- **`rebar-code` 1.0 MCP Server**: Connect IDE or agent harnesses over stdio JSON-RPC 2.0 via `tool_system/rebar_mcp.py`. See [Harness integration](../setup/harness-integration.md).
- **`dsh-rebar` (Concrete) UI**: Launch the local Concrete dashboard against `http://127.0.0.1:8791` for interactive document, record, and visual inspection.

## 5. Run Verification Suites

```bash
.venv/bin/python run_suites.py
```

Each suite uses an isolated data root and never modifies user records.

## Troubleshooting

| Symptom | Cause & Fix |
|---|---|
| `HTTP 401` on `/v1/*` | Missing `Authorization: Bearer $REBAR_API_KEY` header, or `REBAR_API_KEY` not set (use `REBAR_ALLOW_ANONYMOUS=1` for local keyless mode). |
| Rust crate load error | Run `bash scripts/bootstrap.sh` with `cargo` on `PATH` to build `organ-rs` and `decoder-rs`. |
| OCR returns empty on `/v1/rebar/vision` | Install system `tesseract` binary; verify-first OCR abstains when confidence is below threshold. |
| `could not create .venv` | Install `python3-venv` on Debian/Ubuntu. |
