# HTTP API Integration

The REBAR HTTP service (`tool_system/rebar_api.py`) exposes an OpenAI-compatible chat endpoint alongside native `/v1/rebar/*` endpoints for grounded Q&A, claim verification, reranking, vision, and capability discovery.

## Start the Server

```bash
export REBAR_DATA_ROOT=/srv/rebar-data
export REBAR_API_KEY=choose-something
.venv/bin/python tool_system/rebar_api.py
# Listening on 127.0.0.1:8791
```

Set `REBAR_API_PORT` to change the port. For single-user local development without a key, set `REBAR_ALLOW_ANONYMOUS=1`.

## Core Endpoints

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/health` | No | Liveness: `ok`, `model`, `user`, `uptime`, `rss`, `inflight` |
| `GET` | `/v1/rebar/capabilities` | Bearer | Installed tools, active model tiers, and feature flags |
| `POST` | `/v1/chat/completions` | Bearer | OpenAI-compatible chat turn (streaming SSE and non-streaming) |
| `POST` | `/v1/rebar/ask` | Bearer | Grounded Q&A with citations, symbolic calc (`argmax`/`sum`/`avg`/`diff`), and abstention reasons |
| `POST` | `/v1/rebar/verify` | Bearer | Claim verification against retrieved or supplied evidence, plus receipt checks |
| `POST` | `/v1/rebar/rerank` | Bearer | Multi-channel + discriminative passage reranking |
| `POST` | `/v1/rebar/vision` | Bearer | `SigLIP 2` zero-shot classification, `left`/`center`/`right` spatial grid, and verify-first Tesseract OCR |

The `/v1/rebar/ask`, `/rerank`, `/verify` and `/route-tool` routes need the loaded CQ model. When it is not loaded they answer `503` with `{"error": {"message": "...", "type": "model_unavailable"}}` naming what is missing; there is no word-overlap substitute. `/v1/rebar/capabilities` still answers `200` with `"loaded": false`.

For the full generated route table (including memory, records, pipelines, and OIDC/SCIM routes), see [HTTP API Reference](../reference/api.md) and [`openapi.json`](../reference/openapi.json).

## Authentication

The discovery and page routes `/health`, `/healthz`, `/.well-known/rebar`,
`/v1/rebar/server`, `/ui`, and `/ui/aliases` are unauthenticated; the
login/logout, OIDC, and SCIM routes authenticate themselves before the
workspace gate. All other endpoints require a Bearer token:

```text
Authorization: Bearer <token>
```

| Mode | Configuration | Identity |
|---|---|---|
| Single key | `REBAR_API_KEY=<secret>` | `REBAR_CHAT_USER` (default `default`) |
| Multi-user keys | `REBAR_API_KEYS='{"tok-alice":"alice","tok-bob":"bob"}'` | Mapped user |
| Anonymous local | `REBAR_ALLOW_ANONYMOUS=1` | `REBAR_CHAT_USER` |
| Session / Service key | OIDC session cookie or `rk_<id>_<secret>` | Authenticated user |

## `curl` Examples

### Health Check

```bash
curl -s http://127.0.0.1:8791/health
```

### Capabilities

```bash
curl -s -H "Authorization: Bearer $REBAR_API_KEY" \
  http://127.0.0.1:8791/v1/rebar/capabilities
```

### Grounded Q&A (`/v1/rebar/ask`)

```bash
curl -s -H "Authorization: Bearer $REBAR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Which region had the highest Q3 revenue?",
    "top_k": 5
  }' \
  http://127.0.0.1:8791/v1/rebar/ask
```

### Claim Verification (`/v1/rebar/verify`)

```bash
curl -s -H "Authorization: Bearer $REBAR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "claim": "Retention is set to 90 days.",
    "evidence": ["Audit logs are retained for 90 days before archival."]
  }' \
  http://127.0.0.1:8791/v1/rebar/verify
```

### Passage Reranking (`/v1/rebar/rerank`)

```bash
curl -s -H "Authorization: Bearer $REBAR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "audit log retention",
    "passages": [
      "Audit logs are retained for 90 days.",
      "Office hours are 9am to 5pm."
    ]
  }' \
  http://127.0.0.1:8791/v1/rebar/rerank
```

### Visual Inspection (`/v1/rebar/vision`)

```bash
curl -s -H "Authorization: Bearer $REBAR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "image_path": "/path/to/diagram.png",
    "question": "What label is on the right?"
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

## Tooling & Clients

- **OpenAI SDK**: Point `base_url="http://127.0.0.1:8791/v1"` and `api_key="$REBAR_API_KEY"`.
- **`rebar-code` 1.0 MCP Server**: Expose REBAR directly over stdio JSON-RPC 2.0 via `tool_system/rebar_mcp.py`.
- **`dsh-rebar` (Concrete) UI**: Connect the Concrete dashboard to `http://127.0.0.1:8791` for interactive document, record, and visual workflows.
