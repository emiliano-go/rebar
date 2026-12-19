# OpenAI-compatible API integration

The HTTP service (`tool_system/rebar_api.py`) speaks the OpenAI chat-completions shape, so an OpenAI client, harness, or plain `curl` can use rebar as a model. Under the wire format it is not an LLM: one chat turn is one `ToolCtl.handle()` call, and the answer is computed from records, memory and rules. That has two consequences worth knowing before you integrate:

- The **last user message is the request**. Earlier messages are used only to recover the conversation's session identity and a few referents; they are not replayed into a model context.
- The model's state lives in **records, pending confirmations and memory**, not in a chat transcript. Destructive actions complete on a later turn with `confirm` or `decline`.

This page is the integration manual: exact request and response shapes, SSE framing, errors, limits, authentication, multi-user setup, and runnable examples. The machine-readable contract is [`openapi.json`](../reference/openapi.json) (OpenAPI 3.1), and the generated [API reference](../reference/api.md) is the complete route table.

## Quick start

Start a loopback service with one API key:

```bash
export REBAR_DATA_ROOT=/srv/rebar-data
export REBAR_API_KEY=choose-something
.venv/bin/python tool_system/rebar_api.py
# rebar-api serving model rebar on 127.0.0.1:8791 (user default, totem 1)
```

In another shell:

```bash
curl -s http://127.0.0.1:8791/healthz
# {"ok": true, "model": "rebar", "user": "default", ...}

curl -s -H "Authorization: Bearer $REBAR_API_KEY" http://127.0.0.1:8791/v1/models
# {"object": "list", "data": [{"id": "rebar", "object": "model", ...}]}

curl -s -H "Authorization: Bearer $REBAR_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"rebar","messages":[{"role":"user","content":"hello"}]}' \
  http://127.0.0.1:8791/v1/chat/completions
```

The service binds `127.0.0.1` on port `8791` by default. Set `REBAR_API_PORT` to move it; the bind address is not configurable.

## Base URL and aliases

Use `http://127.0.0.1:8791/v1` as the OpenAI client's `base_url` (some clients want the origin `http://127.0.0.1:8791` plus an API path; the examples below show both styles).

| Canonical path | Alias | Methods |
|---|---|---|
| `/v1/chat/completions` | `/chat/completions` | `POST` |
| `/v1/models` | `/models` | `GET`, `HEAD` |
| `/v1/models/{id}` | - | `GET` |
| `/healthz` | `/health` | `GET`, `HEAD` |
| `/metrics` | - | `GET`, `HEAD` |

Trailing-slash aliases exist for most `/v1/rebar/*` routes (for example `/v1/rebar/memory/`); see the [API reference](../reference/api.md). A `GET`/`HEAD` route also answers `HEAD` with the same headers and no body.

## Authentication

Every route except `/healthz`, `/health`, `/ui` and `/ui/aliases` requires a Bearer credential.

| Deployment | Header | Identity |
|---|---|---|
| One key | `Authorization: Bearer $REBAR_API_KEY` | `REBAR_CHAT_USER` (default `default`) |
| Many keys | same header with a token from `REBAR_API_KEYS` | the user mapped to that token |
| No key, explicit local mode | none | `REBAR_CHAT_USER` |
| Session | `Cookie: rebar_session=...` or `Authorization: Bearer rs1....` | the user the signed session names |
| Service key | `Authorization: Bearer rk_<id>_<secret>` | the user the hashed key is bound to |
| Dashboard proxy | `X-Rebar-User: <name>` + `X-Rebar-Proxy-Token: <REBAR_PROXY_TOKEN>` from a peer in `REBAR_TRUSTED_PROXIES` | the asserted user |

`REBAR_API_KEYS` accepts either a JSON object or comma-separated pairs:

```bash
REBAR_API_KEYS='{"tok-alice":"alice","tok-bob":"bob"}'
REBAR_API_KEYS='tok-alice=alice,tok-bob=bob'
```

A user name must match `[A-Za-z0-9][A-Za-z0-9._@-]{0,63}` and may not start with `org-` (reserved for organisation workspaces). Malformed `REBAR_API_KEYS` refuses to start.

With no key configured the server **refuses** callers unless single-user local mode is requested explicitly:

```bash
curl -s http://127.0.0.1:8791/v1/models
# {"error": {"message": "no API key is configured: set REBAR_API_KEY or REBAR_API_KEYS, or REBAR_ALLOW_ANONYMOUS=1 for a single-user local server"}}
# HTTP 401

REBAR_ALLOW_ANONYMOUS=1 .venv/bin/python tool_system/rebar_api.py   # opt in
```

`REBAR_ALLOW_ANONYMOUS` is truthy for `1`, `true`, `yes`, `on`. Loopback alone is not treated as identity, because a tunnel, another local process, or a browser page also arrives from `127.0.0.1`. A wrong or non-ASCII Bearer value is `401 {"error": {"message": "invalid API key", "type": "authentication_error", "param": null, "code": "invalid_api_key"}}` with `WWW-Authenticate: Bearer realm="rebar"`; with no key configured at all the message is `no API key is configured: ...`.

`X-Rebar-UI: 1` is **not** an authentication mechanism. It appears only in the CORS allowlist; a request with that header and a loopback `Origin` but no valid Bearer key is still 401.

### Sessions, service keys, and OIDC

A request is resolved in this order: a verified proxy assertion, an explicit
Bearer (session, service key, then legacy key), the browser session cookie,
and finally anonymous mode when it is enabled. A credential that is present
but invalid refuses the request; it never falls through to a weaker one. An
unproven `X-Rebar-User` is ignored for identity, but it also never becomes an
anonymous caller.

**Sessions** are HMAC-signed tokens with no secret in the payload, stored in
`REBAR_AUTH_DIR` (default `<data root>/_auth`) and revocable:

| Route | Purpose |
|---|---|
| `GET /v1/rebar/auth/oidc/login?next=/path` | Start an OIDC login (302 to the provider). |
| `GET /v1/rebar/auth/oidc/callback` | Finish it; sets the session cookie. |
| `POST /v1/rebar/auth/local` | Dev fallback login when `REBAR_LOCAL_AUTH=1`; loopback only. Body `{"user":"alice"}`. |
| `POST /v1/rebar/auth/logout` | Revoke the presented session and clear the cookie. |
| `GET /v1/rebar/auth/me` | The caller, admin bit, and auth method (no secrets). |
| `GET /v1/rebar/auth/sessions` | The caller's live sessions (`?user=` needs an admin). |
| `POST /v1/rebar/auth/sessions/revoke` | `{"session_id": "..."}` or `{"all": true}`. |
| `GET/POST /v1/rebar/service-keys`, `POST /v1/rebar/service-keys/revoke` | Admin-only management of hashed service keys. The clear token is returned once. |

OIDC is configured with `REBAR_OIDC_ISSUER`, `REBAR_OIDC_CLIENT_ID`, and
optionally `REBAR_OIDC_CLIENT_SECRET`, `REBAR_OIDC_REDIRECT_URI`,
`REBAR_OIDC_USER_CLAIM`, `REBAR_OIDC_USER_MAP` and
`REBAR_OIDC_ALLOWED_DOMAINS`. The callback validates state, nonce and the
provider's claims (userinfo, or a signature-verified id_token), then maps the
subject to one workspace user and keeps that binding across email changes.
`REBAR_SESSION_SECRET` (32+ characters) is the deployment key; unset, a 0600
secret is generated in the auth directory, which is a dev fallback, not a
production configuration. Set `REBAR_SESSION_COOKIE_SECURE=1` when the
dashboard is served over https.

**Service keys** are stored only as SHA-256 digests with a lookup prefix, so a
stolen data directory cannot be replayed as a credential. Revoking one is
immediate; the legacy `REBAR_API_KEY`/`REBAR_API_KEYS` values live in the
environment and can only be changed by restarting, which is why new
deployments should use service keys or sessions.

**SCIM provisioning** is a separate trust domain: with `REBAR_SCIM_TOKEN` set,
an IdP provisioning agent may call `/scim/v2/Users` and `/scim/v2/Groups` with
that Bearer. It can manage the directory and, as `REBAR_SCIM_ACTOR`, group
membership through the organisation model's own role checks; it cannot make
turns. Deactivating a user revokes every session and service key they hold.
Without the token the routes are 404.

**Auth audit.** Every identity decision that changes something (login,
revocation, proxy assertion, service-key use, SCIM change) appends one JSON
line to `<auth dir>/auth_audit.jsonl` (0600), with secret-shaped fields
redacted. `REBAR_AUTH_AUDIT_STDERR=1` also echoes them to stderr.

**Proxy and Cloudflare compatibility.** The dashboard proxy path is unchanged
for existing deployments: `REBAR_PROXY_TOKEN` plus `X-Rebar-User` still names
the browser user. What changed is that the assertion is read only from a
trusted hop (`REBAR_TRUSTED_PROXIES`, loopback by default, which matches the
loopback bind). Cloudflare Access headers (`Cf-Access-Authenticated-User-Email`)
are never identity at the engine: only the dashboard proxy in front of them may
translate one, and a client that sends the header directly gets a 401.

## `GET /v1/models`

```bash
curl -s -H "Authorization: Bearer $REBAR_API_KEY" http://127.0.0.1:8791/v1/models
```

```json
{
  "object": "list",
  "data": [
    {"id": "rebar", "object": "model", "created": 1797627323, "owned_by": "rebar"}
  ]
}
```

- One entry, always. `id` is `REBAR_API_MODEL` (default `rebar`).
- `created` is the current Unix time, not a build date.
- `owned_by` is `rebar`.

## `GET /v1/models/{id}`

`GET /v1/models/rebar` returns the single entry (`{"id": "rebar", "object": "model", "created": ..., "owned_by": "rebar"}`). Any other id is 404 with `code: "model_not_found"`:

```json
{"error": {"message": "model 'nope' does not exist", "type": "invalid_request_error", "param": "model", "code": "model_not_found"}}
```

## `POST /v1/chat/completions`

### Request

A minimal request:

```json
{"model": "rebar", "messages": [{"role": "user", "content": "hello"}]}
```

| Field | Type | Behaviour |
|---|---|---|
| `messages` | array, required, non-empty | Each entry must be an object. `content` may be a string, `null`, or a list of objects/strings (OpenAI multimodal shape). Only the last user message that is not a harness notice becomes the turn text; list content contributes each part's `text` joined by spaces. |
| `model` | string | Echoed in the response. Omitted or empty uses `REBAR_API_MODEL`. It is **not** validated against the served id: any string is accepted and echoed. A non-string is 400. |
| `stream` | boolean | Only the literal JSON `true` streams. `"true"`, `"false"` and `1` do not. |
| `stream_options` | object | Only `{"include_usage": true}` changes anything: it adds a final usage frame. Any other type/value is ignored. |
| `tools` | array | Must be a list when present and non-null (otherwise 400). Consulted only when `REBAR_MCP_TOOLS=1`; otherwise the array is accepted and dropped. |
| `org` | string | Organisation scope for the turn. Conflicts with a different `X-Rebar-Org` header are 400. |

Common OpenAI fields that are **accepted and ignored**: `temperature`, `top_p`, `max_tokens`, `max_completion_tokens`, `n` (one choice is always returned), `stop`, `presence_penalty`, `frequency_penalty`, `logprobs`, `top_logprobs`, `seed`, `response_format`, `tool_choice`, `parallel_tool_calls`, `user`, `service_tier`, `metadata`, `store`, `modalities`, `audio`, `prediction`, `reasoning_effort`. There is no sampler to configure: the engine is deterministic.

Useful headers:

| Header | Effect |
|---|---|
| `Authorization: Bearer <key>` | Required unless anonymous mode is on. |
| `Idempotency-Key: <string>` | Non-streaming only. A retry with the same key from the same user and organisation replays the first response verbatim instead of running the turn twice. Truncated to 120 characters, TTL 10 minutes, bounded cache. Streaming requests bypass replay. |
| `X-Rebar-Org: <org>` | Organisation scope (also for read routes). |
| `X-Session-Id`, `X-Dsh-Session`, `X-Conversation-Id` | Pin the conversation/session id used for pending confirmations and turn carry-over. |
| `Content-Type: application/json` | Required for a JSON body; the server does not sniff. |

### Non-streaming response

`stream` omitted or anything but `true` returns one JSON body with HTTP 200:

```json
{
  "id": "chatcmpl-rebar-1797627330429",
  "object": "chat.completion",
  "created": 1797627330,
  "model": "rebar",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "Hi, I'm Rebar. I search your archives, answer questions with exact sources, and run actions on your records. What can I find for you?",
        "ui": [],
        "evidence": [],
        "trace": [
          {"step": "you", "text": "hello", "ms": 0},
          {"step": "route", "verdict": "no record tool matched", "ms": 0},
          {"step": "doorman", "verdict": "smalltalk", "ms": 196}
        ],
        "reasoning_content": "How I decided your last message:\n\n..."
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {"prompt_tokens": 5, "completion_tokens": 133, "total_tokens": 138},
  "evidence": [],
  "receipt": null
}
```

(The text and trace above are real; the reasoning string is abridged.)

| Field | Meaning |
|---|---|
| `id` | `chatcmpl-rebar-<epoch milliseconds>-<suffix>`. |
| `model` | The request's `model` string, or `REBAR_API_MODEL`. |
| `choices[0].message.content` | The rendered answer as Markdown text. |
| `choices[0].message.reasoning_content` | The readable decision trace, followed by a fenced ` ```rebar-trace ` JSON block. |
| `choices[0].message.trace` | The flat decision events in pipeline order. |
| `choices[0].message.ui` | UI affordances for a native client: `button`, `cite`, `download`, `hint`. |
| `choices[0].message.evidence` | Citations the answer was built from (`[]` when none). |
| `choices[0].finish_reason` | `stop` for every engine turn, including abstentions; `tool_calls` when the harness-tools path returned tool calls. Never `length`. |
| `usage` | Byte counts, see below. Always present here. |
| `evidence` | The same list as `message.evidence`, repeated at the top level. |
| `receipt` | A verifiable receipt object when the turn produced arithmetic, else `null`. `POST /v1/rebar/verify` repeats it. |

### Streaming response (SSE)

```bash
curl -N -H "Authorization: Bearer $REBAR_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"rebar","messages":[{"role":"user","content":"hello"}],"stream":true,"stream_options":{"include_usage":true}}' \
  http://127.0.0.1:8791/v1/chat/completions
```

Response headers:

```text
HTTP/1.1 200 OK
Content-Type: text/event-stream
Cache-Control: no-cache
Transfer-Encoding: chunked
```

Each event is one `data: ` line followed by a blank line, inside an HTTP/1.1 chunked body:

```text
data: {"id":"chatcmpl-rebar-1797627346971","object":"chat.completion.chunk","created":1797627346,"model":"rebar","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}

data: {"id":"chatcmpl-rebar-1797627346971","object":"chat.completion.chunk","created":1797627346,"model":"rebar","choices":[{"index":0,"delta":{"reasoning_content":"How I decided your last message:\n\n"},"finish_reason":null}]}

data: {"id":"chatcmpl-rebar-1797627346971","object":"chat.completion.chunk","created":1797627346,"model":"rebar","choices":[{"index":0,"delta":{"reasoning_content":"1. you said: \"hello\"\n"},"finish_reason":null}]}

data: {"id":"chatcmpl-rebar-1797627346971","object":"chat.completion.chunk","created":1797627346,"model":"rebar","trace":[],"ui":[],"evidence":[],"choices":[{"index":0,"delta":{"content":"Hi, I'm Rebar. I search your archives, answer questions with exact sources, and run actions on your records. What can I find for you?"},"finish_reason":null}]}

data: {"id":"chatcmpl-rebar-1797627346971","object":"chat.completion.chunk","created":1797627346,"model":"rebar","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: {"id":"chatcmpl-rebar-1797627346971","object":"chat.completion.chunk","created":1797627346,"model":"rebar","choices":[],"usage":{"prompt_tokens":5,"completion_tokens":133,"total_tokens":138}}

```

Frame order, as actually emitted:

1. One role frame: `delta: {"role": "assistant"}`.
2. Zero or more `reasoning_content` deltas: the live decision trace lines as they happen. On turns with no live events (`why`, compaction, an early error) the whole readable trace and fence arrive in one delta.
3. The closing reasoning deltas: `TRACE_FOOTER` and the ` ```rebar-trace ` fence.
4. Answer `content` deltas, 256 characters each (never split across a code point; the last delta is shorter). The first content frame also carries `ui`, `evidence` and `trace`; later content frames carry them as empty lists.
5. A final frame with `delta: {}` and `finish_reason: "stop"` (or `"tool_calls"`).
6. Only with `stream_options.include_usage`: a usage frame with `"choices": []` and no `finish_reason`.
7. The final `data: [DONE]` sentinel, then the zero-length chunk that ends the chunked body.

The official SDKs tested here (Python `openai` 3.74.0 and Node `openai` 7.79.0) consume the sentinel; a hand-written client can stop on `[DONE]`, on `finish_reason == "stop"`, or at EOF.

When the decoder proposes text during the turn, an additional delta field `rebar_decoder` may appear. It is a draft channel; the canonical answer is still the rendered `content`.

## Turns, pending confirmations, and session identity

A destructive request does not execute immediately. It returns a normal 200 with a pending question in `content`:

```text
add milk to my shopping list
-> "On record: Milk is on your shopping list (Added: Dec 18, 2026)."

remove the milk from my shopping list
-> "**Ready to remove this:** Milk (in shopping).\n\n**Confirm** to proceed - **decline** to back out."

confirm
-> "Removed: Milk was on your shopping list (Added: Dec 18, 2026)."
```

The pending gate lives on the cached `ToolCtl` for the authenticated user, in the conversation identified by the session id. A later request reaches it only if it resolves to the **same** session:

- an explicit `X-Session-Id` / `X-Dsh-Session` / `X-Conversation-Id` header, or
- a trailing `[rebar-session:<id>]` stamp in a message, or
- by default, a hash of the **first user message** in the request.

That default is why a client that re-sends the conversation history works naturally: the first message is unchanged. A client that sends each turn as a fresh one-message request gets a different session id each time, and `confirm` answers `"You have nothing to confirm."` (`trace` shows `doorman: abstain - reason nothing_pending`). Either keep the history prefix stable or send one of the session headers.

Pending confirmations are per user and per process: a restart, a different `REBAR_CHAT_USER`, or a different data root loses them. `decline` refuses the action; the same pending also completes a preview from `/v1/rebar/reconcile`.

Multi-turn context is not replayed. The engine resolves a pronoun or ordinal against a compact preamble of recent turns plus its durable turn log, but it does not see the full transcript as context. Send each instruction as its own turn.

## Usage, trace, and evidence

`usage` counts UTF-8 **bytes**, because this is a byte-level model where one token is one byte:

- `prompt_tokens`: bytes of the request text the engine actually processed (the last user message after normalization and session-mark stripping), not the re-sent history.
- `completion_tokens`: bytes of the rendered answer.
- `total_tokens`: their sum.

There is no prompt cache, so no `prompt_tokens_details.cached_tokens` field exists.

The trace answers *how the decision was made*; it is not hidden chain-of-thought and the `about` field says so. Every string is redacted for credentials, emails and other users' stored paths before it is sent. Long traces are capped with `omitted_steps`.

Whether a **model** was involved is deliberately separate from whether a model shaped the answer: the decoder's hit/miss counters can move during routing even when no model wrote the reply, while `proposed_by` on an internal result marks an adopted decoder repair. Do not infer "the model answered" from the counters alone.

## Errors

Transport and request errors use HTTP status codes with the OpenAI error envelope `{"error": {"message", "type", "param", "code"}}`:

```json
{"error": {"message": "bad request: Expecting property name enclosed in double quotes: line 1 column 2 (char 1)", "type": "invalid_request_error", "param": null, "code": null}}
```

An exception that escapes the POST dispatcher adds a stable machine code and the request id, and marks retryable failures:

```json
{"error": {"message": "internal server error", "code": "internal_error", "request_id": "fbe120fd", "type": "internal_error", "param": null}}
```

| Status | When | Example body |
|---|---|---|
| 400 | Malformed JSON, non-object body, bad `messages`/`model`/`tools` shape, unsupported text, conflicting `org`, conflicting framing | `{"error": {"message": "'messages' must be a non-empty list", "type": "invalid_request_error", "param": null, "code": null}}` |
| 401 | Missing/wrong Bearer key, or no key configured without anonymous mode | `{"error": {"message": "invalid API key", "type": "authentication_error", "param": null, "code": "invalid_api_key"}}`, `WWW-Authenticate: Bearer realm="rebar"` |
| 403 | Admin-only route, denied by access policy, foreign CORS origin | `{"error": {"message": "admin user required"}}` |
| 404 | Unknown route, unknown export, unknown org sub-resource | `{"error": {"message": "not found", "type": "not_found_error", "param": null, "code": "not_found"}}` |
| 404 | Unknown model id on `/v1/models/{id}` | `{"error": {"message": "model 'nope' does not exist", "type": "invalid_request_error", "param": "model", "code": "model_not_found"}}` |
| 405 | `PUT`/`PATCH`/`DELETE` | `{"error": {"message": "method not allowed"}}` with `Allow: GET, HEAD, POST, OPTIONS` |
| 408 | Request body timed out | `{"error": {"message": "request body timed out"}}` |
| 409 | Organisation conflicts (quota, already member, owner must transfer, org exists) | organisation model's refusal object |
| 410 | Invite expired/revoked/used | organisation model's refusal object |
| 411 | Unparseable/missing `Content-Length` on a non-chunked body | `{"error": {"message": "length required"}}` |
| 413 | Body over `REBAR_MAX_BODY` | `{"error": {"message": "body larger than 8388608 bytes", "type": "invalid_request_error", "param": null, "code": "request_too_large"}}` |
| 429 | Rate limit exceeded | `{"error": {"message": "too many turns, retry in 1s", "type": "rate_limit_error", "code": "rate_limit_exceeded", "param": null}}`, `Retry-After: 1` |
| 500 | Unexpected engine failure | `{"error": {"message": "internal server error", "code": "internal_error", "request_id": "..."}}` |
| 501 | Unsupported `Transfer-Encoding` | `{"error": {"message": "unsupported transfer encoding"}}` |
| 503 | All turn slots busy, run ledger unavailable, retryable storage error | `{"error": {"message": "busy: 64 turns already running, retry shortly"}}` |

JSON and SSE responses carry an `X-Request-Id` header (8 hex characters) that matches `error.request_id` when present. An error after the stream has started cannot be sent as a second HTTP response, so the stream is terminated and the connection closed.

Abstentions are **not** HTTP errors. A turn that cannot answer still returns 200, with the refusal sentence in `content` and `trace` naming the reason (for example `doorman: abstain - reason no_subject`).

## Health and metrics

`GET /healthz` (alias `/health`) is unauthenticated and cheap:

```json
{
  "ok": true, "model": "rebar", "user": "default",
  "uptime_s": 15.9, "rss_mb": 41.9, "inflight": 1,
  "tier": 0, "decoder": "unavailable", "decoder_ms": null,
  "decoder_backend": null, "decoder_detail": null
}
```

`tier` is the **declared** tier. `decoder` is `unavailable`, `loading` or `warm`; `decoder_ms`, `decoder_backend` and `decoder_detail` explain the warm-up. A green health check means the process is up and can accept connections, not that a policy, hook or decoder loaded.

`GET /metrics` requires the key and returns Prometheus text exposition (`text/plain; version=0.0.4`):

```text
rebar_http_total{code="200"} 3
rebar_idempotency_entries 0
rebar_inflight 1
rebar_rate_keys 0
rebar_rss_mb 42
rebar_uptime_seconds 16
rebar_request_seconds_bucket{le="0.005",path="/healthz"} 1
...
```

Counters include per-status HTTP totals, request-duration histograms with bounded path labels, inflight, rate-limit keys, idempotency entries, RSS, uptime, and decoder counters when the decoder is already imported. It never loads a model just to report on it.

## Limits

| Variable | Default | Effect |
|---|---|---|
| `REBAR_API_PORT` | `8791` | Listen port on `127.0.0.1`. |
| `REBAR_MAX_BODY` | `8388608` (8 MiB) | Maximum request body. Refused before reading when `Content-Length` declares more; enforced while decoding chunked bodies. |
| `REBAR_RATE_PER_MIN` | `240` | Sustained requests per minute per authenticated principal. `0` disables. |
| `REBAR_RATE_BURST` | `60` | Short-spike allowance for the token bucket. |
| `REBAR_MAX_INFLIGHT` | `64` | Concurrent POST turns; excess gets 503 instead of queueing into swap. |
| `REBAR_REQUEST_TIMEOUT` | `20` seconds | Socket deadline for one connection. Bounds a silent client and a stalled body read; it is not a total turn deadline. |
| `REBAR_MAX_UPLOAD` | `67108864` (64 MiB) | Largest file accepted through a DSH file-handle message. |

Rate limiting is per authenticated user (never per source address, because a tunnel makes every caller look like loopback). It applies to every `POST` route and to `GET /v1/rebar/*`, `/metrics` and `/ui/download`. `GET /v1/models` and the health routes are not rate-limited. The server also checks authentication before taking a turn slot, so an unauthenticated client cannot park one for the socket timeout.

Concurrency and framing details:

- A declared body over the cap returns 413 immediately, because the body is never read.
- `Content-Length` plus `Transfer-Encoding: chunked` in one request is 400 (request-smuggling shape).
- Unsupported transfer encodings are 501; a bad chunk size or terminator is 400.
- A request that stalls mid-body is answered 408 after the socket deadline.
- A 429 carries `Retry-After` (seconds); back off that long before retrying.

## CORS

The server is not a general web API. CORS is granted only to loopback HTTP origins matching `http://127.0.0.1:<port>` or `http://localhost:<port>` (no `https`, no other hosts):

- `OPTIONS` from an allowed origin: `204` with `Access-Control-Allow-Origin`, `Access-Control-Allow-Methods: GET, HEAD, POST, OPTIONS`, `Access-Control-Allow-Headers: Authorization, Content-Type, Idempotency-Key, X-Rebar-UI, X-Rebar-Org`, `Access-Control-Max-Age: 600`, `Vary: Origin`.
- `OPTIONS` from any other origin: `403` with an empty body.
- JSON responses from an allowed origin echo `Access-Control-Allow-Origin` and `Vary: Origin`.
- SSE streams from an allowed origin carry `Access-Control-Allow-Origin` and `Vary: Origin` too, so a loopback browser page can read the stream. Any other origin gets no CORS header.

There is no `Access-Control-Allow-Credentials`.

## Harness tools (`REBAR_MCP_TOOLS`)

When a harness sends its own `tools` array, rebar can route to them instead of dropping the array. This is **off by default**:

```bash
REBAR_MCP_TOOLS=1 .venv/bin/python tool_system/rebar_api.py
```

With it off, the array is accepted and ignored. With it on, the tools pass the argument policy in `tool_system/mcp_client.py` (reads-only by default for a foreign catalogue), the catalogue is ranked against the request, and a matched call comes back as `tool_calls` in the message (or as streamed `tool_calls` deltas) with `finish_reason: "tool_calls"`. The harness executes the call and sends the result back as a message; rebar reports it as-is.

Policy knobs include `REBAR_MCP_ALLOW`, `REBAR_MCP_HARMLESS`, `REBAR_MCP_PROFILE`, `REBAR_MCP_CATALOGUE`, `REBAR_MCP_SEMANTIC`, `REBAR_MCP_PLAN` and `REBAR_MCP_PARALLEL`. [Integrating a harness](harness-integration.md#direction-b-harness-tools-flowing-through-rebar) documents the full matrix; the short version is that an unset policy is reads-only and an explicit allowlist is obeyed literally.

## Multi-user, organisations, and the data root

One HTTP process can serve many people when `REBAR_API_KEYS` maps tokens to users; controller instances are cached per user (`REBAR_CTL_CACHE`, default 16) and serialise turns per user.

```bash
REBAR_DATA_ROOT=/srv/rebar-data \
REBAR_API_KEYS='{"tok-alice":"alice","tok-bob":"bob"}' \
REBAR_ADMIN_USERS=alice \
  .venv/bin/python tool_system/rebar_api.py
```

| Concept | Where it lives | Notes |
|---|---|---|
| Data root | `REBAR_DATA_ROOT`, else `REBAR_TOOL_DATA`, else the `rebartools` install's `tool_data/` | Set it deliberately for a service. |
| User workspace | `<data_root>/users/<user>/` | Archives, journals, exports, learned aliases, turn log. A user never reads another's directory. |
| Organisation | `<data_root>/orgs/<org>/` (served internally as user `org-<org>`) | Members share records, memory and retrieval in that scope. |
| Chat user | `REBAR_CHAT_USER` (default `default`) | Identity for a single-key or anonymous deployment. |
| Admin users | `REBAR_ADMIN_USERS` (comma list) | May use installation-wide and MCP-management routes. A multi-user deployment grants nothing implicitly; a single-user local install keeps its chat user as the operator. |
| Proxy identity | `REBAR_PROXY_TOKEN` + `X-Rebar-User` / `X-Rebar-Proxy-Token` | For a trusted dashboard proxy; without the secret, or from an untrusted peer, the headers are ignored. |
| Auth state | `REBAR_AUTH_DIR` (default `<data root>/_auth`) | Sessions, hashed service keys, SCIM directory and auth audit, all 0600. |
| Session | `rebar_session` cookie or `rs1.` Bearer | Signed, expiring, revocable; `REBAR_SESSION_TTL` (default 12 h). |
| Service key | `rk_<id>_<secret>` Bearer | Hash-at-rest credential bound to one user; managed by an admin. |
| SCIM | `/scim/v2/*` with `REBAR_SCIM_TOKEN` | Provisioning trust domain; groups act as `REBAR_SCIM_ACTOR`. |
| Controller cache | `REBAR_CTL_CACHE` (default 16) | Bounded LRU of per-user controllers; in-use controllers are pinned. |

Organisation scope is requested with `X-Rebar-Org` (reads and chat) or `org` in the chat body. It is a request, not a grant: membership and quota are checked, and a chat turn consumes the organisation's turn quota. The organisation surface is `/v1/rebar/orgs[/<org>[/<sub>]]` with sub-resources `members`, `invites`, `settings`, `audit`, `activity`, `quota` and `secrets`; identity helpers are `/v1/rebar/me`, `/v1/rebar/me/profile`, `/v1/rebar/me/onboarding`, `/v1/rebar/users` and `/v1/rebar/invites/accept`.

## `/v1/rebar/*` operations

All of these require the same Bearer key as chat (unless anonymous mode is on), and all support the trailing-slash alias where noted. The generated [API reference](../reference/api.md) is the authoritative table; the groups are:

| Group | Representative routes | Purpose |
|---|---|---|
| Records | `GET /v1/rebar/records` | Every archive for the workspace, with fields, counts and records. |
| Memory | `GET /v1/rebar/memory`, `/memory/export`, `/memory/recall?q=...&as_of=...`; `POST /memory/import` | Inspect, export, recall as of a time, and merge a portable copy back. |
| Learning | `GET /v1/rebar/learning`; `POST /v1/rebar/learning/forget` | What was learned; forget through the engine rather than by deleting files. |
| Aliases | `GET/POST /v1/rebar/aliases`; `POST /v1/rebar/aliases/delete` | Name relationships the resolver uses. |
| Capabilities | `GET /v1/rebar/capabilities` | Installed tools and tiers. |
| Cost | `GET /v1/rebar/cost` | Turn cost since process start, split by answering path. |
| Verify | `POST /v1/rebar/verify` | Repeat a receipt's arithmetic; reads no store. |
| Reconcile | `POST /v1/rebar/reconcile` | Make one record tool hold exactly a structured goal, with verification. |
| Harness caps | `GET/POST /v1/rebar/harness/caps`; `POST .../reset` | Memory and context caps with sources. |
| Proactive | `GET /v1/rebar/proactive`, `/proactive/tasks`, `/proactive/notifications`; many `POST` actions | Standing tasks, briefs, schedules and notifications. |
| MCP profile | `GET/POST /v1/rebar/mcp/profile` | Switch the harness-tool allow profile. |
| Canvas / connections | `/v1/rebar/canvas*`, `/v1/rebar/connections*` | Canvas feed and dashboard-managed MCP connections. |
| Downloads | `GET /ui/download?file=<basename>` | One file from the workspace's `exports/` directory; traversal and symlinks are refused. |
| UI | `GET /ui`, `GET /ui/aliases` | Bundled chat and alias editor pages (no key). |

Organisation and identity routes are served by the same process but are not all listed in the generated table; see the section above for their paths.

## Examples

Runnable clients live in the integration kit:

- [`docs/reference/openapi.json`](../reference/openapi.json) - the OpenAPI 3.1 contract for the OpenAI-compatible core and a representative `/v1/rebar` subset, with every other implemented route in `x-rebar-extension-routes`.
- [`integrations/rebar_client.py`](https://github.com/emiliano-go/rebar/blob/master/integrations/rebar_client.py) - the dependency-free standard-library client used by the contract test and its example.
- [`integrations/rebar_client_example.py`](https://github.com/emiliano-go/rebar/blob/master/integrations/rebar_client_example.py) - a runnable stdlib-client example.
- [`integrations/api_curl_examples.sh`](https://github.com/emiliano-go/rebar/blob/master/integrations/api_curl_examples.sh) - health, models, chat, streaming, pending confirm, error cases.
- [`integrations/openai_python_example.py`](https://github.com/emiliano-go/rebar/blob/master/integrations/openai_python_example.py) - the official Python SDK with a streaming client and pending-confirm handling.
- [`integrations/openai_node_example.mjs`](https://github.com/emiliano-go/rebar/blob/master/integrations/openai_node_example.mjs) - the official Node/TypeScript SDK.
- [`integrations/stdlib_client_example.py`](https://github.com/emiliano-go/rebar/blob/master/integrations/stdlib_client_example.py) - no SDK: `urllib` plus a hand-written SSE parser.

A minimal SDK call:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8791/v1", api_key="choose-something")
r = client.chat.completions.create(
    model="rebar", messages=[{"role": "user", "content": "hello"}])
print(r.choices[0].message.content)
```

```typescript
import OpenAI from "openai";
const client = new OpenAI({
  baseURL: "http://127.0.0.1:8791/v1",
  apiKey: process.env.REBAR_API_KEY,
});
const r = await client.chat.completions.create({
  model: "rebar",
  messages: [{ role: "user", content: "hello" }],
});
console.log(r.choices[0].message.content);
```

## Verification checklist

```text
[ ] GET /healthz returns 200 without a key
[ ] GET /v1/models returns one entry with the configured model id
[ ] a chat turn returns 200 with content, trace and usage
[ ] a streaming turn starts with a role frame and ends with finish_reason "stop"
[ ] stream_options.include_usage adds a usage frame with choices []
[ ] a pending action is completed by confirm in the same session (header or stable history)
[ ] a wrong Bearer key is 401
[ ] an oversized body is 413, a flood is 429, an unsupported method is 405
[ ] REBAR_MCP_TOOLS=1 plus one harmless harness tool is reachable; with it off the array is ignored
```

## What this API does not implement

Documented honestly so you do not design around it:

- No token sampling options (`temperature`, `top_p`, `max_tokens`, `stop`, penalties, seeds, `n > 1`); they are accepted and ignored.
- No enforced `response_format`, logprobs, embeddings, `/v1/completions`, image/audio input, or batch API.
- `finish_reason` is never `length`.
- `tool_calls` exist only through the harness-tools path (`REBAR_MCP_TOOLS=1`), not as a general OpenAI function-calling implementation.
