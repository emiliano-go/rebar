# Integrating rebar into a harness

Rebar integrates in three shapes, and they compose: as a **model** behind an OpenAI-compatible HTTP endpoint, as an **MCP server** over stdio, or **embedded** in Python through `ToolCtl`. A fourth direction runs the other way: harness-provided tools flowing *through* rebar, screened by its argument policy. This page is the setup for all four, with the exact environment variables, payload shapes, and verification steps for each. The HTTP wire details (exact SSE frames, error bodies, auth modes, limits, runnable clients) have their own page: [OpenAI-compatible API integration](api-integration.md).

## Standardized integration kit

Copy ready templates from the [`integrations/`](https://github.com/emiliano-go/rebar/tree/master/integrations) kit in the repository root: `opencode.json.example` for the opencode provider and MCP entries, `mcp-servers.json.example` for generic MCP clients, `dsh-provider.json.example` for DSH provider values, and `env.example` for the canonical service environment block, with the standardized matrix and the caveats about harness-specific keys listed in the kit README.

```text
                         +-----------------------------+
   harness (your agent)  |  Option A: HTTP model       |   rebar_api.py
   --------------------> |  POST /v1/chat/completions  | ------------+
                         |  Option B: MCP server       |   rebar_mcp.py (stdio)
                         |  Option C: embedded ToolCtl |   in-process
                         +-----------------------------+

   harness tools array --(REBAR_MCP_TOOLS=1)--> argument policy --> screened catalogue
        ^                                                              |
        +------------------------- tool results -----------------------+
```

## The default harness: dsh-rebar

The reference install runs rebar inside **dsh-rebar**, the maintainer's fork of DSH (the DeepSeek Harness). If you use any DSH-derived harness, this is the setup to copy; the generic shapes further down (HTTP provider, MCP server, embedding) are the same wirings described without a specific client.

The moving parts, matching how the maintainer's machine is actually wired:

1. **The service.** Rebar's HTTP API runs as a systemd user unit (`rebar-api.service`, bound to `127.0.0.1:8791`; see [Operations](operations.md) for the unit shape). The desktop launcher on the maintainer's machine is the whole trick in one line:

   ```ini
   # ~/.local/share/applications/dsh-rebar.desktop (shape; adjust paths)
   [Desktop Entry]
   Type=Application
   Name=DSH Rebar
   Exec=sh -c "systemctl --user start rebar-api.service; sleep 2; xdg-open http://127.0.0.1:8791/ui"
   Terminal=false
   ```

2. **The model registration.** In dsh-rebar's model selector, register rebar as a provider with `api: openai-completions` and `baseURL http://127.0.0.1:8791/v1`; the model then appears as a selectable model under the id the API reports (`rebar` by default, `REBAR_API_MODEL` to change). From that point a dsh-rebar turn whose model is rebar is one `handle()` call per user message, with pending confirms completed by the next message.
3. **The organ UI.** dsh-rebar's rebar client (`packages/client/ui-rebar`) talks to the same API origin directly (`http://127.0.0.1:8791`) for records and memory panels, and the API itself serves the chat page at `/ui` with working choice/download buttons rendered from `message.ui` affordances. No second service exists.
4. **Harness tools, screened.** With `REBAR_MCP_TOOLS=1` on the API process, tools the harness sends with a turn flow through rebar's argument policy (reads-only by default for unvetted catalogues; see Direction B below). The API also handles DSH's mechanical turn shapes itself: compaction requests get a checkpoint answer instead of being treated as user commands, uploaded files arrive as staged read-only copies named in the handle text, and sampled-time notices are stripped before routing.
5. **Verify from the harness.** Select the rebar model, send `remember that my sister is Maria`, then `who is my sister?`, then an action that needs confirmation and complete it with `confirm`. Type `why` after any turn to see the decision trace. If the model does not appear in the selector, the API is not answering `/v1/models` yet (check the unit, then `curl -s http://127.0.0.1:8791/v1/models`).

Everything after this section applies unchanged to other harnesses: the provider registration values, turn semantics, environment variables, and verification checklist are the same, only the client differs.

## 0. Prerequisites (all shapes)

```bash
git clone https://github.com/emiliano-go/rebar.git
cd rebar
./scripts/bootstrap.sh        # venv, Rust crates, decoder weights dump
```

Bootstrap creates `.venv/` (torch and sklearn live there; production runs the venv interpreter), downloads and hash-verifies the published intent arm into `models/`, builds `organ-rs` and `decoder-rs`, dumps decoder weights from that checkpoint, and runs a repair demo. The `core-rs` fastpath library is **not** built by bootstrap; build it yourself with `cargo build --release --manifest-path core-rs/Cargo.toml` when you want the Rust routing path (`REBAR_FASTPATH_LIB`). Tier 0 (rules only) needs nothing beyond Python; the decoder repair path (tier 1) additionally needs the Rust decoder and a checkpoint with a fresh dump (`REBAR_DECODER=1`, `REBAR_INTENT_CKPT=<path>`). Torch is the offline reference for parity and training, not part of serving. Every shape below serves the same `ToolCtl`, so behaviour, journals, and confirm gates are identical whichever door you use.

Shared variables, whatever the shape:

| Variable | Meaning |
|---|---|
| `REBAR_DATA_ROOT` | Root holding `users/<user>/` workspaces and `orgs/`. Default: the rebar-mcp install's `tool_data/` (or `$REBAR_TOOL_DATA` when set). The HTTP docstring marks overrides as test-oriented; set it deliberately for a service, never per request. |
| `REBAR_TOTEM` | `1` mirrors facts into the Totem store. Both servers set it to `1` by default for their own process (`setdefault`); embedding leaves it off unless you set it. |
| `REBAR_TOTEM_PROJECT` | Totem project root for mirrors (default `~/.rebar/memory`). |
| `REBAR_POLICY` | `module:factory` access policy for privileged operations (see [Tools and policy](../architecture/tools-and-policy.md)). Unset means the engine default. A factory that fails to load propagates at controller construction. |
| `REBAR_HOOKS` | `module:factory` turn hooks. Unset means no hooks. A configured factory that cannot load propagates, by design: a redaction hook that silently never installed is worse than a boot failure. |
| `REBAR_CAPTURE` | Path of the capture journal (the Songe loop). Unset means nothing is recorded. Treat the file as user training data. |

## Option A: HTTP model provider (OpenAI-compatible)

`tool_system/rebar_api.py` serves `/v1/models` and `/v1/chat/completions` (streaming and non-streaming) backed by `ToolCtl.handle()`. This is the surface a harness model selector talks to: register a provider with `api: openai-completions` and `baseURL http://127.0.0.1:8791/v1`, and rebar appears as a selectable model. Production binds loopback (`127.0.0.1:8791` via the systemd unit; see [Operations](operations.md)). The full request/response contract, SSE format and client examples are in [OpenAI-compatible API integration](api-integration.md).

```bash
# With no key and no anonymous opt-in, every guarded route answers 401.
# Set a key (or REBAR_ALLOW_ANONYMOUS=1 for single-user local use).
REBAR_API_PORT=8791 \
REBAR_API_KEY=choose-something \
REBAR_API_MODEL=rebar     \
REBAR_CHAT_USER=default   \
REBAR_MCP_TOOLS=0         \
  .venv/bin/python tool_system/rebar_api.py
```

| Variable | Default | Meaning |
|---|---|---|
| `REBAR_API_PORT` | `8791` | Listen port. |
| `REBAR_API_KEY` | empty | Bearer token for a single-user server. With no key and no `REBAR_ALLOW_ANONYMOUS=1`, callers are refused with 401 (loopback alone is not an identity). |
| `REBAR_API_KEYS` | empty | JSON object or `token=user,...` pairs mapping many Bearer tokens to workspaces; one process then serves many users. |
| `REBAR_ALLOW_ANONYMOUS` | off | `1` accepts callers when no API key is configured, for explicit single-user local use. |
| `REBAR_API_MODEL` | `rebar` | Model id answered by `/v1/models`; chat requests accept any model value and echo it without comparing. |
| `REBAR_CHAT_USER` | `default` | Workspace user for chat turns, read from the server environment and never from request text; it selects `<data_root>/users/<user>/`. |
| `REBAR_MCP_TOOLS` | off | `1` lets harness tools sent with the turn reach the engine (see Direction B). Off by default: a 3M router over a foreign catalogue is a different product, and a missing `mcp_client` module must never take the model down. |
| `REBAR_REQUEST_TIMEOUT` | `20` (seconds) | Closes a silent connection instead of holding a worker. |
| `REBAR_MAX_INFLIGHT` | `64` | Concurrent turns; excess is answered, not queued into swap. |
| `REBAR_MAX_BODY` | 8 MiB | Maximum request body. |
| `REBAR_RATE_PER_MIN` / `REBAR_RATE_BURST` | 240 / 60 | Per-client rate limit. |

Semantics your harness must know:

- **One chat turn is one `handle()` call.** The last user message is the request; multi-turn context is not replayed, because rebar's state is its records, pendings, and memory, not a transcript. Send each instruction as its own turn.
- **Pending confirms ride the next message.** A destructive action returns as a pending confirmation; the next user message with the bare text `confirm` executes it (`decline` refuses). This works identically over HTTP, MCP, and embedding, because the pending lives in the controller, not the transport.
- **Trace is structured output.** HTTP responses carry `trace` (decision steps in pipeline order, plus `ui`/`evidence`/`receipt`) and the reasoning channel carries a `rebar-trace` fence with the same `events`/`ui` plus the trace document: `schema` (`rebar.trace/2`), `about` (the honesty statement - a decision record, not hidden computation), `goal` (your message and what the router understood it as), `outline` (the stages the turn took), `steps` (every event labelled with a status: `done`, `waiting`, `blocked`, `failed` or `info`), `evidence` (deduplicated sources), `assumptions`, `uncertainty` (`level` plus `basis`: `measured` or `not_measured`), `verification` (`passed`, `failed`, `gated` or `not_run`) and `answer` (`status`, `summary`, `anchor`). Every string is redacted for credentials, emails and other users' stored paths before it is sent, and a long trace is capped with `omitted_steps` saying how many middle steps were dropped. `fallback_trace` (doorman verdict, decoder proposal, gate verdicts) rides the internal result dict seen by embedded and MCP callers, not the HTTP payload. Type `why` in chat to render the previous decision as text; the API intercepts it on turns that carry a harness `tools` array, a file handle or a compaction marker, so a bare curl without tools gets the engine's ordinary answer instead.
- **Usage counters are honest but subtle.** The usage block counts bytes (one token is one byte in this model). Whether a model *ran* (decoder hit/miss counters moved) is a different question from whether the model *shaped* the result (`proposed_by` on the result); routing itself can move the counters on a loaded checkpoint. Do not report "the model answered" from counters alone.
- **Streaming** emits reasoning/trace events live; the answer content arrives afterwards as 256-character `content` deltas, then a `finish_reason: "stop"` frame and `data: [DONE]`. Non-streaming returns the composed answer in one payload. `stream_options: {"include_usage": true}` adds the final usage-only chunk (empty `choices`) before `[DONE]`.
- **Errors use the OpenAI envelope.** Every error is `{"error": {"message", "type", "param", "code"}}` with a meaningful HTTP status: 400 for malformed JSON or a bad chat shape, 401 for a missing/wrong key, 404 for an unknown route or `/v1/models/{id}`, 405 for a wrong method, 413 for an oversized body, 429 for the rate limit, 503 for the in-flight cap and 500 for an internal failure.
- **Fields that are accepted but not enforced.** The engine answers once, so `n > 1` still returns one choice, and `max_tokens` / `max_completion_tokens` / `stop` / `temperature` / `top_p` / penalties / `seed` / `user` / `logprobs` are accepted and ignored rather than rejected: the answer is never truncated or resampled by the HTTP layer. `tools` is the exception - it is passed to the MCP turn when `REBAR_MCP_TOOLS` is on (Direction B).
- **CORS is loopback-only.** `OPTIONS` and responses carry `Access-Control-Allow-Origin` only for `http://127.0.0.1:<port>` / `http://localhost:<port>` origins; any other origin gets no CORS header (and `OPTIONS` is 403). This matches the loopback bind: it decides which local page may read the answer, not which machine may ask.

Verify:

```bash
curl -s http://127.0.0.1:8791/v1/models
# {"object": "list", "data": [{"id": "rebar", "object": "model", "created": ..., "owned_by": "rebar"}]}
curl -s http://127.0.0.1:8791/healthz        # declared tier and decoder import state
curl -s http://127.0.0.1:8791/v1/rebar/cost  # cost payload with the running tier
```

### Extra HTTP reads

Beyond chat completions, the same server exposes these reads. They require the same Bearer key as chat unless `REBAR_ALLOW_ANONYMOUS=1`; only `/ui`, `/ui/aliases`, `/healthz` and `/health` skip auth (see [Limits](../architecture/limits.md) and the [API guide](api-integration.md#authentication)):

| Route | Purpose |
|---|---|
| `GET /v1/rebar/records` | Record archives for the chat user. |
| `GET /v1/rebar/memory`, `GET /v1/rebar/memory/export`, `GET /v1/rebar/memory/recall` | Memory payload, restorable export, recall reads. |
| `POST /v1/rebar/memory/import` | Restore an export. |
| `POST /v1/rebar/learning/forget` | Forget learned items through the engine, not by file deletion. |
| `GET /v1/rebar/capabilities` | What this install can do (tools, tiers). |
| `GET /v1/rebar/cost` | Measured cost payload for the running tier. |
| `POST /v1/rebar/verify` | Recompute an answer's arithmetic server-side. |
| `GET /ui` | The bundled chat page. |

The machine-readable HTTP contract is [`docs/reference/openapi.json`](../reference/openapi.json) (OpenAPI 3.1). It fully describes the OpenAI-compatible core and a representative `/v1/rebar` subset; every other implemented route is listed in `x-rebar-extension-routes`, because `tool_system/rebar_api.py` remains the source of truth. A dependency-free standard-library client lives at [`integrations/rebar_client.py`](../../integrations/rebar_client.py), and the contract plus live-client smoke test is `tool_system/openapi_client_test.py`.

## Option B: MCP server over stdio

`tool_system/rebar_mcp.py` speaks JSON-RPC 2.0 line-delimited over stdio (the same transport shape as the dsh-mcp-client). `initialize` echoes the client's `protocolVersion` when it sends one and falls back to `2024-11-05`. One controller per user is cached across calls, so pending confirmation gates survive within a conversation.

```bash
.venv/bin/python tool_system/rebar_mcp.py
# env: REBAR_DATA_ROOT, REBAR_TOTEM_PROJECT, REBAR_POLICY=module:factory,
#      REBAR_HOOKS=module:factory
```

Wire it into any MCP client as a stdio server with command `.venv/bin/python`, args `["tool_system/rebar_mcp.py"]` (absolute paths in production), and the env above. Handshake:

```json
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}
{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2024-11-05","capabilities":{"tools":{"listChanged":false}},"serverInfo":{"name":"rebar","version":"1.0.0","title":"Rebar"}}}
```

Tools exposed:

| Tool | Arguments | Behaviour |
|---|---|---|
| `rebar_handle` | `text` (required), `user` (default `"default"`) | One full conversation turn: greetings, routing, fact teaching, queries, abstentions, returned as the engine response JSON. Destructive actions return `pending_confirm`; a second `rebar_handle` with bare text `confirm` executes. |
| `rebar_status` | (none) | Engine state: tool count, Totem wiring, registry path. |
| `rebar_reconcile` | `tool` (required), `goal` (required, array of record objects), `confirm` (default `false`), `user` | Makes one record tool's visible state match the goal: previews create/edit/delete changes and returns `pending_confirm`, or applies them immediately with `confirm=true` (a later bare `confirm` also applies a preview). |
| `rebar_register_tool` | `spec` (object, required), `user` | Installs a validated tool spec at runtime (contract below). Refusals return an `errors` list, never an exception; nothing lands on a refusal. |
| `rebar_unregister_tool` | `name` (required), `user` | Removes the definition. Records and journals stay on disk; locked tools (`facts`) are refused. |
| `rebar_list_tools` | (none) | Registered tools with keywords, nouns, actions, archive file. |
| `rebar_pipeline` | `operation` (`list`, `templates`, `show`, `validate`, `preview`, `create`, `duplicate`, `delete`, `schedule`, `run`, `history`), `name`, `request`, `template`, `params`, `steps`, `schedule`, `dry_run`, `approved`, `user` | Creates and manages pipelines in one call. `create` accepts a plain-language request, a template plus parameters, or explicit steps; `preview` validates and summarises without saving or running. Invalid input comes back with the violations and a suggested fix for each. |

Call example:

```json
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"rebar_handle","arguments":{"text":"remember that my sister is Maria","user":"emiliano"}}}
```

User ids are validated (`[a-z0-9_-]{1,64}` after lowercasing and space folding) because the harness supplies the string and a traversal there would escape the per-user workspace join. Unknown tools return `isError` with `unknown tool <name>`; unknown methods return JSON-RPC error `-32601`.

## Option C: embed `ToolCtl` in your Python process

For harnesses that already run Python, skip both transports:

```python
import sys
sys.path.insert(0, "tool_system")          # as the servers do
import rebartools.tool_ctl as tool_ctl
from core_py.hooks import BaseHook

class Audit(BaseHook):                      # shape a turn, or just watch it
    def on_turn_end(self, ctx):
        print(ctx.tool, ctx.action, (ctx.result or {}).get("status"))

ctl = tool_ctl.ToolCtl(user="you", data="/srv/rebar-data",
                       policy=None, hooks=[Audit()])
result = ctl.handle("add milk to my shopping list")            # creates at once
pending = ctl.handle("remove the milk from my shopping list")  # pending_confirm
confirm = ctl.handle("confirm")             # pending gates complete as turns
```

Constructor facts that matter:

- `ToolCtl(user="default", data=None, registry=None, policy=None, hooks=(), on_turn_start=None, on_turn_end=None, hooks_raise=True)`. `data=None` uses the deployed default root; `registry=None` loads the shipped `tools_registry.json`, while an injected registry marks the instance as a bench (registration then refuses, read-only).
- `policy=None` is the open default (workspace isolation is the boundary); any injected policy is wrapped fail-closed (`SafePolicy`): exceptions, `None`, or malformed returns deny, and denials log to stderr.
- `handle(text, files=None, on_event=None, hooks=None, on_turn_start=None, on_turn_end=None, hooks_raise=None, session_id=None)` returns the result dict (`status`, `reason` on abstentions, `trace`/`fallback_trace` when present). `session_id` names the conversation the turn belongs to; omitting it keys the memory lane on a hash of the first user message. Turns are serialized per instance; hooks must be fast and non-blocking.
- One instance never touches another user's directory: `data` is the root, the workspace is `<root>/users/<user>`.

### Registering a tool at runtime

A tool is one JSON entry plus its archive file; behavior (routing, CRUD, confirm gates, journaling, abstentions) is inherited. A minimal spec, valid once the archive exists:

```json
{
  "name": "workouts",
  "keywords": ["workout", "training"],
  "archive": "workouts.json",
  "actions": ["create", "edit", "delete", "query"],
  "id_prefix": "wk",
  "fields": {"item": "keyword", "date": "date"},
  "nouns": {"specific": ["run", "swim"], "generic": ["session"]}
}
```

Two preconditions that the example above does not show, both from the MCP route: `id_prefix` must not collide with a shipped tool (`w` belongs to `inventory`), and the archive file must already exist in the user's workspace (`mkdir -p <data>/users/<user> && : > <data>/users/<user>/workouts.json`). With those in place, registration succeeds, a create returns `wk1`, a query returns one record, and unregistration succeeds; the record stays in the workspace's SQLite store after the tool definition is gone. The chat flow creates the archive provisionally instead, which is why prose registration works without the `touch`.

Contract rules the validator enforces (full table in [Tools and policy](../architecture/tools-and-policy.md)): name, archive, and id prefix unique; keywords unique across all tools (collisions refused with the clash list); actions a subset of create/edit/delete/query; at most one field per type, with the `keyword` field named `item` or `title`. Registration is admin-gated by policy, journals to `journal_registry.jsonl`, and rolls back completely on refusal, including removing the provisionally created archive file. The nouns are load-bearing: a record is created only when the request names a specific noun.

```python
resp = ctl.register_tool(spec)     # {"status": "done", ...} or abstain + errors
ctl.handle("add a run to my workouts")
ctl.handle("what workouts do i have")
ctl.unregister_tool("workouts")    # definition goes; records stay on disk
```

From chat the same registration exists in prose ("create a tool called workouts with keywords workout, training and nouns run, swim"), behind a pending-confirm.

## Direction B: harness tools flowing through rebar

When the harness sends its own tools array with each HTTP turn, rebar can route to them instead of dropping the array (the old behaviour, which made harness tools unreachable by construction). Enable with `REBAR_MCP_TOOLS=1` on the API. What reaches the engine then passes the argument policy in `tool_system/mcp_client.py`:

| Variable | Default | Effect |
|---|---|---|
| `REBAR_MCP_ALLOW` | shipped read-shaped patterns | Comma-separated fnmatch patterns replacing the default list wholesale, obeyed literally (`"*"` allows everything; an empty value counts as unset). The setting `mcp_allow` is the per-user equivalent; the environment wins, and an empty `mcp_allow` list denies everything. |
| `REBAR_MCP_HARMLESS` | settings `mcp_harmless` | Comma-separated patterns the operator declares read-only outright; the escape hatch when the argument screen fails closed on a genuinely read-only function with a write-shaped argument name. |
| `REBAR_MCP_CATALOGUE` | on | `0` restores the legacy fixed-depth lexical shortlist (kept so ablations can price the catalogue against it). |
| `REBAR_MCP_EXPANSIONS` | on | `0` disables learned expansions files (absent or rejected files are inert either way). |
| `REBAR_MCP_SEMANTIC` | on | `0` disables the semantic layer in catalogue ranking. |
| `REBAR_MCP_PLAN` | on | `0` disables plan-shaped multi-step handling over harness tools. |
| `REBAR_MCP_PARALLEL` | off | `1` groups independent read-only harness tool calls into one batch so the harness can run them concurrently. |
| `REBAR_MCP_PARALLEL_WRITES` | off | `1` lets write and destructive calls join a parallel batch; leave unset to keep writes sequential. |
| `REBAR_MCP_APPROVED_DEFAULTS` | off | Schema defaults in tool arguments count as approved for the turn. |
| `REBAR_MCP_PROFILE` | `read` | Selects the access profile: built-in `read`, `write` or `danger`, or a custom name under settings `mcp_profiles`. |

Default with nothing configured is the **read** profile: the shipped pattern list (`*_read*`, `*_list*`, `*_search*`, `*_get*`, `get_*`, `*_find*`, `*_stat*`, `*_info*`, `*_status*`, `*_describe*`, `*_output*`, `*_view*`, `*_show*`, `*_lookup*`, `*_query*`) plus any function whose name and required arguments say it changes nothing, screened against mutating verbs and write-shaped schemas. A tool's description is screened too, but verbs that are ordinary nouns or access language in prose (`commit` in "commit log", `grant` in "grants access", `touch`, `set`, `clear`) do not count there; strong verbs (`write`, `delete`, `submit`, `replace`, ...) still do, and every one of them still counts in the tool's name and schema. The list lives in code so a fresh clone gets exactly the reviewed list a git change can review. An explicit allowlist is obeyed literally instead.

With `REBAR_SEMANTIC_AUTOROUTE=1` a connected MCP host catalogue also feeds the semantic auto-train hook (`mcp_client.request_semantic_update`): MCP functions are converted to registry-shaped specs (`organ.semantic_autotrain.mcp_tool_specs`) and merged with the registry, with the registry winning a name collision. When torch is not installed the job reports `skipped` (with `training_ran: false`) instead of `error`, and the head artifact is left byte-identical.

```text
harness turn (tools=[...])
  -> own router already matched? yes -> harness tools never consulted
  -> REBAR_MCP_TOOLS=1 ?
       no  -> tools array dropped (rebar's own tools only)
       yes -> allowed(tools, allow, harmless)
                None configured -> reads-only screen
                list configured -> literal patterns + harmless declarations
              -> catalogue shortlist -> route -> screened call -> result
```

## Direction C: rebar as an MCP client (host mode)

`tool_system/mcp_host.py` connects rebar to other MCP servers over stdio and exposes a merged, fingerprint-pinned catalogue:

```python
from mcp_host import Host

host = Host(
    servers=[
        {"name": "files", "command": ["my-fs-server", "--root", "/srv/docs"],
         "env": {"TOKEN": "..."}, "allow": ["read_*", "search_*"]},
        {"name": "git", "command": "git-mcp-server"},   # string commands are shlex-split
    ],
    pins_path="/srv/rebar-data/mcp-pins.json",
    timeout=30)
delta = host.connect_all()      # {"added": [...], "removed": [...], "changed": [...]}
specs = host.catalogue()        # OpenAI-shaped specs, _mcp_server/_mcp_tool annotated
result = host.call("read_file", {"path": "/srv/docs/a.md"})
host.close()
```

Behaviour worth knowing before you wire it:

- `connect_all()` raises `MCPError` when servers are configured but none connect (per-server failures collect in `host.errors`); on success it returns the pin delta against the saved pins file, so catalogue changes between runs are visible instead of silent. Pins are fingerprints of tool specs.
- Name collisions across servers are exposed as `<server>__<tool>`; unique names stay bare. Per-server `allow` patterns filter at catalogue build when set; unset exposes that server's whole catalogue.
- The catalogue specs carry `_mcp_server` and `_mcp_tool` annotations, which is how a later `call(exposed_name, arguments)` routes back to the right server and original tool name.

## Paths and databases the harness provides

Files and databases reach rebar by path, not by uploading content through the turn. The harness stages bytes on local disk (its own copies, often read-only), then hands rebar paths; rebar copies what it must, records manifests for the rest, and cites paths in answers. Three mechanisms cover it.

### Files by path: received uploads land in the documents inbox

The embedder entry point is `handle(text, files=[(name, path), ...])`. The HTTP surface fills that parameter from the message itself: DSH rides uploads as handle text of the form `[File "report.pdf" (12345 bytes, sha256:...): verbatim read-only copy saved at "/staged/report.pdf"]`, which the API extracts with a strict regex, strips from the user text, and passes as files; the decision trace shows a `file intake` step before the doorman (`N file(s) received - filed to the searchable inbox`). The MCP tool has no files argument (text and user only), so MCP-only harnesses should stage files and mention their paths in text for the HTTP or embedded shapes to receive.

What happens to a received file, in order (`tools/docs_layer.py` in the installed rebar-mcp package):

| Step | Behaviour |
|---|---|
| Filter | Only entries whose source path is an existing file are kept; anything else is skipped silently (per-file failures never fail the turn). |
| Copy | Copied (metadata preserved) into `<data>/documents/inbox/` under its basename; name collisions take `-2`, `-3`, ... suffixes instead of overwriting. |
| Cover | The whole documents tree joins the archive manifest `paths`, and any loaded archive is invalidated, so the very next search covers the new file. |
| Acknowledge | If the turn otherwise abstains (`no_tool`/`no_action`/`no_subject`), the answer is the filing receipt instead: status `done`, tool `docs`, action `receive`, with the hint to say "save this with the reports" to file it by kind. |
| Save by kind | "Save this with the reports" (policy-gated as a docs mutation) moves inbox files into a kind folder named from the target words, or inferred from the filename (report/invoice/receipt/ticket/photo/note hints, `txt`/`md` to notes, else `documents`). Inbox listing is oldest-first, so the newest received file is the natural follow-up target. |

```python
# embedded shape: stage on disk yourself, hand over (name, path) pairs
ctl.handle("what does the contract say about termination?",
           files=[("contract.pdf", "/srv/staging/contract-copy.pdf")])
ctl.handle("save this with the reports")
```

### Databases by descriptor: connect once, ask in plain words

Databases are the same idea for structured sources. `ToolCtl` constructs a `DatabaseLayer` over the workspace at startup (`tools/db_tool.py`): a manifest file `databases.json` in the workspace mapping names to `{"path": ..., "tables": {table: {"columns": {col: role}}}}`. The harness (or the user, through the db tool) connects paths once; role guesses (dimension, measure, date) are made from the schema at connect time and stored, so the question parser never invents a mapping at query time.

```python
name, err = ctl.databases.connect("/srv/data/ledger.db")        # sqlite: introspect schema
name, err = ctl.databases.connect("/srv/data/sales.csv", "sales")  # csv: imported to dbimports/sales.db
ctl.databases.names()        # connected database names, sorted
ctl.handle("which client had the most revenue in q3 2026?")     # routed to the db layer's ask()
```

Guarantees, all enforced in code rather than by convention:

- **Read-only, physically.** Connections open through a percent-quoted `mode=ro` URI (an unquoted `?` or `#` in a filename would otherwise silently point at another file); values are bound as parameters, identifiers come only from the manifest, and write verbs (`delete`, `drop`, `update`, `insert`, `alter`, ...) are refused before parsing, so there is no path from a question to a write.
- **CSV lands in the same manifest.** `connect_csv` imports the file into a generated SQLite database under `<data>/dbimports/<safe-name>.db` with sanitized column names and roles inferred from values (ISO dates are dates, all-numeric columns are measures, the rest dimensions), so the question engine never treats a file differently from a database.
- **Connect failures are values, not exceptions.** Missing files, unreadable schemas, and table-less databases return `(None, "<reason>")` and leave the manifest untouched. Reconnecting an existing name overwrites its manifest entry and re-saves.
- **Questions it cannot map are refused naming what is declared** (the manifest roles), never guessed at the nearest column. The deterministic shapes are compare, total, growth, and single-value by dimension/measure/date, with quarters and months parsed from the question. Named business metrics run through the same `calc/` catalogue inside turns: “roi per client in november”, “roi on ad spend per campaign”, “roi for acme in november” (group-value filter), “revenue growth in november” (against the equal-length previous window), conversion, CAC, churn/retention/GRR/NRR, LTV/payback, GMROI/turnover, sell-through, win rate, NPS, target achievement, burn and runway all compute in exact decimal from the connected table's declared columns (rows fetched bounded at 500,000 for the computation; refusals name missing columns).

### Databases in resolution: descriptors, caps, citations

Connected databases also participate in cross-source resolution (the multihop walk in [Consumer and resolution](../architecture/consumer.md)): the walk passes the workspace `DatabaseLayer` into `tools/multisource.scan(data_dir, databases)`, which normalizes harness-provided descriptors without owning any connection. Accepted forms, per `_db_entries`: a DatabaseLayer-like object with a `.dbs` manifest dict (`{name: {"path": ...}}`), a plain `{name: path-or-spec}` dict, or an iterable of `(name, path)` pairs, `{"name", "path"}` dicts, or bare paths. The harness owns paths and connections at setup time; the model side only consumes descriptors.

Scan rules worth knowing before you point it at a large tree:

| Rule | Detail |
|---|---|
| Sources | Every readable file under `<data>/documents` (`.csv`, `.json`, `.md`, `.markdown`, `.txt`, `.rst`, `.pdf`, `.db`, `.sqlite`, `.sqlite3`), plus each harness database read as SQLite rows under its label. |
| Dedup | A database whose realpath was already scanned as a file is not read twice. |
| Caps | 200 files (sorted walk order), 5 MB per file, 10,000 rows per table. Unreadable files are skipped silently; the caller abstains when the resulting graph has no answer. |
| Structured extraction | Columns classify by header role everywhere: entity (`company`, `entity`, `client`, `name`, `customer`, `account`), relation (`provider`, `vendor`, `supplier`, `seller`, `parent`, `owner`), money (`revenue`, `sales`, `amount`, `gains`, `income`, `turnover`, `total`). |
| Prose extraction | Text contributes only explicit relation lines (`X's provider is Y`, `X provider: Y`) and explicit priced lines (`X sales was 70`), never free inference. |
| Citations | Edges cite as `<source> row: <entity> \| <relation>=<value>` (source is the file basename, or the database label); sales entries carry their cite plus the row's texts, so a rationale step can say exactly where a hop or a sum was read. |
| Disagreement | A fact-store edge and a file/database edge that disagree make the hop ambiguous (the walk abstains naming both), never a coin flip; sales from files sum alongside invoice records with per-source counts stated. |

One consequence to design around: because the scan runs per multihop question over the descriptor set, adding a very large documents tree or many databases costs latency on resolution-shaped questions only (sales-of-provider shapes); ordinary routing and retrieval do not scan. Keep the documents tree curated (kind folders, inbox hygiene) and the caps will rarely bind.

## Hooks and policy plugs (both directions)

```python
# module:factory plugs, loaded by core_py.hooks.load_hooks / rebar_access.load_policy
# myplugin.py
from core_py.hooks import BaseHook

class RedactAndAudit(BaseHook):
    def on_turn_start(self, ctx):
        ctx.text = ctx.text.replace("secret", "[redacted]")   # shaping is allowed
    def on_turn_end(self, ctx):
        ship(ctx.run_id, ctx.tool, ctx.action, ctx.result)    # observing is allowed

def build_hooks():
    return [RedactAndAudit()]
```

```bash
REBAR_HOOKS=myplugin:build_hooks REBAR_POLICY=myplugin:build_policy
```

Hook events: `on_turn_start` (rewrite text, or `ctx.skip(result)`), `on_route` (rewrite tool/action before execution), `on_repair` (rewrite the decoder proposal before the copy gate), `on_turn_end` (replace result; fires on skip and error paths too), `on_error` (observe), `on_register`/`on_unregister` (observe). A failing hook propagates by default (`hooks_raise=True`); set it `False` for telemetry hooks that must never fail a turn. A configured hooks or policy factory that cannot load **propagates when it is loaded**, deliberately: a protection that silently never installed is worse than a boot failure. The servers build controllers lazily, so that is the first turn, not process start (see the last section).

## Verification checklist

```text
[ ] GET /v1/models answers with the configured model id
[ ] GET /healthz and /v1/rebar/cost distinguish declared from loaded state
    (`/healthz`: declared tier and decoder import state; `/v1/rebar/cost`: decoderImported/checkpointPresent)
[ ] teach a fact, ask it back ("remember that my sister is Maria" -> "who is my sister?")
[ ] delete through a pending confirm ("remove the milk from my shopping list" -> "confirm" -> gone; ordinary creates without confirm_create execute immediately, with no pending step)
[ ] type "why": the previous decision renders as a trace
[ ] MCP: initialize returns serverInfo name "rebar"; tools/list shows the six tools
[ ] foreign catalogue: REBAR_MCP_TOOLS=1 plus one harmless read tool is reachable,
    one writer is hidden by the policy and the hide is visible in the result
[ ] wrong REBAR_API_KEY is rejected 401 when a key is configured
```

## Security notes

- The HTTP server assumes loopback. With no API key it refuses callers unless `REBAR_ALLOW_ANONYMOUS=1` was set deliberately; set a key for anything shared, and prefer a reverse proxy or tunnel over widening the bind.
- Exports download is basename-only under `exports/` (a caller-supplied path can never escape the directory) and requires the key like every route except `/ui` and the health checks; do not proxy it past a host boundary without auth in front.
- User ids are server-side only. Never derive the workspace user from message text you do not control; the MCP layer validates the id shape for exactly this reason.
- Capture journals are user data. `REBAR_CAPTURE` writes phrasings; rotate and protect the file like a record archive, and keep it out of shared state.
## Client configuration shapes

Both transports are plain protocols; the snippets below are the wire shapes, not any one harness's config file dialect. Adapt keys to your harness, keep values exact.

MCP stdio server entry (the shape most MCP hosts accept):

```json
{"mcpServers": {"rebar": {
  "command": "/home/you/rebar/.venv/bin/python",
  "args": ["/home/you/rebar/tool_system/rebar_mcp.py"],
  "env": {"REBAR_DATA_ROOT": "/srv/rebar-data",
          "REBAR_TOTEM_PROJECT": "/home/you/.rebar/memory"}}}}
```

HTTP provider registration (shape):

```json
{"provider": {"api": "openai-completions",
              "baseURL": "http://127.0.0.1:8791/v1",
              "models": ["rebar"]}}
```

Chat completion request (the confirm flow, end to end):

```bash
curl -s http://127.0.0.1:8791/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"rebar","messages":[{"role":"user","content":"remove the milk from my shopping list"}]}'
# -> pending-confirm payload; the next turn completes it:
curl -s http://127.0.0.1:8791/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"rebar","messages":[{"role":"user","content":"confirm"}]}'
```

Add `-H "Authorization: Bearer <REBAR_API_KEY>"` to every call unless the server runs in anonymous local mode.

## Multi-user and multi-workspace setups

- **HTTP:** a single-key process serves one `REBAR_CHAT_USER` workspace; with `REBAR_API_KEYS` one process serves many users, each request resolving to its own workspace and cached controller. The workspace is `<REBAR_DATA_ROOT>/users/<user>/`; every turn takes a shared `fcntl.flock` on `<data>/users/<user>/.turn.lock`, and the first mutation upgrades to an exclusive `.write.lock` held to turn end, so same-user processes serialize writes while read-only turns can run beside each other. On platforms without `fcntl` the lock degrades to the in-process lock, and the limitation is logged on the first turn that needs it. See [Multi-user, organisations, and the data root](api-integration.md#multi-user-organisations-and-the-data-root).
- **MCP:** the `user` argument selects the workspace per call and controllers are cached per user, so one server process serves many users with pendings intact per user.
- **Embedded:** construct one `ToolCtl` per user. Instances never touch another user's files, and the user id must come from your server side, never from message text.

## Upgrades and checkpoint promotion

```bash
./scripts/bootstrap.sh --force   # redo venv/arm/build/dump end to end
```

Promoting a retrained arm goes through `distill.promote(path)` (records the previous checkpoint, refuses missing paths), never by overwriting the serving file in place; `rollback()` restores the recorded previous. After promotion, the Rust backend only engages once a fresh dump belongs to the new checkpoint (bootstrap re-dumps; the `(size, mtime_ns)` sidecar identity makes a stale dump fall back to torch instead of serving a diverged stepper). Long-lived processes key the loaded stepper by checkpoint identity, so promotion takes effect without a restart for the decoder; registry changes (tools added at runtime) save immediately and journal.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `/v1/models` answers, chat abstains `no_tool` on everything | Wrong `REBAR_CHAT_USER` workspace (empty facts/records), or tier 0 with no route vocabulary for the phrasing | Check the workspace directory contents; confirm phrasing against registered tools (`rebar_list_tools`). |
| Health reports tier 0 though a checkpoint path is set | Checkpoint named but not loaded (missing file, or `REBAR_DECODER` unset) | Set `REBAR_DECODER=1` and a readable `REBAR_INTENT_CKPT`; the cost endpoint distinguishes named from loaded. |
| Repairs never happen, abstentions only | `REBAR_DECODER` unset, or proposals below the confidence floor | Enable tier 1; check `fallback_trace` on the response for the exact stage that stopped. |
| Rust search slow, Python build fast | Daemon died once and latched to CLI fallback | Restart the service; check stderr for the daemon failure line. Fallback is per-call process spawn by design. |
| Harness tools unreachable over HTTP | `REBAR_MCP_TOOLS` unset (tools array dropped by construction) | Set it to `1` and review the argument policy (reads-only default hides writers deliberately). |
| A harness writer is hidden and the user needs it | Default policy is reads-only for foreign catalogues | Set `REBAR_MCP_ALLOW` patterns (or `mcp_allow`) explicitly; `["*"]` is the whole catalogue and is a deliberate, reviewable choice. |
| `register_tool` returns `access_denied` | Admin gate: policy does not grant registry mutation | Grant it in your `REBAR_POLICY` factory for trusted callers, or register from an admin context. |
| MCP client cannot find the server | Relative paths in stdio config resolve against the client, not the repo | Absolute paths for both the interpreter and `rebar_mcp.py`. |
| Slot filling silently inert | `REBAR_SLOT=1` with a missing `REBAR_SLOT_CKPT` file | Point at an existing checkpoint; `available()` checks existence and fails silent by design (see the slot-fill suite traps). |
## Session lifecycle and state

- **HTTP:** one cached `ToolCtl` per user serves that user's turns; pending confirms, routines, and learned repairs live on that controller across requests. The turn lock serializes `handle()` per instance, so hooks and pendings observe one turn at a time. Streaming and non-streaming forms of the same turn produce the same result dict; only the transport framing differs. A pending confirmation is reachable only from the same session identity (header, session stamp, or the hash of the first user message).
- **MCP:** controllers are cached per user for the life of the server process (`_CONTROLLERS`), which is what makes a `pending_confirm` from one call completable by the next. Invalid user ids raise before any workspace join.
- **Embedded:** your process owns the lifecycle; construct per user, keep instances long-lived if you want pendings and caches to persist, and expect `handle()` to serialize per instance.

## Data directory layout after first run

```text
<REBAR_DATA_ROOT>/
  users/
    <user>/
      <archive>.json          per-tool record stores (workouts.json, facts.json, ...)
      journal_<tool>.jsonl    before/after state per mutation
      journal_registry.jsonl  tool registrations and removals (full specs)
      exports/                memory exports (basename-only downloads)
      learn.json              learned nouns from confirmed creates
  orgs/
    <org>/...                 organisation layer beside the workspaces
~/.rebar/memory/.totem/totem.db   facts mirror (only with REBAR_TOTEM on)
<REBAR_CAPTURE>                   decoder encounter journal (only when set)
```

Nothing else is written implicitly: the organ archive defaults to `~/.local/share/rebar/organ` (or `REBAR_ORGAN_RS_ARCHIVE`), and the checkpoint pointer is `<data_root>/intent_ckpt.json` (see [Training](../architecture/training.md)).

## Registering a tool from chat

The same contract is reachable in prose, which is how a harness user grows the tool set without code. Exact exchange shape (from `tool_system/TOOL_API.md`):

```text
create a tool called workouts with keywords workout, training and nouns run, swim
-> pending_confirm ... reply: confirm
-> Registered the workouts tool - keywords: workout, workouts, training, trainings; record nouns: run, swim.

add a run to my workouts        -> creates record w1
remove the workouts tool        -> pending_confirm -> confirm -> tool gone, records stay on disk
```

Two traps from that contract, both measured: (1) skip the nouns and the tool registers but creates abstain until re-registered with nouns, because a record is created only when the request names a specific noun; (2) chat cannot edit a spec in place, while programmatic registration can replace it (unregister, then register with the new spec; the archive name and its records carry over).

## Error shapes by transport

| Transport | Refusal shape | Notes |
|---|---|---|
| HTTP chat | Rendered answer text plus structured fields on the result (`status`, `reason`, `trace`, `fallback_trace`); auth failure is HTTP 401, `invalid API key` when a key is configured or `no API key is configured...` when none is | Abstentions are normal 200 results with a named reason; only transport/auth failures are HTTP errors. |
| HTTP extra routes | JSON error objects per route (see the API reference) | Memory import/forget go through the engine, not file operations. |
| MCP tools/call | `{"isError": true, "content": [{"type": "text", "text": "..."}]}` for unknown tools and engine exceptions (`rebar error: ...`) | Engine abstentions from `rebar_handle` are successful tool results carrying the abstain dict, not protocol errors; register/unregister refusals instead return `isError` whenever the status is not `done`. |
| MCP unknown method | JSON-RPC error `-32601` | |
| Embedded | Result dicts; `register_tool` refusals return `{"status": "abstain", "reason": ..., "errors": [...]}` and never raise | Policy denials (`access_denied`) use the same dict shape. |
| Organ daemon (internal) | `{"error": "<message>"}` per line | Converted by the adapter into CLI fallback; end users see latency or abstention, never this JSON. |

## Python API surface worth pinning to

| Method | Role |
|---|---|
| `ToolCtl(user, data=, registry=, policy=, hooks=, on_turn_start=, on_turn_end=, hooks_raise=)` | Controller construction (one per user). |
| `handle(text, files=, on_event=, hooks=, ...)` | One turn; returns the result dict. `files` are received uploads filed into the documents inbox first. |
| `register_tool(spec)` / `unregister_tool(name)` | Validated runtime tool-set changes (admin-gated, journaled, rollback-safe). |
| `funnel_counts()` | Decoder adoption funnel counters for benches and dashboards. |
## Load failures surface at first use, not at boot

Both servers construct user controllers lazily: the HTTP `ctl()` builds on first use (warmed by the runtime thread when configured), and the MCP server builds per user on first call. A bad `REBAR_POLICY` or `REBAR_HOOKS` factory therefore does not stop the process from binding or answering `/healthz`; it fails the first turn that needs a controller, with the factory's exception, rather than at startup. Treat a green health check as "process up", not "policy and hooks loaded": the first real turn is the proof. The same laziness applies to the decoder warm-up thread, which is why `/healthz` reports declared tier only while `/v1/rebar/cost` carries the loaded state.
## Proofs and business arithmetic: the sibling repos

Two adjacent pieces finish the map. Both are optional; neither is needed to run rebar as a model.

**Business arithmetic (`calc/`, in this repo).** For money questions over CSV-shaped tables, run the standalone package directly (no server, no model): `python3 calc/business.py --table calc/example.csv --ask "what is the roi per client for november"`, or `--dir <dir>` for multi-table directories where `calc/sources.py` picks the table by header roles and refuses ties by name. Suites: `python3 calc/business_test.py`, `python3 calc/sources_test.py`, or `run_suites.py -k business`. Inside a live turn, prefer connected databases (above) for the same questions; `calc/` is the reproducible CLI for one-off tables.

**Proofs (`rebar-math`, sibling repository).** Claims that hold for all n (Lean statements, integrals as identities, equations to solve with proofs) belong to [rebar-math](https://github.com/emiliano-go/rebar-math), which vendors this repository as a submodule and imports the core through one seam (`model/core.py`: submodule preferred, sibling `../rebar` or `REBAR_HOME` fallback, chosen source recorded). Install and smoke:

```bash
git clone --recurse-submodules https://github.com/emiliano-go/rebar-math
cd rebar-math
python3 prover/setup.py --smoke     # reports model, Lean, Mathlib: what is where
python3 corpus/mathdata.py          # verify the 16 core gold proofs compile
python3 run_suites.py --heavy       # every suite, the Lean one included
```

Weights are committed (`models/rebar8_v7.pt`, 12 MB; no download step). The two non-Python pieces: Lean (reported by setup; `--lean` installs through elan) and Mathlib (only the complex tier needs it; `--mathlib` clones it; path resolution via `REBAR_MODEL_DIR`, `REBAR_MATHLIB_PROJECT`, `REBAR_LEAN`, with `~/.elan/bin/lean` preferred over any system `elan` annotation app). From a harness, `prover/server.py` speaks MCP over stdio with five tools: `math_ask` (read a spec as a statement, then check it), `math_status` (what is installed, with paths), `math_check` (compile Lean through the oracle), `math_ladder` (tactic ladder, then retrieval), and `math_prove` (generate, Lean judges, errors go back). In the maintainer's dsh-rebar install, `dsh-rebar/scripts/rebar-math-setup.sh` installs the served checkout and the bundle patch row starts it; a machine without that checkout fails that row alone, not the harness. Honest boundary, from its measurements: the model itself closes nothing (81 attempts, 0 compiled); the deterministic ladder and search stage close 27/28 core statements and take the hard bench to 11/14. Route proof questions there, value questions to `calc/` or the engine aggregates, and pure arithmetic expressions to the engine's calculator (`tools/calculator_cmd.py` in rebar-mcp): each owner refuses what it cannot check, by name.
