# Rebar integration kit

Ready to copy templates for wiring rebar into another harness, either as a model behind the OpenAI compatible HTTP endpoint or as a subagent toolbox over MCP stdio. This page is the standardized map. Depth on turn semantics, env vars, and troubleshooting lives in [Integrating rebar into a harness](../docs/setup/harness-integration.md). Start the service with the `env.example` values, then copy the template for your harness type and adapt only the keys listed under caveats.

## Standardized matrix

| Shape | Harness type | Config file | Env vars | Verify step |
|---|---|---|---|---|
| HTTP model provider | opencode | `opencode.json.example`, the `provider.rebar` block | Service process uses `env.example`. The opencode process needs `REBAR_API_KEY` set to the same value when the service key is set, because the template reads it by env substitution | `curl -s -H "Authorization: Bearer $REBAR_API_KEY" http://127.0.0.1:8791/v1/models` lists `rebar`, then select the rebar provider model in opencode and send a teach turn followed by a query turn |
| HTTP model provider | DSH and dsh-rebar | `dsh-provider.json.example` (values document, see caveats) | Service process uses `env.example` | Same curl check (with the Bearer header), then select the registered model in the DSH model selector and send `remember that my sister is Maria` followed by `who is my sister?` |
| HTTP model provider | Any OpenAI compatible client | Provider values in `dsh-provider.json.example`: `api` is DSH dialect, the `baseURL` and model id values are the portable part | Service process uses `env.example`. Add a Bearer `REBAR_API_KEY` header in the client when the service key is set | `curl -s http://127.0.0.1:8791/v1/chat/completions` with model `rebar`, one teach turn, one query turn, then a destructive turn completed by a bare `confirm` turn |
| MCP server over stdio | opencode | `opencode.json.example`, the `mcp.rebar` block | Server entry `environment` block sets `REBAR_DATA_ROOT`, `REBAR_TOTEM`, and `REBAR_TOTEM_PROJECT` for the MCP process | Start opencode with the config merged, confirm the six rebar tools are listed, call `rebar_status`, then call `rebar_handle` with text `Hi` |
| MCP server over stdio | Generic MCP client | `mcp-servers.json.example` | Server entry `env` block sets `REBAR_DATA_ROOT`, `REBAR_TOTEM`, and `REBAR_TOTEM_PROJECT` for the MCP process | Send `initialize` and confirm `serverInfo` name `rebar`, then `tools/list` shows the six tools and a `rebar_handle` teach and query pair round trips facts |
| MCP server over stdio | DSH dsh-mcp-client transport | Start from `mcp-servers.json.example` and adapt the keys to the DSH client dialect in use | Same server entry env values | Same handshake check: `initialize` returns name `rebar`, `tools/list` shows six tools, teach and query round trip through `rebar_handle` |
| Embedded Python | Python harness process | No config file in this kit. Construct `rebartools.tool_ctl.ToolCtl` in process as shown in the harness integration doc | Process env, mainly `REBAR_DATA_ROOT` and the Totem pair | Run one embedded teach, query, and confirm sequence in process and confirm the record round trips |

## Files in this kit

- `env.example`: canonical environment block for the HTTP service, with the MCP server sharing the data root and Totem settings. Copy the values into a systemd unit environment file or export them in the launching shell.
- `opencode.json.example`: opencode config with a rebar provider (`npm` package `@ai-sdk/openai-compatible`, `baseURL` `http://127.0.0.1:8791/v1`, model `rebar`) and a local MCP server entry running `tool_system/rebar_mcp.py` with `.venv/bin/python`.
- `mcp-servers.json.example`: generic MCP client servers config with the rebar stdio server under the widely used `mcpServers` shape.
- `dsh-provider.json.example`: DSH and dsh-rebar provider registration values (`api` `openai-completions`, `baseURL` `http://127.0.0.1:8791/v1`, model `rebar`) in a neutral values shape following the example already documented in the harness integration doc.

Runnable clients (no template editing needed, they read the same env values):

- `api_curl_examples.sh`: health, models, one plain turn, one streaming turn, the pending-confirm flow, error cases and a CORS preflight.
- `openai_python_example.py`: the official OpenAI Python SDK, with `--stream` and `--confirm-flow`.
- `openai_node_example.mjs`: the official OpenAI Node SDK, with `--stream` and `--confirm-flow`.
- `stdlib_client_example.py`: `urllib` plus a hand-written SSE parser, no third-party package.
- `rebar_server.py`: discovers and validates a Rebar server URL (`/.well-known/rebar`) before login, for the first-login/join-org wizard; read-only, no credential sent.

The wire contract these examples follow is [OpenAI-compatible API integration](../docs/setup/api-integration.md).

The machine-readable contract is [`docs/reference/openapi.json`](../docs/reference/openapi.json) (OpenAPI 3.1): it fully describes the OpenAI-compatible core plus a representative `/v1/rebar` subset, and lists every other implemented route in `x-rebar-extension-routes`. `rebar_client.py` is the dependency-free standard-library client behind `rebar_client_example.py`; the OpenAI SDK examples use the official packages and are optional.

## Caveats: keys each harness must adapt

JSON templates have no comments, so every uncertain or harness specific choice is listed here instead of in the template files.

- opencode provider id and model key: the template uses provider id `rebar` and model key `rebar`, so the selector name is `rebar/rebar`. Renaming either key renames the selector entry. The model key is the wire model id sent to the server. The server reports `rebar` from `/v1/models` by default (`REBAR_API_MODEL` to change) and accepts any model value on chat requests, so keep the wire id and the service model id aligned.
- opencode `apiKey`: the template uses `{env:REBAR_API_KEY}` substitution, which requires an opencode version that expands env substitution in config strings. The service key must match the one the server was started with (or the server must run with `REBAR_ALLOW_ANONYMOUS=1`, in which case any placeholder works). Replace the substitution with the literal key if your opencode version does not expand it.
- opencode MCP entry: `type` `local`, `command` as an array, `enabled`, and `environment` are the opencode local server dialect. Generic MCP clients instead expect `command` as a single string plus an `args` array and an `env` object, as in `mcp-servers.json.example`. Do not mix the two dialects in one file.
- Generic MCP top level key: `mcpServers` is the shape documented for many MCP clients and is the shape the harness integration doc uses as its wire example, but it is not universal. Some clients use a different top level key or a settings UI. Keep the server entry values (`command`, `args`, `env`) and adapt the wrapper to your client.
- DSH provider file shape: no canonical DSH config file shape exists in this repository. The repo documents only the registration values (`api`, `baseURL`, model id) and the wire shapes. `dsh-provider.json.example` is therefore a plain key and value document to copy values from into the dsh-rebar model selector or provider registration, not a drop in file. The `models` list key follows the shape example in the harness integration doc.
- Paths: template commands use relative paths (`.venv/bin/python` and `tool_system/rebar_mcp.py`) and assume the client launches the server with the repository root as working directory. Many MCP clients launch servers from elsewhere, so production configs should use absolute paths for both the interpreter and `rebar_mcp.py`. The same applies to `REBAR_DATA_ROOT` and `REBAR_TOTEM_PROJECT` values.
- Service values are deployment choices: port `8791`, data root, Totem project root, chat user, and API key in `env.example` are starting points for a loopback service. Change the port when it is taken, set a real `REBAR_API_KEY` before the port is reachable from anyone but loopback, and use `REBAR_API_KEYS` when one HTTP process must serve several users.

## MCP behavior notes

The MCP server negotiates by echoing the client `protocolVersion` from `initialize` params when it is a string and falling back to `2024-11-05` otherwise, reports `serverInfo` name `rebar` with title `Rebar`, and returns `structuredContent` on `rebar_handle`, `rebar_status`, `rebar_reconcile`, and `rebar_list_tools` results alongside the unchanged text content. Tool annotations mark `rebar_status` and `rebar_list_tools` read only, `rebar_handle` not read only because turns can mutate records through the confirm flow, and `rebar_reconcile`, `rebar_register_tool`, and `rebar_unregister_tool` destructive. Unknown methods still return JSON-RPC error `-32601`, unknown tools still return an `isError` result, and user id validation is unchanged.

## Quick verify

```bash
curl -s http://127.0.0.1:8791/v1/models
curl -s http://127.0.0.1:8791/healthz
```

For MCP, send one `initialize` request over stdio and confirm the reply carries `serverInfo` name `rebar`, then `tools/list` and one teach plus query pair through `rebar_handle`. Full checklists, including the confirm flow and wrong key rejection, are in the harness integration doc.
