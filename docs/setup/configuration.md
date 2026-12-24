<!-- description: Rebar configuration: the environment variables you set, grouped by state, the HTTP service, identity and sessions, tiers, Rust paths, and harness-facing switches. -->

# Configuration at install time

Rebar configures through environment variables, not files. There is no config file to drift out of sync with the code, and every switch below is read at process start (or controller construction) from the environment of the shape you launched. This page lists the variables you actually set while installing. The complete generated catalogue, including bench-only knobs, is the [environment reference](../reference/env.md).

## State and identity

| Variable | Default | Set it when |
|---|---|---|
| `REBAR_DATA_ROOT` | the rebar-mcp install's `tool_data/` (or `$REBAR_TOOL_DATA`) | Running as a service, or keeping per-user workspaces somewhere durable. Holds `users/<user>/` and `orgs/`. The servers pass it as the controller `data=` root and it overrides `REBAR_TOOL_DATA`. |
| `REBAR_TOOL_DATA` | unset | Fallback data root used when `REBAR_DATA_ROOT` is unset (the engine's `DATA` default). |
| `REBAR_SESSION_STORE` | `<rebar checkout>/.rebar/session_context.json` | Two instances, a test run or a service share one machine: it holds the per-conversation turn log that "what did i just say" and referent resolution read. Point each one at its own file instead of the checkout's. |
| `REBAR_CHAT_USER` | `default` | The HTTP service should serve a specific workspace user. |
| `REBAR_ORGAN_RS_ARCHIVE` | `~/.local/share/rebar/organ` | The organ archive lives elsewhere; setting it also enables the Rust organ. |
| `REBAR_CAPTURE` | unset (off) | You want the Songe journal (decoder encounters as future training data). Treat the file as user data. |
| `REBAR_TOTEM` | servers setdefault `1`; embedding off | Facts mirror into Totem only when exactly `1`. `REBAR_TOTEM_PROJECT` selects the Totem project root (default `~/.rebar/memory`). |

## Service (HTTP shape)

| Variable | Default | Set it when |
|---|---|---|
| `REBAR_API_PORT` | `8791` | The port is taken, or you run several installs. |
| `REBAR_API_KEY` | empty | Set a Bearer token before the port is reachable from anything but loopback. With no key (and no `REBAR_ALLOW_ANONYMOUS=1`) callers get 401; mismatches get 401. `REBAR_API_KEYS` maps many tokens to users instead. |
| `REBAR_API_MODEL` | `rebar` | Your harness should select the model under a different id. |
| `REBAR_REQUEST_TIMEOUT` | `20` (seconds) | How long a silent connection may idle before it is closed; it does not bound an in-process turn. |
| `REBAR_MAX_INFLIGHT` | `64` | Tuning concurrency headroom on small machines. |
| `REBAR_MAX_BODY` | 8 MiB | Uploads bigger than the cap (received-file flow). |
| `REBAR_RATE_PER_MIN` / `REBAR_RATE_BURST` | 240 / 60 | Bench loads that should not be rate-limited. |

## Identity and sessions

| Variable | Default | Set it when |
|---|---|---|
| `REBAR_ADMIN_USERS` | none | You want operator routes (MCP configuration, service keys, the user directory). `REBAR_CHAT_USER` is not an operator implicitly. |
| `REBAR_SESSION_SECRET` | generated 0600 secret in the auth dir | Any deployment: it is the HMAC key for session and OIDC state tokens (32+ characters). |
| `REBAR_SESSION_TTL` | `43200` (12 h) | Sessions should expire sooner or last longer. |
| `REBAR_SESSION_COOKIE_SECURE` | off | The dashboard is served over https. |
| `REBAR_OIDC_ISSUER` / `REBAR_OIDC_CLIENT_ID` / `REBAR_OIDC_CLIENT_SECRET` | unset | People sign in through an OIDC provider instead of local login or keys. |
| `REBAR_OIDC_USER_MAP` | `{}` | An email maps to a workspace name the default local-part rule cannot make (JSON object). |
| `REBAR_LOCAL_AUTH` / `REBAR_LOCAL_USERS` | off / chat user | Development or a single-user machine wants a passwordless session (`POST /v1/rebar/auth/local`, loopback only). |
| `REBAR_TRUSTED_PROXIES` | `127.0.0.0/8,::1/128` | The dashboard proxy runs on a different host or network than the engine. |
| `REBAR_SCIM_TOKEN` / `REBAR_SCIM_ACTOR` | unset | An IdP provisioning agent manages users and group membership over `/scim/v2`. |
| `REBAR_AUTH_DIR` | `<data root>/_auth` | Sessions, hashed service keys, the SCIM directory and the auth audit should live elsewhere (for example on encrypted storage). |

## Tiers and the neural stack

| Variable | Default | Set it when |
|---|---|---|
| `REBAR_CODE` | `1` | Code mode (scaffold/generate/review/outline handlers). `0` disables code mode turns; normal routing answers instead. |
| `REBAR_CODEGEN_EXAMPLE_TIMEOUT` | `30` | Seconds an example check in a `generate` spec may run before it times out. |
| `REBAR_CODE_HOME` | sibling `rebar-code` checkout of the shared repository's main worktree | Where the rebar-code MCP server lives; `$REBAR_CODE_HOME/codegen/serve` is the launcher. A linked worktree resolves to the main checkout's sibling first, then its own parent's. |
| `REBAR_CODE_CMD` | unset | Full command line for the rebar-code MCP server, overriding `REBAR_CODE_HOME` and `REBAR_CODE_SERVER`. |
| `REBAR_CODE_SERVER` | unset | The rebar-code server executable or script, when it is not `$REBAR_CODE_HOME/codegen/serve`. |
| `REBAR_CODE_TIMEOUT` | `30` | Seconds one rebar-code MCP reply may take before the call fails with an honest error. |
| `REBAR_CODE_LOCAL` | `1` | `0` refuses the local compatibility copy when no external rebar-code server is available, instead of falling back with an explicit note. |
| `REBAR_CODE_STDERR_LINES` | `200` | How many server stderr lines are kept in memory for an error report (ring buffer; raise it when debugging a chatty server). |
| `REBAR_CODE_STDERR_TAIL` | `20` | How many of the kept stderr lines an error message quotes. |
| `REBAR_CODE_STDERR_LOG` | unset | File that receives the server's stderr as it arrives, keeping context beyond the in-memory ring; an error names it. |
| `REBAR_CODE_STDERR_LOG_MAX` | `262144` | Byte cap for `REBAR_CODE_STDERR_LOG`. |
| `REBAR_WINDOW_PROFILE` | `2k` | `128` or `2k`: a trained attention profile. A window the weights were not trained at is refused unless `REBAR_ALLOW_EXTRAPOLATED_WINDOW=1`, and is then labelled extrapolated everywhere, never trained. |
| `REBAR_ATTENTION_WINDOW` / `REBAR_WINDOW` | unset | A specific attention window instead of a profile name; the same trained-set rule applies. |
| `REBAR_DOC_CONTEXT_WINDOW` / `REBAR_DOC_CONTEXT_BUDGET` | `32k` | The document-context preset (`16k` or `32k`) or an exact byte budget for retrieval evidence. This is **not** an attention reach and no report calls it one. |

## Rust paths

| Variable | Default | Set it when |
|---|---|---|
| `REBAR_ORGAN_RS` | on when the organ binary exists; `0` opts out | Serving documents through the Rust organ (the production path). `0` opts out (document ingest then refuses, having no Python index), `1` forces it on and `REBAR_ORGAN_RS_ARCHIVE` also enables it while the switch is unset. |
| `REBAR_ORGAN_RS_BIN` | repo build output | The `rebar-organ` binary lives elsewhere. |
| `REBAR_FASTPATH_LIB` | repo build output candidate | The `librebar_core.so` path (tried after the conventional build path; see [The Rust boundary](../architecture/rust-boundary.md)). |
| `REBAR_ROUTE_DEBUG` | off | `1` re-raises Rust route-core load failures instead of degrading, during development. |

## Harness-facing switches

| Variable | Default | Set it when |
|---|---|---|
| `REBAR_MCP_TOOLS` | off | `1` lets harness-provided tools sent with HTTP turns reach the engine, behind the argument policy. |
| `REBAR_MCP_ALLOW` / `REBAR_MCP_HARMLESS` | shipped read-shaped defaults | Allowing specific foreign tools, or declaring a read-only function harmless despite write-shaped argument names. |
| `REBAR_POLICY` | engine default | `module:factory` access policy for privileged operations (registration, mutations per user). |
| `REBAR_HOOKS` | none | `module:factory` turn hooks (audit, redaction, shaping). A configured factory that fails to load stops startup loudly, by design. |
| `REBAR_RESOLVE` | off | `1` enables general alias/possessive context resolution before routing (steps attached to results). |

## Precedence rules worth knowing

- Servers set defaults with `setdefault` for their own process (`REBAR_TOTEM=1` in both the HTTP and MCP servers). An explicit value in your environment always wins over the server's default, and embedding code gets no implicit Totem.
- Serving weights are the exported `RBCQ1` / `RBCQPCG1` files read by `decoder-rs`; `REBAR_DECODER_SO` pins the shared library and the organ runtimes resolve their own weight paths. A missing weight file is an error, never a smaller model.
- `REBAR_MCP_ALLOW` (environment) wins over the per-user `mcp_allow` setting, which wins over the shipped default list in code; `REBAR_MCP_HARMLESS` likewise wins over the `mcp_harmless` setting.
- Toolchain variables for the docs site (`zensical` pin) live in the `docs` extra in `pyproject.toml`, not in this catalogue: they configure the documentation build, not rebar.
