<!-- description: Server mode: the multi-tenant deployment profile, its configuration, the discovery endpoint, first-login enrollment, join policy, CORS, limits, and the security checklist. -->

# Server mode: powering organisations

Rebar is one engine with two deployment profiles. **Local** (the default) is
one person's workspace on loopback. **Server** is a multi-tenant deployment:
several people, several organisations, a public URL a client can be pointed
at, and a first-login flow that lets a new user join or create an organisation
without an operator editing files.

Server mode is configuration, not a second codebase. The organisation model,
OIDC/SCIM identity, tenant stores, spaces and record ACLs are the same in both
profiles; the profile decides what the deployment advertises, which browser
origins may read it, which join policy applies and which deployment quotas are
enforced. **Nothing changes for an existing install until
`REBAR_SERVER_MODE=server` is set.**

## Quick start

```bash
export REBAR_DATA_ROOT=/srv/rebar/data          # users/ and orgs/ live here
export REBAR_SERVER_MODE=server
export REBAR_SERVER_NAME="Acme Rebar"
export REBAR_SERVER_URL=https://rebar.acme.example
export REBAR_SERVER_DASHBOARD_URL=https://app.acme.example
export REBAR_ALLOWED_ORIGINS=https://app.acme.example
export REBAR_OIDC_ISSUER=https://idp.acme.example
export REBAR_OIDC_CLIENT_ID=rebar-web
export REBAR_API_KEY="$(openssl rand -hex 32)"   # or REBAR_API_KEYS for many users

python tool_system/rebar_api.py
curl -s localhost:8791/.well-known/rebar | python -m json.tool
```

A deployment that binds a non-loopback interface without any authentication
is refused at startup. Set a key, OIDC, a proxy token, or (for a throwaway
server only) `REBAR_ALLOW_ANONYMOUS=1`.

## Configuration

Every switch is environment-based and read at request time, so a container can
override the persisted identity without rewriting its data volume.

### Profile and identity

| Variable | Default | Meaning |
|---|---|---|
| `REBAR_SERVER_MODE` | `local` | `local` or `server`. `org-server`, `multi-tenant` and `saas` are accepted aliases for `server`; `standalone` and `single-user` for `local`. An unknown value is a startup error, not a silent fallback. |
| `REBAR_SERVER_ID` | from `_server/server.json` | Stable id advertised in discovery (`[A-Za-z0-9][A-Za-z0-9._-]{2,63}`). |
| `REBAR_SERVER_NAME` | from identity file, else `Rebar` | Human name. An env override is not persisted. |
| `REBAR_SERVER_URL` | identity file | Public base URL. Advertised and allowed as a browser origin. |
| `REBAR_SERVER_DASHBOARD_URL` | identity file | Where the dashboard lives. Advertised and allowed as a browser origin. |
| `REBAR_VERSION` | distribution version | Version string a client compares against. |
| `REBAR_API_HOST` / `REBAR_BIND_HOST` | `127.0.0.1` | Interface to bind. Honoured only in server mode; local mode always binds loopback. |

Server identity is written to `<data root>/_server/server.json` (mode `0600`,
directory `0700`) on the first server-mode start. In local mode it is never
written: a laptop's installation is not a deployment record, and discovery
derives a stable `local_<hash>` id from the data root instead.

The **data root** is the tenant root: `<data root>/users/<uid>/` is a person's
private workspace and `<data root>/orgs/<org>/data/` is an organisation's
tenant workspace. `REBAR_DATA_ROOT` (or `REBAR_TOOL_DATA`) must be set
deliberately for a service; the fallback is the tool package's `tool_data`.
Two Rebar processes must never share a data root unless they are meant to
share every tenant.

### Discovery

| Variable | Default | Meaning |
|---|---|---|
| `REBAR_ALLOWED_ORIGINS` | empty | Comma-separated exact origins. `REBAR_SERVER_ALLOWED_ORIGINS` is an alias. |
| `REBAR_JOIN_POLICY` | `invite` | `open`, `invite` or `closed`. `REBAR_SERVER_JOIN_POLICY` is an alias. |
| `REBAR_SERVER_MAX_ORGS` | `0` (unlimited) | Deployment ceiling on organisations. Creation is refused at the cap. |
| `REBAR_SERVER_MAX_MEMBERS` | `0` (engine default) | Deployment ceiling on members per organisation, on top of the engine's per-organisation quota (default 50 on join). |
| `REBAR_SERVER_JOIN_RATE` | `20` | Join attempts per minute per client address. |
| `REBAR_SERVER_DISCOVERY_RATE` | `120` | Discovery requests per minute per client address. |

The API's own limits (`REBAR_RATE_PER_MIN`, `REBAR_RATE_BURST`,
`REBAR_MAX_BODY`, `REBAR_MAX_INFLIGHT`, `REBAR_SESSION_TTL`) are advertised in
discovery as well, so a client knows what it will be held to.

### Auth and provisioning

OIDC and SCIM are the identity layer documented in
[Integrating a harness](harness-integration.md) and the identity module's own
docstring. Server mode adds no new secret handling; it publishes only the
public half:

* `REBAR_OIDC_ISSUER`, `REBAR_OIDC_CLIENT_ID`, `REBAR_OIDC_REDIRECT_URI`,
  `REBAR_OIDC_SCOPES` appear in discovery. `REBAR_OIDC_CLIENT_SECRET` never
  does.
* `REBAR_SCIM_TOKEN` turns the SCIM surface on; discovery reports a boolean,
  never the token.
* `REBAR_PROXY_TOKEN` enables the dashboard proxy assertion; discovery reports
  that it exists.
* Sessions (`rebar_session` cookie), hashed service keys and the
  `REBAR_API_KEY`/`REBAR_API_KEYS` bearers are unchanged.

## Discovery endpoint

`GET /.well-known/rebar` (alias `GET /v1/rebar/server`) is unauthenticated by
design: a client that has only a URL must be able to find out what the server
is before it can log in. It answers capabilities and public configuration
only.

```json
{
  "schema": "rebar.server/1",
  "mode": "server",
  "server": {"id": "srv_1a2b3c4d5e6f7788", "name": "Acme Rebar",
             "url": "https://rebar.acme.example",
             "dashboard_url": "https://app.acme.example",
             "version": "0.1.0"},
  "capabilities": {"orgs": true, "spaces": true, "acl": true,
                   "invites": true, "multi_tenant": true,
                   "oidc": true, "scim": false, "enrollment": true},
  "auth": {"methods": ["oidc", "session", "service_key"],
           "oidc": {"enabled": true, "issuer": "https://idp.acme.example",
                    "client_id": "rebar-web", "login_url": "/v1/rebar/auth/oidc/login"},
           "scim": {"enabled": false},
           "session": {"cookie": "rebar_session", "ttl_s": 43200}},
  "join": {"policy": "invite", "invite_required": true,
           "endpoints": {"enroll": "/v1/rebar/enroll",
                         "invite_accept": "/v1/rebar/invites/accept"}},
  "dashboard": {"url": "https://app.acme.example"},
  "cors": {"allowed_origins": ["https://app.acme.example"]},
  "limits": {"max_orgs": 0, "max_members_per_org": 0,
             "rate_per_min": 240, "max_body_bytes": 8388608}
}
```

It carries **no** user name, organisation, member count, invite code, secret,
API key or filesystem path. A test asserts exactly that.

## First-login enrollment

A remote client follows one sequence:

1. **Validate the server URL.** Fetch `/.well-known/rebar` and check the
   schema, mode, server id, join policy and limits. `integrations/rebar_server.py`
   does this with the standard library:

   ```bash
   python integrations/rebar_server.py https://rebar.acme.example --expect-orgs
   ```

   URL validation happens before any request: `http`/`https` only, a host, no
   credentials, no query. A server URL is never fetched by the server on the
   client's behalf, so there is no server-side SSRF surface here.

2. **Log in.** OIDC (`/v1/rebar/auth/oidc/login`), a local session
   (`/v1/rebar/auth/local`), a service key, or a bearer key. The result is a
   session cookie or a bearer the client sends on the next calls.

3. **Read the state.** `GET /v1/rebar/enroll` returns the person's profile,
   onboarding steps (`profile`, `org`, `scope`), their organisations, and the
   server's join policy.

4. **Act.** `POST /v1/rebar/enroll` with one `action`:

   | Action | Body | Result |
   |---|---|---|
   | `join` | `{"code": "<invite>"}` or `{"org": "<id>"}` (open policy) | Membership; the answer names the org and role. |
   | `create_org` | `{"name": "Acme", "slug": "acme"}` | A new organisation, caller is owner. |
   | `profile` | `{"display_name": ..., "email": ..., "locale": ..., "timezone": ...}` | Updated profile. |
   | `complete` | `{"step": "scope", "value": "org"}` | One onboarding step recorded. |

   The same join is available as `POST /v1/rebar/orgs/join` for a client that
   has a code but no organisation id, and as `POST /v1/rebar/invites/accept`.

5. **Use the tenant.** Send `X-Rebar-Org: <org>` with every org-scoped call
   (chat, records, memory). The organisation is derived from that header and
   checked against membership on every request; it is never taken from a body.

## Join policy

`REBAR_JOIN_POLICY` applies in server mode; local mode keeps each
organisation's own `join_mode` unchanged.

| Policy | Invite code | Open org join | Effect |
|---|---|---|---|
| `open` | yes | yes | Anyone with an account may join an organisation whose `join_mode` is `open`, or redeem an invite. |
| `invite` (default) | yes | no | Joining needs an invite code; an `open` organisation is still not joinable without one. |
| `closed` | no | no | Self-service joining is off. An administrator adds members through the organisation API. |

Per-organisation `join_mode` (`invite`, `open`, `closed`) still exists and is
the second gate. `closed` at the server is a lockdown: existing members are
unaffected, and admins can still add people.

## CORS

An origin is allowed only by exact match of scheme, host and port:

* Local mode: loopback origins only (`http://127.0.0.1:<port>`,
  `http://localhost:<port>`). `REBAR_ALLOWED_ORIGINS` is ignored.
* Server mode: loopback, plus `REBAR_ALLOWED_ORIGINS`, plus the origin of
  `REBAR_SERVER_URL` and `REBAR_SERVER_DASHBOARD_URL`.
* `*`, `null`, an origin with a path, a query, or userinfo is refused and
  reported as a warning, never widened into an origin.
* A cross-origin answer in server mode carries
  `Access-Control-Allow-Credentials: true` because the session is a cookie.
  That is safe only because the allowed origin is exact; a wildcard is never
  emitted.

## Rate limits, quotas and isolation

* One rate bucket per authenticated principal (`REBAR_RATE_PER_MIN`,
  `REBAR_RATE_BURST`), plus address-keyed buckets for login, discovery and
  join attempts.
* `REBAR_MAX_BODY` bounds every request body; `REBAR_MAX_INFLIGHT` bounds
  concurrent turns; `REBAR_REQUEST_TIMEOUT` bounds a silent connection.
* Deployment quotas: organisations (`REBAR_SERVER_MAX_ORGS`) and members
  (`REBAR_SERVER_MAX_MEMBERS`). Per-organisation turn and member quotas remain
  the engine's (`/v1/rebar/orgs/<org>/quota`, `/orgs/<org>/budget`).
* Tenant isolation is structural: each organisation has its own workspace
  principal (`org-<org>`) and tenant store under `orgs/<org>/data`, and every
  read is filtered by `org` inside the store. A member of one organisation
  cannot read another's records, memory, spaces or learning; a platform admin
  can list organisations but does not get their data by listing them.
* The SCIM surface manages the directory; it does not bypass organisation
  roles. A deprovisioned person's sessions and service keys are revoked.

## Operator view

`GET /v1/rebar/server/config` (admin only) returns the public discovery plus
the operator-only facts: data root, tenant root, identity file, organisation
count, bind host, configuration warnings and the migration dry run.

```bash
curl -s -H "Authorization: Bearer $ADMIN_KEY" \
  localhost:8791/v1/rebar/server/config | python -m json.tool
```

## CLI

```bash
python tool_system/rebar_cli.py server show
python tool_system/rebar_cli.py server init --name "Acme Rebar"
python tool_system/rebar_cli.py server migrate          # dry run
python tool_system/rebar_cli.py server migrate --apply  # write, keep a .bak
```

`server show` prints the profile, identity, join policy, origins, limits,
warnings and the discovery document.

## Migration

Existing installs need nothing: local mode is the default, and no file is
written until server mode starts. When turning an install into a server:

1. Set `REBAR_DATA_ROOT` to the directory that already holds `users/` and
   `orgs/` (or copy it there).
2. Set `REBAR_SERVER_MODE=server` and the public URL settings.
3. Start the API once: it writes `_server/server.json`.
4. If an older deployment kept a `<data root>/server.json`, run
   `server migrate --apply`; it copies the document into `_server/server.json`,
   preserves every existing key, fills the required ones and leaves a
   `server.json.bak` beside the new file.
5. Re-run discovery and the operator view before pointing users at it.

Downgrading is just unsetting `REBAR_SERVER_MODE`: the org data stays, and the
install serves as a local (still multi-workspace) deployment. The identity file
is inert in local mode.

## Security checklist

- Terminate TLS in front of Rebar and set `REBAR_SERVER_URL` to the public
  `https` URL; `http` on a non-loopback host is reported as a warning.
- Keep `REBAR_DATA_ROOT` private to the service account (`0700`); tenant
  directories and `_server/server.json` are written private.
- Set `REBAR_SESSION_COOKIE_SECURE=1` when the dashboard is served over https.
- Do not bind a public interface without authentication; startup refuses it
  unless `REBAR_ALLOW_ANONYMOUS=1` is explicit.
- Give admins deliberately (`REBAR_ADMIN_USERS`); the platform-admin role is
  installation-wide.
- Prefer OIDC plus SCIM for a real organisation, and keep `REBAR_API_KEYS`
  for automation only.
- List exact dashboard origins; never try to make `*` work.

## What server mode is not

- It is not a hosted control plane: there is no account database separate from
  the data root, no billing, no cross-server federation.
- It does not make a public bind safe by itself; it only refuses the most
  dangerous silence.
- It does not change the organisation model, which lives in rebar-mcp and is
  shared by the CLI, MCP, HTTP and `ModelAPI`.
- It does not validate a server URL on the server. Validation is the client's
  job (`integrations/rebar_server.py`) and happens before it contacts anything.

## Tests

```bash
python tool_system/server_mode_test.py       # profile, origins, limits, quotas, migration
python tool_system/server_mode_api_test.py   # two real servers + a remote client
```

The API suite starts an organisation server and a local server on throwaway
ports and data roots. Its tenant-isolation turn needs the core-rs fastpath
library (`REBAR_FASTPATH_LIB`); without it those gates print `SKIP` and the
rest still runs.
