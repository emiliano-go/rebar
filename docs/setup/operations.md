# Operations

How the organ runs on this machine, how to restart it, what to check afterwards, and what to do when a suite fails.

## How production runs

One systemd user unit, one process, one port. Nothing else may bind that port.

| Item | Value |
|---|---|
| Unit | `~/.config/systemd/user/rebar-api.service` |
| Port | `8791` by default (`REBAR_API_PORT`), bound to `127.0.0.1` |
| Environment file | Maintainer-local example (point your unit at your own env file) |
| Key variable | `REBAR_API_KEY` |
| Health check | `GET /healthz` and `/health` (declared tier and decoder import state), unauthenticated; checkpoint detail is on `/v1/rebar/cost` |

The unit is the maintainer's production launch; the repository ships no unit file, and direct launches (`.venv/bin/python tool_system/rebar_api.py`) are supported for development and simpler installs. Either way, a second process against the same data root gives you two organs with two copies of the state in memory, and the one you are talking to may not be the one holding your records.

## Everyday commands

```bash
systemctl --user status rebar-api
systemctl --user restart rebar-api
journalctl --user -u rebar-api -n 50 --no-pager
curl -s localhost:8791/healthz
```

`/healthz` costs nothing and exposes no record, so it is safe to poll. It does not load the model: a health check that loads a model is a health check that takes twenty seconds to tell you the process is alive.

## Before and after every change

A restart is not verification. The order that catches regressions is:

```bash
systemctl --user restart rebar-api
curl -s localhost:8791/healthz
.venv/bin/python tool_system/gen_docs.py --check
.venv/bin/python tool_system/gen_docs_test.py
```

Then the suites that constrain behaviour, from the repository root:

```bash
REBAR_DATA_ROOT=$(mktemp -d) REBAR_TOTEM=0 \
  .venv/bin/python tool_system/learn_test.py
REBAR_DATA_ROOT=$(mktemp -d) REBAR_TOTEM=0 \
  REBAR_DECODER=1 REBAR_INTENT_CKPT=models/rebar-intent-v3d.pt \
  .venv/bin/python tool_system/paraphrase_battery.py
```

A fresh `REBAR_DATA_ROOT` each run is not tidiness. A suite that reads the workspace it left behind last time can pass while the shipped behaviour is broken.

## Backups

```bash
# from the repository root; the CLI module lives in tool_system/
PYTHONPATH=tool_system .venv/bin/python -m rebar_cli backup --keep 7
```

The backup helper tars only `users/<user>` under the data root (records, verdict files, learned vocabulary, settings). It is not the whole install state: copy the registry file (`REBAR_REGISTRY_FILE`, by default `tools_registry.json` in the rebar-mcp checkout), the organ archive, and the checkpoint pointer (`<data_root>/intent_ckpt.json`) separately if you need them back.

## Turning the journal on

`REBAR_CAPTURE` is the one switch that writes request text to disk. With it unset no request text is journalled, the moment check has nothing to score, and distillation has nothing to train on. Turning it on is a decision about retention, not a performance knob, so it is not a default. Record mutations are a separate matter: the archive journals (`journal_<tool>.jsonl`) are written on every create, edit and delete whether or not capture is on.

## Authentication boundary

REBAR is local first, but loopback is not an identity: a tunnel, another local process or a browser page also arrives from `127.0.0.1`.

- With no key configured, guarded routes answer 401 unless `REBAR_ALLOW_ANONYMOUS=1` explicitly asks for single-user local mode.
- With `REBAR_API_KEY` set (or tokens in `REBAR_API_KEYS`), a request needs `Authorization: Bearer <token>`.
- `X-Rebar-UI: 1` with a loopback `Origin` is a **CORS** allowance, not authentication; it does not replace the Bearer key.
- A trusted dashboard proxy may assert a user with `X-Rebar-User` plus `X-Rebar-Proxy-Token: $REBAR_PROXY_TOKEN`, but only from a peer in `REBAR_TRUSTED_PROXIES` (loopback by default); elsewhere both headers are ignored, and Cloudflare Access headers are never identity at the engine.
- Sessions (`rebar_session` cookie or `rs1.` Bearer), hashed service keys (`rk_...`) and OIDC logins are the durable identities. `REBAR_SESSION_SECRET` should be set in a deployment; sessions and service keys are revocable at `/v1/rebar/auth/sessions/revoke` and `/v1/rebar/service-keys/revoke`.
- `REBAR_ADMIN_USERS` names operators explicitly. Unset means no operator in a multi-user deployment; only a single-user local install keeps its chat user as the operator.
- Auth events append to `REBAR_AUTH_DIR/auth_audit.jsonl` (default `<data_root>/_auth`, 0600). Back it up with the data root if an incident review matters.

Only `/ui`, `/ui/aliases`, `/healthz` and `/health` are unauthenticated. If you need defense against another local page, run behind your own authenticating reverse proxy. Widening the bind is not a configuration option here: the server constructs its listener on `127.0.0.1` with no host setting.

## Upgrading schedules written before zones

Schedules now name an IANA zone, and a schedule that names none is read in the server's zone. A schedule written before this change meant UTC, so `at: "09:00"` that meant 09:00 UTC is now read as 09:00 server time. To keep the old meaning, pin the old zone first:

1. `python3 scripts/migrate_schedule_zones.py --root <data_root>` prints what it would change and writes nothing.
2. `python3 scripts/migrate_schedule_zones.py --root <data_root> --apply` rewrites only zone-less schedules. It writes a timestamped `.bak` beside every file it touches and is idempotent; a second run changes nothing.
3. `--zone server` pins the server zone instead of UTC. Pipeline YAML files are rewritten as whole documents, so operator comments in them are not preserved: keep the backup until the schedules have been verified.

## Upgrading from JSON archives

Records live in `<data_root>/users/<user>/rebar.db` (SQLite, WAL). The old per-tool `<tool>.json` archives are no longer read: `REBAR_STORAGE=json` is refused. Back up the data root, then migrate once with the migrator (idempotent, so a second run changes nothing):

```bash
# --dry-run first: writes nothing, prints what would change
python3 tool_system/migrate_to_sqlite.py --data-root <data_root> \
  --registry <rebar-mcp checkout>/tools_registry.json --dry-run
python3 tool_system/migrate_to_sqlite.py --data-root <data_root> \
  --registry <rebar-mcp checkout>/tools_registry.json
python3 tool_system/migrate_to_sqlite.py --data-root <data_root> \
  --registry <rebar-mcp checkout>/tools_registry.json --verify
```

`--verify` compares the JSON and SQLite record sets per tool and exits nonzero on a mismatch. The migrator replays `journal_<tool>.jsonl` as evidence and reports journal-only or archive-only rows rather than resurrecting one over the other. Pass `--registry` explicitly: the script's bundled default still names the pre-split `tool_system/rebartools/tools_registry.json`, which now lives in the rebar-mcp checkout.

## What must never happen

- Do not expose port 8791 publicly without authentication in front of it. If you put a proxy or tunnel in front, terminate authentication there: the service's own key does not stop a local page that sends the dashboard headers, and the bind cannot be widened from configuration.
- Never let a denial be reported as a refusal. They read the same in a log and mean opposite things to whoever is debugging.
- Never run a second organ on the same port to test a change. Restart the unit.

## When something is wrong

| Symptom | First thing to check |
|---|---|
| `/healthz` refuses the connection | unit status, then the journal for a bind error |
| Every request answers 401 | `REBAR_API_KEY` in the environment file against the caller's token |
| The model answers nonsense for long input | the byte cap; see [limits](../architecture/limits.md) |
| A tool never fires | routing vocabulary: `docs/reference/tools.md`, then the abstain reason |
| The decoder never fires | `REBAR_DECODER`, then `REBAR_INTENT_CKPT` exists and loads |
| A reference page looks wrong | it is generated; run `gen_docs.py --check` and fix the code or the map |
