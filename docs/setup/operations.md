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

The backup helper tars only `users/<user>` under the data root (records, verdict files, learned vocabulary, settings). It is not the whole install state: copy the registry file (`REBAR_REGISTRY_FILE`, by default `tool_system/rebartools/tools_registry.json`), the organ archive, and the checkpoint pointer (`<data_root>/intent_ckpt.json`) separately if you need them back.

## Turning the journal on

`REBAR_CAPTURE` is the one switch that writes request text to disk. With it unset there is no journal, the moment check has nothing to score, and distillation has nothing to train on. Turning it on is a decision about retention, not a performance knob, so it is not a default.

## What must never happen

- Never expose port 8791 through a proxy, a tunnel or a public bind. Only `/ui` and the health checks skip the key; every other route (records included) requires it whenever `REBAR_API_KEY` is set, so the loopback bind plus the key are the protection.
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
