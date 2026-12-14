# Operations

How the organ runs on this machine, how to restart it, what to check afterwards,
and what to do when a suite fails.

## How production runs

One systemd user unit, one process, one port. Nothing else may bind that port.

| Item | Value |
|---|---|
| Unit | `~/.config/systemd/user/rebar-api.service` |
| Port | `8791`, bound to `127.0.0.1` |
| Environment file | `/home/eclipse/.dsh/.env` |
| Key variable | `REBAR_API_KEY` |
| Health check | `GET /healthz`, unauthenticated by design |

The unit is the only supported launch. Starting a second process on the same
port gives you two organs with two copies of the state in memory, and the one
you are talking to may not be the one holding your records.

## Everyday commands

```bash
systemctl --user status rebar-api
systemctl --user restart rebar-api
journalctl --user -u rebar-api -n 50 --no-pager
curl -s localhost:8791/healthz
```

`/healthz` costs nothing and exposes no record, so it is safe to poll. It does
not load the model: a health check that loads a model is a health check that
takes twenty seconds to tell you the process is alive.

## Before and after every change

A restart is not verification. The order that catches regressions is:

```bash
systemctl --user restart rebar-api
curl -s localhost:8791/healthz
python tool_system/gen_docs.py --check
python tool_system/gen_docs_test.py
```

Then the suites that constrain behaviour, from the repository root:

```bash
REBAR_DATA_ROOT=$(mktemp -d) REBAR_TOTEM=0 \
  python tool_system/learn_test.py
REBAR_DATA_ROOT=$(mktemp -d) REBAR_TOTEM=0 \
  REBAR_DECODER=1 REBAR_INTENT_CKPT=/data/ornith-byte/rebar8_intent_v3d.pt \
  python tool_system/paraphrase_battery.py
```

A fresh `REBAR_DATA_ROOT` each run is not tidiness. A suite that reads the
workspace it left behind last time can pass while the shipped behaviour is
broken.

## Backups

```bash
rebar backup --keep 7
```

Records, verdict files, learned vocabulary and settings all live under the data
root, so one copy of that tree is a complete backup. Nothing else is state.

## Turning the journal on

`REBAR_CAPTURE` is the one switch that writes request text to disk. With it unset
there is no journal, the moment check has nothing to score, and distillation has
nothing to train on. Turning it on is a decision about retention, not a
performance knob, so it is not a default.

## What must never happen

- Never expose port 8791 through a proxy, a tunnel or a public bind. One
  endpoint (`/v1/rebar/records`) answers without the key check, so the loopback
  bind is the whole of its protection.
- Never let a denial be reported as a refusal. They read the same in a log and
  mean opposite things to whoever is debugging.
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
