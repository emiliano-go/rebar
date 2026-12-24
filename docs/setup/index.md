<!-- description: Install rebar from one checkout: prerequisites, the bootstrap walkthrough, the first verification, how to choose a run shape, where state lives, and upgrades. -->

# Setup: install rebar yourself

Most people run rebar by installing it themselves: one checkout, one bootstrap command, one local process. This section is the install path end to end: prerequisites, the bootstrap walkthrough, the first verification, the configuration switches that matter at install time, and production operation. Architecture comes later. If it builds and answers, the [Architecture](../architecture/index.md) section explains why.

## Prerequisites

| Requirement | Why | If missing |
|---|---|---|
| Python 3.10+ | The engine, API, and suites run on it | Bootstrap stops at step 1 with `python is older than 3.10`. |
| `git` | Clone, plus the `rebartools` install | The `rebartools` install fails with git's own error; install it up front. |
| Network access (first install only) | `rebartools` installs from `github.com/emiliano-go/rebar-mcp`, and torch installs from `download.pytorch.org` (fallback PyPI) | Bootstrap stops at the affected step; both are one-time, and re-running skips completed steps. |
| Rust toolchain (`cargo`) | Builds `organ-rs` and `decoder-rs`. Document ingest, document questions and the neural stack need Rust; records and rules do not | Install Rust from https://rustup.rs, then re-run bootstrap. Without cargo, bootstrap warns and finishes, and document and neural turns fail with a named error until the crates are built. The `core-rs` fastpath library is not built by bootstrap: build it yourself (`cargo build --release --manifest-path core-rs/Cargo.toml`) when you want Rust routing. |
| Disk for the torch reference (torch is about 200 MB installed) | Bootstrap installs torch for offline parity and training; the serving stack itself is Rust | Tier 0 (rules only) works without the download completing. |

Document turns also need `scikit-learn` in the venv. The docs layer lazy-imports it and raises a named error without it; bootstrap installs it alongside numpy. Nothing installs system-wide. Everything lands inside the checkout: `.venv/` and build outputs under each crate's `target/`.

## Install in one command

```bash
git clone https://github.com/emiliano-go/rebar.git
cd rebar
./scripts/bootstrap.sh
```

Bootstrap stops at the first failure and is safe to re-run: completed steps are skipped (pass `--force` to redo everything). The steps, in order:

| Step | What happens |
|---|---|
| 1. Python check | Refuses below 3.10 with `python is older than 3.10` (the found version and path print only on success). |
| 2. Virtual environment | Creates `.venv` next to the repo (reused on re-runs). |
| 3. Torch | Installs the CPU build (the large download; macOS uses the default wheel). |
| 4. `rebartools` | Installs the record-tools package from `github.com/emiliano-go/rebar-mcp`. |
| 5. Rust builds | Builds `organ-rs` (failure is fatal: it is required to serve documents) and `decoder-rs` (CQ, pointer-copy, vision and call-grammar ABI). |

## Verify the install

```bash
.venv/bin/python run_suites.py
```

This runs every fast suite against a fresh data root per suite. A suite that needs a module or checkpoint this machine does not have is reported SKIP with the module named, not FAIL. Tier 0 (rules only) needs nothing beyond Python. The neural stack additionally needs exported `RBCQ1` / `RBCQPCG1` weight files and the `decoder-rs` library; `GET /healthz` reports what the running process actually loaded. [Inference tiers](../architecture/tiers.md) has what each tier is for.

## Choose how you will run it

| Shape | Command | Page |
|---|---|---|
| Chat UI / HTTP service | `.venv/bin/python tool_system/rebar_api.py` (loopback, port 8791) | [Integrating a harness](harness-integration.md), [OpenAI-compatible API](api-integration.md) |
| MCP server (stdio) | `.venv/bin/python tool_system/rebar_mcp.py` | [Integrating a harness](harness-integration.md) |
| Embedded in your Python | `ToolCtl(user=..., data=...)` from `tool_system/` | [Integrating a harness](harness-integration.md) |
| Production service | The systemd user unit in [Operations](operations.md) | [Operations](operations.md) |
| Organisation server | `REBAR_SERVER_MODE=server python tool_system/rebar_api.py` | [Server mode](server-mode.md) |

The default harness is **dsh-rebar**, a DSH fork whose model selector registers rebar as an `openai-completions` provider and whose UI talks to the API directly. The worked example, including the desktop launcher and the provider registration values, is the first section of [Integrating a harness](harness-integration.md).

## Where state lives after install

| Path | Contents |
|---|---|
| `<data>/users/<user>/` | Per-user SQLite record store (`rebar.db`), journals (`journal_<tool>.jsonl`), exports, database manifest (`databases.json`), and the empty `<tool>.json` marker files the registry provisions. Default data root is the rebar-mcp install's `tool_data/` (or `$REBAR_TOOL_DATA` when set); `REBAR_DATA_ROOT` on the servers overrides both. Set it deliberately for a service. |
| `~/.local/share/rebar/organ/` | The Rust organ archive (default when `REBAR_ORGAN_RS_ARCHIVE` is unset). |
| `decoder-rs/target/` | Build output, including `librebar_decoder.so`; it carries no weights. |
| `~/.rebar/memory/.totem/totem.db` | Facts mirror, only with `REBAR_TOTEM` on (the servers default it on for their process). |
| Capture journal | Nowhere, unless `REBAR_CAPTURE` names a file. Off by default on purpose. |

## Upgrades and removal

Re-running `./scripts/bootstrap.sh` upgrades in place. Completed steps skip, and the Rust crates rebuild when their sources change. To remove the install, delete the checkout and the state paths above. The [Quickstart](../start-here/quickstart.md) lists the removal steps.
