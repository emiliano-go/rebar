# Setup: install rebar yourself

Most people run rebar by installing it themselves: one checkout, one bootstrap command, one local process. This section is the install path end to end: prerequisites, the bootstrap walkthrough, the first verification, the configuration switches that matter at install time, and production operation. Architecture comes later. If it builds and answers, the [Architecture](../architecture/index.md) section explains why.

## Prerequisites

| Requirement | Why | If missing |
|---|---|---|
| Python 3.10+ | The engine, API, and suites run on it | Bootstrap stops at step 1 with `python is older than 3.10`. |
| `git` and `curl` | Clone, plus the intent-arm download | Bootstrap diagnoses only `curl` by name; a missing `git` fails the `rebartools` install. Install both up front. |
| Network access (first install only) | `rebartools` installs from `github.com/emiliano-go/rebar-mcp`, the intent arm downloads from the `v0.1.0` release (that asset currently returns 404; see below), and torch installs from `download.pytorch.org` (fallback PyPI) | Bootstrap stops at the affected step; all are one-time, and re-running skips completed steps. |
| Rust toolchain (`cargo`) | Builds `organ-rs` and `decoder-rs`. Document ingest, document questions and the served decoder need Rust; records and rules do not | Install Rust from https://rustup.rs, then re-run bootstrap. Without cargo, bootstrap warns and finishes, and document and decoder turns fail with a named error until the crates are built. The `core-rs` fastpath library is not built by bootstrap: build it yourself (`cargo build --release --manifest-path core-rs/Cargo.toml`) when you want Rust routing. |
| About 1 GB of disk for the torch reference (torch alone is 812 MB installed) | Bootstrap installs torch for offline parity, training and the optional semantic router; the served decoder itself is Rust | Tier 0 (rules only) works without the download completing. |

Document turns also need `scikit-learn` in the venv. The docs layer lazy-imports it and raises a named error without it; bootstrap installs it alongside numpy. Nothing installs system-wide. Everything lands inside the checkout: `.venv/`, `models/`, and build outputs under each crate's `target/`.

## Install in one command

```bash
git clone https://github.com/emiliano-go/rebar.git
cd rebar
./scripts/bootstrap.sh
```

Bootstrap stops at the first failure and is safe to re-run: completed steps are skipped (pass `--force` to redo everything). The eight steps, in order:

| Step | What happens |
|---|---|
| 1. Python check | Refuses below 3.10 with `python is older than 3.10` (the found version and path print only on success). Git itself is not checked: install `git` and `curl` up front, only `curl` is diagnosed by name. |
| 2. Virtual environment | Creates `.venv` next to the repo (reused on re-runs). |
| 3. Torch | Installs the CPU build (the large download; macOS uses the default wheel). |
| 4. `rebartools` | Installs the record-tools package from `github.com/emiliano-go/rebar-mcp`. |
| 5. Intent arm | Downloads `rebar-intent-v3d.pt` (release `v0.1.0`) into `models/`. The `v0.1.0` asset currently returns 404; see below. |
| 6. Checksum | Verifies the arm against its pinned sha256 (`fe88fad2...2494fb`); a mismatch stops with instructions to delete and re-run. |
| 7. Rust builds | Builds `organ-rs` (failure is fatal: it is required to serve documents) and `decoder-rs`, then dumps decoder weights from the downloaded arm (dump failure only warns; the serving decoder then refuses with a named reason, because torch is not a serving fallback). |
| 8. Demo | Runs `scripts/demo.py`: a typo'd request repaired into a command, proving the decoder tier end to end. |

### The intent arm has no release asset (as of 19/12/2026)

Step 5 fetches `https://github.com/emiliano-go/rebar/releases/download/v0.1.0/rebar-intent-v3d.pt`, which answers HTTP 404. No `v0.1.0` release is published with that asset. On a bare checkout bootstrap stops there with `download failed; fetch rebar-intent-v3d.pt by hand from the release page`.

Two workarounds, both verified:

| Goal | Do this |
|---|---|
| A full bootstrap | Place the arm at `models/rebar-intent-v3d.pt` first (sha256 `fe88fad2339a96f78661b7c51db7167a629b8c4c3c03e425e3428feeb12494fb`). Step 5 then prints `already downloaded`, step 6 verifies the hash, and steps 7 and 8 run. |
| The demo, the API or the suites with a checkpoint you already have | Set `REBAR_INTENT_CKPT=<path>`. Bootstrap itself still stops at step 5 without the file in `models/`. |

Once a release carrying the asset is published, both workarounds become unnecessary and step 5 downloads normally.

## Verify the install

```bash
.venv/bin/python scripts/demo.py "add mlik to my shopping list"
```

The demo prints the repair: the typo'd item corrected into the canonical command through the grammar, copy gate, and replay. If the demo passes, tier 1 (rules plus decoder) works. Tier 0 needs no checkpoint at all. Enabling the decoder for a service is two variables:

```bash
REBAR_DECODER=1 REBAR_INTENT_CKPT=models/rebar-intent-v3d.pt \
  .venv/bin/python run_suites.py    # smoke the whole sweep against the arm
```

`GET /healthz` reports the declared tier (whether `REBAR_DECODER=1` was set) and whether the decoder module is already imported. `GET /v1/rebar/cost` separates named from loaded. `checkpoint`/`checkpointPresent` describe the arm named by `REBAR_INTENT_CKPT`, while `decoderCounters.ckpt`/`loaded` show what actually loaded. A fresh install loads `models/rebar-intent-v3d.pt` without naming it, so `checkpointPresent` can be false while `loaded` is true. Only a loaded checkpoint can answer repairs. [Inference tiers](../architecture/tiers.md) has what each tier costs.

## Choose how you will run it

| Shape | Command | Page |
|---|---|---|
| Chat UI / HTTP service | `.venv/bin/python tool_system/rebar_api.py` (loopback, port 8791) | [Integrating a harness](harness-integration.md), [OpenAI-compatible API](api-integration.md) |
| MCP server (stdio) | `.venv/bin/python tool_system/rebar_mcp.py` | [Integrating a harness](harness-integration.md) |
| Embedded in your Python | `ToolCtl(user=..., data=...)` from `tool_system/` | [Integrating a harness](harness-integration.md) |
| Production service | The systemd user unit in [Operations](operations.md) | [Operations](operations.md) |
| Organisation server | `REBAR_SERVER_MODE=server python tool_system/rebar_api.py` | [Server mode](server-mode.md) |

The default harness for the maintainer's own install is **dsh-rebar**, a DSH fork whose model selector registers rebar as an `openai-completions` provider and whose UI talks to the API directly. The worked example, including the desktop launcher and the provider registration values, is the first section of [Integrating a harness](harness-integration.md).

## Where state lives after install

| Path | Contents |
|---|---|
| `<data>/users/<user>/` | Per-user SQLite record store (`rebar.db`), journals (`journal_<tool>.jsonl`), exports, database manifest (`databases.json`), and the empty `<tool>.json` marker files the registry provisions. Default data root is the rebar-mcp install's `tool_data/` (or `$REBAR_TOOL_DATA` when set); `REBAR_DATA_ROOT` on the servers overrides both. Set it deliberately for a service. |
| `~/.local/share/rebar/organ/` | The Rust organ archive (default when `REBAR_ORGAN_RS_ARCHIVE` is unset). |
| `models/rebar-intent-v3d.pt` | The downloaded intent arm; decoder dumps for the Rust backend sit beside it (`<ckpt>.rs.bin`, `<ckpt>.rs.json`). |
| `~/.rebar/memory/.totem/totem.db` | Facts mirror, only with `REBAR_TOTEM` on (the servers default it on for their process). |
| Capture journal | Nowhere, unless `REBAR_CAPTURE` names a file. Off by default on purpose: it is user training data. |

## Upgrades and removal

Re-running `./scripts/bootstrap.sh` upgrades in place. Completed steps skip, the arm re-downloads only on `--force` (or when missing), the Rust crates rebuild when their sources change, and decoder weights re-dump when the dump step runs. Promoting a retrained checkpoint goes through the distill gate, never by overwriting the serving file (see [Training](../architecture/training.md)). To remove the install, delete the checkout and the state paths above. The [Quickstart](../start-here/quickstart.md) lists the removal steps.
