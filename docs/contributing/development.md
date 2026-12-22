# Development Setup

Set up a local REBAR development environment for Python, Rust crates, Lean 4 proofs, and Zensical documentation.

## 1. Bootstrap Workspace

```bash
bash scripts/bootstrap.sh
```

This creates `.venv`, installs Python dependencies, and builds `organ-rs` and `decoder-rs`.

## 2. Build Rust Crates Independently

Each Rust crate has its own `Cargo.toml` (there is no root Cargo workspace):

```bash
# Multi-channel retrieval archive
cargo build --release --manifest-path organ-rs/Cargo.toml
cargo test --manifest-path organ-rs/Cargo.toml

# Zero-PyTorch Cactus CQ2/CQ3/CQ4 inference engine
cargo build --release --manifest-path decoder-rs/Cargo.toml
cargo test --manifest-path decoder-rs/Cargo.toml

# Routing kernels
cargo build --release --manifest-path core-rs/Cargo.toml
cargo test --manifest-path core-rs/Cargo.toml
```

## 3. Build Documentation Site

Install Zensical from `requirements-docs.txt` and build or preview locally:

```bash
python3 -m pip install -r requirements-docs.txt
python3 -m zensical build --strict
python3 -m zensical serve
```

## 4. Layering Rules

Enforced automatically by `tool_system/layering_test.py`:

| Directory | Allowed Imports |
|---|---|
| `model/` | Standalone; imports nothing from `organ/`, `core_py/`, or `tool_system/` |
| `organ/` | May import `model/`; no tool implementations |
| `core_py/` | Engine core; no tool implementations or MCP server |
| `training/` | Offline training (`songe_sleep_cycle.py`, exports); no deployment surface |
