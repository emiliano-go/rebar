# Testing

REBAR runs isolated end-to-end suites, `pytest` unit tests, Rust `cargo test` suites, and documentation drift gates.

## 1. End-to-End Suites

```bash
.venv/bin/python run_suites.py
```

`run_suites.py` provisions an isolated temporary data root, temporary registry copy, and strict per-suite deadlines so tests never modify user records.

## 2. Unit Tests (`pytest`)

```bash
python3 -m pytest tests/
```

Covers the discriminative core, 5th Head pointer-copy (`AllowedNumTrie`), visual organ (`SigLIP 2` + OCR), `songe` sleep-cycle trainer, HTTP API endpoints, and synthesis/aggregation guards.

## 3. Rust Crate Tests

```bash
cargo test --manifest-path organ-rs/Cargo.toml
cargo test --manifest-path decoder-rs/Cargo.toml
cargo test --manifest-path core-rs/Cargo.toml
```

Verifies archive round-trips, BM25/RRF ranking order, and Cactus CQ2/CQ3/CQ4 kernel parity.

## 4. Documentation & Style Gates

| Gate | Command | Checks |
|---|---|---|
| Reference drift & house style | `.venv/bin/python tool_system/gen_docs_test.py` | Generated `docs/reference/*` matches code; zero em dashes (`U+2014`) or double hyphens (`--`) in prose |
| Metrics drift | `.venv/bin/python tool_system/gen_metrics.py --check` | Marked metrics match `docs/metrics.json` |
| Strict site build | `python3 -m zensical build --strict` | Zero warnings, zero broken relative links |
