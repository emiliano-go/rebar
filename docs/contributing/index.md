# Contributing

REBAR is developed against deterministic verification gates. Every behavioral change ships with a test suite that fails without it, and generated reference pages are updated in the same commit.

## Guide Map

| Page | Covers |
|---|---|
| [Development](development.md) | Environment bootstrap, Rust crate builds (`organ-rs`, `decoder-rs`, `core-rs`), Lean 4 proofs, Zensical docs build, layering rules |
| [Testing](testing.md) | Isolated suite runner (`run_suites.py`), `pytest` unit suites, Rust `cargo test`, and docs drift gates |
| [Releasing](releasing.md) | Code release checklist, model artifact promotion gates, and documentation site deployment |

## Core Engineering Rules

1. **No gate, no claim**: New behavior or kernel optimizations must land with a regression test or formal proof (`proofs/RebarCqPerformance.lean`).
2. **Respect layer boundaries**: Enforced by `tool_system/layering_test.py`. Never add exemptions for cross-layer imports.
3. **Keep docs synchronized**: Run `python tool_system/gen_docs.py --check` and `python3 -m zensical build --strict` before pushing.
