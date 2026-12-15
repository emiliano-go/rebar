# Development setup

The one-command path is `scripts/bootstrap.sh`: it creates the venv install, builds `organ-rs` and `decoder-rs` and dumps decoder weights from the checkpoint into the format `decoder-rs` loads. After bootstrap:

- Python service and suites run from `.venv` (`torch` and `sklearn` live there, which is why the production unit uses the venv interpreter).
- Rust crates build and test independently: `cargo build --release --manifest-path organ-rs/Cargo.toml` (likewise `decoder-rs`, `core-rs`), and `cargo test --manifest-path <crate>/Cargo.toml` per crate (there is no root manifest).
- The documentation site builds with Zensical, pinned in `requirements-docs.txt`: `python3 -m pip install -r requirements-docs.txt`, `cp CHANGELOG.md docs/changelog.md`, then `zensical build` (output in `site/`, gitignored) or `zensical serve` for a local preview. Use the environment where the pinned requirements were installed; the repository's `.venv/bin/zensical` is the local build command.

Layout rules that the gates enforce: `model/` holds only the base network; `organ/` imports no tool implementations; `core_py/` imports no tools; `training/` imports no deployment surface. Fixing a layering violation means moving the code, not adding an exemption.
