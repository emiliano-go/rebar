# Development setup

The one-command path is `scripts/bootstrap.sh`: it creates the venv install, builds `organ-rs` and `decoder-rs` and dumps decoder weights from the downloaded intent arm into the format `decoder-rs` loads. After bootstrap:

- Python service and suites run from `.venv` (`torch` and `sklearn` live there, which is why the production unit uses the venv interpreter).
- Rust crates build and test independently: `cargo build --release --manifest-path organ-rs/Cargo.toml` (likewise `decoder-rs`, `core-rs`), and `cargo test --manifest-path <crate>/Cargo.toml` per crate (there is no root manifest).
- The documentation site builds with Zensical, pinned in `requirements-docs.txt`: `python3 -m pip install -r requirements-docs.txt`, then `python3 -m zensical build` (output in `site/`, gitignored) or `python3 -m zensical serve` for a local preview. Using `python3 -m zensical` avoids relying on a scripts directory being on `PATH`, which is useful in hosted build environments.

Layout rules that the gates enforce (`tool_system/layering_test.py`): `model/` imports nothing above it; `organ/` imports no tool implementations; `core_py/` does not import tools; `training/` imports no deployment surface. Compatibility shims at old locations are exempt by filename because they only re-export the layers below them. Fixing a layering violation means moving the code, not adding an exemption.
