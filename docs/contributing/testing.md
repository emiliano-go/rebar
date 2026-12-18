# Testing

Suites run in isolated environments by discipline: a tmp registry copy, a tmp data root, `REBAR_TOTEM=0` (or an isolated Totem store), and an explicit tmp data path. That isolation is what lets the sweep run everything at once: `run_suites.py` owns the scratch space, the deadline, and the signal handling, so a suite cannot fill the disk, leak a child past its deadline, or wait on a terminal.

The suites table (generated) is the catalogue: [Suites](../reference/suites.md) lists what each suite proves and the gates behind it. The measured numbers behind the docs tables live in `docs/_generated/measured.json`, written by the runner, never by hand.

Docs gates are part of the sweep:

- `gen_docs_test.py` re-renders the reference in check mode and fails on any drift, and enforces the house style across every page (no em dashes, no double hyphens).
- The Zensical build must stay warning-free; a broken relative link is a build failure, which is why page moves update links in the same commit.

Rust gates run under `cargo test` per crate (search ranking order, archive round-trips, decoder parity against torch on the fixed battery). A kernel change without a parity or ranking gate does not land.

The `tests/` pytest suites (`test_suites_registered.py`, `test_tool_ownership.py`) need a pytest runner. The rebar `.venv` does not install pytest today: use the system `python3 -m pytest`, or `../accroresolv/.venv/bin/python -m pytest` when that checkout is present. The `tool_system/` suites are plain scripts, run directly as `.venv/bin/python tool_system/<suite>.py`.
