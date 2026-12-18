# Testing

Suites run in isolated environments by discipline: a tmp registry copy, a tmp data root, `REBAR_TOTEM=0` (or an isolated Totem store), and an explicit tmp data path. That isolation is what lets the sweep run everything at once: `run_suites.py` owns the scratch space, the deadline, and the signal handling, so a suite cannot fill the disk, leak a child past its deadline, or wait on a terminal.

The suites table (generated) is the catalogue: [Suites](../reference/suites.md) lists what each suite proves and the gates behind it. The measured numbers behind the docs tables live in `docs/_generated/measured.json`, written by the runner, never by hand. The numbers the prose pages state live in `docs/metrics.json`, wrapped in markers and checked by `metrics_docs_test.py`, so a page cannot assert a measurement the source does not hold.

Docs gates are part of the sweep:

- `gen_docs_test.py` re-renders the reference in check mode and fails on any drift, and enforces the house style across every page (no em dashes, no double hyphens).
- `metrics_docs_test.py` fails when a marked number in the docs disagrees with `docs/metrics.json`, when the source loses a required category or field, or when a marker names a metric that does not exist. `python tool_system/gen_metrics.py --check` is the same drift gate on its own; `--write` is how a marked number is updated. Every numeric literal still in hand-written prose is listed in `docs/_generated/metrics_inventory.json`, so a new number fails the gate until it is migrated or the ledger is regenerated with `--inventory` deliberately.
- The Zensical build must stay warning-free; a broken relative link is a build failure, which is why page moves update links in the same commit.

Rust gates run under `cargo test` per crate (search ranking order, archive round-trips, decoder parity against torch on the fixed battery). A kernel change without a parity or ranking gate does not land.

The `tests/` pytest suites (`test_suites_registered.py`, `test_tool_ownership.py`) need a pytest runner. The rebar `.venv` does not install pytest today: use the system `python3 -m pytest`, or `../accroresolv/.venv/bin/python -m pytest` when that checkout is present. The `tool_system/` suites are plain scripts, run directly as `.venv/bin/python tool_system/<suite>.py`.
