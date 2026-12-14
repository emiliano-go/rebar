# Testing

Suites run in isolated environments by discipline: a tmp registry copy, a
tmp data root, `REBAR_TOTEM=0` (or an isolated Totem store), and an
explicit tmp data path. That isolation is what lets the sweep run
Everything at once: `run_suites.py` owns the scratch space, the deadline,
and the signal handling, so a suite cannot fill the disk, leak a child
past its deadline, or wait on a terminal.

The suites table (generated) is the catalogue:
[Suites](../reference/suites.md) lists what each suite proves and the
gates behind it. The measured numbers behind the docs tables live in
`docs/_generated/measured.json`, written by the runner, never by hand.

Docs gates are part of the sweep:

- `gen_docs_test.py` regenerates the reference in memory and fails on any
  drift, and enforces the style rules for hand-written pages (no em
  dashes, no double hyphens, plain punctuation).
- The Zensical build must stay warning-free; a broken relative link is a
  build failure, which is why page moves update links in the same commit.

Rust gates run under `cargo test` per crate (search ranking order,
archive round-trips, decoder parity against torch on the fixed battery).
A kernel change without a parity or ranking gate does not land.
