# Contributing

Rebar is developed against its gates: every change lands with the suite
that proves it, and the generated reference is regenerated in the same
commit. This section is the map; the pages are deliberately thin, because
the canonical detail already lives in the test suites, the reference, and
the architecture pages.

- [Development](development.md): build the crates, dump the weights, run
  the service.
- [Testing](testing.md): the sweep, the isolated-env discipline, and the
  docs gates.
- [Releasing](releasing.md): model arms, the changelog, and the reference
  regeneration order.

Two rules cover most of the rest:

1. **No gate, no claim.** Behaviour changes ship with the test that would
   fail without them.
2. **Plans live out of tree.** Working plans go to `~/Documents`; the repo
   keeps only what shipped and what proves it. The changelog is the
   record of what shipped.
