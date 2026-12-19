# research

The probes behind the architecture, and the artifacts they produced. Nothing
here runs in production and nothing outside this directory imports it.

- `scripts/` holds the probes the decision record cites by name.
- `results/` holds the JSON, logs and figures those probes wrote.
- `FUSION_REJECTED.md` records the fusion and injection experiments that
  were built, measured and not promoted, with the numbers that decided it.
- `REJECTED_ORGANS.md` records the retrieval/memory organs that were built,
  measured and removed from production, with their evidence and pointers.

## Status: archive

These scripts are a record, not a toolchain. Many expect checkpoints
(`/data/ornith-byte/...`) and corpora that are not in the repository, so they
are kept to make the record checkable, not to be run.

406 uncited probes were removed when the repository was organised on 08/12/26.
They remain in history at the tag `research-archive-2026-12-08`:

```bash
git checkout research-archive-2026-12-08, research/
```

See [ARCHIVE.md](ARCHIVE.md) for the list of what moved out and why.
