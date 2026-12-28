# Runtime policy provenance

Benchmark-derived thresholds and weights are no longer embedded as unexplained
constants in runtime modules. They live in
[`configs/runtime_policy.json`](../../configs/runtime_policy.json), loaded by
[`organ/policy_config.py`](../../organ/policy_config.py) and the core-layer
copy [`core_py/policy_config.py`](../../core_py/policy_config.py).

Each entry records `provenance.status` (benchmark-derived or dev-sweep-derived),
`provenance.fit_split`, and usage notes. The extractive answer gate defaults to
`shadow` (records confidence without rejecting); calibrated modes (`balanced`,
`calibrated`, `strict`) require an explicit `REBAR_QA_GATE` opt-in. The
relevance threshold is documented as an operating point, not the symmetric 0.5
prior.

Additional versioned entries cover:

- `head_env`: canonical generic head switches with legacy aliases;
- `model_ids`: local QA model identifiers used by the organ/model readers;
- `concept_index`: held-out-sweep shortlist and concept thresholds.

BFCL schema adaptations, including the measured `CALL_VERBS` list, live in
[`tool_system/bfcl_harness_adaptations.py`](../../tool_system/bfcl_harness_adaptations.py)
and are imported only by the BFCL benchmark runner, labelled with
`HARNESS_PATCH_ID`.

External datasets are configured through environment variables documented in
[`configs/data_paths.json`](../../configs/data_paths.json). Runtime and training
entry points no longer default to machine-specific `/data/...` paths.

Hardcoded Bible question-to-answer tables and fixed-answer renderer branches
were removed. Domain metadata that remains (book names, aliases, and place
aliases) lives in
[`configs/domains/bible_qa.json`](../../configs/domains/bible_qa.json) and is
not an answer lookup table.
