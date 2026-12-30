# Runtime policy provenance

Benchmark-derived thresholds and weights are no longer embedded as unexplained
constants in runtime modules, and they are not active by default. Base entries
in
[`configs/runtime_policy.json`](../../configs/runtime_policy.json), loaded by
[`organ/policy_config.py`](../../organ/policy_config.py) and the core-layer
copy [`core_py/policy_config.py`](../../core_py/policy_config.py), are neutral
defaults. Set `REBAR_POLICY_PROFILE=benchmark` to opt into the benchmark-fitted
profile; benchmark runs must stamp that profile in their result.

Each base entry records `provenance.status` and `provenance.fit_split`. Every
active benchmark-profile entry also records `provenance.reported_on` and a
`provenance.fit_proof` containing SHA-256 hashes of the fit files. Run
`python training/validate_runtime_policy.py --verify-files` to check the schema,
proof presence, and locally available file hashes. Tuned values without a
committed proof are listed under `quarantined_entries` and are never loaded:
`synthesis`, `neural_gate`, `prose_reader`, `latent_context`, `multiview`, and
`abstain_organ`. In particular, unset `REBAR_SYNTHESIS` no longer selects the
LongMemEval-tuned override mode, and unset `REBAR_NEURAL_GATE` is off.

The extractive answer gate defaults to `shadow` (records confidence without
rejecting). Calibrated modes (`balanced`, `calibrated`, `strict`) require both
an explicit `REBAR_QA_GATE` opt-in and the benchmark profile supplying their
thresholds; without thresholds they fall back to shadow.

Additional versioned entries cover:

- `head_env`: canonical generic head switches with legacy aliases;
- `model_ids`: local QA model identifiers used by the organ/model readers;
- `concept_index`: held-out-sweep shortlist and concept thresholds.

BFCL schema adaptations, including the measured `CALL_VERBS` list, live in
[`tool_system/bfcl_harness_adaptations.py`](../../tool_system/bfcl_harness_adaptations.py)
and are imported only by the BFCL benchmark runner. They are disabled by
default: set `REBAR_BFCL_HARNESS_PROFILE=benchmark` to opt in. Results carry
`harness_patch` (`HARNESS_PATCH_ID` when adapted, otherwise null) and
`policy_profile`.

External datasets are configured through environment variables documented in
[`configs/data_paths.json`](../../configs/data_paths.json). Runtime and training
entry points no longer default to machine-specific `/data/...` paths.

Hardcoded Bible question-to-answer tables and fixed-answer renderer branches
were removed. Domain metadata that remains (book names, aliases, and place
aliases) lives in
[`configs/domains/bible_qa.json`](../../configs/domains/bible_qa.json) and is
not an answer lookup table.
