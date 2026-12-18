# Container argument binding

The record engine's field grammar is scalar: a tool declares fields, and one span of the sentence fills each. That grammar cannot hold a JSON array, an object, a tuple or a free `any`, yet MCP tools and benchmark functions declare them routinely. This page describes the bridge that lets the shared Rust binder fill exactly those arguments while the Python scalar extractor keeps every scalar.

## Where the schema comes from

A tool spec may carry `parameters`, the function's original JSON Schema. It is an ordinary optional key of the registry record: `validate_tool` checks the keys it knows and does not reject the rest, so a spec registered through `register_tool` keeps it, and `core_py/registry_api.py` stores it with the tool. The surfaces that build specs fill it in:

- `tool_system/bfcl_run.py` (`build_spec`) copies the BFCL function's `parameters` and declares each array/object/dict/tuple/any argument as a field, so the record store copies it on a create.
- `tool_system/mcp_client.py` already hands the whole tool descriptor to `rb_bind_arguments` for MCP calls, so the same binder improvements serve that path.
- Bundled record tools do not declare `parameters`; for them the hook below is inert and the scalar path is unchanged.

## The split

`core_py/schema_bind.py` is the bridge. `container_props` resolves local `$ref`s and names the top-level properties whose schema can hold a non-scalar: `array`, `object`, `dict`, `tuple`, `any`, a union containing one of them, or any schema with `items`, `prefixItems`, `properties` or `additionalProperties`. `bind_ir` loads `rb_bind_arguments` from the same `librebar_core.so` the routing fast path uses and returns the binder's typed IR.

`core_py/extraction.py` calls it after the scalar passes have run. For every container property the binder bound and did not mark invalid, the typed value replaces whatever the scalar grammar guessed. That precedence is deliberate: the schema says the argument is a container, so a scalar guess for it is a type error, not a more specific answer. Properties the scalar pass left empty stay empty when the binder has nothing.

The binder itself is `core-rs/src/bind.rs`. Its object path already handled JSON objects; the container work adds:

- array items from every delimited segment, so "Santa Barbara and Monterey" is two stops, not one;
- enum items matched against the declared values;
- quoted spans as explicit items;
- every number in the property's region, in order, including `float` items;
- nested arrays, bound one element per clause;
- tuple form: `items` as a list of schemas or `prefixItems`, and a single item schema read from the k-th parenthesized group (a coordinate's hemisphere is its sign: `112.074 W` is `-112.074`);
- the dataset's type names as aliases: `dict` is an object, `tuple` is an array, `float` is a number, and `any` is accepted by validation.

## Measurement

Same machine, same data snapshot, before and after this change. The engine is the worktree checkout; the suites are the ones in `run_suites.py`.

| suite | before | after |
|---|---|---|
| BFCL v3 official args | 157/400 = 39.2 | 165/400 = 41.2 |
| BFCL v3 official untypable required args | 63 | 0 |
| BFCL v3 stress args | 127/399 = 31.8 | 135/399 = 33.8 |
| BFCL v3 official, politeness-perturbed args | 128/400 = 32.0 | 135/400 = 33.8 |
| BFCL v3 stress irrelevance | 193/240 = 80.4 | 193/240 = 80.4 |
| SNIPS validate args | 405/700 = 57.9 | 405/700 = 57.9 |
| rigidity | 393/415 | 393/415 |
| held-out generalization | 44/49, 3 known limits | 44/49, 3 known limits |

Official route (96.8) and action (75.8) are unchanged; stress route moves 68.9 to 69.7 because a declared field's name is routing evidence, which is a consequence of declaring the argument, not a routing change. The container-only probe over the BFCL golds reads 21 exact of 89 container arguments (18 exact of 88 excluding `any`), against 8 exact of 87 recorded before the binder work.

## Residual

The plumbing is solved and the binder's item quality is the limit: 60 arrays still bind a wrong list, 4 dicts are wrong, 1 dict and 3 arrays are unbound. Nested object arrays and dicts whose keys are not ordinary property names are the hard cases. `docs/architecture/limits.md` states the general position: a deterministic span binder cannot infer a structure the sentence only implies.

## Gates

- `cargo test --release --manifest-path core-rs/Cargo.toml` runs the binder unit tests (`bind_tests`), including multi-value items, enum items, numeric items, tuple groups and the `dict`/`float`/`any` aliases.
- `tool_system/schema_bind_test.py` opens the engine in process and pins the bridge and the extraction hook end to end.
