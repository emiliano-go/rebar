<!-- hand written index; the pages below are generated, do not edit them by hand -->

# Reference

Every generated page is rendered from the code by `tool_system/gen_docs.py` and drift-checked by `gen_docs_test.py`: a stale table is a failing test, not a thing a reader has to notice. Regenerate with `python tool_system/gen_docs.py`; prove the pages still match with `python tool_system/gen_docs.py --check`.

| Page | What it covers |
|---|---|
| [Tool reference](tools.md) | Every shipped tool: archive, contract level, actions, fields, required fields on create. |
| [CLI reference](cli.md) | Operator commands and their flags. |
| [Settings](settings.md) | Configuration settings and their owners. |
| [Environment variables](env.md) | Every `REBAR_*` variable, with its meaning. |
| [Fields](fields.md) | Record fields, their types, and where each type is used. |
| [API](api.md) | The HTTP surface: endpoints, auth, and what each one returns. |
| [Reasons](reasons.md) | Every abstain and refusal reason, and where each is raised. |
| [Language packs](languages.md) | The JSON language schema, how to add a language, and pack diagnostics. |
| [Suites](suites.md) | The test files, their measured results, and what each one claims. |
| [Glossary](glossary.md) | Every term, defined once (hand written). |

The environment page lists the `REBAR_*` names read from Python. A Rust-only switch (for example `REBAR_RS_F16_KEEP_MASTERS` in `decoder-rs`) is documented on the architecture page that owns it.
