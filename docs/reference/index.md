<!-- hand written index; the pages below are generated, do not edit them by hand -->

# Reference

Every generated page is rendered from the code by `tool_system/gen_docs.py` and drift-checked by `gen_docs_test.py`: a stale table is a failing test, not a thing a reader has to notice. Regenerate with `python tool_system/gen_docs.py`; prove the pages still match with `python tool_system/gen_docs.py --check`.

| Page | What it covers |
|---|---|
| [Tool reference](tools.md) | Every shipped tool: archive, contract level, actions, fields, required fields on create. |
| [CLI reference](cli.md) | Operator commands and their flags. |
| [Settings](settings.md) | Configuration settings and their owners. |
| [Environment variables](env.md) | Every `REBAR_*` and `RB_*` switch, with its meaning. |
| [Fields](fields.md) | Record fields, types, and anchored patterns. |
| [API](api.md) | The HTTP surface: endpoints, auth, bounds, error shapes. |
| [Reasons](reasons.md) | Every abstain and refusal reason, and the step that emits it. |
| [Suites](suites.md) | The test suites, what each one proves, and the gates behind them. |
| [Glossary](glossary.md) | Every term, defined once (hand written). |
