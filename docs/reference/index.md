<!-- hand written -->

# Reference

Technical reference for REBAR HTTP endpoints, CLI commands, configuration, environment variables, tools, and abstain reasons. Pages under `docs/reference/` marked with a generator banner are kept in sync with the codebase by `tool_system/gen_docs.py`.

| Page | Contents |
|---|---|
| [HTTP API](api.md) | Complete route table (`/v1/chat/completions`, `/v1/rebar/ask`, `/v1/rebar/verify`, `/v1/rebar/rerank`, `/v1/rebar/vision`, `/v1/rebar/capabilities`, `/health`, and workspace routes) |
| [CLI Reference](cli.md) | Operator CLI commands and flags |
| [Environment Variables](env.md) | All `REBAR_*` runtime, auth, storage, and model variables |
| [Settings](settings.md) | Persisted workspace settings |
| [Tool Reference](tools.md) | Registered tools, actions, and required fields |
| [Fields](fields.md) | Field types and validation contracts |
| [Reasons](reasons.md) | Machine-readable abstain and denial reason codes |
| [Language Packs](languages.md) | Supported tokenization and language configurations |
| [Suites](suites.md) | Automated verification suites and coverage |
| [Glossary](glossary.md) | Canonical definitions of REBAR terms |
