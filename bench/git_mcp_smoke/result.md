Architecture of `/tmp/rebar-repo-mcp-model/rebar-arch-fixture`: a small layered Python package, wired manually, with all state in memory.

1. **Domain model** — `archdemo/models.py`: `Item` dataclass with `id`, `name`, `price`.
2. **Storage** — `archdemo/store.py`: `Store` wraps a plain dict, exposes `put`, `get`, `all`; no persistence, no database.
3. **Service layer** — `archdemo/service.py`: `CatalogService` takes a store, assigns IDs as `len(store.all()) + 1`, creates items, and computes `total_value`.
4. **Transport/API** — `archdemo/api.py`: `Api` takes a service, hand-routes `POST /items` and `GET /total`, returns `(status, dict)`, falls back to 404. Parses JSON body with stdlib `json`.
5. **Entry point** — `archdemo/cli.py`: builds `Api(CatalogService(Store()))`, calls `GET /total`, prints the result. `pyproject.toml` only declares name/version (no scripts or dependencies).
6. **Test** — `tests/test_api.py`: end-to-end test through `Api` → service → store, covering create and total.

Dependency direction: `api` → `service` → `store` and `models`; `cli` wires the stack. The package has no docs, no web server framework, and no external dependencies.

Next action: run `python -m archdemo.cli` from the repo root to verify the CLI path in under a minute.
