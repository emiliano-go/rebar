Architecture overview of `/tmp/rebar-repo-mcp-concrete/rebar-arch-fixture` (reviewed 8 source files; no docs used):

**Modules and responsibilities**
- `archdemo/__init__.py` — **supporting module**
- `archdemo/api.py` — **API / transport** — classes: `Api`; functions: `__init__`, `handle`; uses `archdemo/service.py`
- `archdemo/cli.py` — **entry point** — functions: `main`; uses `archdemo/store.py`, `archdemo/service.py`, `archdemo/api.py`
- `archdemo/models.py` — **domain model** — classes: `Item`
- `archdemo/service.py` — **service / orchestration** — classes: `CatalogService`; functions: `__init__`, `create_item`, `total_value`; uses `archdemo/store.py`, `archdemo/models.py`
- `archdemo/store.py` — **storage** — classes: `Store`; functions: `__init__`, `put`, `get`, `all`; uses `archdemo/models.py`
- `pyproject.toml` — **supporting module**
- `tests/test_api.py` — **tests** — functions: `test_create_and_total`; uses `archdemo/api.py`, `archdemo/service.py`, `archdemo/store.py`

**Dependency flow**
- `archdemo/api.py` → `archdemo/service.py`
- `archdemo/cli.py` → `archdemo/store.py`, `archdemo/service.py`, `archdemo/api.py`
- `archdemo/service.py` → `archdemo/store.py`, `archdemo/models.py`
- `archdemo/store.py` → `archdemo/models.py`
- `tests/test_api.py` → `archdemo/api.py`, `archdemo/service.py`, `archdemo/store.py`

**Wiring and tests**
- Entry point(s): `archdemo/cli.py`.
- Test coverage: `tests/test_api.py`.

**Assessment** — the structure is inferred only from the files read through the tools; review the cited paths before relying on it.
