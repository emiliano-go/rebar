"""FastAPI code-generation tasks for the rebar-code / PointerCopyGenHead probe.

Twelve tutorial modules from FastAPI's own ``docs_src``, each with the matching
upstream pytest file in ``tests/test_tutorial/``.  The upstream tests are the
oracle: they import the module in a FastAPI venv and exercise its endpoints
with ``TestClient``.

Nothing here hardcodes an expected implementation.  The copy arm's template
and rename map are derived at run time from the sibling files' own top-level
names (``run.py::pick_template``), and grading runs FastAPI's test, not a
string match.

Families follow the user-facing capability:

  get        a basic GET endpoint
  post       a POST endpoint with a Pydantic model
  params     path / query / header parameters
  crud       in-memory update or error handling
  security   a dependency-based endpoint
"""

TASKS = [
    {"id": "get_items", "family": "get",
     "target": "query_params/tutorial001.py"},
    {"id": "get_required_query", "family": "get",
     "target": "query_params/tutorial003.py"},
    {"id": "post_item", "family": "post",
     "target": "body/tutorial001.py"},
    {"id": "post_embedded", "family": "post",
     "target": "body/tutorial002.py"},
    {"id": "path_param", "family": "params",
     "target": "path_params/tutorial001.py"},
    {"id": "path_enum", "family": "params",
     "target": "path_params/tutorial002.py"},
    {"id": "header_param", "family": "params",
     "target": "header_params/tutorial001.py"},
    {"id": "error_http", "family": "crud",
     "target": "handling_errors/tutorial004.py"},
    {"id": "error_custom", "family": "crud",
     "target": "handling_errors/tutorial006.py"},
    {"id": "update_exclude", "family": "crud",
     "target": "body_updates/tutorial001.py"},
    {"id": "update_dict", "family": "crud",
     "target": "body_updates/tutorial002.py"},
    {"id": "security_key", "family": "security",
     "target": "security/tutorial001.py"},
]
