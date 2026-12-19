"""Compatibility shim: the implementation lives in the docs_* modules."""
from docs_base import (HERE, REPO, _mcp_repo, BANNER, REASON_MEANING, TEST_ROOTS, _rebartools)  # noqa: F401
from docs_pages import (_md_escape, _cell, _code, _load_tools, _reason_sites, page_tools, page_fields, page_reasons, page_cli, _docstring_head, _digest, _reading, page_suites)  # noqa: F401
from docs_env import (ENV_MEANING)  # noqa: F401
from docs_api import (SETTINGS_ROWS, API_ROWS)  # noqa: F401
from docs_env_pages import (_package_roots, _is_test_source, _env_defaults, page_env, page_settings, page_api)  # noqa: F401
from docs_build import (_write, build, main)  # noqa: F401


import sys  # noqa: E402  (used by the __main__ guard)

if __name__ == "__main__":
    sys.exit(main())
