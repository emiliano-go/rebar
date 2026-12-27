**In plain English** — This is a Python project built around the `markupsafe` package. This is a library-style project: `src/markupsafe/__init__.py` exposes `Markup`, `EscapeFormatter`, `escape`, `escape_silent`, and `soft_str`; `src/markupsafe/_native.py` contains the main code.

**What it is like to work with** — The tests in `tests/__init__.py`, `tests/conftest.py`, `tests/test_escape.py`, and `tests/test_exception_custom_html.py` check the main flow. This explanation comes from reading the source; there were no docs.
