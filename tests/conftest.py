"""Central test harness setup.

The regression suites are standalone scripts (`*_test.py`/`*_battery.py`)
living beside the code they gate, executed one subprocess per suite by
`run_suites.py` (hermetic REBAR_DATA_ROOT, SKIP-on-missing-module). This
package is the centralized pytest layer on top of that runner: meta-gates
about the suite registry itself, plus the known-failure ratchets CI uses.

Suites are deliberately NOT collected as pytest tests: they execute at
import time and report via exit code, which is run_suites.py's contract.
`pyproject.toml` pins testpaths here so a bare `pytest` means this layer.
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, os.path.join(ROOT, "tool_system")):
    if p not in sys.path:
        sys.path.insert(0, p)

# an engine started by a test must not open the archive in the person's home folder
os.environ.setdefault("REBAR_ORGAN_RS_ARCHIVE", tempfile.mkdtemp(prefix="rebar_test_archive_"))
