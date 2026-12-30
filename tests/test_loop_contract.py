"""What organs and the loop promise each other, including what is only reached by a built name."""
import json
import re
from pathlib import Path

import pytest

from core_py import paths
from core_py.extraction import ExtractionMixin
from core_py.safe_bash import engine as bash
from organ.graph import big_loop as B
from tool_system.loop_moves.base import _STATUS

ROOT = Path(__file__).resolve().parents[1]
NOT_DONE = {"abstain", "error", "failed", "refused", "blocked", "finish"}      # read as "failed"


def test_a_move_cannot_invent_a_status():
    with pytest.raises(ValueError):
        B.Obs("declined", "x")


def test_every_status_a_handler_writes_is_known():
    files = [*ROOT.glob("core_py/**/*.py"), *ROOT.glob("tool_system/api_*.py")]
    found = {m for f in files for m in re.findall(r'"status": *"([a-z_]+)"', f.read_text())}
    assert found - set(_STATUS) - NOT_DONE == set()


def test_every_declared_field_type_has_its_reader():
    registry = json.loads(Path(paths.BUNDLED).read_text())
    tools = registry.get("tools", registry)
    specs = tools.values() if isinstance(tools, dict) else tools
    kinds = {str(k).split("@")[0] for spec in specs for k in spec.get("fields", {}).values()}
    assert [k for k in sorted(kinds) if not hasattr(ExtractionMixin, "ex_" + k)] == []


def test_every_shell_verb_has_its_runner():
    owner = next(c for c in vars(bash).values() if isinstance(c, type) and hasattr(c, "_do_read"))
    assert [v for v in bash.ALLOWED_VERBS if v != "undo" and not hasattr(owner, "_do_" + v)] == []
