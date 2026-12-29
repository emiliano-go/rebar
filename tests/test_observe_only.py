"""Trace, debug and log switches are read in core_py/observe.py and nowhere else."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SWITCH = re.compile(r"""(?:environ(?:\.get)?[\[(]|getenv\()\s*["'](REBAR_[A-Z_]*(?:TRACE|LOG|DEBUG|VERBOSE|OBSERVE)(?![A-Z])[A-Z_]*)""")
ALLOWED = {
    "REBAR_GRAPH_TRACE_FULL", "REBAR_GRAPH_TRACE_MAX_BYTES", "REBAR_GRAPH_TRACE_MAX_MB",
    "REBAR_TRACE_ROOTS", "REBAR_CODE_STDERR_LOG_MAX",     # sizes and scope, not on/off
    "REBAR_AUDIT_LOG", "REBAR_LME_TRACE_OUT",             # an output path handed to a child
    "REBAR_ROUTE_DEBUG",                                  # changes behaviour: re-raises
    "REBAR_TICK_LOG_EVERY", "REBAR_TICK_STUCK_LOG",       # how often, in seconds
    "REBAR_DIALOGUE_RECALL", "REBAR_MT_DIALOGUE_MEMORY",  # features, not logs
}


def test_no_switch_is_read_outside_observe():
    found = {}
    for top in ("core_py", "organ", "tool_system", "model", "scripts"):
        for path in (ROOT / top).rglob("*.py"):
            if path.name.endswith("_test.py") or path == ROOT / "core_py" / "observe.py":
                continue
            for name in SWITCH.findall(path.read_text(errors="ignore")):
                if name not in ALLOWED:
                    found.setdefault(name, str(path.relative_to(ROOT)))
    assert not found, "read it through core_py.observe: %s" % found


def test_a_retired_switch_is_an_error_not_a_silence(monkeypatch):
    import pytest

    from core_py import observe

    monkeypatch.setenv("REBAR_WEB_TRACE", "/tmp/x")
    with pytest.raises(ValueError, match="web=debug"):
        observe.check()


def test_a_part_has_its_own_level_and_calls_is_only_by_name(monkeypatch):
    from core_py import observe

    monkeypatch.setenv("REBAR_OBSERVE", "trace,web=error")
    assert observe.enabled("trace") and not observe.enabled("info", "web")
    assert not observe.enabled("trace", "calls")
    monkeypatch.setenv("REBAR_OBSERVE", "info,calls=trace")
    assert observe.enabled("trace", "calls") and not observe.enabled("debug")
