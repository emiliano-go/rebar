"""Meta-gates: the suite registry cannot silently lose a suite.

The documented failure mode (see run_suites.py header): suites were written
and named on the docs page while the runner never executed them, because
discovery is a directory walk with a name filter. These gates pin the
discovery contract so that class of lie fails in CI, plus the repo's
file-size invariant as a ratchet over today's grandfathered overflows.
"""
import os

import run_suites

ROOT = run_suites.HERE
HERE = os.path.dirname(os.path.abspath(__file__))


def _on_disk_suites():
    out = set()
    for d in run_suites.SUITE_DIRS:
        base = os.path.join(ROOT, d)
        if not os.path.isdir(base):
            continue
        for name in os.listdir(base):
            if name.endswith(("_test.py", "_battery.py")) and name not in run_suites.SKIP:
                out.add(os.path.join(base, name))
    return out


def test_every_suite_on_disk_is_discovered():
    discovered = set(run_suites.discover(heavy=True, pattern=None))
    missing = sorted(_on_disk_suites() - discovered)
    assert not missing, (
        "suites on disk but never run by run_suites.discover: %s -- a suite "
        "the runner cannot see is a gate that does not exist" % missing)


def test_fast_discovery_excludes_heavy():
    fast = {os.path.basename(p) for p in run_suites.discover(heavy=False, pattern=None)}
    leaked = sorted(fast & set(run_suites.HEAVY))
    assert not leaked, "heavy suites leaked into fast discovery: %s" % leaked


def _ratchet(name):
    path = os.path.join(HERE, name)
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as fh:
        return {ln.split("#")[0].strip() for ln in fh if ln.split("#")[0].strip()}


def test_no_new_oversize_files():
    """Files stay <1000 lines; today's overflows are grandfathered by name
    in known_overflow.txt and any *new* (or grown-past) file fails."""
    grandfathered = _ratchet("known_overflow.txt")
    offenders = []
    for d in ("model", "organ", "core_py", "tools", "tool_system", "training", "calc"):
        base = os.path.join(ROOT, d)
        for dirpath, dirs, files in os.walk(base):
            dirs[:] = [x for x in dirs if x != "__pycache__"]
            for name in files:
                if not name.endswith(".py"):
                    continue
                rel = os.path.relpath(os.path.join(dirpath, name), ROOT)
                with open(os.path.join(dirpath, name), encoding="utf-8") as fh:
                    n = sum(1 for _ in fh)
                if n > 1000 and rel not in grandfathered:
                    offenders.append("%s (%d lines)" % (rel, n))
    assert not offenders, (
        "files over the 1000-line cap (shrink the file, or if the overflow "
        "is deliberate add it to tests/known_overflow.txt with a reason): %s"
        % offenders)


def test_default_registry_is_owned_by_rebar_mcp():
    """Tools live in rebar-mcp: this repo vendors no registry or archives."""
    import pytest
    from core_py import paths as core_paths
    if core_paths.MCP_HOME is None:
        pytest.skip("rebar-mcp not available (set REBAR_MCP_HOME)")
    assert os.path.isfile(core_paths.BUNDLED), (
        "registry missing at %s; is rebar-mcp installed?" % core_paths.BUNDLED)
    assert os.path.commonpath([os.path.abspath(ROOT),
                               os.path.abspath(core_paths.BUNDLED)]) != \
        os.path.abspath(ROOT), (
            "the registry must not live inside rebar: %s" % core_paths.BUNDLED)
    vendored = os.path.join(ROOT, "tools")
    assert not os.path.exists(vendored), (
        "a tools/ package is vendored again in rebar: %s" % vendored)


def test_known_failures_are_real_suites():
    """The CI allowlist must not drift into fiction: every name in
    known_failures.txt must still be a discovered suite."""
    known = _ratchet("known_failures.txt")
    discovered = {os.path.basename(p)
                  for p in run_suites.discover(heavy=True, pattern=None)}
    stale = sorted(known - discovered)
    assert not stale, "known_failures.txt names suites that no longer exist: %s" % stale
