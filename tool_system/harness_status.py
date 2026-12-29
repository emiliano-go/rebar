"""The harness caps and the stores they bound, as one live view.

``core_py.harness_caps`` owns the schema, the defaults and the settings
document. This module is the deployment surface around it: it gathers the
usage numbers from the stores (session turns, imprints, retrieval caches,
cached controllers, process RSS) so a panel, a health check or the stable
model API can answer "what is capped, what is used, what was dropped" from
one place instead of each caller knowing every store.

Every read is best effort and bounded: a store that is missing or unreadable
reports its error as a string, never takes the caller down with it. Nothing
here writes except :func:`apply`, which delegates validation and the atomic
save to the caps module.
"""
from core_py.loud import fell_back as _fell_back
import os

from core_py import harness_caps

MIB = 1024 * 1024


def _safe(fn, fallback=None):
    try:
        return fn()
    except Exception as exc:  # a status view must still render
        _fell_back()
        return {"error": "%s: %s" % (type(exc).__name__, exc)}


def process_rss_bytes():
    """Resident set size of this process, or None where the OS will not say."""
    try:
        with open("/proc/self/statm") as fh:
            return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError, AttributeError):
        return None


def _session_usage(user=None):
    from tool_system import session_context
    return session_context.stats(user)


def _imprint_usage(user=None):
    from core_py import memory_imprint
    return memory_imprint.usage(user or "default")


def _organ_usage():
    rust_organ = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.consumer', 'rust_organ')
    budgets = harness_caps.cache_budgets()
    return {
        "configured": budgets,
        "effective": rust_organ.cache_configuration(),
        "applies": "next controller (constructors read at call time)",
    }


def apply_process_defaults():
    """Push the resolved caps into modules that may not import core_py.

    The organ is below the harness by the layering contract, so it receives
    its cache numbers as data instead of reading the settings itself. Each
    embedding surface (the HTTP API, the in-process model API) calls this once
    before it builds a controller; calling it twice is harmless. Returns what
    was applied so a caller can log it rather than guess.
    """
    applied = {}
    try:
        rust_organ = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.consumer', 'rust_organ')
        cache = harness_caps.cache_budgets()
        entries = {cap.name: harness_caps.get(cap.name)
                   for cap in harness_caps.CAPS if cap.unit == "entries"}
        applied["organ"] = rust_organ.configure_caches(cache["budgets"], entries)
        applied["serving"] = {"cap_bytes": cache["cap_bytes"],
                              "effective_bytes": cache["effective_bytes"],
                              "scale": cache["scale"],
                              "trimmed": cache["trimmed"]}
    except Exception as exc:
        _fell_back()
        applied["organ"] = {"error": "%s: %s" % (type(exc).__name__, exc)}
    return applied


def _controller_usage():
    from tool_system import api_views
    return {"cached": len(api_views._ctl_cached()),
            "max": api_views._ctl_cache_max(),
            "applies": "next eviction"}


def features():
    """Effective feature switches and the default each one ships with.

    One place for the opt-out switches the product owns, so a panel, a health
    check or a deployment diff can see what is on without reading every
    module. ``enabled`` is the live value (environment included); ``default``
    is what an unset environment means. Values are read at call time: a
    restart or a new turn sees a changed environment, this call does not
    cache it.
    """
    from core_py import memory_imprint
    from tool_system import mcp_plan

    rows = (
        (memory_imprint.ENV, True, memory_imprint.enabled),
        (mcp_plan.PARALLEL_ENV, True, mcp_plan.parallel_enabled),
        (mcp_plan.PARALLEL_WRITES_ENV, False,
         mcp_plan.parallel_writes_enabled),
    )
    return {name: {"default": default, "enabled": bool(getter())}
            for name, default, getter in rows}


def memory_usage(user=None, data_root=None):
    """Caps, store usage, cache split and RSS in one JSON-able dict.

    The shape is flat on purpose: ``caps`` is name -> effective row, the same
    shape a POST accepts and returns, so a client reads and writes one
    document instead of learning two.
    """
    rss = process_rss_bytes()
    report = harness_caps.report(data_root)
    return {
        "user": user,
        "version": report["version"],
        "settings_file": report["settings_file"],
        "settings_key": report["settings_key"],
        "hardware": report["hardware"],
        "windows": report["windows"],
        "budgets": report["budgets"],
        "caps": report["caps"],
        "rss_bytes": rss,
        "rss_mib": None if rss is None else rss // MIB,
        "features": _safe(features),
        "stores": {
            "session": _safe(lambda: _session_usage(user)),
            "imprint": _safe(lambda: _imprint_usage(user)),
            "retrieval_caches": _safe(_organ_usage),
            "controllers": _safe(_controller_usage),
        },
    }


def apply(values, data_root=None):
    """Validate and save a batch of caps; ``(ok, result)`` like the module."""
    ok, out = harness_caps.set_caps(values, data_root)
    if not ok:
        return False, out
    return True, {"caps": out["caps"], "report": harness_caps.report(data_root),
                  "note": "retrieval cache sizes apply on next start"}


def reset(names=None, data_root=None):
    ok, out = harness_caps.reset_caps(names, data_root)
    if not ok:
        return False, out
    return True, {"caps": out["caps"], "report": harness_caps.report(data_root)}
