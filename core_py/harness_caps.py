"""Harness caps: one schema for every bounded resource a turn may spend.

Two windows are named in this project and they are not the same thing:

* the **attention window** (``REBAR_WINDOW``, :mod:`core_py.rebar_window`) is
  how far back the byte network looks. It is a property of the weights, fixed
  when the model is built: the trained 2k arm is the default, and a missing
  checkpoint or Rust dump is refused rather than replaced by the 128 shipped
  arm. Raising it past a trained value is extrapolation the caller measures.
* the **document context window** (``REBAR_DOC_CONTEXT_WINDOW``, here) is how
  much document evidence, session memory and retrieval output one harness turn
  may carry. It is a harness budget, not a model property: retrieval picks a
  few spans out of a corpus that is megabytes larger, so 16k or 32k of working
  set can be presented to a model whose attention reaches 128 or 2k.

The model is byte-level, so one token is one byte and the document window is
both a token count and a byte count; :data:`CHARS_PER_TOKEN` is 1 and exists so
the unit is stated rather than implied.

Resolution order for every cap, first hit wins::

    environment variable      one-off runs, deployments, tests
    settings.json "harness_caps"  the owner's choice, next to their records
    built-in default          fixed, or hardware-aware when the cap has "auto"

Values are validated on write and clamped on read: a typo in an environment
variable must not make a process allocate gigabytes, while ``set`` refuses an
out-of-range value outright instead of storing a surprise. ``auto`` (also 0 or
an empty value) means the hardware-aware default: 32k of document context and
a 256 MiB serving cache on a machine with 16 GiB of RAM or more, 32k and
128 MiB below that (the document budget is 32k everywhere; the cache is what
still follows the machine).

Nothing here allocates. The module decides *what the bound is*; the consumers
(the organ caches, the session store, the imprint store, the consumer's span
budget) apply it and report what they dropped.
"""

import argparse
import json
import os
import platform
import sys

def _window_module():
    """core_py.rebar_window, imported lazily so `python -m` also works."""
    try:
        from core_py import rebar_window
    except ImportError:  # pragma: no cover - run from inside core_py/
        import rebar_window
    return rebar_window


def _profiles_module():
    """core_py.window_profiles, imported lazily (same reason as above)."""
    try:
        from core_py import window_profiles
    except ImportError:  # pragma: no cover - run from inside core_py/
        import window_profiles
    return window_profiles


MIB = 1 << 20
GIB = 1 << 30
SETTINGS_KEY = "harness_caps"
SCHEMA_VERSION = 1
# One byte is one token in a byte-level model. Named so every page that talks
# about the document window can say which unit it means.
CHARS_PER_TOKEN = 1
AUTO = "auto"


class Cap:
    """One bounded setting: its range, unit, environment name and meaning."""

    __slots__ = ("name", "default", "minimum", "maximum", "unit", "env",
                 "group", "doc", "auto")

    def __init__(self, name, default, minimum, maximum, unit, env, group,
                 doc, auto=False):
        self.name = name
        self.default = default
        self.minimum = minimum
        self.maximum = maximum
        self.unit = unit
        self.env = env
        self.group = group
        self.doc = doc
        self.auto = auto

    def spec(self):
        return {"name": self.name, "default": self.default,
                "min": self.minimum, "max": self.maximum,
                "unit": self.unit, "env": self.env, "group": self.group,
                "auto": self.auto, "doc": self.doc}


# The schema. Every bounded resource the harness owns is one row; a cap that
# is not here is not a setting, it is a constant, and a constant is a decision
# nobody can revisit without a patch.
CAPS = [
    # -- attention ---------------------------------------------------------
    Cap("attention_window", AUTO, 64, 32768, "tokens",
        "REBAR_ATTENTION_WINDOW", "attention",
        "How far back the byte network looks. Defaults to the trained 2k arm; "
        "a missing checkpoint or Rust dump is an error, never a silent 128. "
        "This is the attention window, not the document context window.",
        auto=True),
    # -- document context --------------------------------------------------
    Cap("doc_context_window", AUTO, 2048, 131072, "tokens/bytes",
        "REBAR_DOC_CONTEXT_WINDOW", "document context",
        "How much document evidence one turn may carry. Defaults to 32k (auto "
        "also resolves to 32k). This is the document context window, not the "
        "attention window.", auto=True),
    Cap("retrieval_k", 20, 1, 64, "sections", "REBAR_RETRIEVAL_K",
        "document context",
        "Sections retrieval may return before the document budget trims them."),
    Cap("reason_context_budget", 1200, 120, 8192, "chars",
        "REBAR_REASON_CONTEXT_BUDGET", "document context",
        "Character budget of the reasoning-context envelope; also bounded to "
        "half the document window."),
    # -- memory stores -----------------------------------------------------
    Cap("session_max_turns", 20, 1, 256, "turns", "REBAR_SESSION_MAX_TURNS",
        "memory stores",
        "Turns kept per conversation in the session-context store."),
    Cap("session_max_sessions", 512, 1, 100000, "sessions",
        "REBAR_SESSION_MAX_SESSIONS", "memory stores",
        "Conversations kept in the session store; the oldest is evicted."),
    Cap("imprint_max_entries", 2000, 1, 1000000, "entries",
        "REBAR_IMPRINT_MAX_ENTRIES", "memory stores",
        "Durable imprints kept per owner before decay prunes the oldest."),
    Cap("imprint_max_per_document", 40, 1, 10000, "entries",
        "REBAR_IMPRINT_MAX_PER_DOCUMENT", "memory stores",
        "Imprints one ingested document may contribute (dedupe limit)."),
    Cap("imprint_max_scan_chars", 20000, 1000, 10000000, "chars",
        "REBAR_IMPRINT_MAX_SCAN_CHARS", "memory stores",
        "Characters of one document the imprint scan reads."),
    Cap("imprint_max_seen", 2000, 100, 10000000, "keys",
        "REBAR_IMPRINT_MAX_SEEN", "memory stores",
        "Dedupe keys remembered so the same claim is not imprinted twice."),
    Cap("imprint_retention_days", 180, 0, 3650, "days",
        "REBAR_IMPRINT_RETENTION_DAYS", "memory stores",
        "Days a forgotten or superseded imprint is kept as a tombstone."),
    # -- retrieval caches --------------------------------------------------
    Cap("organ_chunk_cache_entries", 64, 1, 100000, "entries",
        "REBAR_ORGAN_CHUNK_CACHE_ENTRIES", "retrieval caches",
        "Chunks the organ's chunk cache holds."),
    Cap("organ_chunk_cache_bytes", 8 * MIB, 0, GIB, "bytes",
        "REBAR_ORGAN_CHUNK_CACHE_BYTES", "retrieval caches",
        "Byte budget of the Rust organ's chunk cache."),
    Cap("organ_doc_cache_bytes", 8 * MIB, 0, GIB, "bytes",
        "REBAR_ORGAN_DOC_CACHE_BYTES", "retrieval caches",
        "Byte budget of the Rust organ's document cache."),
    Cap("organ_fetch_cache_bytes", 8 * MIB, 0, GIB, "bytes",
        "REBAR_ORGAN_FETCH_CACHE_BYTES", "retrieval caches",
        "Byte budget of the Rust organ's fetch cache."),
    Cap("organ_fetch_cache_entries", 128, 1, 100000, "entries",
        "REBAR_ORGAN_FETCH_CACHE_ENTRIES", "retrieval caches",
        "Fetched documents the fetch cache holds."),
    Cap("organ_search_cache_entries", 16, 1, 100000, "entries",
        "REBAR_ORGAN_SEARCH_CACHE_ENTRIES", "retrieval caches",
        "Searches the organ's search cache holds."),
    Cap("organ_join_cache_entries", 64, 1, 100000, "entries",
        "REBAR_ORGAN_JOIN_CACHE_ENTRIES", "retrieval caches",
        "Join results the organ's join cache holds."),
    # -- serving -----------------------------------------------------------
    Cap("ctl_cache_entries", 16, 1, 1024, "controllers",
        "REBAR_CTL_CACHE", "serving",
        "Workspace controllers kept cached by the HTTP surface."),
    Cap("serving_cache_bytes", AUTO, 16 * MIB, 8 * GIB, "bytes",
        "REBAR_SERVING_CACHE_BYTES", "serving",
        "Total byte budget shared by the retrieval caches; individual "
        "budgets are scaled down proportionally when their sum exceeds it. "
        "Defaults to 256 MiB on 16 GiB machines, 128 MiB below.", auto=True),
]

BY_NAME = {cap.name: cap for cap in CAPS}
CACHE_CAPS = [cap.name for cap in CAPS
              if cap.group == "retrieval caches" and cap.unit == "bytes"]
KNOWN_SETTINGS = frozenset(cap.name for cap in CAPS)


# ---------------------------------------------------------------------------
# hardware
# ---------------------------------------------------------------------------

def total_memory_bytes():
    """Physical memory in bytes, or None when the platform will not say.

    No torch and no psutil: this is read on every settings resolution and must
    stay a syscall. None means "unknown", which resolves to the conservative
    default rather than to the large one.
    """
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and size > 0:
            return int(pages) * int(size)
    except (AttributeError, ValueError, OSError):
        pass
    try:  # Linux without sysconf values
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _auto_value(name, memory_bytes=None):
    """The hardware-aware default for one auto cap."""
    mem = total_memory_bytes() if memory_bytes is None else memory_bytes
    big = mem is not None and mem >= 16 * GIB
    if name == "attention_window":
        return _window_module().DEFAULT
    if name == "doc_context_window":
        # The document budget is a retrieval envelope, not a dense attention
        # matrix: it is spent on selected spans, so 32k is the default on
        # every machine and only the serving cache still follows RAM.
        return 32768
    if name == "serving_cache_bytes":
        return (256 * MIB) if big else (128 * MIB)
    cap = BY_NAME.get(name)
    return cap.default if cap is not None else None


def hardware(memory_bytes=None):
    """What the harness sees of this machine, and what it chose because of it."""
    mem = total_memory_bytes() if memory_bytes is None else memory_bytes
    return {
        "platform": sys.platform,
        "arch": platform.machine() or "unknown",
        "cpus": os.cpu_count() or 1,
        "memory_bytes": mem,
        "memory_mib": None if mem is None else mem // MIB,
        "auto": {cap.name: _auto_value(cap.name, mem)
                 for cap in CAPS if cap.auto},
    }


# ---------------------------------------------------------------------------
# settings file
# ---------------------------------------------------------------------------

def settings_path(data_root=None):
    """The settings file this process reads (REBAR_SETTINGS_FILE wins).

    ``data_root`` may also be the settings file itself (a value ending in
    ``.json``): an HTTP surface serves several workspaces in one process and
    must read each one's own settings without mutating the environment.
    """
    if data_root and str(data_root).endswith(".json"):
        return str(data_root)
    return _window_module().settings_path(data_root)


def load_settings(data_root=None):
    """The settings document as a dict; unreadable means empty, never fatal."""
    try:
        with open(settings_path(data_root)) as fh:
            data = json.load(fh)
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def save_settings(data, data_root=None):
    """Write the settings document atomically, keeping its permissions."""
    return _window_module().save_settings(data, data_root)


def _stored(name, settings):
    block = settings.get(SETTINGS_KEY)
    if isinstance(block, dict) and name in block:
        return block[name]
    return None


# ---------------------------------------------------------------------------
# parsing and validation
# ---------------------------------------------------------------------------

_SUFFIX = {"k": 1024, "m": MIB, "g": GIB}


def _number(raw):
    """int(raw), accepting 16k / 8m / 1g and 'auto'; ValueError otherwise."""
    if isinstance(raw, bool):
        raise ValueError("a boolean is not a size")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float) and raw == int(raw):
        return int(raw)
    text = str(raw).strip().lower().replace("_", "")
    if text in ("", AUTO):
        return AUTO
    mult = 1
    if text and text[-1] in _SUFFIX:
        mult = _SUFFIX[text[-1]]
        text = text[:-1]
    return int(float(text) * mult)


def validate(name, raw):
    """(ok, value_or_message) for one proposed value.

    Validation is strict: an unknown name, a non-number or a value outside the
    declared range is a refusal with the reason, never a clamp. Clamping is
    what :func:`get` does to values it merely *reads* (a stray environment
    variable), because a read cannot argue with the caller.
    """
    cap = BY_NAME.get(name)
    if cap is None:
        return False, "unknown cap %r (known: %s)" % (
            name, ", ".join(sorted(BY_NAME)))
    try:
        value = _number(raw)
    except (TypeError, ValueError):
        return False, "%s must be an integer (optionally with k/m/g), got %r" % (
            name, raw)
    if value == AUTO:
        if not cap.auto:
            return False, "%s has no auto value" % name
        return True, AUTO
    if value < cap.minimum or value > cap.maximum:
        return False, "%s must be between %d and %d %s, got %d" % (
            name, cap.minimum, cap.maximum, cap.unit, value)
    if name == "attention_window":
        profiles = _profiles_module()
        if (value not in profiles.ATTENTION_TRAINED
                and not profiles.allow_extrapolated()):
            return False, (
                "attention_window %d is not a trained profile (%s); set %s=1 "
                "to run it as a labelled experiment"
                % (value,
                   ", ".join("%s=%d" % (n, w) for w, n in
                             sorted(profiles.ATTENTION_TRAINED.items())),
                   profiles.ALLOW_EXTRAPOLATED_ENV))
    return True, value


def _clamped(cap, value):
    return max(cap.minimum, min(cap.maximum, int(value)))


# ---------------------------------------------------------------------------
# resolution
# ---------------------------------------------------------------------------

def get(name, data_root=None, memory_bytes=None):
    """The effective value of one cap, as an int."""
    return effective(name, data_root=data_root,
                     memory_bytes=memory_bytes)["value"]


def _attention_effective(data_root=None):
    """The attention row, resolved by the window-profile layer.

    Attention is a property of the weights with a trained set, so its
    resolution (env, settings, the arm's own record, the 2k default and the
    explicit 128 override) lives in :mod:`core_py.window_profiles`. This row exposes
    that answer through the same schema as every other cap without storing a
    second copy of the setting under ``harness_caps``.
    """
    cap = BY_NAME["attention_window"]
    win = _window_module()
    try:
        prof = win.profile(data_root)
    except Exception as why:  # a status row must still render
        # Never show 128 here: it is not what the deployment asked for, and a
        # status row that quietly names a different reach is the fallback the
        # owner forbade. The default is stated with the error beside it.
        prof = {"window": win.DEFAULT, "profile": str(win.DEFAULT),
                "source": "error", "trained": False, "extrapolated": False,
                "available": False,
                "error": "%s: %s" % (type(why).__name__, why)}
    return {
        "name": "attention_window",
        "value": int(prof["window"]),
        "source": prof.get("source") or "default",
        "default": win.DEFAULT,
        "auto_default": win.DEFAULT,
        "min": cap.minimum, "max": cap.maximum, "unit": cap.unit,
        "env": cap.env, "group": cap.group, "doc": cap.doc,
        "profile": prof.get("profile"),
        "trained": bool(prof.get("trained")),
        "extrapolated": bool(prof.get("extrapolated")),
        "available": bool(prof.get("available", not prof.get("error"))),
        "error": prof.get("error") or "",
        "ckpt": prof.get("ckpt"), "dump": prof.get("dump"),
        "dump_present": prof.get("dump_present"),
        "note": prof.get("note") or "",
    }


def effective(name, data_root=None, memory_bytes=None):
    """One cap with its value, where it came from and what it could be."""
    cap = BY_NAME.get(name)
    if cap is None:
        raise KeyError("unknown cap %r" % (name,))
    if name == "attention_window":
        return _attention_effective(data_root)
    raw = os.environ.get(cap.env)
    source = "env:" + cap.env
    if raw in (None, ""):
        raw = _stored(name, load_settings(data_root))
        source = "settings:" + SETTINGS_KEY
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raw = cap.default
        source = "default"
    try:
        value = _number(raw)
    except (TypeError, ValueError):
        value = cap.default
        source += " (unreadable, default)"
    if value == AUTO:
        value = _auto_value(name, memory_bytes)
        source += " (auto)"
    value = _clamped(cap, value)
    return {"name": name, "value": int(value), "source": source,
            "default": cap.default,
            "auto_default": _auto_value(name, memory_bytes) if cap.auto else None,
            "min": cap.minimum, "max": cap.maximum, "unit": cap.unit,
            "env": cap.env, "group": cap.group, "doc": cap.doc}


def all_caps(data_root=None, memory_bytes=None):
    """Every effective value as one dict."""
    return {cap.name: get(cap.name, data_root=data_root,
                          memory_bytes=memory_bytes) for cap in CAPS}


def schema():
    """The declarative schema, for a UI or an API to render."""
    return {"version": SCHEMA_VERSION, "settings_key": SETTINGS_KEY,
            "caps": [cap.spec() for cap in CAPS]}


# ---------------------------------------------------------------------------
# windows and budgets
# ---------------------------------------------------------------------------

def document_window(data_root=None, memory_bytes=None):
    """The document context window in tokens (one byte per token here)."""
    return get("doc_context_window", data_root=data_root,
               memory_bytes=memory_bytes)


def windows(data_root=None, memory_bytes=None):
    """Both windows, named, with the relation stated once."""
    win = _window_module()
    attention = win.profile(data_root)
    document = effective("doc_context_window", data_root, memory_bytes)
    return {
        "attention": {
            "window": int(attention["window"]),
            "profile": attention["profile"],
            "source": attention["source"],
            "default": win.DEFAULT,
            "baseline": win.BASELINE,
            "trained": bool(attention["trained"]),
            "trained_profiles": list(win.TRAINED),
            "extrapolated": bool(attention["extrapolated"]),
            "available": bool(attention.get("available",
                                            not attention.get("error"))),
            "error": attention.get("error") or "",
            "ckpt": attention.get("ckpt"),
            "dump": attention.get("dump"),
            "dump_present": attention.get("dump_present"),
            "unit": "tokens",
            "setting": "REBAR_WINDOW_PROFILE / REBAR_ATTENTION_WINDOW / "
                       "settings.json \"attention_window\"",
            "note": "How far back the network looks. A property of the "
                    "weights: the 2k arm is the default, and a missing "
                    "checkpoint or dump is reported as unavailable rather "
                    "than replaced by 128. Raising it is extrapolation, "
                    "measured per arm."
                    + ((" " + attention["note"]) if attention.get("note")
                       else ""),
        },
        "document": {
            "window": int(document["value"]),
            "source": document["source"],
            "default": _auto_value("doc_context_window", memory_bytes),
            "unit": "tokens (one byte each in this byte-level model)",
            "bytes": int(document["value"]) * CHARS_PER_TOKEN,
            "setting": "REBAR_DOC_CONTEXT_WINDOW / settings.json "
                       "\"harness_caps\".doc_context_window",
            "selectable": list(win.DOCUMENT_CHOICES),
            "auto": _auto_value("doc_context_window", memory_bytes),
            "note": "How much document evidence, session memory and "
                    "retrieval output one harness turn may carry. Not the "
                    "attention window: retrieval selects spans from a corpus "
                    "far larger than either.",
        },
        "relation": "attention <= document is the normal case; the document "
                    "window bounds what is presented, the attention window "
                    "bounds what the network can look at once.",
    }


def reason_budget(data_root=None, memory_bytes=None):
    """The reasoning envelope budget, never more than half the document window."""
    doc = document_window(data_root, memory_bytes)
    return min(get("reason_context_budget", data_root, memory_bytes),
               max(120, doc // 2))


# ---------------------------------------------------------------------------
# enforcement helpers
# ---------------------------------------------------------------------------

def truncate(items, budget, size=lambda item: len(item)):
    """Admit items until ``budget`` is spent; count what did not fit.

    The first item is always admitted (the context-package floor rule): an
    empty result with nothing dropped would be indistinguishable from "the
    source was empty", while one oversized item plus a drop count tells the
    caller exactly what happened. Returns ``(kept, used, dropped)``.
    """
    kept, used, dropped = [], 0, 0
    for item in items:
        cost = max(0, int(size(item)))
        if kept and used + cost > budget:
            dropped += 1
            continue
        kept.append(item)
        used += cost
    return kept, used, dropped


def cache_budgets(data_root=None, memory_bytes=None):
    """Per-cache byte budgets after the shared serving cap is applied.

    The individual caps are requests; ``serving_cache_bytes`` is the ceiling.
    When their sum exceeds it every byte budget is scaled down by the same
    factor, so one cache cannot starve the others and the total is bounded by
    construction. ``trimmed`` says whether that happened, so a caller can
    report the smaller number as a decision instead of a mystery.
    """
    requested = {name: get(name, data_root, memory_bytes)
                 for name in CACHE_CAPS}
    total = sum(requested.values())
    cap = get("serving_cache_bytes", data_root, memory_bytes)
    scale = 1.0
    if total > cap and cap > 0:
        scale = float(cap) / float(total)
    budgets = {name: int(value * scale) for name, value in requested.items()}
    return {"cap_bytes": cap, "requested_bytes": total,
            "effective_bytes": sum(budgets.values()), "scale": round(scale, 6),
            "trimmed": total > cap, "budgets": budgets}


def report(data_root=None, memory_bytes=None):
    """The whole settings picture: schema, hardware, caps, windows, budgets."""
    return {
        "version": SCHEMA_VERSION,
        "settings_file": settings_path(data_root),
        "settings_key": SETTINGS_KEY,
        "hardware": hardware(memory_bytes),
        "caps": {cap.name: effective(cap.name, data_root, memory_bytes)
                 for cap in CAPS},
        "windows": windows(data_root, memory_bytes),
        "budgets": {
            "document_bytes": document_window(data_root, memory_bytes),
            "reason_context_chars": reason_budget(data_root, memory_bytes),
            "retrieval_k": get("retrieval_k", data_root, memory_bytes),
            "cache": cache_budgets(data_root, memory_bytes),
        },
    }


# ---------------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------------

def set_caps(values, data_root=None):
    """Validate and persist a batch; all-or-nothing.

    Returns ``(ok, report_or_error)``. A batch with one bad row writes
    nothing: a half-applied settings document is how a process ends up
    running a combination nobody chose.
    """
    if not isinstance(values, dict) or not values:
        return False, {"error": "expected a non-empty object of cap names"}
    parsed = {}
    problems = []
    for name, raw in values.items():
        ok, out = validate(str(name), raw)
        if ok:
            parsed[str(name)] = out
        else:
            problems.append(out)
    if problems:
        return False, {"error": "; ".join(problems)}
    settings = load_settings(data_root)
    # Attention is not stored in the harness_caps block: it is a property of
    # the selected weights and lives under the window-profile keys, so a
    # second copy here could disagree with what the decoder resolves.
    if "attention_window" in parsed:
        try:
            _profiles_module().store_attention(
                settings, parsed["attention_window"])
        except _profiles_module().WindowProfileError as why:
            return False, {"error": str(why)}
    block = settings.get(SETTINGS_KEY)
    block = dict(block) if isinstance(block, dict) else {}
    block.update({name: value for name, value in parsed.items()
                  if name != "attention_window"})
    if block:
        settings[SETTINGS_KEY] = block
    else:
        settings.pop(SETTINGS_KEY, None)
    try:
        save_settings(settings, data_root)
    except Exception as exc:
        return False, {"error": "could not save settings: %s" % exc}
    return True, {"saved": parsed,
                  "caps": {name: effective(name, data_root)
                           for name in parsed}}


def reset_caps(names=None, data_root=None):
    """Drop stored choices so the default (or auto) applies again."""
    settings = load_settings(data_root)
    block = settings.get(SETTINGS_KEY)
    block = dict(block) if isinstance(block, dict) else {}
    wanted = None if names is None else [str(n) for n in names]
    if wanted is not None:
        for name in wanted:
            if name not in BY_NAME:
                return False, {"error": "unknown cap %r" % (name,)}
    removed = {}
    profiles = _profiles_module()
    if wanted is None or "attention_window" in wanted:
        for key in (profiles.ATTENTION_SETTING, profiles.LEGACY_SETTING):
            if key in settings:
                removed[key] = settings.pop(key)
        if "attention_window" in block:
            removed["attention_window"] = block.pop("attention_window")
    for name in (list(block) if wanted is None else wanted):
        if name == "attention_window":
            continue
        if name in block:
            removed[name] = block.pop(name)
    if block:
        settings[SETTINGS_KEY] = block
    else:
        settings.pop(SETTINGS_KEY, None)
    try:
        save_settings(settings, data_root)
    except Exception as exc:
        return False, {"error": "could not save settings: %s" % exc}
    return True, {"removed": removed,
                  "caps": {cap.name: effective(cap.name, data_root)
                           for cap in CAPS}}


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------

def _print_caps(data_root=None, as_json=False):
    rep = report(data_root)
    if as_json:
        print(json.dumps(rep, indent=1, sort_keys=True))
        return 0
    hw = rep["hardware"]
    print("document window %d (%s), attention window %d"
          % (rep["windows"]["document"]["window"],
             rep["windows"]["document"]["auto"],
             rep["windows"]["attention"]["window"]))
    print("memory %s MiB, %d cpus, %s/%s"
          % (hw["memory_mib"] if hw["memory_mib"] is not None else "unknown",
             hw["cpus"], hw["platform"], hw["arch"]))
    group = None
    for cap in CAPS:
        row = rep["caps"][cap.name]
        if cap.group != group:
            group = cap.group
            print("\n[%s]" % group)
        print("  %-28s %10d %-14s %-18s %s"
              % (cap.name, row["value"], cap.unit, row["source"],
                 "" if cap.auto and row["default"] != AUTO
                 else ("auto=%s" % row["auto_default"] if cap.auto else "")))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m core_py.harness_caps",
        description="Read or change the harness caps (document context "
                    "window, memory stores, retrieval caches, serving).")
    parser.add_argument("--data-root", default=None,
                        help="workspace whose settings.json to use")
    sub = parser.add_subparsers(dest="cmd")
    show = sub.add_parser("show", help="every cap with its source")
    show.add_argument("--json", action="store_true")
    getp = sub.add_parser("get", help="one cap's effective value")
    getp.add_argument("name")
    getp.add_argument("--json", action="store_true")
    setp = sub.add_parser("set", help="persist NAME VALUE [NAME VALUE ...]")
    setp.add_argument("pairs", nargs="+")
    resetp = sub.add_parser("reset", help="forget stored choices")
    resetp.add_argument("names", nargs="*")
    sub.add_parser("schema", help="the declarative schema")
    sub.add_parser("hardware", help="what this machine reports")
    sub.add_parser("windows", help="attention and document windows")
    sub.add_parser("budgets", help="derived budgets and cache split")
    args = parser.parse_args(argv)
    root = args.data_root
    if args.cmd in (None, "show"):
        return _print_caps(root, getattr(args, "json", False))
    if args.cmd == "get":
        if args.name not in BY_NAME:
            print("unknown cap %r" % args.name, file=sys.stderr)
            return 2
        row = effective(args.name, root)
        print(json.dumps(row, indent=1, sort_keys=True) if args.json
              else row["value"])
        return 0
    if args.cmd == "set":
        if len(args.pairs) % 2:
            print("set needs NAME VALUE pairs", file=sys.stderr)
            return 2
        values = dict(zip(args.pairs[0::2], args.pairs[1::2]))
        ok, out = set_caps(values, root)
        print(json.dumps(out, indent=1, sort_keys=True))
        return 0 if ok else 2
    if args.cmd == "reset":
        ok, out = reset_caps(args.names or None, root)
        print(json.dumps(out, indent=1, sort_keys=True))
        return 0 if ok else 2
    if args.cmd == "schema":
        print(json.dumps(schema(), indent=1, sort_keys=True))
        return 0
    if args.cmd == "hardware":
        print(json.dumps(hardware(), indent=1, sort_keys=True))
        return 0
    if args.cmd == "windows":
        print(json.dumps(windows(root), indent=1, sort_keys=True))
        return 0
    if args.cmd == "budgets":
        print(json.dumps({"document_window": document_window(root),
                          "reason_context": reason_budget(root),
                          "cache": cache_budgets(root)},
                         indent=1, sort_keys=True))
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
