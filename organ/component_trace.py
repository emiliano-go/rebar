"""Component trace: which neural/optional arms ran on a turn, as JSONL.

One line per activation in component.jsonl (core_py.observe, consumer=trace). The trace is a
diagnostic: an offline join aggregates it into per-component activation
counts, it is never an input to an answer.
"""
from core_py import observe
import json
import os


def enabled():
    return bool(observe.directory()) and observe.enabled("trace", "consumer")


def note(name, **fields):
    """One activation record."""
    observe.record("component", {"component": str(name), **fields}, "consumer")


def counts(path):
    """{component: count} from a trace file, for a run summary."""
    out = {}
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                name = str(row.get("component") or "")
                if name:
                    out[name] = out.get(name, 0) + 1
    except OSError:
        pass
    return out
