"""Component trace: which neural/optional arms ran on a turn, as JSONL.

One line per activation, appended to ``REBAR_COMPONENT_TRACE``. Unset (the
default) is a no-op, so production behaviour is unchanged. The trace is a
diagnostic: an offline join aggregates it into per-component activation
counts, it is never an input to an answer.
"""
import json
import os


def enabled():
    return bool(os.environ.get("REBAR_COMPONENT_TRACE"))


def note(name, **fields):
    """Append one activation record; never raise into the answer path."""
    path = os.environ.get("REBAR_COMPONENT_TRACE")
    if not path:
        return
    row = {"component": str(name)}
    row.update(fields)
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    except OSError:
        pass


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
