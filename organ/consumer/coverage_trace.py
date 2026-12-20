"""Coverage trace: what each answer stage kept, as JSONL, when asked.

One line per stage per turn, appended to the file named by
``REBAR_COVERAGE_TRACE``.  Unset (the default) is a no-op, so production
behaviour is unchanged; the trace is a diagnostic, never an input to the
answer.

The stages are the funnel a question travels:

``package``   the retrieval context package (document ids, kept/dropped)
``state_key`` the state-key repair's effect on that package
``route``     which answer branch got the turn
``episodic``  what the episodic reader saw and what span it answered from
``preference`` the preference branch's outcome

A document id is a session in a transcript archive, so ``docs`` at each
stage is the session coverage at that stage.  Nothing here reads the gold
answer or the benchmark: coverage against gold is an offline join.
"""
import json
import os


def enabled():
    return bool(os.environ.get("REBAR_COVERAGE_TRACE"))


def trace(stage, **fields):
    """Append one JSON line; never raise into the answer path."""
    path = os.environ.get("REBAR_COVERAGE_TRACE")
    if not path:
        return
    row = {"stage": stage}
    row.update(fields)
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    except OSError:
        pass


def docs_of(pkg):
    """Sorted distinct document ids of a context package's evidence."""
    if not isinstance(pkg, dict):
        return []
    out = []
    for ev in pkg.get("evidence") or []:
        if not isinstance(ev, dict):
            continue
        did = ev.get("doc_id")
        if did is not None and str(did) not in out:
            out.append(str(did))
    return sorted(out)


def span_doc(span):
    """The document a consumer span names, or None.

    A span is ``(text, file)`` for one hit or a list of such pairs for a
    multi-span answer; the archive file name is the document identity the
    package and the gold join use.
    """
    if isinstance(span, tuple) and len(span) >= 2:
        return str(span[1]) if span[1] else None
    if isinstance(span, list):
        out = []
        for item in span:
            got = span_doc(item)
            if got and got not in out:
                out.append(got)
        return out or None
    return None


def turn_docs(turns):
    """Sorted distinct session/file names behind turn records."""
    out = set()
    for turn in turns or []:
        if isinstance(turn, dict):
            name = turn.get("file") or turn.get("session")
            if name:
                out.add(str(name))
    return sorted(out)
