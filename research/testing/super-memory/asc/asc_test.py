#!/usr/bin/env python3
"""Unit checks for the ASC prototype. Run: python3 asc_test.py"""
import sys

import asc


def _events():
    return [
        asc.Event(seq=0, entity="bike", value="red", aspect="standing",
                  start=asc.day("2023-01-01"), source="s0"),
        asc.Event(seq=1, entity="bike", value="blue", aspect="standing",
                  start=asc.day("2023-02-01"), source="s1"),
        asc.Event(seq=2, entity="trip", value="started", aspect="ongoing",
                  start=asc.day("2023-02-10"), source="s1"),
        asc.Event(seq=3, entity="trip", value="ended", aspect="completed",
                  start=asc.day("2023-03-01"), source="s2"),
    ]


def test_aspect():
    assert asc.infer_aspect("I bought a bike") == "completed"
    assert asc.infer_aspect("I am currently working on it") == "ongoing"
    assert asc.infer_aspect("my bike is red") == "standing"
    assert asc.infer_aspect("") == "unknown"


def test_intervals():
    rows = asc.resolve_intervals(_events(), asc.day("2023-04-01"))
    by = {r.event.seq: r.end for r in rows}
    # bike's first assertion ends when the second begins; trip's ongoing one
    # runs to the horizon; the completed point event has no successor
    assert by[0] == asc.day("2023-02-01")
    assert by[1] == asc.day("2023-02-01")
    assert by[2] == asc.day("2023-03-01")
    assert by[3] == asc.day("2023-03-01")


def test_folds():
    ev = _events()
    assert asc.fold_count(ev) == 4
    assert [e.seq for e in asc.fold_order(ev)] == [0, 1, 2, 3]
    changes = asc.fold_changes(ev)
    assert changes and changes[0]["to"] == 1 and changes[0]["from"] == 0
    span = asc.fold_interval(ev, asc.day("2023-04-01"))
    assert span["n"] == 4 and span["duration"] == 19.0


def test_audit_clean_and_tampered():
    ev = _events()
    root = asc.build_tree(ev)
    assert asc.audit(root) == []
    root.children[0].change_points = (999,)
    kinds = {p[0] for p in asc.audit(root)}
    assert "change_point_missing" in kinds
    assert asc.asc_consolidate(ev) is not None
    root2 = asc.build_tree(ev)
    root2.counts_by_value["ghost value"] = 1
    assert "counts_mismatch" in {p[0] for p in asc.audit(root2)}


def test_flat_loses_shape_asc_keeps_it():
    ev = _events()
    horizon = asc.day("2023-04-01")
    flat = asc.flat_consolidate(ev)
    assert flat.answers("count", "bike", horizon) == 1
    assert flat.answers("duration", "trip", horizon) == 0.0
    assert flat.answers("first", "bike", horizon) == "blue"   # wrong by design
    tree = asc.asc_consolidate(ev)
    assert tree.answers("count", "bike", horizon) == 2
    assert tree.answers("duration", "trip", horizon) == 19.0
    assert tree.answers("first", "bike", horizon) == "red"


def test_budget_is_matched_and_kept_is_real():
    ev = _events()
    horizon = asc.day("2023-04-01")
    flat = asc.flat_consolidate(ev)
    tree = asc.asc_consolidate(ev)
    for limit in (8, 16, 32, 64):
        flines, _, _ = asc.budget(flat, horizon, limit)
        alines, kept, _ = asc.budget(tree, horizon, limit)
        assert sum(asc.n_tokens(x) for x in flines) <= limit
        assert sum(asc.n_tokens(x) for x in alines) <= limit
        limited, _ = asc.with_budget(tree, horizon, limit)
        assert set(limited.kept) == set(kept)
        # a truncated leaf is invisible to the reader
        for e in tree.leaves:
            if e.seq not in kept:
                assert limited.answers("single", e.entity, e.start - 1) != e.value


def test_no_answer_fields_needed():
    # the prototype's API has no place to pass a gold answer or evidence ids
    import inspect
    params = set()
    for name in ("flat_consolidate", "asc_consolidate", "gold_answer",
                 "structured_answer"):
        params |= set(inspect.signature(getattr(asc, name)).parameters)
    assert not params & {"gold", "answer", "answer_session_ids", "has_answer"}


def main():
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS %s" % name)
            except Exception as exc:  # noqa: BLE001 - a check reports, not raises
                failures += 1
                print("FAIL %s: %s: %s" % (name, type(exc).__name__, exc))
    print("%d failed" % failures)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
