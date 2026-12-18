#!/usr/bin/env python3
"""Equivalence gate for the Rust reason-context scoring kernel.

core_py/reason_context.select has two scoring loops: the original Python one
and rb_reason_score in core-rs. They must agree on every item - the same
relevance decision and the same base score - or the fast path silently ranks
differently from the one the test suite pins.

The reference here is the Python loop itself, not a third implementation:
this test recomputes the base score with the module's own helpers and compares
it with what the kernel returned. It also runs the whole select() both ways and
requires the same envelope (same items, same order, same drop counts).

Skipped, with a line saying so, when librebar_core.so is not built or
REBAR_FASTPATH=0 turns the fast path off.

Run: python3 tool_system/reason_context_rs_test.py
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for path in (HERE, ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.pop("REBAR_FASTPATH", None)

from core_py import reason_context as rc  # noqa: E402

WORDS = ("wifi router network password office key badge parking lease rent "
         "invoice acme solar provider helios ana dentist phone insurance "
         "policy premium renewal date address apartment landlord deposit "
         "coffee budget meeting calendar taxi lunch milk shopping").split()

KINDS = ("record", "memory", "document", "imprint", "organ")
FAIL = []


def check(name, ok, detail=""):
    print("%-62s %s  %s" % (name, "ok  " if ok else "FAIL", detail))
    if not ok:
        FAIL.append(name)


def py_base(query, item):
    """The base score the all-Python loop computes for one item."""
    query_tokens = [t for t in rc.content_tokens(query) if t not in rc._ASK]
    qset = set(query_tokens)
    query_norm = rc._norm(query)
    word_set = set(rc.tokens(item.text + " " + (item.key or "")))
    overlap = sum(rc.idf_probe[t] for t in qset if rc._hit(t, word_set))
    # idf_probe is filled by the caller below, from the same item pool the
    # kernel saw, so both sides price a token identically.
    coverage = overlap / rc.query_idf_probe
    phrase = 0.4 if query_norm and len(query_norm) > 3 \
        and query_norm in rc._norm(item.text) else 0.0
    key_hit = 0.3 if item.key and any(
        rc._hit(t, set(rc.tokens(item.key))) for t in qset) else 0.0
    relevant = (not qset) or bool(overlap or phrase or key_hit)
    return coverage + phrase + key_hit, relevant


def prepare(query, items):
    """The idf the Python loop would use, shared with py_base."""
    token_sets = [set(rc.tokens(it.text + " " + (it.key or ""))) for it in items]
    df = {}
    for word_set in token_sets:
        for word in set(word_set):
            df[word] = df.get(word, 0) + 1
    total = max(1, len(items))
    qset = {t for t in rc.content_tokens(query) if t not in rc._ASK}
    rc.idf_probe = {t: rc.math.log((total + 1.0) / (df.get(t, 0) + 1.0)) + 1.0
                    for t in qset}
    rc.query_idf_probe = sum(rc.idf_probe.values()) or 1.0


def corpus(rng, n):
    out = []
    for i in range(n):
        words = [rng.choice(WORDS) for _ in range(rng.randint(2, 8))]
        key = rng.choice(WORDS) if rng.random() < 0.6 else None
        out.append(rc.ContextItem(
            source_id="record:facts:%d" % i,
            kind=rng.choice(KINDS),
            text=" ".join(words),
            key=key,
            ts=(1700000000.0 + i * 7919) if rng.random() < 0.7 else None,
            stale=rng.random() < 0.15,
            meta={"always": True} if rng.random() < 0.05 else {}))
    return out


def main():
    if rc._rs_score() is None:
        print("SKIP reason_context_rs_test: librebar_core.so with "
              "rb_reason_score is not built (or REBAR_FASTPATH=0)")
        return 0
    rng = random.Random(20261218)
    queries = ["what is my wifi password", "how much did i spend on coffee",
               "who is my dentist", "meeting with ana on friday",
               "the total for coffee", "what is my landlord's phone",
               "solar provider", "insurance renewal date", ""]
    worst = 0.0
    mismatched = 0
    for trial in range(12):
        items = corpus(rng, rng.randint(0, 40))
        query = queries[trial % len(queries)]
        prepare(query, items)
        fast = rc._rust_base_scores(query, items)
        check("trial %d: the kernel ran on %d item(s)"
              % (trial, len(items)), fast is not None and len(fast) == len(items))
        if fast is None:
            continue
        for item, (score, relevant) in zip(items, fast):
            want_score, want_relevant = py_base(query, item)
            delta = abs(score - want_score)
            worst = max(worst, delta)
            if relevant != want_relevant or delta > 1e-9:
                mismatched += 1
    check("every item agrees on relevance and base score (worst |delta| "
          "%.3g)" % worst, mismatched == 0, "mismatched=%d" % mismatched)

    # End to end: the packed envelope must be identical either way.
    same = True
    for trial in range(6):
        items = corpus(rng, 120)
        query = queries[trial % len(queries)]
        fast_env = rc.select(query, items)
        saved = (rc._RS_SCORE, rc._RS_TRIED)
        rc._RS_SCORE, rc._RS_TRIED = None, True
        try:
            slow_env = rc.select(query, items)
        finally:
            rc._RS_SCORE, rc._RS_TRIED = saved
        same = same and (
            [i.source_id for i in fast_env.items]
            == [i.source_id for i in slow_env.items]
            and fast_env.dropped == slow_env.dropped
            and fast_env.superseded == slow_env.superseded)
    check("select() packs the same envelope with and without the kernel", same)

    print("reason_context_rs_test: %s (%d check(s) failed)"
          % ("OK" if not FAIL else "FAIL", len(FAIL)))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
