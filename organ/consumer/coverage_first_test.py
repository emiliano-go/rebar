#!/usr/bin/env python3
"""Gates for coverage-first evidence (coverage_first.py) and its trace.

The contract is about what survives, not about the answer: a permutation
never loses a turn, a package keeps one span per session, the answer's own
span stays first, the caps hold, and an unset switch reproduces the old
line exactly.  A fake package and plain turn dicts stand in for the organ.
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.dirname(HERE))

from organ.consumer import coverage_first as CF  # noqa: E402
from organ.consumer import coverage_trace as CT  # noqa: E402
from organ.consumer.span_hit import SpanHit  # noqa: E402

fails = 0


def gate(name, cond, detail=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:200]))
    if not cond:
        fails += 1


def env(**kw):
    saved = {k: os.environ.get(k) for k in kw}
    for k, v in kw.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    return saved


def restore(saved):
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def turn(session, n, rank):
    return {"file": session, "rank": rank, "text": "%s-%d" % (session, n),
            "session": session}


def span(name, text=None, hit=True):
    if not hit:
        return (text or ("text of " + name), name)
    return SpanHit("### %s (text)\n%s" % (name, text or ("text of " + name)),
                      name, {"doc_id": name, "version": 1, "start": 0,
                             "end": 5, "section": "s", "text": "x"})


saved = env(REBAR_COVERAGE_FIRST=None, REBAR_OBSERVE=None, REBAR_OBSERVE_DIR=None)
try:
    gate("unset defaults to all", CF.mode() == "all", CF.mode())
    gate("unset enables every part",
         all(CF.enabled(p) for p in ("order", "evidence", "merge")))
    os.environ["REBAR_COVERAGE_FIRST"] = "off"
    gate("off enables nothing",
         not CF.enabled("order") and not CF.enabled("evidence")
         and not CF.enabled("merge"))
    os.environ["REBAR_COVERAGE_FIRST"] = "all"
    gate("all enables every part",
         all(CF.enabled(p) for p in ("order", "evidence", "merge")))
    os.environ["REBAR_COVERAGE_FIRST"] = "order"
    gate("one part enables only itself",
         CF.enabled("order") and not CF.enabled("evidence"))
    os.environ["REBAR_COVERAGE_FIRST"] = "merge"
    gate("merge enables only itself",
         CF.enabled("merge") and not CF.enabled("order")
         and not CF.enabled("evidence"))
    os.environ["REBAR_COVERAGE_FIRST"] = "evidence"
    gate("evidence enables only itself",
         CF.enabled("evidence") and not CF.enabled("order")
         and not CF.enabled("merge"))
    os.environ["REBAR_COVERAGE_FIRST"] = "junk"
    gate("unknown value falls back to off", CF.mode() == "off")

    # order: a permutation that interleaves sessions, keeping each order
    turns = [turn("a", 0, 0), turn("a", 1, 1), turn("a", 2, 2),
             turn("b", 0, 3), turn("c", 0, 4)]
    ordered = CF.order_turns(turns)
    gate("order keeps every turn", len(ordered) == len(turns), len(ordered))
    gate("order keeps every identity",
         sorted(t["text"] for t in ordered) == sorted(t["text"] for t in turns))
    gate("order interleaves sessions",
         [t["text"] for t in ordered[:3]] == ["a-0", "b-0", "c-0"],
         [t["text"] for t in ordered])
    gate("order keeps within-session order",
         [t["text"] for t in ordered if t["file"] == "a"] == ["a-0", "a-1", "a-2"])
    gate("order of nothing is nothing", CF.order_turns([]) == [])
    nameless = CF.order_turns([{"rank": 0}, {"file": "a", "rank": 1},
                               {"rank": 2}])
    gate("order keeps nameless turns as their own groups",
         [t.get("file") for t in nameless] == [None, "a", None],
         [t.get("file") for t in nameless])
    # candidates: a session with many scored sentences cannot fill the window
    cands = [(9.0, "a0", {"file": "a"}), (8.0, "a1", {"file": "a"}),
             (7.0, "a2", {"file": "a"}), (6.0, "b0", {"file": "b"}),
             (5.0, "c0", {"file": "c"})]
    ordered_c = CF.order_candidates(cands)
    gate("candidates put every session's best first",
         [c[1] for c in ordered_c[:3]] == ["a0", "b0", "c0"],
         [c[1] for c in ordered_c])
    gate("candidates keep each session's score order",
         [c[1] for c in ordered_c if c[2]["file"] == "a"]
         == ["a0", "a1", "a2"])
    gate("candidates are a permutation", len(ordered_c) == len(cands))
    gate("candidates of nothing is nothing",
         CF.order_candidates([]) == [])

    # pack_evidence: primary first, one span per session, capped
    spans = [span("s000"), span("s001"), span("s002")]
    turns = [turn("s000", 0, 0), turn("s001", 0, 1), turn("s002", 0, 2)]
    packed = CF.pack_evidence(spans, turns, spans[0])
    gate("pack keeps the primary first", packed[0][1] == "s000", packed[0][1])
    gate("pack adds every retrieved session",
         [p[1] for p in packed] == ["s000", "s001", "s002"],
         [p[1] for p in packed])
    packed = CF.pack_evidence(spans, turns, spans[0], limit=2)
    gate("pack honours the session cap", len(packed) == 2, len(packed))
    packed = CF.pack_evidence(spans, turns, spans[0], max_bytes=1)
    gate("pack honours the byte cap", packed is spans[0], packed)
    one = CF.pack_evidence([spans[0]], [turns[0]], spans[0])
    gate("single-session answer is unchanged", one is spans[0], one)
    empty = CF.pack_evidence(spans, turns, ("", ""))
    gate("span-less answer gets the sessions",
         isinstance(empty, list) and len(empty) == 3, empty)
    # a multi-span primary is kept whole and its sessions are not repeated
    multi = CF.pack_evidence(spans, turns, [spans[0], spans[1]])
    gate("pack keeps a multi-span primary in order",
         [p[1] for p in multi[:2]] == ["s000", "s001"],
         [p[1] for p in multi])
    gate("pack does not repeat a primary session",
         [p[1] for p in multi] == ["s000", "s001", "s002"],
         [p[1] for p in multi])
    # turns ranked out of order are still emitted in rank order
    ranked = CF.pack_evidence(spans, [turn("s002", 0, 0), turn("s000", 0, 1),
                                      turn("s001", 0, 2)], spans[0])
    gate("pack orders added sessions by turn rank",
         [p[1] for p in ranked] == ["s000", "s002", "s001"],
         [p[1] for p in ranked])
    gate("pack ignores a turn whose session was not retrieved",
         CF.pack_evidence(spans, [turn("gone", 0, 0)], spans[0]) is spans[0])

    # pack_from_package: exact organ spans, no invented ones
    pkg = {"evidence": [
        {"doc_id": "d2", "version": 1, "start": 10, "end": 20,
         "section": "s2", "excerpt": "session two"},
        {"doc_id": "d0", "version": 1, "start": 0, "end": 5,
         "section": "s0", "excerpt": "session zero"}]}
    ctx = {"rust_filemap": {"d0": "s000", "d2": "s002"}}
    got = CF.pack_from_package(("answer text", "s000"), pkg, ctx)
    gate("package pack keeps the primary first", got[0][1] == "s000", got[0])
    gate("package pack skips the primary session",
         [g[1] for g in got] == ["s000", "s002"], [g[1] for g in got])
    gate("package pack carries the exact hit",
         isinstance(got[1], SpanHit)
         and got[1].hit.get("doc_id") == "d2", getattr(got[1], "hit", None))
    gate("package pack without a package is unchanged",
         CF.pack_from_package(("a", "b"), None, ctx) == ("a", "b"))
    gate("package pack with an empty package is unchanged",
         CF.pack_from_package(("a", "b"), {"evidence": []}, ctx) == ("a", "b"))
    gate("package pack honours the session cap",
         len(CF.pack_from_package(("answer text", "s000"), pkg, ctx,
                                  limit=1)) == 2)
    dup_pkg = {"evidence": [
        {"doc_id": "d2", "version": 1, "start": 10, "end": 20,
         "section": "s2", "excerpt": "first"},
        {"doc_id": "d2", "version": 1, "start": 30, "end": 40,
         "section": "s2", "excerpt": "second"}]}
    dated_ctx = {"rust_filemap": {"d2": "s002"},
                 "rust_doc_dates": {"d2": "2023-04-10"}}
    dated = CF.pack_from_package(("answer text", "s000"), dup_pkg, dated_ctx)
    gate("package pack keeps one span per session",
         len(dated) == 2 and dated[1][1] == "s002", [d[1] for d in dated])
    gate("package pack puts the session date in the header",
         "[session: 2023-04-10]" in dated[1][0], dated[1][0])

    # merge: history packages add sessions the last search no longer holds
    ctx = {"rust_filemap": {"d0": "s000", "d1": "s001"},
           "_pkg_history": [
               {"evidence": [{"doc_id": "d1", "version": 1, "start": 0,
                              "end": 4, "section": "s", "excerpt": "old"}]},
               {"evidence": [{"doc_id": "d0", "version": 1, "start": 0,
                              "end": 4, "section": "s", "excerpt": "new"}]}]}
    merged = CF.merge_spans([span("s000")], ctx, per_session=1)
    gate("merge adds an older package's session",
         [m[1] for m in merged] == ["s000", "s001"], [m[1] for m in merged])
    hist = [{"evidence": [{"doc_id": "d0", "version": 1, "start": i,
                           "end": i + 4, "section": "s", "excerpt": "e%d" % i}]}
            for i in range(5)]
    per = CF.merge_spans([], {"rust_filemap": {"d0": "s000"},
                              "_pkg_history": hist}, per_session=2)
    gate("merge caps spans per session", len(per) == 2, len(per))
    gate("merge of one package is a no-op",
         CF.merge_spans([span("s000")], {"_pkg_history": [
             {"evidence": []}]})[0][1] == "s000")
    many = {"rust_filemap": {"d%d" % i: "s%03d" % i for i in range(5)},
            "_pkg_history": [
                {"evidence": [{"doc_id": "d%d" % i, "version": 1,
                               "start": 0, "end": 4, "section": "s",
                               "excerpt": "e%d" % i}]}
                for i in range(5)]}
    gate("merge honours the session cap",
         [m[1] for m in CF.merge_spans([], many, max_sessions=2)]
         == ["s004", "s003"],
         [m[1] for m in CF.merge_spans([], many, max_sessions=2)])
    twice = {"rust_filemap": {"d0": "s000"},
             "_pkg_history": [
                 {"evidence": [{"doc_id": "d0", "version": 1, "start": 0,
                                "end": 4, "section": "s", "excerpt": "e"}]},
                 {"evidence": [{"doc_id": "d0", "version": 1, "start": 0,
                                "end": 4, "section": "s", "excerpt": "e"}]}]}
    gate("merge does not duplicate the same span",
         len(CF.merge_spans([], twice)) == 1,
         len(CF.merge_spans([], twice)))
    rctx = {"_pkg_history": []}
    for i in range(CF.MAX_HISTORY + 4):
        CF.remember_package(rctx, {"evidence": [{"doc_id": "d%d" % i}]})
    gate("remember_package bounds the history",
         len(rctx["_pkg_history"]) == CF.MAX_HISTORY,
         len(rctx["_pkg_history"]))
    gate("remember_package keeps the newest packages",
         rctx["_pkg_history"][-1]["evidence"][0]["doc_id"]
         == "d%d" % (CF.MAX_HISTORY + 3))
    bad = {}
    CF.remember_package(bad, "not a package")
    CF.remember_package(None, {"evidence": []})
    gate("remember_package ignores malformed input", bad == {} and
         "bad" not in bad)

    # coverage trace: unset is silent, set is JSONL
    CT.trace("package", q="x", docs=["s000"])
    gate("trace unset writes nothing", not os.path.exists("trace.jsonl"))
    out = tempfile.mkdtemp(prefix="cov_")
    path = os.path.join(out, "coverage.jsonl")
    os.environ["REBAR_OBSERVE"], os.environ["REBAR_OBSERVE_DIR"] = "info,consumer=trace", out
    CT.trace("package", q="x", docs=["s000", "s001"], kept=2)
    CT.trace("episodic", q="x", span_doc="s000")
    with open(path, encoding="utf-8") as fh:
        lines = [json.loads(x) for x in fh if x.strip()]
    gate("trace writes one line per stage",
         [x["stage"] for x in lines] == ["package", "episodic"], lines)
    gate("trace keeps fields", lines[0]["docs"] == ["s000", "s001"], lines[0])
    gate("docs_of reads package evidence",
         CT.docs_of({"evidence": [{"doc_id": "b"}, {"doc_id": "a"},
                                  {"doc_id": "a"}]}) == ["a", "b"])
    gate("span_doc reads a tuple", CT.span_doc(("t", "f")) == "f")
    gate("span_doc reads a list",
         CT.span_doc([("t", "f1"), ("u", "f2")]) == ["f1", "f2"])
    gate("span_doc of no span", CT.span_doc(None) is None)
    gate("turn_docs dedupes",
         CT.turn_docs([{"file": "b"}, {"file": "a"}, {"session": "a"}])
         == ["a", "b"])
finally:
    restore(saved)

print("%d gate(s) failed" % fails)
sys.exit(1 if fails else 0)
