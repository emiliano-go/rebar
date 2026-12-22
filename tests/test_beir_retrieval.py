"""BEIR harness: metric arithmetic and the daemon client's wire contract.

The retrieval quality itself is measured end-to-end by
``tool_system/beir_retrieval_run.py`` against the BEIR corpora; these tests
pin the pieces that a benchmark number silently depends on: the graded
nDCG@10 definition, recall/MRR, span-to-document collapsing, the percentile
convention, and one JSON line per daemon request.
"""
import io
import json

import beir_retrieval_run as beir


def test_ndcg_perfect_and_miss():
    rel = {"a": 1, "b": 1}
    assert beir.ndcg(["a", "b"], rel, 10) == 1.0
    assert beir.ndcg(["x", "y"], rel, 10) == 0.0


def test_ndcg_uses_graded_relevance_and_cutoff():
    rel = {"a": 2, "b": 1}
    assert beir.ndcg(["a", "b"], rel, 10) == 1.0
    swapped = beir.ndcg(["b", "a"], rel, 10)
    assert 0.0 < swapped < 1.0
    # a relevant document beyond the cutoff does not count
    assert beir.ndcg(["x"] * 10 + ["a"], rel, 10) == 0.0


def test_recall_and_mrr():
    rel = {"a": 1, "b": 1, "c": 0}
    assert beir.recall(["a"], rel, 10) == 0.5
    assert beir.recall(["x", "b"], rel, 10) == 0.5
    assert beir.recall([], rel, 10) == 0.0
    assert beir.mrr(["x", "b"], rel, 10) == 0.5
    assert beir.mrr(["x"], rel, 10) == 0.0


def test_rank_hits_keeps_best_span_per_document():
    hits = [{"doc_id": "a", "score": 1.0}, {"doc_id": "b", "score": 2.0},
            {"doc_id": "a", "score": 3.0}, {"doc_id": "c", "score": 0.5}]
    assert beir.rank_hits(hits) == ["a", "b", "c"]


def test_percentiles_are_monotone():
    p = beir.percentiles([1.0, 2.0, 3.0, 4.0])
    assert p["p50"] <= p["p95"]
    assert p["mean"] == 2.5
    assert beir.percentiles([]) == {"p50": 0.0, "p95": 0.0, "mean": 0.0}


class _FakeProc:
    def __init__(self, replies):
        self.stdin = io.StringIO()
        self.stdout = io.StringIO(replies)
        self.terminated = False

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return 0

    def kill(self):
        pass


def test_daemon_search_decodes_one_reply_per_request():
    d = beir.Daemon("rebar-organ", "archive")
    d.proc = _FakeProc(json.dumps([{"doc_id": "d1", "score": 2.0}]) + "\n")
    hits, ms = d.search("query", 5)
    assert hits == [{"doc_id": "d1", "score": 2.0}]
    assert ms >= 0.0
    # one JSON line per request, carrying the no-excerpt flag
    assert json.loads(d.proc.stdin.getvalue()) == {
        "op": "search", "query": "query", "k": 5, "no_text": True}


def test_daemon_error_reply_raises_instead_of_looking_empty():
    d = beir.Daemon("rebar-organ", "archive")
    d.proc = _FakeProc(json.dumps({"error": "boom"}) + "\n")
    try:
        d.search("query", 5)
    except RuntimeError as exc:
        assert "boom" in str(exc)
    else:
        raise AssertionError("expected RuntimeError")


def test_daemon_close_releases_the_process():
    d = beir.Daemon("rebar-organ", "archive")
    d.proc = _FakeProc("")
    d.close()
    assert d.proc is None
