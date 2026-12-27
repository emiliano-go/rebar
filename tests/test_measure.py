"""Tests for scripts/measure: except census, runtime tracer, RSS, capped memory, taxonomy."""

from __future__ import annotations

import importlib.util
import json
import os
import socket
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MEASURE = REPO / "scripts" / "measure"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, MEASURE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


census = _load("except_census")
runtime = _load("runtime_excepts")
rss = _load("rss")
capped = _load("capped_memory_score")
taxonomy = _load("failure_taxonomy")


def _write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


# -- except census -----------------------------------------------------------

CENSUS_MODULE = """\
def silent():
    try:
        x = 1
    except Exception:
        pass


def logged():
    try:
        x = 1
    except BaseException as exc:
        print(exc)


def narrow():
    try:
        x = 1
    except ValueError:
        pass


def bare():
    try:
        x = 1
    except:
        return None


def tupled():
    try:
        x = 1
    except (KeyError, Exception):
        x = None
"""


@pytest.fixture()
def tree(tmp_path: Path) -> Path:
    _write(tmp_path, "organ/a.py", CENSUS_MODULE)
    _write(tmp_path, "core_py/b_test.py", CENSUS_MODULE)  # excluded: test file
    _write(tmp_path, "tool_system/fixtures/bad.py", "def (:\n")  # excluded: fixture
    _write(tmp_path, "docs/c.py", CENSUS_MODULE)  # excluded: not in scope
    # Every function in an api_*.py file is a root; the others are reached by name.
    _write(tmp_path, "tool_system/api_http.py", """\
        def handle():
            return helper()
        """)
    _write(tmp_path, "organ/helper_mod.py", """\
        def helper():
            try:
                return 1
            except Exception:
                pass
        """)
    _write(tmp_path, "organ/unused_mod.py", """\
        def unused():
            try:
                return 2
            except Exception:
                pass
        """)
    return tmp_path


def test_census_finds_broad_handlers_and_flags_silent(tree: Path):
    sites = census.collect_sites(tree)
    by_key = {(s.path, s.enclosing): s for s in sites}
    assert len([s for s in sites if s.path == "organ/a.py"]) == 4
    assert all(not s.path.startswith(("docs", "core_py/b_test")) for s in sites)
    assert by_key[("organ/a.py", "silent")].silent is True
    assert by_key[("organ/a.py", "logged")].silent is False
    assert by_key[("organ/a.py", "bare")].silent is True  # `return None` makes no call
    assert by_key[("organ/a.py", "bare")].broad_kind == "bare"
    assert by_key[("organ/a.py", "tupled")].broad_kind == "Exception"
    assert "narrow" not in {s.enclosing for s in sites}


def test_census_line_is_the_except_keyword(tree: Path):
    sites = census.collect_sites(tree)
    site = next(s for s in sites if s.enclosing == "silent")
    lines = (tree / site.path).read_text(encoding="utf-8").splitlines()
    assert lines[site.line - 1].strip().startswith("except Exception")


def test_census_api_reachability_bounds(tree: Path):
    sites = census.collect_sites(tree)
    helper = [s for s in sites if s.path == "organ/helper_mod.py"]
    unused = [s for s in sites if s.path == "organ/unused_mod.py"]
    # helper is called by the api_* root `handle`, so it is on the path in both bounds.
    assert helper and helper[0].on_api_path and helper[0].api_path_upper
    # unused is never called from an api_* root, so it is off the path in both bounds.
    assert unused and not unused[0].on_api_path and not unused[0].api_path_upper


def test_census_fanout_pruning_is_lower_bound(tree: Path):
    # Six definitions named `helper` exceed FANOUT_LIMIT, so the pruned bound skips them.
    for i in range(5):
        _write(tree, "organ/many%d.py" % i, "def helper():\n    return 0\n")
    indexes = {}
    for path in census.scope_files(tree):
        idx = census._parse(tree, path)
        indexes[path.relative_to(tree).as_posix()] = idx
    pruned = census.api_reachable(indexes, census.FANOUT_LIMIT)
    upper = census.api_reachable(indexes, None)
    assert ("organ/helper_mod.py", "helper") not in pruned
    assert ("organ/helper_mod.py", "helper") in upper


def test_census_summary_and_unparsed(tree: Path):
    unparsed: list[str] = []
    sites = census.collect_sites(tree, unparsed)
    summary = census.summarize(sites)
    assert summary["broad_total"] == len(sites)
    assert summary["silent_total"] == sum(s.silent for s in sites)
    assert unparsed == []


def test_census_on_real_repo_points_at_except_lines():
    sites = census.collect_sites(REPO)
    assert sites, "expected broad excepts in the repo"
    for site in sites[:50]:
        text = (REPO / site.path).read_text(encoding="utf-8").splitlines()
        assert text[site.line - 1].lstrip().startswith("except"), site


# -- runtime tracer ------------------------------------------------------------

RUNTIME_MODULE = """\
def fires():
    try:
        raise ValueError("boom")
    except Exception:
        return "caught"


def idle():
    try:
        return "fine"
    except Exception:
        return "never"
"""


def test_runtime_tracer_counts_only_handlers_that_run(tmp_path: Path):
    path = _write(tmp_path, "organ/rt.py", RUNTIME_MODULE)
    sites = census.collect_sites(tmp_path)
    tracer = runtime.Tracer(sites, root=tmp_path)
    tracer.install()
    try:
        ns = {}
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ns)
        assert ns["fires"]() == "caught"
        assert ns["idle"]() == "fine"
    finally:
        tracer.remove()
    assert dict(tracer.counts) == {("organ/rt.py", 4): 1}
    assert dict(tracer.exc_types[("organ/rt.py", 4)]) == {"ValueError": 1}


def test_runtime_report_lists_fired_sites(tmp_path: Path):
    _write(tmp_path, "organ/rt.py", RUNTIME_MODULE)
    sites = census.collect_sites(tmp_path)
    tracer = runtime.Tracer(sites, root=tmp_path)
    tracer.counts[("organ/rt.py", 4)] = 2
    tracer.exc_types[("organ/rt.py", 4)] = runtime.Counter({"ValueError": 2})
    report = runtime.build_report(census, sites, tracer, ["x.py"], 0)
    assert report["sites_fired"] == 1
    assert report["fired"][0]["count"] == 2
    assert report["fired"][0]["silent"] is True


def test_runtime_parse_args_requires_separator():
    with pytest.raises(SystemExit):
        runtime.parse_args(["--report", "x.json"])


# -- RSS -----------------------------------------------------------------------

def test_weight_bytes_counts_only_weight_files(tmp_path: Path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "model.safetensors").write_bytes(b"x" * 100)
    (tmp_path / "sub" / "pytorch.bin").write_bytes(b"x" * 50)
    (tmp_path / "config.json").write_bytes(b"x" * 999)
    result = rss.weight_bytes(tmp_path)
    assert result["bytes"] == 150
    assert {f["file"] for f in result["files"]} == {"model.safetensors", "sub/pytorch.bin"}


def test_sample_sees_current_process():
    rss_total, hwm, count = rss.sample(os.getpid())
    assert rss_total > 0 and hwm > 0 and count >= 1


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


SERVER = """\
import http.server, json, sys
class H(http.server.BaseHTTPRequestHandler):
    def _send(self):
        body = json.dumps({"ok": True}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    do_GET = _send
    do_POST = _send
    def log_message(self, *a):
        pass
http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
"""


def test_rss_end_to_end_with_stdlib_server(tmp_path: Path):
    port = _free_port()
    server = tmp_path / "server.py"
    server.write_text(SERVER, encoding="utf-8")
    reqs = tmp_path / "reqs.jsonl"
    reqs.write_text('{"path": "/a", "body": {"q": 1}}\n{"path": "/b"}\n', encoding="utf-8")
    weights = tmp_path / "m"
    weights.mkdir()
    (weights / "w.safetensors").write_bytes(b"x" * 64)
    report = tmp_path / "rss.json"
    args = rss.parse_args([
        "--cmd", "%s %s %d" % (sys.executable, server, port),
        "--ready-url", "http://127.0.0.1:%d/health" % port,
        "--request-file", str(reqs), "--repeat", "2", "--settle", "0.1",
        "--ready-timeout", "30", "--model", "tiny=%s" % weights,
        "--report", str(report),
    ])
    result = rss.measure(args)
    report.write_text(json.dumps(result), encoding="utf-8")
    assert result["requests"] == 4
    assert result["http_2xx"] == 4
    assert result["peak_rss_bytes"] > 0
    assert result["models"][0]["bytes"] == 64
    assert result["weight_bytes_total"] == 64
    assert report.exists()


def test_rss_rejects_bad_model_spec(tmp_path: Path):
    reqs = tmp_path / "r.jsonl"
    reqs.write_text('{"path": "/a"}\n', encoding="utf-8")
    args = rss.parse_args(["--cmd", "true", "--ready-url", "http://127.0.0.1:1/",
                           "--request-file", str(reqs), "--ready-timeout", "1",
                           "--model", "nodir"])
    with pytest.raises(SystemExit):
        rss.measure(args)


# -- capped memory score -------------------------------------------------------

def _mem_row(i: int, valid: bool, answer, **extra) -> dict:
    row = {"id": "mem_%d" % i, "valid": valid, "error_type": "" if valid else "memory:no_answer",
           "answer": answer, "scenario": "customer", "question": "q"}
    row.update(extra)
    return row


def test_capped_score_boundary_and_official(tmp_path: Path):
    rows = [
        _mem_row(1, True, "a" * 200),   # counted: exactly at cap
        _mem_row(2, True, "a" * 201),   # valid, over cap: not counted
        _mem_row(3, False, "short"),    # invalid
        _mem_row(4, True, None),        # missing answer
        _mem_row(5, True, ""),          # empty answer: counted (0 chars)
    ]
    payload = {"rows": {"memory_kv": rows, "web_search_base": [_mem_row(9, True, "x")]}}
    path = tmp_path / "v4.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    groups = capped.category_rows(json.loads(path.read_text()), None)
    assert list(groups) == ["memory_kv"]
    s = capped.score(groups["memory_kv"], 200)
    assert s["total"] == 5
    assert s["official_correct"] == 4
    assert s["capped_correct"] == 2
    assert s["valid_over_cap"] == 1
    assert s["missing_answer"] == 1


def test_capped_score_slice_payload_and_missing_category(tmp_path: Path):
    payload = {"category": "memory_vector", "rows": [_mem_row(1, True, "ok")]}
    groups = capped.category_rows(payload, None)
    assert list(groups) == ["memory_vector"]
    with pytest.raises(SystemExit):
        capped.category_rows(payload, ["memory_kv"])


def test_capped_newest_json_and_missing_dir(tmp_path: Path):
    import os

    older = tmp_path / "old.json"
    newer = tmp_path / "sub" / "new.json"
    newer.parent.mkdir()
    older.write_text("{}")
    newer.write_text("{}")
    os.utime(older, (1_000_000, 1_000_000))
    assert capped.newest_json(tmp_path) == newer
    with pytest.raises(SystemExit):
        capped.newest_json(tmp_path / "absent")


# -- failure taxonomy ----------------------------------------------------------

def test_taxonomy_buckets_each_error_type():
    rows = [
        {"id": 1, "_category": "simple", "valid": False,
         "error_type": "parallel_function_checker_no_order:wrong_count"},
        {"id": 2, "_category": "simple", "valid": False,
         "error_type": "simple_function_checker:wrong_func_name"},
        {"id": 3, "_category": "simple", "valid": False, "error_type": "value_error:string"},
        {"id": 4, "_category": "simple", "valid": False, "error_type": "irrelevance:called"},
        {"id": 5, "_category": "parallel", "valid": False,
         "error_type": "parallel_function_checker_no_order:cannot_find_match"},
        {"id": 6, "_category": "live", "valid": False, "error_type": "relevance:no_call"},
        {"id": 7, "_category": "memory_kv", "valid": False, "error_type": "memory:no_answer",
         "answer": "A", "evidence": {"doc": "d"}},
        {"id": 8, "_category": "memory_kv", "valid": False, "error_type": "memory:no_answer",
         "answer": "", "evidence": None},
        {"id": 9, "_category": "web", "valid": False, "error_type": "web:wrong_answer",
         "answer": "x", "query": "q"},
        {"id": 10, "_category": "live", "valid": False, "error_type": "adapter_error:KeyError"},
        {"id": 11, "_category": "live", "valid": False, "error_type": "new_thing:odd"},
        {"id": 12, "_category": "live", "valid": True, "error_type": ""},
        {"id": 13, "_category": "live", "valid": False,
         "error_type": "simple:missing_required"},
    ]
    result = taxonomy.taxonomy(rows)
    b = result["buckets"]
    assert b["wrong_call_count"] == 2
    assert b["wrong_tool"] == 1
    assert b["argument_binding"] == 2
    assert b["unmatched_ambiguous"] == 1
    assert b["empty_turn"] == 1
    assert b["reading"] == 1
    assert b["retrieval_or_reading"] == 2
    assert b["adapter_error"] == 1
    assert b["unclassified"] == 1
    assert result["failed"] == 12
    notes = " ".join(result["cannot_tell_apart"])
    assert "cannot_find_match" in notes
    assert "copy" in notes
    assert "state" not in b


def test_taxonomy_state_bucket_and_no_false_split():
    rows = [{"id": 1, "_category": "multi_turn_base", "valid": False,
             "error_type": "multi_turn:state_mismatch"}]
    result = taxonomy.taxonomy(rows)
    assert result["buckets"] == {"state": 1}
    assert any("state" in n for n in result["cannot_tell_apart"])


def test_taxonomy_load_rows_both_shapes():
    full = {"rows": {"a": [{"id": 1, "valid": True}]}}
    slice_ = {"category": "b", "rows": [{"id": 2, "valid": True}]}
    assert taxonomy.load_rows(full)[0]["_category"] == "a"
    assert taxonomy.load_rows(slice_)[0]["_category"] == "b"
    with pytest.raises(SystemExit):
        taxonomy.load_rows({"no": "rows"})
