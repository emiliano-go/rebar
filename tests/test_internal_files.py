"""Tests for organ.internal.files (F1) and organ.internal.code_structure (F2).

Every test builds its own tree under pytest's tmp_path. Nothing outside tmp_path is read.
Symlinks and FIFOs are created inside the tree to exercise the root confinement.
"""

import hashlib
import os

import pytest

from organ.graph.contracts import PlanDelta, TaskNode
from organ.graph.errors import GraphError
from organ.graph.executor import Catalogue, Executor, Operation
from organ.graph.store import EvidenceStore
from organ.internal.code_structure import PARAMETERS as F2_PARAMETERS
from organ.internal.code_structure import code_structure_operations
from organ.internal.files import (MAX_LIST_ENTRIES, MAX_QUERY_CHARS, MAX_READ_BYTES,
                                  file_operations)

PY_SOURCE = '''import os
from collections import OrderedDict as OD
from . import sibling
from ..pkg import thing as other

CONST: int = 3
NAME = "x"


class Outer:
    attr = 1

    def method(self):
        def nested():
            return 1
        return nested

    async def amethod(self):
        pass


def top(a, b=2):
    import json
    return json.dumps(a)


async def atop():
    pass
'''


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "root"
    (root / "sub").mkdir(parents=True)
    outside = tmp_path / "outside"
    (outside / "dir").mkdir(parents=True)
    (outside / "secret.txt").write_text("SECRET")
    (outside / "dir" / "x.txt").write_text("nope")
    (root / "a.txt").write_bytes("hello world\nsecond héllo line\n".encode())
    (root / "u.txt").write_bytes("aaaé".encode())  # the last character is 2 bytes
    (root / "sub" / "b.py").write_text(PY_SOURCE)
    (root / "bin.dat").write_bytes(b"\x00\x01\x02")
    (root / "big.txt").write_bytes(b"x" * 100)
    (root / "bad.txt").write_bytes(b"\xff\xfeabc\n")
    (root / "ism.txt").write_bytes("İstanbul\n".encode())
    os.symlink(root / "sub" / "b.py", root / "link_inside.py")
    os.symlink(outside / "secret.txt", root / "escape.txt")
    os.symlink(outside / "dir", root / "outdir")
    os.symlink("loop", root / "loop")
    os.mkfifo(root / "pipe")
    return root


def ops(root, **kwargs):
    return {op.name: op for op in file_operations(root, **kwargs)}


def call(root, name, args, **kwargs):
    return ops(root, **kwargs)[name].invoke(args)


def refused(result, status, reason):
    assert (result.status, result.reason) == (status, reason)
    assert result.value is None
    assert result.evidence == ()


def done(result):
    assert result.status == "done", (result.status, result.reason)
    return result.value


# --- construction and metadata --------------------------------------------------------------

def test_operations_are_read_only_and_named(tree):
    listed = file_operations(tree)
    assert [op.name for op in listed] == ["F1_list", "F1_read", "F1_search"]
    assert all(isinstance(op, Operation) and op.access == "read" for op in listed)
    assert all(op.producer == "organ.internal.files" for op in listed)


@pytest.mark.parametrize("bad", ["", "/no/such/dir/anywhere-xyz"])
def test_declared_root_must_exist_and_be_a_directory(bad):
    with pytest.raises(GraphError) as info:
        file_operations(bad)
    assert info.value.reason == "invalid_root"


def test_root_that_is_a_file_is_refused(tree):
    with pytest.raises(GraphError) as info:
        file_operations(tree / "a.txt")
    assert info.value.reason == "invalid_root"


def test_root_argument_of_wrong_type_is_refused():
    with pytest.raises(GraphError) as info:
        file_operations(None)
    assert info.value.reason == "invalid_root"


def test_max_file_bytes_must_be_a_positive_integer(tree):
    for bad in (0, -1, True, 1.5):
        with pytest.raises(GraphError) as info:
            file_operations(tree, max_file_bytes=bad)
        assert info.value.reason == "invalid_limit"


# --- list -----------------------------------------------------------------------------------

def test_list_reports_files_dirs_and_refuses_escaping_entries(tree):
    value = done(call(tree, "F1_list", {}))
    entries = {e["path"]: e for e in value["entries"]}
    assert entries["a.txt"]["type"] == "file"
    assert entries["a.txt"]["size"] == len("hello world\nsecond héllo line\n".encode())
    assert entries["sub"]["type"] == "dir"
    assert entries["link_inside.py"]["type"] == "symlink"
    assert "escape.txt" not in entries and "outdir" not in entries
    refused_map = {r["path"]: r["reason"] for r in value["refused"]}
    assert refused_map["escape.txt"] == "symlink_outside_root"
    assert refused_map["outdir"] == "symlink_outside_root"
    assert refused_map["pipe"] == "other"
    assert value["truncated"] is False


def test_list_is_sorted_and_recursive_without_following_directory_links(tree):
    value = done(call(tree, "F1_list", {"recursive": True}))
    paths = [e["path"] for e in value["entries"]]
    assert paths.index("sub") < paths.index("sub/b.py")
    assert "sub/b.py" in paths
    assert not any(p.startswith("outdir/") for p in paths)


def test_list_truncates_and_says_so(tree):
    value = done(call(tree, "F1_list", {"max_entries": 2}))
    assert len(value["entries"]) == 2 and value["truncated"] is True


@pytest.mark.parametrize("limit", [0, MAX_LIST_ENTRIES + 1])
def test_list_limit_out_of_range_refuses(tree, limit):
    refused(call(tree, "F1_list", {"max_entries": limit}), "failed", "invalid_max_entries")


def test_list_of_a_single_file_returns_that_file(tree):
    value = done(call(tree, "F1_list", {"path": "a.txt"}))
    assert [e["path"] for e in value["entries"]] == ["a.txt"]


def test_list_missing_path_is_missing(tree):
    refused(call(tree, "F1_list", {"path": "nope"}), "missing", "not_found")


# --- read -----------------------------------------------------------------------------------

def test_read_whole_file_carries_hash_offsets_and_flags(tree):
    data = (tree / "a.txt").read_bytes()
    result = call(tree, "F1_read", {"path": "a.txt"})
    value = done(result)
    assert value["text"] == data.decode()
    assert value["sha256"] == sha(data)
    assert (value["offset"], value["end_offset"], value["size"]) == (0, len(data), len(data))
    assert value["truncated"] is False
    ((kind, text, source),) = result.evidence
    assert kind == "text" and text == value["text"]
    assert source == {"path": "a.txt", "sha256": sha(data), "offset": 0,
                      "end_offset": len(data)}


def test_read_window_splits_multibyte_characters_without_corrupting_text(tree):
    # u.txt is b"aaa\xc3\xa9" (5 bytes). The first window ends inside the 2-byte character.
    first = done(call(tree, "F1_read", {"path": "u.txt", "offset": 0, "length": 4}))
    assert first["text"] == "aaa" and first["end_offset"] == 3 and first["truncated"] is True
    second = done(call(tree, "F1_read", {"path": "u.txt", "offset": 3, "length": 4}))
    assert second["text"] == "é" and second["end_offset"] == 5
    assert second["truncated"] is False
    assert first["text"] + second["text"] == "aaaé"


def test_read_offset_inside_a_character_refuses(tree):
    refused(call(tree, "F1_read", {"path": "u.txt", "offset": 4}), "failed", "invalid_utf8")


def test_read_offset_bounds(tree):
    refused(call(tree, "F1_read", {"path": "u.txt", "offset": 6}), "failed", "invalid_offset")
    refused(call(tree, "F1_read", {"path": "u.txt", "offset": -1}), "failed",
            "invalid_offset")
    at_end = done(call(tree, "F1_read", {"path": "u.txt", "offset": 5}))
    assert at_end["text"] == "" and at_end["truncated"] is False


@pytest.mark.parametrize("length", [0, 3, MAX_READ_BYTES + 1])
def test_read_length_out_of_range_refuses(tree, length):
    refused(call(tree, "F1_read", {"path": "a.txt", "length": length}), "failed",
            "invalid_length")


def test_read_truncates_long_files_and_reports_the_next_offset(tree):
    value = done(call(tree, "F1_read", {"path": "a.txt", "length": 4}))
    assert value["end_offset"] == 4 and value["truncated"] is True
    assert value["text"] == "hell"


@pytest.mark.parametrize("path", [
    "../outside/secret.txt",
    "sub/../../outside/secret.txt",
    "./../outside/secret.txt",
    "sub/..",
    "a.txt/../../outside/secret.txt",
])
def test_read_refuses_traversal(tree, path):
    result = call(tree, "F1_read", {"path": path})
    assert (result.status, result.reason) == ("blocked", "path_traversal")
    assert "SECRET" not in repr(result)


def test_read_refuses_absolute_paths(tree, tmp_path):
    result = call(tree, "F1_read", {"path": str(tmp_path / "outside" / "secret.txt")})
    refused(result, "blocked", "absolute_path")
    refused(call(tree, "F1_read", {"path": "/etc/passwd"}), "blocked", "absolute_path")


def test_read_refuses_empty_and_nul_paths(tree):
    refused(call(tree, "F1_read", {"path": ""}), "failed", "invalid_path")
    refused(call(tree, "F1_read", {"path": "a.txt\x00.png"}), "failed", "invalid_path")


def test_read_refuses_symlinks_that_leave_the_root(tree):
    refused(call(tree, "F1_read", {"path": "escape.txt"}), "blocked", "symlink_outside_root")
    result = call(tree, "F1_read", {"path": "outdir/x.txt"})
    refused(result, "blocked", "symlink_outside_root")
    assert "nope" not in repr(result)


def test_read_follows_symlinks_that_stay_inside_the_root(tree):
    value = done(call(tree, "F1_read", {"path": "link_inside.py"}))
    assert value["text"] == PY_SOURCE


def test_read_refuses_self_referencing_symlink(tree):
    refused(call(tree, "F1_read", {"path": "loop"}), "blocked", "symlink_loop")


def test_read_refuses_binary_files(tree):
    refused(call(tree, "F1_read", {"path": "bin.dat"}), "failed", "binary_file")


def test_read_refuses_invalid_utf8(tree):
    refused(call(tree, "F1_read", {"path": "bad.txt"}), "failed", "invalid_utf8")


def test_read_refuses_oversized_files(tree):
    refused(call(tree, "F1_read", {"path": "big.txt"}, max_file_bytes=50), "failed",
            "file_too_large")
    assert done(call(tree, "F1_read", {"path": "big.txt"}, max_file_bytes=100))["size"] == 100


def test_read_refuses_directories_and_fifos_without_blocking(tree):
    refused(call(tree, "F1_read", {"path": "sub"}), "failed", "not_regular_file")
    refused(call(tree, "F1_read", {"path": "pipe"}), "failed", "not_regular_file")


def test_read_missing_paths(tree):
    refused(call(tree, "F1_read", {"path": "nope.txt"}), "missing", "not_found")
    refused(call(tree, "F1_read", {"path": "a.txt/child"}), "missing", "not_found")


def test_read_schema_violations_are_typed(tree):
    assert call(tree, "F1_read", {}).reason == "missing_required"
    assert call(tree, "F1_read", {"path": "a.txt", "offset": "3"}).reason == "wrong_type"
    assert call(tree, "F1_read", {"path": "a.txt", "extra": 1}).reason == "unknown_property"
    assert call(tree, "F1_read", {"path": 7}).reason == "wrong_type"


# --- search ---------------------------------------------------------------------------------

def test_search_reports_byte_offsets_line_numbers_and_hashes(tree):
    data = (tree / "a.txt").read_bytes()
    value = done(call(tree, "F1_search", {"query": "héllo"}))
    assert [m["path"] for m in value["matches"]] == ["a.txt"]
    match = value["matches"][0]
    assert match["line"] == 2
    assert match["byte_offset"] == data.find("héllo".encode("utf-8"))
    assert data[match["byte_offset"]:].startswith("héllo".encode("utf-8"))
    assert match["sha256"] == sha(data)
    assert match["snippet"] == "second héllo line"


def test_search_skips_and_reports_unreadable_files(tree):
    # A query that matches nothing, so every file is visited and the match cap never ends
    # the walk early.
    value = done(call(tree, "F1_search", {"query": "zzz-no-match"}))
    skipped = {s["path"]: s["reason"] for s in value["skipped"]}
    assert skipped["bin.dat"] == "binary_file"
    assert skipped["bad.txt"] == "invalid_utf8"
    assert skipped["escape.txt"] == "symlink_outside_root"
    assert skipped["outdir"] == "symlink_outside_root"
    assert skipped["link_inside.py"] == "symlink"
    assert skipped["pipe"] == "other"
    assert skipped["loop"] == "symlink"
    assert "SECRET" not in repr(value)


def test_search_case_insensitive_matches_ascii_case(tree):
    value = done(call(tree, "F1_search", {"query": "HELLO", "case_sensitive": False,
                                         "path": "a.txt"}))
    assert [(m["line"], m["byte_offset"]) for m in value["matches"]] == [(1, 0)]


def test_search_is_case_sensitive_by_default(tree):
    value = done(call(tree, "F1_search", {"query": "HELLO", "path": "a.txt"}))
    assert value["matches"] == []


def test_search_treats_query_as_literal_text(tree):
    value = done(call(tree, "F1_search", {"query": "l.*o", "path": "a.txt"}))
    assert value["matches"] == []


def test_search_refuses_queries_with_line_breaks_or_bad_length(tree):
    refused(call(tree, "F1_search", {"query": "a\nb"}), "failed", "invalid_query")
    refused(call(tree, "F1_search", {"query": "a\rb"}), "failed", "invalid_query")
    refused(call(tree, "F1_search", {"query": ""}), "failed", "invalid_query")
    refused(call(tree, "F1_search", {"query": "x" * (MAX_QUERY_CHARS + 1)}), "failed",
            "invalid_query")


def test_search_max_matches_truncates_and_flags(tree):
    value = done(call(tree, "F1_search", {"query": "l", "path": "a.txt", "max_matches": 2}))
    assert len(value["matches"]) == 2 and value["truncated"] is True


def test_search_truncation_is_flagged_when_the_cap_is_hit_before_more_files(tree):
    # "hello" occurs once, in a.txt. The cap is reached there, and later files were not
    # scanned, so the result must say it is truncated.
    value = done(call(tree, "F1_search", {"query": "hello", "max_matches": 1}))
    assert [m["path"] for m in value["matches"]] == ["a.txt"]
    assert value["truncated"] is True


def test_search_zero_matches_is_not_truncated(tree):
    value = done(call(tree, "F1_search", {"query": "absent-token", "path": "a.txt"}))
    assert value["matches"] == [] and value["truncated"] is False


@pytest.mark.parametrize("limit", [0, 10_000])
def test_search_limit_out_of_range_refuses(tree, limit):
    refused(call(tree, "F1_search", {"query": "a", "max_matches": limit}), "failed",
            "invalid_max_matches")


def test_search_skips_when_case_folding_changes_length(tree):
    value = done(call(tree, "F1_search", {"query": "i", "case_sensitive": False,
                                         "path": "ism.txt"}))
    assert value["matches"] == []
    assert value["skipped"] == [{"path": "ism.txt", "reason": "case_fold_changes_length"}]


def test_search_scope_must_stay_inside_the_root(tree):
    result = call(tree, "F1_search", {"query": "x", "path": "../outside"})
    refused(result, "blocked", "path_traversal")
    refused(call(tree, "F1_search", {"query": "x", "path": "missing-dir"}), "missing",
            "not_found")


def test_search_limits_scope_to_a_subdirectory(tree):
    value = done(call(tree, "F1_search", {"query": "def", "path": "sub"}))
    assert {m["path"] for m in value["matches"]} == {"sub/b.py"}
    assert len(value["matches"]) == 5  # method, nested, amethod, top, atop


def test_search_on_a_single_file_scope(tree):
    value = done(call(tree, "F1_search", {"query": "hello", "path": "a.txt"}))
    assert value["files_scanned"] == 1 and len(value["matches"]) == 1


# --- code structure (F2) --------------------------------------------------------------------

@pytest.fixture
def code_root(tree, tmp_path):
    root = tree
    (root / "sub" / "bad.py").write_bytes(b"x = 1\x00\n")
    (root / "sub" / "broken.py").write_text("def (:\n")
    (root / "sub" / "notes.txt").write_text("import nothing\n")
    (tmp_path / "outside" / "secret.py").write_text("import leaked\n")
    os.symlink(tmp_path / "outside" / "secret.py", root / "outlink.py")
    return root


def f2(root, args, **kwargs):
    (op,) = code_structure_operations(root, **kwargs)
    return op.invoke(args)


def symbols_of(record):
    return {(s["name"], s["kind"]) for s in record["symbols"]}


def test_f2_operation_metadata(tree):
    (op,) = code_structure_operations(tree)
    assert (op.name, op.access, op.producer) == (
        "F2_code_structure", "read", "organ.internal.code_structure")
    assert F2_PARAMETERS["required"] == ["path"]


def test_f2_symbols_are_module_and_class_level_only(tree):
    result = f2(tree, {"path": "sub/b.py"})
    record = done(result)["files"][0]
    assert symbols_of(record) == {
        ("CONST", "variable"), ("NAME", "variable"), ("Outer", "class"),
        ("Outer.attr", "variable"), ("Outer.method", "function"),
        ("Outer.amethod", "async_function"), ("top", "function"), ("atop", "async_function"),
    }
    assert "nested" not in {s["name"] for s in record["symbols"]}
    outer = next(s for s in record["symbols"] if s["name"] == "Outer")
    assert (outer["line"], outer["end_line"]) == (10, 19)


def test_f2_imports_include_relative_aliases_and_nested_imports(tree):
    record = done(f2(tree, {"path": "sub/b.py"}))["files"][0]
    imports = [(i["module"], i["name"], i["alias"], i["level"]) for i in record["imports"]]
    assert ("os", "", "", 0) in imports
    assert ("collections", "OrderedDict", "OD", 0) in imports
    assert ("", "sibling", "", 1) in imports
    assert ("pkg", "thing", "other", 2) in imports
    assert ("json", "", "", 0) in imports
    lines = [i["line"] for i in record["imports"]]
    assert lines == sorted(lines)


def test_f2_hash_matches_the_file_bytes(tree):
    record = done(f2(tree, {"path": "sub/b.py"}))["files"][0]
    assert record["sha256"] == sha((tree / "sub" / "b.py").read_bytes())


def test_f2_include_selects_symbols_or_imports(tree):
    only_symbols = done(f2(tree, {"path": "sub/b.py", "include": "symbols"}))["files"][0]
    assert "symbols" in only_symbols and "imports" not in only_symbols
    only_imports = done(f2(tree, {"path": "sub/b.py", "include": "imports"}))["files"][0]
    assert "imports" in only_imports and "symbols" not in only_imports
    assert f2(tree, {"path": "sub/b.py", "include": "all"}).reason == "not_in_enum"


def test_f2_directory_walk_reports_skipped_files_with_reasons(code_root):
    value = done(f2(code_root, {"path": "."}))
    assert sorted(r["path"] for r in value["files"]) == ["sub/b.py"]
    skipped = {s["path"]: s["reason"] for s in value["skipped"]}
    assert skipped["sub/bad.py"] == "binary_file"
    assert skipped["sub/broken.py"] == "syntax_error"
    assert skipped["outlink.py"] == "symlink_outside_root"
    assert skipped["link_inside.py"] == "symlink"
    assert "leaked" not in repr(value)
    assert value["truncated"] is False


def test_f2_max_files_truncates(code_root):
    for name in ("one", "two", "three"):
        (code_root / "sub" / f"{name}.py").write_text(f"def {name}():\n    pass\n")
    value = done(f2(code_root, {"path": "sub", "max_files": 2}))
    assert len(value["files"]) == 2 and value["truncated"] is True
    refused(f2(code_root, {"path": "sub", "max_files": 0}), "failed", "invalid_max_files")


def test_f2_single_file_failures_are_failed_results(code_root):
    refused(f2(code_root, {"path": "sub/broken.py"}), "failed", "syntax_error")
    refused(f2(code_root, {"path": "sub/notes.txt"}), "failed", "not_python")
    refused(f2(code_root, {"path": "sub/bad.py"}), "failed", "binary_file")
    refused(f2(code_root, {"path": "missing.py"}), "missing", "not_found")


def test_f2_refuses_traversal_and_escaping_links(code_root):
    result = f2(code_root, {"path": "../outside/secret.py"})
    refused(result, "blocked", "path_traversal")
    refused(f2(code_root, {"path": "outlink.py"}), "blocked", "symlink_outside_root")


def test_f2_schema_violations_are_typed(code_root):
    assert f2(code_root, {}).reason == "missing_required"
    assert f2(code_root, {"path": "sub/b.py", "max_files": "2"}).reason == "wrong_type"
    assert f2(code_root, {"path": "sub/b.py", "run": True}).reason == "unknown_property"


def test_f2_evidence_is_a_record_with_provenance(tree):
    result = f2(tree, {"path": "sub/b.py"})
    ((kind, value, source),) = result.evidence
    assert kind == "record" and value["path"] == "sub/b.py"
    assert source == {"operation": "F2_code_structure"}


# --- executor integration -------------------------------------------------------------------

def test_f1_and_f2_run_through_the_graph_executor(tree):
    catalogue = Catalogue(file_operations(tree) + code_structure_operations(tree))
    store = EvidenceStore()
    executor = Executor(catalogue, store)
    nodes = (
        TaskNode(id="read", operation="F1_read", arguments={"path": "a.txt", "length": 5}),
        TaskNode(id="structure", operation="F2_code_structure",
                 arguments={"path": "sub/b.py", "include": "symbols"}),
    )
    observations = executor.execute(PlanDelta(turn_id="t1", planner_step=0, add_nodes=nodes))
    assert [o.status for o in observations] == ["done", "done"]
    assert observations[0].value["text"] == "hello"
    assert store.get(observations[0].evidence_ids[0])["kind"] == "text"
    assert store.get(observations[1].evidence_ids[0])["kind"] == "record"


def test_executor_turns_path_refusals_into_blocked_observations(tree):
    executor = Executor(Catalogue(file_operations(tree)), EvidenceStore())
    node = TaskNode(id="n", operation="F1_read", arguments={"path": "../x"})
    (obs,) = executor.execute(PlanDelta(turn_id="t1", planner_step=0, add_nodes=(node,)))
    assert (obs.status, obs.reason) == ("blocked", "path_traversal")
