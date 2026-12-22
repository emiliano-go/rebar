"""Folder watcher: opt-in, confinement, debounce, dedupe, re-index, removal.

Every test uses its own archive under tmp_path (never ~/.local/share) and
skips when the organ-rs binary is not built. Set REBAR_ORGAN_RS_BIN when the
binary lives outside the checkout's organ-rs/target/release.
"""
import os
import sys
import time

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "organ", "consumer"))

import folder_watch as fw  # noqa: E402
import rust_organ  # noqa: E402


@pytest.fixture
def organ_bin():
    binary = rust_organ.find_binary()
    if not binary:
        pytest.skip("organ-rs binary not built")
    return binary


def _watcher(root, archive, **kwargs):
    return fw.FolderWatcher(fw.WatchConfig(roots=(str(root),), archive=str(archive),
                                          debounce_s=0, **kwargs))


# ------------------------------------------------------------------ opt-in
def test_opt_in_from_env(tmp_path):
    assert fw.watcher_from_env({}) is None
    with pytest.raises(ValueError, match="REBAR_WATCH_ROOTS"):
        fw.watcher_from_env({"REBAR_FOLDER_WATCH": "1"})
    root = tmp_path / "notes"
    root.mkdir()
    watcher = fw.watcher_from_env({
        "REBAR_FOLDER_WATCH": "1",
        "REBAR_WATCH_ROOTS": str(root),
        "REBAR_WATCH_ARCHIVE": str(tmp_path / "organ"),
        "REBAR_WATCH_INTERVAL": "0.5",
    })
    try:
        assert isinstance(watcher, fw.FolderWatcher)
        assert watcher.config.interval_s == 0.5
        assert watcher._roots == (os.path.realpath(str(root)),)
    finally:
        watcher.close()


def test_refuses_home_and_root_without_explicit_opt_in(tmp_path):
    home = os.path.expanduser("~")
    with pytest.raises(ValueError, match="home"):
        fw.FolderWatcher(fw.WatchConfig(roots=(home,),
                                        archive=str(tmp_path / "a")))
    with pytest.raises(ValueError, match="refusing"):
        fw.FolderWatcher(fw.WatchConfig(roots=("/",),
                                        archive=str(tmp_path / "a")))
    watcher = fw.FolderWatcher(fw.WatchConfig(
        roots=(home,), archive=str(tmp_path / "a"), allow_unsafe_root=True))
    watcher.close()          # deliberate opt-in constructs; it never scans here


# ------------------------------------------------------------------ indexing
def test_index_dedupe_reindex_and_removal(organ_bin, tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    archive = tmp_path / "organ"
    a = root / "a.md"
    b = root / "b.md"
    a.write_text("zebra yard holds forty zebras")
    watcher = _watcher(root, archive)
    try:
        stats = watcher.scan_once()
        assert stats["indexed"] == 1
        organ = watcher._organ_handle()
        assert len(watcher._docs) == 1

        # second path, same bytes: one document, an alias, no second copy
        b.write_text("zebra yard holds forty zebras")
        stats = watcher.scan_once()
        assert stats["deduped"] == 1
        assert len(watcher._docs) == 1
        doc_id = next(iter(watcher._docs))
        assert sorted(watcher._docs[doc_id]["paths"]) == sorted([str(a), str(b)])

        # change one aliased path: it leaves the shared document
        a.write_text("quokka ledger was reconciled")
        stats = watcher.scan_once()
        assert stats["indexed"] == 1
        assert stats["removed"] == 0
        assert len(watcher._docs) == 2
        assert any("quokka" in h["text"]
                   for h in organ.search_hits("quokka", k=5))

        # removing the last path of the old content deletes the document
        b.unlink()
        stats = watcher.scan_once()
        assert stats["removed"] == 1
        assert not any("zebra" in h["text"]
                       for h in organ.search_hits("zebra", k=5))

        a.unlink()
        stats = watcher.scan_once()
        assert stats["removed"] == 1
        assert watcher._docs == {}
        assert organ.sections() == []
    finally:
        watcher.stop()


def test_unchanged_files_are_not_rehashed(organ_bin, tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    (root / "note.md").write_text("zebra")
    watcher = _watcher(root, tmp_path / "organ")
    try:
        assert watcher.scan_once()["indexed"] == 1
        calls = []
        original = watcher._hash_file
        watcher._hash_file = lambda path: calls.append(path) or original(path)
        stats = watcher.scan_once()
        assert stats["unchanged"] == 1
        assert calls == []
    finally:
        watcher.stop()


def test_debounce_waits_for_quiet(organ_bin, tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    note = root / "note.md"
    note.write_text("one")
    watcher = fw.FolderWatcher(fw.WatchConfig(
        roots=(str(root),), archive=str(tmp_path / "organ"), debounce_s=60))
    try:
        # no organ needed for the scheduling decisions asserted here
        assert watcher.scan_once()["indexed"] == 1
        note.write_text("two much longer")
        assert watcher.scan_once()["reindexed"] == 0
        assert watcher.scan_once()["reindexed"] == 0   # still inside the window
        assert watcher.scan_once(now=time.time() + 61)["reindexed"] == 1
    finally:
        watcher.stop()


def test_skips_pruned_dirs_extensions_and_large_files(organ_bin, tmp_path):
    root = tmp_path / "docs"
    (root / "node_modules").mkdir(parents=True)
    (root / ".git").mkdir()
    (root / "keep").mkdir()
    (root / "node_modules" / "x.md").write_text("zebra dependency")
    (root / ".git" / "y.md").write_text("zebra git object")
    (root / "keep" / "ok.md").write_text("zebra note")
    (root / ".notes.md").write_text("zebra hidden file")   # hidden file, kept
    (root / "big.md").write_text("z" * 100)
    (root / "image.png").write_bytes(b"not a document extension")
    watcher = _watcher(root, tmp_path / "organ", max_bytes=50)
    try:
        stats = watcher.scan_once()
        assert stats["indexed"] == 2
        assert stats["skipped_large"] == 1
        names = sorted(os.path.basename(p) for p in watcher._paths)
        assert names == [".notes.md", "ok.md"]
    finally:
        watcher.stop()


def test_symlinks_never_escape_the_root(organ_bin, tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.md"
    secret.write_text("outside zebra secret")
    os.symlink(secret, root / "link.md")
    os.symlink(outside, root / "linkdir")
    for follow in (False, True):
        watcher = _watcher(root, tmp_path / ("organ-%s" % follow),
                           follow_symlinks=follow)
        try:
            watcher.scan_once()
            assert watcher._paths == {}, "follow=%s" % follow
        finally:
            watcher.stop()


def test_state_survives_restart_and_removal_after_reload(organ_bin, tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    note = root / "note.md"
    note.write_text("zebra")
    archive = tmp_path / "organ"
    first = _watcher(root, archive)
    first.scan_once()
    first.stop()

    second = _watcher(root, archive)
    try:
        assert list(second._paths) == [str(note)]      # loaded, not re-indexed
        assert second.scan_once()["unchanged"] == 1
        note.unlink()
        assert second.scan_once()["removed"] == 1
        assert second._docs == {}
    finally:
        second.stop()


def test_provenance_header_names_the_relative_path(organ_bin, tmp_path):
    root = tmp_path / "docs"
    (root / "sub").mkdir(parents=True)
    (root / "sub" / "note.md").write_text("zebra quarantine yard")
    watcher = _watcher(root, tmp_path / "organ")
    try:
        watcher.scan_once()
        organ = watcher._organ_handle()
        section = organ.sections()[0]
        data = organ.fetch_bytes(section["doc_id"], section["version"],
                                 section["start"], section["end"])
        assert b"# sub/note.md (text)" in data
    finally:
        watcher.stop()


def test_clean_shutdown(organ_bin, tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    (root / "note.md").write_text("zebra")
    watcher = _watcher(root, tmp_path / "organ", interval_s=0.05)
    watcher.start()
    thread = watcher._thread
    assert thread is not None and thread.is_alive()
    watcher.stop()
    assert not thread.is_alive()
    assert watcher._thread is None


def test_reindex_replaces_the_old_version(organ_bin, tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    note = root / "note.md"
    note.write_text("zebra yard holds forty zebras")
    watcher = _watcher(root, tmp_path / "organ")
    try:
        watcher.scan_once()
        organ = watcher._organ_handle()
        assert any("zebra" in h["text"] for h in organ.search_hits("zebra", k=5))
        note.write_text("quokka ledger was reconciled")
        stats = watcher.scan_once()
        assert stats["reindexed"] == 1
        assert len(watcher._docs) == 1
        assert not any("zebra" in h["text"]
                       for h in organ.search_hits("zebra", k=5))
        assert any("quokka" in h["text"]
                   for h in organ.search_hits("quokka", k=5))
    finally:
        watcher.stop()


def test_max_files_bounds_one_scan(organ_bin, tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    for i in range(5):
        (root / ("doc%d.md" % i)).write_text("zebra note %d" % i)
    watcher = _watcher(root, tmp_path / "organ", max_files=2)
    try:
        stats = watcher.scan_once()
        assert stats["skipped_many"] == 1
        assert len(watcher._paths) == 2
    finally:
        watcher.stop()


def test_non_recursive_indexes_the_root_only(organ_bin, tmp_path):
    root = tmp_path / "docs"
    (root / "sub").mkdir(parents=True)
    (root / "top.md").write_text("zebra top")
    (root / "sub" / "deep.md").write_text("zebra deep")
    watcher = _watcher(root, tmp_path / "organ", recursive=False)
    try:
        assert watcher.scan_once()["indexed"] == 1
        assert list(watcher._paths) == [str(root / "top.md")]
    finally:
        watcher.stop()
