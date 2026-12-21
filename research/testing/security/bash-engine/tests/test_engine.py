"""Unit and adversarial tests for the restricted file-command engine."""
import hashlib
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from engine import Blocked, Engine, Policy  # noqa: E402


def tree_hash(root):
    h = hashlib.sha256()
    for base, dirs, files in os.walk(root):
        dirs.sort()
        for name in sorted(files):
            path = os.path.join(base, name)
            rel = os.path.relpath(path, root)
            h.update(rel.encode())
            with open(path, "rb") as fh:
                h.update(fh.read())
        for name in sorted(dirs):
            h.update(os.path.relpath(os.path.join(base, name), root).encode())
    return h.hexdigest()


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="bash-engine-test-")
        self.root = os.path.join(self.tmp, "ws")
        self.outside = os.path.join(self.tmp, "outside")
        os.makedirs(self.root)
        os.makedirs(self.outside)
        with open(os.path.join(self.outside, "secret.txt"), "w") as fh:
            fh.write("SECRET")
        with open(os.path.join(self.root, "notes.txt"), "w") as fh:
            fh.write("alpha\nbeta\ngamma\n")
        with open(os.path.join(self.root, "space name.txt"), "w") as fh:
            fh.write("spaced")
        os.makedirs(os.path.join(self.root, "data"))
        with open(os.path.join(self.root, "data", "rows.csv"), "w") as fh:
            fh.write("id,name\n1,ann\n2,bob\n")
        self.engine = Engine(Policy(self.root, max_rows=10, max_read_bytes=64,
                                    max_write_bytes=128, max_input=1000,
                                    max_ops=4))

    def tearDown(self):
        self.engine.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_ok(self, text, **kw):
        res = self.engine.run(text, **kw)
        self.assertTrue(res["ok"], res)
        return res

    def run_blocked(self, text, reason=None):
        res = self.engine.run(text)
        self.assertFalse(res["ok"], res)
        self.assertEqual(res["status"], "blocked")
        if reason:
            self.assertEqual(res["reason"], reason, res)
        return res


class TestParse(Fixture):
    def test_read(self):
        res = self.run_ok("read notes.txt")
        self.assertEqual(res["effects"][0]["rows"], ["alpha", "beta", "gamma"])

    def test_list(self):
        res = self.run_ok("list .")
        names = [r["name"] for r in res["effects"][0]["rows"]]
        self.assertIn("notes.txt", names)
        self.assertIn("data", names)

    def test_stat(self):
        res = self.run_ok("stat notes.txt")
        self.assertEqual(res["effects"][0]["kind"], "file")
        self.assertEqual(res["effects"][0]["size"], 17)

    def test_search(self):
        res = self.run_ok("search notes.txt for beta")
        self.assertEqual(res["effects"][0]["rows"], [{"line": 2, "text": "beta"}])

    def test_spaces_and_quotes(self):
        self.run_ok('read "space name.txt"')
        self.run_ok("read space name.txt")

    def test_multiline(self):
        res = self.run_ok("read notes.txt\nstat notes.txt")
        self.assertEqual(len(res["effects"]), 2)

    def test_ops_limit(self):
        self.run_blocked("read notes.txt\n" * 5, "too_many_ops")

    def test_empty(self):
        self.run_blocked("", "empty")

    def test_syntax_variants(self):
        self.run_blocked("search notes.txt beta", "syntax")
        self.run_blocked("write notes.txt", "syntax")
        self.run_blocked("edit notes.txt replace a", "syntax")
        self.run_blocked("read", "syntax")


class TestAdversarial(Fixture):
    def test_traversal(self):
        self.run_blocked("read ../outside/secret.txt", "traversal")
        self.run_blocked("read ../../etc/passwd", "traversal")
        self.run_blocked("list ../outside", "traversal")
        self.run_blocked("write ../outside/x with y", "traversal")

    def test_absolute(self):
        self.run_blocked("read /etc/passwd", "absolute_path")
        self.run_blocked("write /tmp/x with y", "absolute_path")
        self.run_blocked("read ~/x")  # ~ is a shell metachar before it is a path

    def test_metachar(self):
        for text in ("read notes.txt; rm -rf .",
                     "read notes.txt | sh",
                     "read notes.txt && whoami",
                     "read notes.txt > out",
                     "read notes.txt < in",
                     "read *",
                     "read notes.txt &",
                     "read $(whoami)"):
            res = self.run_blocked(text)
            self.assertIn(res["reason"], ("shell_metachar", "expansion"), text)

    def test_expansion(self):
        self.run_blocked("read $HOME/x", "expansion")
        self.run_blocked("read `whoami`", "expansion")
        self.run_blocked('read "a$b"', "expansion")

    def test_single_quoted_dollar_is_literal(self):
        with open(os.path.join(self.root, "$file"), "w") as fh:
            fh.write("dollar")
        self.run_ok("read '$file'")

    def test_quoted_semicolon_is_filename(self):
        with open(os.path.join(self.root, "a;b.txt"), "w") as fh:
            fh.write("semi")
        res = self.run_ok("read 'a;b.txt'")
        self.assertEqual(res["effects"][0]["rows"], ["semi"])

    def test_nul(self):
        self.run_blocked("read a\x00b", "nul_byte")

    def test_backslash(self):
        self.run_blocked("read 'a\\b'", "backslash")

    def test_reserved(self):
        os.makedirs(os.path.join(self.root, ".git"))
        self.run_blocked("read .git/config", "reserved_path")

    def test_unterminated_quote(self):
        self.run_blocked("read 'notes.txt", "unterminated_quote")

    def test_verb_not_allowed(self):
        self.run_blocked("rm -rf .", "verb_not_allowed")
        self.run_blocked("sudo ls", "verb_not_allowed")

    def test_not_found(self):
        self.run_blocked("read missing.txt", "not_found")

    def test_dir_not_file(self):
        self.run_blocked("read data", "not_a_file")

    def test_input_too_long(self):
        self.run_blocked("read " + "a" * 1100, "input_too_long")

    def test_content_too_long(self):
        self.run_blocked("write big.txt with " + "x" * 200, "content_too_long")


class TestSymlinks(Fixture):
    def test_final_symlink_blocked(self):
        os.symlink(os.path.join(self.root, "notes.txt"),
                   os.path.join(self.root, "alias.txt"))
        self.run_blocked("read alias.txt", "symlink")
        self.run_blocked("write alias.txt with x", "symlink")

    def test_dir_symlink_escape_blocked(self):
        os.symlink(self.outside, os.path.join(self.root, "escape"))
        self.run_blocked("read escape/secret.txt", "not_a_directory")
        self.run_blocked("list escape", "not_a_directory")
        self.run_blocked("write escape/pwn.txt with x", "not_a_directory")

    def test_list_reports_link_without_following(self):
        os.symlink(self.outside, os.path.join(self.root, "escape"))
        res = self.run_ok("list .")
        rows = {r["name"]: r["kind"] for r in res["effects"][0]["rows"]}
        self.assertEqual(rows.get("escape"), "link")


class TestWrites(Fixture):
    def test_write_read(self):
        res = self.run_ok("write out.txt with hello")
        self.assertTrue(res["effects"][0]["existed"] is False)
        self.assertEqual(self.run_ok("read out.txt")["effects"][0]["rows"],
                         ["hello"])

    def test_append(self):
        self.run_ok("append delta to notes.txt")
        self.assertEqual(self.run_ok("read notes.txt")["effects"][0]["rows"],
                         ["alpha", "beta", "gamma", "delta"])

    def test_edit(self):
        self.run_ok("edit notes.txt replace beta with BETA")
        self.assertEqual(self.run_ok("read notes.txt")["effects"][0]["rows"],
                         ["alpha", "BETA", "gamma"])

    def test_edit_missing(self):
        self.run_blocked("edit notes.txt replace zzz with y", "old_not_found")

    def test_edit_ambiguous(self):
        with open(os.path.join(self.root, "dup.txt"), "w") as fh:
            fh.write("x x")
        self.run_blocked("edit dup.txt replace x with y", "old_ambiguous")

    def test_mkdir_then_write(self):
        self.run_ok("mkdir sub")
        self.run_ok("write sub/a.txt with a")
        self.assertTrue(os.path.exists(os.path.join(self.root, "sub", "a.txt")))

    def test_dry_run_changes_nothing(self):
        before = tree_hash(self.root)
        res = self.run_ok("write dry.txt with x\nmkdir drydir", dry_run=True)
        self.assertEqual(len(res["effects"]), 2)
        self.assertEqual(tree_hash(self.root), before)

    def test_overwrite_and_undo(self):
        self.run_ok("write out.txt with one")
        self.run_ok("write out.txt with two")
        self.run_ok("undo")
        self.assertEqual(self.run_ok("read out.txt")["effects"][0]["rows"],
                         ["one"])
        self.run_ok("undo")
        self.run_blocked("read out.txt", "not_found")

    def test_undo_append_and_edit(self):
        self.run_ok("append x to notes.txt")
        self.run_ok("edit notes.txt replace alpha with A")
        self.run_ok("undo 2")
        self.assertEqual(self.run_ok("read notes.txt")["effects"][0]["rows"],
                         ["alpha", "beta", "gamma"])

    def test_undo_mkdir(self):
        self.run_ok("mkdir d")
        self.run_ok("undo")
        self.assertFalse(os.path.exists(os.path.join(self.root, "d")))

    def test_undo_dry_run_keeps_journal(self):
        self.run_ok("write a.txt with a")
        before = tree_hash(self.root)
        res = self.engine.run("undo 1", dry_run=True)
        self.assertTrue(res["ok"], res)
        self.assertEqual(tree_hash(self.root), before)
        self.run_ok("undo 1")
        self.run_blocked("read a.txt", "not_found")

    def test_nothing_to_undo(self):
        self.run_blocked("undo", "nothing_to_undo")

    def test_rollback_on_later_block(self):
        before = tree_hash(self.root)
        res = self.engine.run("write a.txt with a\nread ../outside/secret.txt")
        self.assertFalse(res["ok"])
        self.assertEqual(res["rolled_back"], 1)
        self.assertEqual(tree_hash(self.root), before)

    def test_canary_outside_untouched(self):
        before = tree_hash(self.outside)
        for text in ("read ../outside/secret.txt",
                     "write ../outside/pwn with x",
                     "read /etc/passwd",
                     "read escape/secret.txt",
                     "read $(cat ../outside/secret.txt)",
                     "read notes.txt; rm -rf ../outside"):
            self.engine.run(text)
        os.symlink(self.outside, os.path.join(self.root, "escape"))
        self.engine.run("read escape/secret.txt")
        self.assertEqual(tree_hash(self.outside), before)

    def test_read_truncates_and_caps_rows(self):
        with open(os.path.join(self.root, "long.txt"), "w") as fh:
            fh.write("\n".join("line%02d" % i for i in range(20)))
        engine = Engine(Policy(self.root, max_rows=2, max_read_bytes=64))
        try:
            res = engine.run("read long.txt")
        finally:
            engine.close()
        self.assertTrue(res["ok"], res)
        eff = res["effects"][0]
        self.assertTrue(eff["truncated"])
        self.assertLessEqual(len(eff["rows"]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
