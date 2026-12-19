#!/usr/bin/env python3
"""code_lang suite: detection, parsing, symbols, runners and patching.

One row per language. A good fixture must detect, parse (or report 'na'
with the missing engine named), yield symbols and - where a toolchain is
installed - run to exit 0. A bad fixture must be caught with at least one
diagnostic. Shape fingerprints must match rename twins and differ on
different structure. Patches must apply, re-parse, and refuse a stale hunk.

Run: python3 tool_system/code_lang_test.py
Exit 0 = every gate passed. The summary table prints per-language latency.
"""
import os
import sys
import time

os.environ["REBAR_TOTEM"] = "0"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FIX = os.path.join(HERE, "fixtures", "multilang")

import code_exec  # noqa: E402
import code_lang  # noqa: E402

FAILS = []


def gate(name, ok, detail=""):
    if not ok:
        FAILS.append(name)
    print("%s %s%s" % ("PASS" if ok else "FAIL", name,
                      "" if ok else " | " + str(detail)[:200]))


def read(*parts):
    with open(os.path.join(FIX, *parts), encoding="utf-8") as fh:
        return fh.read()


def path_of(*parts):
    return os.path.join(FIX, *parts)


#: lang, good file, bad file (None = no bad fixture), runnable
CASES = [
    ("python", "python/good.py", "python/bad.py", True),
    ("javascript", "javascript/good.js", "javascript/bad.js", True),
    ("typescript", "typescript/good.ts", "typescript/bad.ts", True),
    ("rust", "rust/good.rs", "rust/bad.rs", True),
    ("go", "go/good.go", "go/bad.go", True),
    ("c", "c/good.c", "c/bad.c", True),
    ("cpp", "cpp/good.cpp", "cpp/bad.cpp", True),
    ("java", "java/Good.java", "java/Bad.java", True),
    ("kotlin", "kotlin/good.kt", "kotlin/bad.kt", False),
    ("sql", "sql/good.sql", "sql/bad.sql", True),
    ("shell", "shell/good.sh", "shell/bad.sh", True),
    ("html", "html/good.html", "html/bad.html", False),
    ("css", "css/good.css", "css/bad.css", False),
    ("yaml", "yaml/good.yaml", "yaml/bad.yaml", False),
    ("json", "json/good.json", "json/bad.json", False),
    ("toml", "toml/good.toml", "toml/bad.toml", False),
    ("markdown", "markdown/good.md", None, False),
    ("notebook", "notebook/good.ipynb", "notebook/bad.ipynb", False),
]


def audit_table():
    print("== per-language audit ==")
    print("%-11s %-6s %-6s %-7s %-7s %-6s %8s %8s"
          % ("lang", "detect", "good", "bad", "symbols", "run",
             "check_ms", "run_ms"))
    for lang, good, bad, runnable in CASES:
        gpath = path_of(good)
        src = read(good)
        det = code_lang.detect(gpath, src)
        gate("%s detect" % lang, det["lang"] == lang, det)
        chk = code_lang.check(src, gpath)
        gate("%s good parses (engine %s)" % (lang, chk["engine"]),
             chk["parse"] is not False, chk["errors"][:2])
        sym = code_lang.symbols(src, gpath)
        gate("%s symbols" % lang, len(sym["defs"]) > 0,
             (sym["engine"], sym["notes"]))
        if bad:
            bchk = code_lang.check(read(bad), path_of(bad))
            gate("%s bad caught" % lang, bchk["parse"] is False,
                 (bchk["parse"], bchk["engine"], bchk["errors"][:2]))
            gate("%s bad has a diagnostic" % lang,
                 len(bchk["errors"]) > 0, bchk["errors"])
        else:
            bchk = {"parse": "n/a", "elapsed_ms": 0}
        run_ms = 0.0
        run_state = "n/a"
        if runnable:
            res = code_exec.run(src, gpath, timeout=30)
            run_state = res["status"]
            run_ms = res["elapsed_ms"]
            gate("%s runs" % lang, res["status"] == "ok",
                 (res["status"], res["exit"], res["stderr"][-160:],
                  res["errors"][:2]))
            gate("%s run prints" % lang, bool(res["stdout"].strip()),
                 res["stdout"][:80])
        print("%-11s %-6s %-6s %-7s %-7s %-6s %8.1f %8.1f"
              % (lang, "ok" if det["lang"] == lang else "BAD",
                 "ok" if chk["parse"] is not False else "BAD",
                 "ok" if bchk["parse"] is False else str(bchk["parse"]),
                 "ok" if sym["defs"] else "BAD", run_state,
                 chk["elapsed_ms"], run_ms))


def detection_beyond_extension():
    print("== detection == ")
    cases = [
        ("run", "#!/usr/bin/env python3\nprint(1)\n", "python"),
        ("run", "#!/bin/bash\necho hi\n", "shell"),
        ("data", '{"a": 1}', "json"),
        ("page", "<!doctype html><p>x</p>", "html"),
        ("notes", "# Title\n\ntext\n", "markdown"),
        ("mystery.bin", "plain text", "unknown"),
    ]
    for name, text, want in cases:
        got = code_lang.detect(name, text)["lang"]
        gate("detect %r -> %s" % (name, want), got == want, got)


def shape_families():
    print("== shape fingerprints ==")
    twins = [
        ("python",
         "def add(a, b):\n    return a + b\n",
         "def plus(x, y):\n    return x + y\n",
         "def add(a, b):\n    if a:\n        return a\n    return b\n"),
        ("javascript",
         "function add(a, b) { return a + b; }",
         "function plus(x, y) { return x + y; }",
         "function add(a, b) { if (a) { return a; } return b; }"),
        ("rust",
         "fn add(a: i32, b: i32) -> i32 { a + b }",
         "fn plus(x: i32, y: i32) -> i32 { x + y }",
         "fn add(a: i32, b: i32) -> i32 { if a > 0 { a } else { b } }"),
        ("go",
         "package m\nfunc add(a, b int) int { return a + b }",
         "package m\nfunc plus(x, y int) int { return x + y }",
         "package m\nfunc add(a, b int) int { if a > 0 { return a }; "
         "return b }"),
        ("c",
         "int add(int a, int b) { return a + b; }",
         "int plus(int x, int y) { return x + y; }",
         "int add(int a, int b) { if (a) { return a; } return b; }"),
        ("shell",
         "count() {\n  for x in a b; do echo $x; done\n}",
         "tally() {\n  for y in c d; do echo $y; done\n}",
         "count() {\n  while true; do break; done\n}"),
    ]
    for lang, a, b, c in twins:
        fa = code_lang.shape_fp(a, lang)
        fb = code_lang.shape_fp(b, lang)
        fc = code_lang.shape_fp(c, lang)
        gate("%s rename twins share shape" % lang, fa == fb and fa, (fa, fb))
        gate("%s different structure differs" % lang, fa != fc, (fa, fc))
    gate("python unparseable yields None",
         code_lang.shape_fp("def broken(:", "python") is None)
    gate("unknown language still fingerprints",
         code_lang.shape_fp("a b c", "mystery") is not None)


def patching():
    print("== patching ==")
    py = "def area(w, h):\n    return w + h\n"
    sr = ("<<<<<<< SEARCH\n    return w + h\n=======\n"
          "    return w * h\n>>>>>>> REPLACE\n")
    res = code_exec.patch(py, sr, "a.py")
    gate("search/replace applies", res["ok"] and res["applied"] == 1, res)
    gate("search/replace reparses", res["parse"] is True, res)
    gate("search/replace changed text", "w * h" in res["text"], res["text"])
    stale = sr.replace("w + h", "w - h")
    res = code_exec.patch(py, stale, "a.py")
    gate("stale search rejected", not res["ok"] and res["rejected"] == 1,
         res)
    broken = sr.replace("    return w * h", "    return w * (h")
    res = code_exec.patch(py, broken, "a.py")
    gate("patch that breaks syntax is not ok",
         not res["ok"] and res["parse"] is False, res)
    js = "function f(x) {\n  return x + 1;\n}\n"
    diff = ("--- a/f.js\n+++ b/f.js\n@@ -1,3 +1,3 @@\n"
            " function f(x) {\n-  return x + 1;\n+  return x * 2;\n }\n")
    res = code_exec.patch(js, diff, "f.js")
    gate("unified diff applies", res["ok"] and res["applied"] == 1, res)
    gate("unified diff reparses", res["parse"] is True, res)
    bad_diff = diff.replace("return x + 1;", "return nope;")
    res = code_exec.patch(js, bad_diff, "f.js")
    gate("stale diff hunk rejected", not res["ok"] and res["rejected"] == 1,
         res)


def runtime_diagnostics():
    print("== runtime diagnostics ==")
    cases = [
        ("a.py", "print(1 / 0)\n", "ZeroDivisionError"),
        ("a.rs", 'fn main() { let x: i32 = "s"; }\n', "mismatched types"),
        ("a.c", "int main(void) { return missing(); }\n", "missing"),
        ("a.sh", "echo $((1 / 0))\n", "division"),
    ]
    for name, src, needle in cases:
        res = code_exec.run(src, name, timeout=30)
        joined = " ".join("%s %s" % (e["code"], e["message"])
                         for e in res["errors"])
        if res["status"] == "na":
            print("SKIP %s run (%s)" % (name, res.get("detail")))
            continue
        gate("%s error is diagnosed" % name,
             res["status"] == "error" and needle in joined,
             (res["status"], joined[:160]))
        gate("%s error names a line" % name,
             any(e["line"] for e in res["errors"]), res["errors"][:2])


def capabilities():
    print("== capabilities ==")
    caps = code_lang.capabilities()
    gate("every language in the table", len(caps) == len(code_lang.LANGUAGES),
         (len(caps), len(code_lang.LANGUAGES)))
    gate("no language reports a None parse",
         all(v["parse"] is not None for v in caps.values()),
         {k: v for k, v in caps.items() if v["parse"] is None})
    gate("python and rust are runnable",
         caps["python"]["run"] and caps["rust"]["run"])
    gate("markdown is not runnable", not caps["markdown"]["run"])


def main():
    started = time.time()
    detection_beyond_extension()
    audit_table()
    shape_families()
    patching()
    runtime_diagnostics()
    capabilities()
    print("\n%d gate(s) failed in %.1fs"
          % (len(FAILS), time.time() - started))
    if FAILS:
        print("failed: " + ", ".join(FAILS[:12]))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
