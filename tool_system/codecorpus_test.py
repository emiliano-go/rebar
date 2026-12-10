"""Phase 1: the docs layer pointed at raw CODE (no documents at all).

Two big Python codebases, ingested as pure .py trees (documents-only heuristic
cannot fire: <100 doc files, so every file is read). The battery asks the
model's own question types against code: which-file navigation, verify on
docstring claims, whatis on code prose. Ground truth grep-verified 06/12/26.

Run: python3 codecorpus_test.py
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["REBAR_TOTEM"] = "0"
sys.path.insert(0, HERE)

import rebartools.tool_ctl as tool_ctl  # noqa: E402

R = os.environ.get("REBAR_GITHUB_ROOT") or os.path.dirname(os.path.dirname(HERE))

# (path, [(kind, question, [expected substrings])...])
REPOS = [
    ("%s/dbwarden-org/dbwarden/dbwarden" % R, [
        ("doc", "which file implements compile_data", ["compiler.py"]),
        ("doc", "which file implements compile_merge_source", ["advanced.py"]),
        ("doc", "which file implements migrate_plan", ["migrate_plan.py"]),
        ("doc", "which file implements the check command", ["check_cmd.py"]),
        ("verify", "is it true that this module handles dbwarden merge handling",
         ["yes", "merge handling"]),
    ]),
    ("%s/trustsight/trustsight/src" % R, [
        ("doc", "which file implements score_text", ["display.py"]),
        ("doc", "which file implements scored_source_urls", ["_analyze.py"]),
        ("verify", "is it true that this module re-exports the shared parameter-expansion resolver",
         ["yes", "parameter-expansion resolver"]),
        ("verify", "is it true that this is a small json webhook used by canary and anchor alerts",
         ["yes", "webhook"]),
        ("whatis", "what is the render sandbox", ["render sandbox"]),
    ]),
]

ok = abstain = wrong = 0
for path, qs in REPOS:
    name = os.path.basename(path)
    print("\n=== %s (%s) ===" % (name, path))
    data = tempfile.mkdtemp(prefix="rebar_codecorpus_")
    ctl = tool_ctl.ToolCtl(user="cc", data=data)
    r = ctl.handle("read the documents in %s" % path)
    if r.get("status") != "done" or r.get("tool") != "docs":
        print("INGEST FAILED:", r)
        continue
    print("ingested %d files, %.2f MB, docsonly=%s" % (
        r.get("files", 0), r.get("bytes", 0) / 1e6, r.get("documents_only")))
    for kind, q, exp in qs:
        r = ctl.handle(q)
        if r.get("tool") == "docs" and r.get("action") == "query":
            v = ("%s %s" % (r.get("value", ""), r.get("source", ""))).lower()
            hit = [e for e in exp if e in v]
            if hit:
                ok += 1
                print("  ok   [%s] %r -> %r (%s)" % (kind, q, r.get("value", "")[:90], r.get("source")))
            else:
                wrong += 1
                print("  WRONG [%s] %r -> %r (%s)" % (kind, q, r.get("value", "")[:90], r.get("source")))
        else:
            abstain += 1
            note = r.get("detail") or r.get("reason")
            print("  ABSTAIN [%s] %r -> %s %s" % (kind, q, r.get("status"), note if note else ""))
    ctl.handle("forget the documents")

print("\ncodecorpus: %d ok / %d abstain / %d wrong" % (ok, abstain, wrong))
print("CODECORPUS-TEST-DONE")
