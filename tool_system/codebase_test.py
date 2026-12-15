"""Codebase A/B: does the docs layer answer questions over real codebases,
and does cloning the language's docs/source into the folder change the answers.

Arms per repo:
  A (base)  - the real repo folder, product path ("read the documents in <repo>")
  B (lang)  - a staged copy of the repo plus a _lang/ tree: the language's own
              docs/source (python stdlib for gpg-mcp, Go stdlib packages for
              clickvault, the Rust Book for aster-qt, TS lib.*.d.ts for dsig)

Questions come in two classes:
  C - codebase questions, ground truth grepped from the repos
  L - language questions, answerable only from the language source:
      arm A should abstain on them, arm B should answer them. That delta is
      the "does cloning help" measurement.

Scoring per question: CORRECT (answer contains a ground-truth substring),
CONFLICT (model reports several values), WRONG (answered, no expected
substring - printed for eyeballing), ABSTAIN (fell through to the pipeline).
"""
import os
import sys
import tempfile
import json

os.environ["REBAR_TOTEM"] = "0"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rebartools.tool_ctl as tool_ctl

REPOS = os.environ.get("REBAR_GITHUB_ROOT") or os.path.dirname(os.path.dirname(HERE))
STAGE = os.path.join(tempfile.gettempdir(), "rebar_cb", "stage")

BATTERY = [
    # (repo, arm A path, arm B path, [(kind, question, [expected substrings])...])
    ("gpg-mcp", REPOS + "/gpg-mcp", STAGE + "/gpg-mcp", [
        ("C", "find the document that talks about reporting a vulnerability", ["security.md"]),
        ("C", "which file defines the require_approval policy", ["policy.py"]),
        ("C", "is it true that high-risk operations require an explicit human approval",
         ["yes", "explicit human approval"]),
        ("C", "what is gpg-mcp", ["model context protocol"]),
        ("C", "explain the destructive operations", ["revoke_key", "delete_key"]),
        ("L", "what is argparse", ["parsing library", "command-line parsing"]),
        ("L", "what is the json module", ["interchange"]),
    ]),
    ("clickvault", REPOS + "/clickvault", STAGE + "/clickvault", [
        ("C", "find the document that talks about the architecture", ["architecture.md"]),
        ("C", "which file talks about dynamic roles", ["roles.md"]),
        ("C", "is it true that clickvault implements the vault database plugin sdk interface",
         ["yes", "plugin", "implements"]),
        ("C", "what is clickvault", ["database plugin"]),
        ("C", "find the document that talks about the glossary", ["glossary.md"]),
        ("L", "what is package sql", ["generic interface"]),
        ("L", "explain package time", ["measuring and displaying"]),
    ]),
    ("aster-qt", REPOS + "/aster-qt", STAGE + "/aster-qt", [
        ("C", "find the document that talks about the trust boundaries", ["security.md"]),
        ("C", "which file talks about the rune migration", ["rune-migration.md"]),
        ("C", "is it true that mail is decrypted by the bridge core and stored in a SQLCipher database",
         ["yes", "sqlcipher"]),
        ("C", "what is aster-qt", ["email client"]),
        ("C", "find the document that talks about the QA checklist", ["qa.md"]),
        ("L", "what is ownership", ["manages memory", "set of rules"]),
        ("L", "what is cargo", ["build system and package manager"]),
    ]),
    ("dsig", REPOS + "/dsig", STAGE + "/dsig", [
        ("C", "find the document that talks about badges", ["readme"]),
        ("C", "is it true that your messages travel in plaintext", ["yes", "plaintext"]),
        ("C", "what is dsig", ["gpg message signing"]),
        ("C", "which file talks about the footer", ["footer.test.ts", "readme"]),
        ("L", "what is a Promise", ["asynchronous operation"]),
    ]),
]


def classify(r, expected):
    if r.get("tool") == "docs" and r.get("action") == "query":
        v = (str(r.get("value")) + " " + str(r.get("source"))).lower()
        if r.get("status") == "conflict":
            return "CONFLICT", v
        if any(e.lower() in v for e in expected):
            return "CORRECT", v
        return "WRONG", v
    return "ABSTAIN", json.dumps(r)[:160]


def run_arm(repo, path, questions, arm):
    data = tempfile.mkdtemp(prefix="cb_")
    ctl = tool_ctl.ToolCtl(user="cb", data=data)
    ing = ctl.handle("read the documents in %s" % path)
    if ing.get("status") != "done":
        print("  ARM %s INGEST FAILED: %s" % (arm, json.dumps(ing)[:200]))
        return None
    print("  ARM %s ingest: %d files, %.1f MB, documents_only=%s%s" % (
        arm, ing.get("files", 0), ing.get("bytes", 0) / 1e6,
        ing.get("documents_only"), " (%s)" % ing["note"] if ing.get("note") else ""))
    out = {"C": {"CORRECT": 0, "WRONG": 0, "ABSTAIN": 0, "CONFLICT": 0},
           "L": {"CORRECT": 0, "WRONG": 0, "ABSTAIN": 0, "CONFLICT": 0}}
    for kind, q, exp in questions:
        r = ctl.handle(q)
        cls, v = classify(r, exp)
        out[kind][cls] += 1
        print("    %-7s %-58s -> %-8s %s" % (
            kind, q[:58], cls, v[:110].replace("\n", " ")))
    return out


def main():
    totals = {}
    for repo, pa, pb, qs in BATTERY:
        print("== %s ==" % repo)
        totals[repo] = {"A": run_arm(repo, pa, qs, "A(base)"),
                        "B": run_arm(repo, pb, qs, "B(+lang)")}
    print("\n== SUMMARY (codebase Q / language Q) ==")
    for repo, arms in totals.items():
        for arm, res in arms.items():
            if res is None:
                print("%-12s %s INGEST FAILED" % (repo, arm))
                continue
            c, l_ = res["C"], res["L"]
            print("%-12s %s C: %d ok / %d wrong / %d conflict / %d abstain   "
                  "L: %d ok / %d wrong / %d conflict / %d abstain"
                  % (repo, arm, c["CORRECT"], c["WRONG"], c["CONFLICT"],
                     c["ABSTAIN"], l_["CORRECT"], l_["WRONG"], l_["CONFLICT"],
                     l_["ABSTAIN"]))
    print("CODEBASE-TEST-DONE")


main()
