"""The 3M byte-level model stays retired.

The legacy byte-level Rebar6/7 intent decoder and its checkpoint
(`rebar-intent-v3d.pt`, 3,079,826 parameters) were removed. The current stack
is the 150M ModernBERT 4-head core, the pointer-copy 5th head, the
FunctionPlanner and the organ pipeline. A new reference to the old arm is how
it comes back: a doc quoting it as the default, a script importing the lineage
module, or a fallback path naming a checkpoint that is no longer shipped.

This gate scans tracked text files for those references. Historical records
(research notes, the changelog, generated measurements, recorded benchmark and
audit results) are allowed; anything that ships or describes the product is
not.
"""
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: Checkpoint identities and architecture names of the retired model.
LEGACY_PATTERNS = (
    r"rebar-intent-v3d",
    r"rebar8_(?:intent|v6|v7|copygate)",
    r"\bRebar[67]\b",
    r"\bmodel/v[2467]\.py",
    r"^\s*from\s+v[2467]\s+import",
    r"^\s*import\s+v[2467]\b",
    r"/data/ornith-byte",
    r"3,079,826",
    r"\bintent_decoder\b",
    r"REBAR_INTENT_CKPT",
)

#: Prefixes that are records of the past, not descriptions of the product.
ALLOWED_PREFIXES = (
    "docs/_generated/",
)

#: Individual recorded files outside those prefixes.
ALLOWED_FILES = {
    "docs/changelog.md": "history of shipped releases",
    "CHANGELOG.md": "history of shipped releases",
    "tool_system/eval_audit_report.md": "audit recorded before the retirement",
    "tool_system/eval_audit_results.json": "audit recorded before the retirement",
    "tests/test_no_legacy_3m.py": "this gate's own pattern list",
}


def _tracked_files():
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    return [f for f in out.split("\0") if f]


def _offenders():
    hits = []
    rx = [(p, re.compile(p, re.M)) for p in LEGACY_PATTERNS]
    for rel in _tracked_files():
        if rel.startswith(ALLOWED_PREFIXES) or rel in ALLOWED_FILES:
            continue
        if "/results/" in rel or rel.startswith("bench/") and "/results/" in rel:
            continue
        path = os.path.join(ROOT, rel)
        try:
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
        except (OSError, UnicodeDecodeError):
            continue
        for pattern, compiled in rx:
            m = compiled.search(text)
            if m:
                line = text.count("\n", 0, m.start()) + 1
                hits.append("%s:%d: %s" % (rel, line, pattern))
    return hits


def test_no_legacy_3m_references():
    hits = _offenders()
    assert not hits, (
        "the 3M byte-level model is retired; remove these references or, if "
        "this is a historical record, add the file to ALLOWED_FILES with a "
        "reason:\n" + "\n".join(hits))
