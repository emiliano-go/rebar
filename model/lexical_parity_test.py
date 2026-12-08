"""Parity gate: lexical_index (stdlib) vs lexical_index_sk (sklearn) on real archives.

Compares search() results query by query: same tiles in the same order, scores
within 1e-6. Needs scikit-learn and the fixture the corpus suites build. When
either is missing it skips and exits 0: the stdlib implementation is the one
that ships, and the corpus suites cover it.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

FOLDER = "/tmp/rebar_docs_test/folder"
if not os.path.isdir(FOLDER):
    print("SKIP parity: %s is not there, build it with the corpus suites" % FOLDER)
    raise SystemExit(0)
try:
    import sklearn  # noqa: F401
except ImportError:
    print("SKIP parity: scikit-learn is not installed")
    raise SystemExit(0)

import ingest
import lexical_index as NEW
import lexical_index_sk as OLD

paths = []
for root, dirs, files in os.walk(FOLDER):
    for f in sorted(files):
        paths.append(os.path.join(root, f))
doc = b"\n".join(ingest.read_file(p)[0] for p in paths)

QUERIES = [
    ("when is the dentist appointment", False),
    ("when is the delivery of the desk", False),
    ("when does the mixer warranty expire", False),
    ("what changed between the plans", False),
    ("how much did the plumber charge", True),
    ("what did the plumber charge for the tap", False),
    ("find the document that talks about the warranty", False),
    ("who prepares the slides", True),
    ("what color is the teapot on mars", False),
    ("preferred delivery date", True),
    ("plumber", False),
    ("the kitchen mixer warranty receipt", True),
]

fails = 0
for method in ("bm25", "tfidf"):
    for tile in (1024, 256):
        o = OLD.LexicalIndex(tile, method=method).build(doc)
        n = NEW.LexicalIndex(tile, method=method).build(doc)
        for q, expand in QUERIES:
            a = o.search(q, k=5, expand=expand)
            b = n.search(q, k=5, expand=expand)
            a_nz = [(t, s) for t, s in a if s != 0.0]
            b_nz = [(t, s) for t, s in b if s != 0.0]
            ok_tiles = [t for t, _ in a_nz] == [t for t, _ in b_nz]
            ok_scores = all(abs(x - y) <= 1e-6 for (_, x), (_, y) in zip(a_nz, b_nz))
            ok_zeropad = len(a_nz) == len(b_nz) and all(
                s == 0.0 for t, s in a[len(a_nz):]) and all(
                s == 0.0 for t, s in b[len(b_nz):])
            if not (ok_tiles and ok_scores and ok_zeropad):
                fails += 1
                print("FAIL %s tile=%d q=%r\n  old=%s\n  new=%s" % (method, tile, q, a, b))
print("PARITY %s (%d comparisons, %d fails)" % (
    "PASS" if fails == 0 else "FAIL", 4 * len(QUERIES), fails))
sys.exit(0 if fails == 0 else 1)
