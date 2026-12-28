"""Text fidelity metrics. Normalisation is applied before every comparison:
NFKC (ligatures), rejoin end-of-line hyphenation, collapse whitespace."""
from __future__ import annotations

import re
import subprocess
import unicodedata


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"(\w)-\n(\w)", r"\1\2", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(reference: str, hypothesis: str) -> float:
    r, h = normalize(reference), normalize(hypothesis)
    if not r:
        return 0.0 if not h else 1.0
    return edit_distance(r, h) / len(r)


def pdf_text(pdf_path: str) -> str:
    p = subprocess.run(["pdftotext", "-layout", "-enc", "UTF-8", pdf_path, "-"],
                       capture_output=True, text=True, timeout=60)
    if p.returncode != 0:
        raise RuntimeError("pdftotext failed: " + p.stderr[:300])
    return p.stdout
