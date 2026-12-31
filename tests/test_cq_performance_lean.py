"""Differential test tying the CQ copy-span verifier to production Python."""
from __future__ import annotations

import os
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from organ.non_generative_pipeline import (
    CopyGroundingVerifier,
    EvidenceSpan,
    ExtractedCandidate,
    RankedSpan,
)

ROOT = Path(__file__).resolve().parents[1]
PROOF = ROOT / "proofs" / "RebarCqPerformance.lean"
LEAN = shutil.which("lean") or str(Path.home() / ".elan" / "bin" / "lean")

HARNESS = r"""
import RebarCqPerformance
open RebarCqPerformance

partial def main : IO Unit := do
  let rec loop (h : IO.FS.Stream) : IO Unit := do
    let row ← h.getLine
    if row.isEmpty then return
    let row := (row.splitOn "\n").headD ""
    match row.splitOn "\t" with
    | [src, startStr, endStr, cand] =>
      let ev : EvidenceSpan := { docId := 0, src := src.toList }
      let c : ExtractedCandidate := {
        text := cand.toList, spanStart := startStr.toNat!,
        spanEnd := endStr.toNat! }
      IO.println (toString (CopyGroundingVerifier.verify ev c))
    | _ => IO.println "bad"
    loop h
  loop (← IO.getStdin)
"""


def test_cq_copy_verifier_differential():
    rng = random.Random(20261232)
    lines, expected = [], []
    counts = {"accepted": 0, "range": 0, "mismatch": 0}
    verifier = CopyGroundingVerifier(min_answerable_prob=0.0)
    alphabet = "abcde xyz."
    for _ in range(250):
        src = "".join(rng.choices(alphabet, k=rng.randint(0, 22)))
        start = rng.randint(0, len(src) + 2)
        end = rng.randint(0, len(src) + 2)
        valid = start <= end <= len(src)
        if valid and rng.random() < 0.55:
            cand_text = src[start:end]
        else:
            cand_text = "".join(rng.choices(alphabet, k=rng.randint(0, 6)))
        candidate = ExtractedCandidate(cand_text, "s", start, end, 1.0)
        span = EvidenceSpan("s", "doc", src, 1.0)
        verdict = verifier.verify("what", candidate, [RankedSpan(span, 1.0)])
        lines.append(f"{src}\t{start}\t{end}\t{cand_text}")
        expected.append(verdict.accepted)
        if verdict.accepted:
            counts["accepted"] += 1
        elif not valid:
            counts["range"] += 1
        else:
            counts["mismatch"] += 1
    assert all(value > 0 for value in counts.values()), counts

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        subprocess.run(
            [LEAN, "-o", str(tmp_path / "RebarCqPerformance.olean"), str(PROOF)],
            check=True,
            capture_output=True,
            text=True,
            timeout=45,
        )
        harness = tmp_path / "harness.lean"
        harness.write_text(HARNESS, encoding="utf-8")
        proc = subprocess.run(
            [LEAN, "--run", str(harness)],
            input="\n".join(lines) + "\n",
            capture_output=True,
            text=True,
            timeout=45,
            env={**os.environ, "LEAN_PATH": str(tmp_path)},
        )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    got = [line.strip() == "true" for line in proc.stdout.splitlines() if line.strip()]
    assert got == expected
