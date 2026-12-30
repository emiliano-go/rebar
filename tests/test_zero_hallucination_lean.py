"""Differential tests tying the kept ZeroHallucination definitions to Python."""
from __future__ import annotations

import random
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from core_py.handle_exec_parts.route import _is_conditional_write
from core_py.shared import pure_confirm
from organ.grounded.quote import reply, spans
from organ.non_generative_pipeline import (
    EvidenceSpan,
    LexicalReranker,
    _EXPLICIT_NEG_RE,
    _NEG_STATE_RE,
    _SENT_SPLIT_RE,
    _best_overlapping_sentence,
    _extract_dates,
    _predicate_family_hit,
    _tokens,
    verify_nli_deterministic_override,
)

ROOT = Path(__file__).resolve().parents[1]
PROOF = ROOT / "proofs" / "RebarZeroHallucination.lean"
LEAN = shutil.which("lean") or str(Path.home() / ".elan" / "bin" / "lean")

HARNESS = r"""
import RebarZeroHallucination
open RebarZeroHallucination

partial def main : IO Unit := do
  let rec loop (h : IO.FS.Stream) : IO Unit := do
    let row ← h.getLine
    if row.isEmpty then return
    let row := (row.splitOn "\n").headD ""
    match row.splitOn "\t" with
    | ["RERANK", kStr, pairsStr] =>
      let pairs := if pairsStr.isEmpty then [] else pairsStr.splitOn ","
      let archive := (List.range pairs.length).map fun id =>
        (⟨id, []⟩ : EvidenceItem)
      let scores := pairs.map fun p =>
        ((p.splitOn ":")[1]?).getD "0" |>.toNat!
      let score : EvidenceItem → Nat := fun e => scores.getD e.docId 0
      let out := rerank archive score kStr.toNat!
      if out.isEmpty then IO.println "-" else
        IO.println (String.intercalate "," (out.map fun e => toString e.docId))
    | ["SLICE", startStr, stopStr, src] =>
      let s := extractSpan src.toList startStr.toNat! stopStr.toNat!
      IO.println (String.ofList s)
    | ["NLI", qneg, evneg, qyear, eyear, entails] =>
      let qp : QueryPolarity := if qneg == "1" then .negative else .affirmative
      let ep : EvidencePolarity := if evneg == "1" then .negated else .affirmative
      let yr (s : String) : Option Nat := if s == "none" then none else some s.toNat!
      let inp : NliGateInput := {
        queryPolarity := qp, evidencePolarity := ep,
        queryYear := yr qyear, evidenceYear := yr eyear,
        nliEntails := entails == "1" }
      IO.println (match nliGate inp with
        | .accepted => "accepted"
        | .rejected_contradiction => "rejected")
    | ["ROUTE", cond, margin, threshold, perm, confirmed, mutating] =>
      let action : ToolAction := if mutating == "1" then .mutateState 0 else .readOnly 0
      let inp : RoutingInput := {
        proposedAction := action, confidenceMargin := margin.toNat!,
        marginThreshold := threshold.toNat!, isConditional := cond == "1",
        hasWritePermission := perm == "1", isConfirmed := confirmed == "1" }
      IO.println (match routeTool inp with
        | .abstain => "abstain"
        | .execute _ => "execute")
    | _ => IO.println "bad"
    loop h
  loop (← IO.getStdin)
"""


def _lean_batch(lines: list[str]) -> list[str]:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        olean = tmp_path / "RebarZeroHallucination.olean"
        subprocess.run(
            [LEAN, "-o", str(olean), str(PROOF)],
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
            env={**__import__("os").environ, "LEAN_PATH": str(tmp_path)},
        )
        if proc.returncode != 0:
            raise AssertionError(proc.stdout + proc.stderr)
        return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def test_zero_rerank_extract_nli_and_route_differential():
    rng = random.Random(20261231)
    rerank_lines, rerank_expected = [], []
    reranker = LexicalReranker()
    words = ["alpha", "beta", "gamma", "delta", "omega"]
    for _ in range(80):
        n = rng.randint(0, 8)
        texts = [" ".join(rng.choices(words, k=rng.randint(1, 6))) for _ in range(n)]
        query = " ".join(rng.choices(words, k=rng.randint(1, 3)))
        source_spans = [
            EvidenceSpan(f"s{i}", "doc", text, rng.random()) for i, text in enumerate(texts)
        ]
        all_ranked = reranker.rerank(query, source_spans, top_k=n) if n else []
        scores = {int(r.span.span_id[1:]): max(0, round(r.rerank_score * 1_000_000))
                  for r in all_ranked}
        pairs = ",".join(f"{i}:{scores.get(i, 0)}" for i in range(n)) or ""
        k = rng.randint(0, n + 2)
        rerank_lines.append(f"RERANK\t{k}\t{pairs}")
        expected = reranker.rerank(query, source_spans, top_k=k) if n else []
        rerank_expected.append(
            ",".join(str(int(r.span.span_id[1:])) for r in expected) or "-"
        )
    assert _lean_batch(rerank_lines) == rerank_expected
    assert any(e != "-" for e in rerank_expected) and any(e == "-" for e in rerank_expected)

    slice_lines, slice_expected = [], []
    for _ in range(80):
        source = " ".join(rng.choices(["ab", "cd", "ef", "gh"], k=rng.randint(2, 10))) + "."
        pool = spans([source])
        if not pool:
            continue
        pick = rng.randrange(len(pool))
        chosen = reply([source], pool, [pick])
        if not chosen:
            continue
        line = chosen[0][1]
        span = pool[pick]
        slice_lines.append(f"SLICE\t{span.start}\t{span.start + span.length}\t{source}")
        slice_expected.append(line)
    assert len(slice_lines) >= 50
    assert _lean_batch(slice_lines) == slice_expected

    nli_lines, nli_expected = [], []
    predicates = [
        ("paid", "not paid"), ("approved", "not approved"),
        ("shipped", "not shipped"), ("completed", "not completed"),
    ]
    neural_configs = [
        ("entails", (0.85, 0.05, 0.10)),
        ("contradicts", (0.05, 0.85, 0.10)),
        ("insufficient", (0.05, 0.10, 0.85)),
    ]
    seen_labels = {"accepted": 0, "rejected": 0}
    for _ in range(120):
        aff, neg = rng.choice(predicates)
        ev_neg, cl_neg = rng.choice([True, False]), rng.choice([True, False])
        ev_year = cl_year = None
        if rng.choice([True, False]):
            ev_year = rng.randint(2018, 2026)
            cl_year = ev_year if rng.random() < 0.5 else ev_year + rng.choice([-1, 1])
        ev_text = f"Invoice 42 was {neg if ev_neg else aff}" + (
            f" in {ev_year}." if ev_year else "."
        )
        cl_text = f"Invoice 42 was {neg if cl_neg else aff}" + (
            f" in {cl_year}." if cl_year else "."
        )
        neural, (p_ent, p_con, p_ins) = rng.choice(neural_configs)
        out = verify_nli_deterministic_override(ev_text, cl_text, p_ent, p_con, p_ins)
        py_label = (
            "contradicts" if out[1] >= max(out[0], out[2])
            else "entails" if out[0] >= out[2] else "insufficient"
        )
        focus = _best_overlapping_sentence(ev_text.strip(), cl_text.strip())
        ev_neg_fact = bool(_EXPLICIT_NEG_RE.search(focus)) or bool(_NEG_STATE_RE.search(focus))
        cl_toks = _tokens(cl_text)
        cl_neg_fact = bool(_EXPLICIT_NEG_RE.search(cl_text)) or (
            bool(_NEG_STATE_RE.search(cl_text))
            and not bool(_predicate_family_hit(cl_toks))
        )
        qy = str(cl_year) if cl_year else "none"
        ey = str(ev_year) if ev_year else "none"
        nli_lines.append(
            f"NLI\t{int(cl_neg_fact)}\t{int(ev_neg_fact)}\t{qy}\t{ey}\t"
            f"{int(neural == 'entails')}"
        )
        expected = "accepted" if py_label == "entails" else "rejected"
        seen_labels[expected] += 1
        nli_expected.append(expected)
    assert _lean_batch(nli_lines) == nli_expected
    assert seen_labels["accepted"] > 0 and seen_labels["rejected"] > 0

    route_lines, route_expected = [], []
    conditional_phrases = ["if you can edit it", "when you edit it", "edit it", "please edit it"]
    confirm_phrases = ["yes", "confirm", "no", "yes please"]
    seen_route = {"abstain": 0, "execute": 0}
    for _ in range(160):
        action = rng.choice(["edit", "read"])
        text = rng.choice(conditional_phrases + ["read it"])
        conditional = _is_conditional_write(text.lower(), action)
        confirmed = pure_confirm(rng.choice(confirm_phrases))
        permission = rng.choice([True, False])
        margin, threshold = rng.randint(0, 8), rng.randint(0, 8)
        mutating = action == "edit"
        route_lines.append(
            f"ROUTE\t{int(conditional)}\t{margin}\t{threshold}\t{int(permission)}\t"
            f"{int(confirmed)}\t{int(mutating)}"
        )
        if conditional:
            decision = "abstain"
        elif margin < threshold:
            decision = "abstain"
        elif not mutating:
            decision = "execute"
        elif not permission:
            decision = "abstain"
        elif not confirmed:
            decision = "abstain"
        else:
            decision = "execute"
        seen_route[decision] += 1
        route_expected.append(decision)
    assert _lean_batch(route_lines) == route_expected
    assert seen_route["abstain"] > 0 and seen_route["execute"] > 0
