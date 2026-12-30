"""Differential tests for the VGD Lean oracle against live Python."""
from __future__ import annotations

import random
import shutil
import subprocess
from pathlib import Path

import pytest

from core_py.handle_exec_parts.route import _WRITE_ACTIONS, _is_conditional_write
from core_py.shared import pure_confirm
from organ.non_generative_pipeline import (
    _EXPLICIT_NEG_RE,
    _NEG_STATE_RE,
    _SENT_SPLIT_RE,
    _best_overlapping_sentence,
    _context_stems,
    _entity_tokens,
    _extract_dates,
    _predicate_family_hit,
    _stem_tokens,
    _tokens,
    _value_mentions,
    verify_nli_deterministic_override,
)
from organ.pointer_copy_runtime import check_num_allowed_exact

PROOF = Path(__file__).resolve().parents[1] / "proofs" / "RebarVgdOracle.lean"
LEAN = shutil.which("lean") or str(Path.home() / ".elan" / "bin" / "lean")


def _run_batch(queries: list[str]) -> list[str]:
    proc = subprocess.run(
        [LEAN, "--run", str(PROOF), "--batch"],
        input="\n".join(queries) + "\n",
        text=True,
        capture_output=True,
        check=True,
        timeout=45,
    )
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert len(lines) == len(queries), proc.stderr
    return lines


def _decide_write(
    is_conditional: bool,
    confirmed: bool,
    permission: bool,
    mutating: bool,
) -> str:
    if not mutating:
        return "allowReadOnly"
    if is_conditional:
        return "blockConditional"
    if not permission:
        return "blockUnauthorized"
    if not confirmed:
        return "blockUnconfirmed"
    return "allowWrite"


def _label(p_ent: float, p_con: float, p_ins: float) -> str:
    if p_con >= p_ent and p_con >= p_ins:
        return "contradicts"
    if p_ent >= p_con and p_ent >= p_ins:
        return "entails"
    return "insufficient"


def _same_context(evidence: str, claim: str) -> bool:
    mentions = _value_mentions(claim)
    context = _context_stems(claim, mentions)
    entities = _entity_tokens(claim)
    for sentence in (s.strip() for s in _SENT_SPLIT_RE.split(evidence) if s.strip()):
        stems = _context_stems(sentence, _value_mentions(sentence))
        if context & stems and (not entities or entities & _tokens(sentence)):
            return True
    return False


def _nli_query(evidence: str, claim: str, neural: str) -> str:
    focus = _best_overlapping_sentence(evidence.strip(), claim.strip())
    related = bool(
        _predicate_family_hit(_tokens(claim)) & _predicate_family_hit(_tokens(focus))
    ) or bool(_stem_tokens(claim) & _stem_tokens(focus))
    same = _same_context(evidence, claim)
    ev_years = sorted(_extract_dates(evidence)[0])
    cl_years = sorted(_extract_dates(claim)[0])
    ev_neg = bool(_EXPLICIT_NEG_RE.search(focus)) or bool(_NEG_STATE_RE.search(focus))
    cl_neg = bool(_EXPLICIT_NEG_RE.search(claim)) or (
        bool(_NEG_STATE_RE.search(claim))
        and not bool(_predicate_family_hit(_tokens(claim)))
    )
    def years(values):
        return ",".join(map(str, values)) if values else "none"
    return (
        f"VERIFY\t{str(ev_neg).lower()}\t{str(cl_neg).lower()}\t"
        f"{str(related).lower()}\t{str(same).lower()}\t"
        f"{years(ev_years)}\t{years(cl_years)}\t{neural}"
    )


@pytest.mark.skipif(not Path(LEAN).is_file(), reason="Lean is not installed")
def test_vgd_write_and_parser_differential():
    subprocess.run([LEAN, str(PROOF)], check=True, timeout=45)
    rng = random.Random(20261230)
    queries, expected = [], []
    for _ in range(120):
        conditional = rng.choice([True, False])
        confirmed = rng.choice([True, False])
        permission = rng.choice([True, False])
        action = rng.choice(["create", "edit", "delete", "read"])
        mutating = action in _WRITE_ACTIONS
        queries.append(
            f"WRITE\t{str(conditional).lower()}\t{str(confirmed).lower()}\t"
            f"{str(permission).lower()}\t{str(mutating).lower()}"
        )
        expected.append(_decide_write(conditional, confirmed, permission, mutating))
    assert _run_batch(queries) == expected
    counts = {label: expected.count(label) for label in set(expected)}
    assert len(counts) == 5 and all(counts.values()), counts
    assert pure_confirm("yes") and pure_confirm("confirm")
    assert not pure_confirm("yes but also change it")
    assert _is_conditional_write("if the invoice is paid, edit it", "edit")
    bad = [
        "WRITE\ttrue\ttrue\ttrue\tmaybe",
        "VERIFY\ttrue\tfalse\ttrue\ttrue\t20x4\tnone\tinsufficient",
        "VERIFY\ttrue\tfalse\ttrue\ttrue\tnone\tnone\tbogus",
        "VERIFY\tmaybe\tfalse\ttrue\ttrue\tnone\tnone\tinsufficient",
        "UNKNOWN\t1\t2\t3",
    ]
    assert _run_batch(bad) == ["ERROR:invalid_query"] * len(bad)


@pytest.mark.skipif(not Path(LEAN).is_file(), reason="Lean is not installed")
def test_vgd_nli_and_numeric_differential():
    rng = random.Random(71)
    predicates = [
        ("paid", "not paid"),
        ("approved", "not approved"),
        ("shipped", "not shipped"),
        ("completed", "not completed"),
        ("signed", "not signed"),
    ]
    neural_configs = [
        ("entails", (0.85, 0.05, 0.10)),
        ("contradicts", (0.05, 0.85, 0.10)),
        ("insufficient", (0.05, 0.10, 0.85)),
    ]
    queries, expected = [], []
    for _ in range(80):
        aff, neg = rng.choice(predicates)
        ev_neg, cl_neg = rng.choice([True, False]), rng.choice([True, False])
        ev_yr = cl_yr = None
        if rng.choice([True, False]):
            ev_yr = rng.randint(2018, 2026)
            cl_yr = ev_yr if rng.random() < 0.5 else ev_yr + rng.choice([-2, -1, 1, 2])
        ev_text = f"Invoice 42 was {neg if ev_neg else aff}" + (f" in {ev_yr}." if ev_yr else ".")
        cl_text = f"Invoice 42 was {neg if cl_neg else aff}" + (f" in {cl_yr}." if cl_yr else ".")
        neural, (p_ent, p_con, p_ins) = rng.choice(neural_configs)
        o = verify_nli_deterministic_override(ev_text, cl_text, p_ent, p_con, p_ins)
        expected.append(_label(o[0], o[1], o[2]))
        queries.append(_nli_query(ev_text, cl_text, neural))
    for _ in range(60):
        subj = rng.choice(["Invoice 42", "The contract"])
        pred = rng.choice(["paid", "approved"])
        ev_years = rng.sample([2018, 2019, 2024, 2025], rng.randint(0, 2))
        cl_years = rng.sample([2018, 2019, 2024, 2025], rng.randint(0, 2))
        ev_text = f"{subj} was {pred}" + "".join(f" in {y}" for y in ev_years) + "."
        cl_text = f"{subj} was {pred}" + "".join(f" in {y}" for y in cl_years) + "."
        neural, (p_ent, p_con, p_ins) = rng.choice(neural_configs)
        o = verify_nli_deterministic_override(ev_text, cl_text, p_ent, p_con, p_ins)
        expected.append(_label(o[0], o[1], o[2]))
        queries.append(_nli_query(ev_text, cl_text, neural))
    assert _run_batch(queries) == expected
    assert {"entails", "contradicts", "insufficient"} <= set(expected)
    rng = random.Random(73)
    num_queries, num_expected = [], []
    for _ in range(80):
        attested = [str(rng.randint(0, 999)) for _ in range(rng.randint(0, 4))]
        generated = rng.choice(attested + [str(rng.randint(0, 9999))])
        num_queries.append("NUM\t" + "|".join(attested) + "\t" + generated)
        num_expected.append(str(check_num_allowed_exact(attested, generated)).lower())
    assert _run_batch(num_queries) == num_expected
    assert num_expected.count("true") > 0 and num_expected.count("false") > 0
    assert check_num_allowed_exact(["12"], "12.34") is False
    assert check_num_allowed_exact(["12.34"], "12.34") is True
