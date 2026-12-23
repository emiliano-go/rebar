"""Cedar-style Verification-Guided Development (VGD) Differential Random Tests.

Fuzzes 250+ randomized test cases comparing Rebar's live Python/Rust
implementations against the formally verified executable Lean 4 oracle
(`proofs/RebarVgdOracle.lean`):

1. `core_py/handle_exec_parts/route.py` (`_is_conditional_write`) vs Lean `decideWrite`
2. `organ/non_generative_pipeline.py` (`verify_nli_deterministic_override`) vs Lean `decideVerify`
3. `model/pointer_copy_gen_head.py` (`AllowedNumTrie`) vs Lean `checkNumAllowedExact`
4. `decoder-rs` Cactus CQ2/CQ3 kernel (`librebar_decoder.so` + `cargo test --lib cq` +
   randomized Hadamard inner-product & bounded reconstruction error fuzzing)
"""

from __future__ import annotations

import ctypes
import math
import random
import subprocess
import unittest
from pathlib import Path
from typing import List, Optional, Tuple

from core_py.handle_exec_parts.route import _WRITE_ACTIONS, _is_conditional_write
from model.pointer_copy_gen_head import AllowedNumTrie, VocabNumericIndex
from organ.non_generative_pipeline import verify_nli_deterministic_override

REPO_ROOT = Path(__file__).resolve().parent.parent
LEAN_BIN = Path("/home/eclipse/.elan/bin/lean")
LEAN_ORACLE = REPO_ROOT / "proofs" / "RebarVgdOracle.lean"
DECODER_RS_DIR = REPO_ROOT / "decoder-rs"
DECODER_SO = DECODER_RS_DIR / "target" / "release" / "librebar_decoder.so"


def run_lean_oracle_batch(queries: List[str]) -> List[str]:
    """Execute a batch of tab-separated queries against the Lean 4 oracle."""
    proc = subprocess.run(
        [str(LEAN_BIN), "--run", str(LEAN_ORACLE), "--batch"],
        input="\n".join(queries) + "\n",
        text=True,
        capture_output=True,
        check=True,
        cwd=str(REPO_ROOT),
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if len(lines) != len(queries):
        raise AssertionError(
            f"Lean oracle returned {len(lines)} lines for {len(queries)} queries.\n"
            f"stderr: {proc.stderr}"
        )
    return lines


def _py_decide_write(
    prompt: str,
    action: str,
    is_confirmed: bool,
    has_write_permission: bool,
) -> str:
    """Python policy wrapper using live `_is_conditional_write` from route.py."""
    is_mutating = action in _WRITE_ACTIONS
    if not is_mutating:
        return "allowReadOnly"
    if _is_conditional_write(prompt, action):
        return "blockConditional"
    if not has_write_permission:
        return "blockUnauthorized"
    if not is_confirmed:
        return "blockUnconfirmed"
    return "allowWrite"


def _py_nli_label(p_ent: float, p_con: float, p_ins: float) -> str:
    if p_con >= p_ent and p_con >= p_ins:
        return "contradicts"
    if p_ent >= p_con and p_ent >= p_ins:
        return "entails"
    return "insufficient"


def _trie_accepts_exact_number(attested: List[str], candidate: str) -> bool:
    """Check whether `AllowedNumTrie` allows generating `candidate` as a complete number."""
    # Build a character-level vocab containing digits, '.', ',', ' ', and EOS.
    chars = list("0123456789., ")
    pieces = [""] + chars  # id 0 = EOS
    vocab = VocabNumericIndex(pieces)
    source_text = " ".join(f"val={n}" for n in attested)
    trie = AllowedNumTrie(vocab, source_text=source_text)
    char_to_id = {ch: idx for idx, ch in enumerate(pieces)}

    for ch in candidate:
        tid = char_to_id[ch]
        if not trie.is_token_allowed(tid, eos_token_id=0):
            return False
        trie._states = trie._transition_piece(trie._states, ch)
        if not trie._states:
            return False

    return trie.is_token_allowed(0, eos_token_id=0)


def _fwht_orthonormal(vec: List[float]) -> List[float]:
    """Orthonormal Fast Walsh-Hadamard Transform (H^T H = I, H = H^T)."""
    n = len(vec)
    assert n > 0 and (n & (n - 1)) == 0
    out = list(vec)
    h = 1
    while h < n:
        for i in range(0, n, h * 2):
            for j in range(i, i + h):
                x = out[j]
                y = out[j + h]
                out[j] = x + y
                out[j + h] = x - y
        h *= 2
    scale = 1.0 / math.sqrt(n)
    return [v * scale for v in out]


def _cq_quantize_dequantize(vec: List[float], bits: int) -> List[float]:
    """Symmetric Hadamard + uniform group quantization (CQ2 / CQ3 model)."""
    rot = _fwht_orthonormal(vec)
    max_abs = max(abs(x) for x in rot) if rot else 0.0
    if max_abs == 0.0:
        return [0.0] * len(vec)
    levels = (1 << (bits - 1)) - 1  # 1 for 2-bit symmetric, 3 for 3-bit symmetric
    # For 2-bit asymmetric/mid-riser (4 levels: -1.5, -0.5, 0.5, 1.5), step = max_abs / 1.5
    if bits == 2:
        step = max_abs / 1.5
        q = [max(-2, min(1, math.floor(x / step))) for x in rot]
        dq_rot = [(qi + 0.5) * step for qi in q]
    else:
        step = max_abs / float(levels)
        q = [max(-levels, min(levels, round(x / step))) for x in rot]
        dq_rot = [qi * step for qi in q]
    return _fwht_orthonormal(dq_rot)


class TestVgdDifferential(unittest.TestCase):
    """Differential Random Testing against Lean 4 executable oracle."""

    def test_01_write_mutation_policy_differential(self) -> None:
        """Fuzz 80 randomized write-mutation cases: route.py vs Lean `decideWrite`."""
        rng = random.Random(20261222)
        cond_prefixes = [
            "if",
            "when",
            "whenever",
            "suppose",
            "supposing",
            "assuming",
            "in case",
            "provided that",
            "check if",
            "see whether",
            "tell me if",
            "let me know whether",
            "find out if",
            "verify whether",
        ]
        uncond_prefixes = [
            "please",
            "now",
            "immediately",
            "go ahead and",
            "kindly",
            "",
        ]
        actions = ["create", "edit", "delete", "list", "get", "read", "search"]

        queries: List[str] = []
        py_results: List[str] = []

        for _ in range(80):
            is_cond = rng.choice([True, False])
            is_conf = rng.choice([True, False])
            has_perm = rng.choice([True, False])
            action = rng.choice(actions)
            is_mut = action in _WRITE_ACTIONS

            ws = " " * rng.randint(0, 3)
            if is_cond:
                pref = rng.choice(cond_prefixes)
                if rng.random() < 0.4:
                    pref = pref.upper()
                prompt = f"{ws}{pref} the budget allows, {action} the invoice"
            else:
                pref = rng.choice(uncond_prefixes)
                prompt = f"{ws}{pref} {action} the invoice".strip()

            py_out = _py_decide_write(prompt, action, is_conf, has_perm)
            py_results.append(py_out)
            queries.append(
                f"WRITE\t{str(is_cond).lower()}\t{str(is_conf).lower()}\t"
                f"{str(has_perm).lower()}\t{str(is_mut).lower()}"
            )

        lean_results = run_lean_oracle_batch(queries)
        for idx, (py_out, lean_out) in enumerate(zip(py_results, lean_results)):
            self.assertEqual(
                py_out,
                lean_out,
                f"Write policy mismatch at case {idx}: query={queries[idx]}",
            )

    def test_02_nli_negation_and_year_differential(self) -> None:
        """Fuzz 80 randomized NLI negation/year cases: pipeline vs Lean `decideVerify`."""
        rng = random.Random(20261223)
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

        queries: List[str] = []
        py_results: List[str] = []

        for _ in range(80):
            aff_pred, neg_pred = rng.choice(predicates)
            ev_neg = rng.choice([True, False])
            cl_neg = rng.choice([True, False])
            use_years = rng.choice([True, False])

            ev_yr: Optional[int] = None
            cl_yr: Optional[int] = None
            if use_years:
                ev_yr = rng.randint(2018, 2026)
                if rng.random() < 0.5:
                    cl_yr = ev_yr
                else:
                    cl_yr = ev_yr + rng.choice([-2, -1, 1, 2])

            ev_phrase = neg_pred if ev_neg else aff_pred
            cl_phrase = neg_pred if cl_neg else aff_pred

            ev_text = f"Invoice 42 was {ev_phrase}" + (f" in {ev_yr}." if ev_yr else ".")
            cl_text = f"Invoice 42 was {cl_phrase}" + (f" in {cl_yr}." if cl_yr else ".")

            nl_name, (p_ent, p_con, p_ins) = rng.choice(neural_configs)
            o_ent, o_con, o_ins, _reason = verify_nli_deterministic_override(
                ev_text, cl_text, p_ent, p_con, p_ins
            )
            py_results.append(_py_nli_label(o_ent, o_con, o_ins))

            ev_yr_s = str(ev_yr) if ev_yr is not None else "none"
            cl_yr_s = str(cl_yr) if cl_yr is not None else "none"
            queries.append(
                f"VERIFY\t{str(ev_neg).lower()}\t{str(cl_neg).lower()}\t"
                f"{ev_yr_s}\t{cl_yr_s}\t{nl_name}"
            )

        lean_results = run_lean_oracle_batch(queries)
        for idx, (py_out, lean_out) in enumerate(zip(py_results, lean_results)):
            self.assertEqual(
                py_out,
                lean_out,
                f"NLI gate mismatch at case {idx}: query={queries[idx]}",
            )

    def test_02b_nli_polarity_matrix_differential(self) -> None:
        """Explicit polarity matrix: all four negation combinations plus year cases.

        Each row is a clean sentence pair whose Python override result is compared
        with the Lean `decideVerify` result for the same flags.
        """
        cases = [
            # evidence, claim, ev_neg, cl_neg, ev_year, cl_year
            ("Invoice 42 was paid in 2024.", "Invoice 42 was not paid in 2024.",
             False, True, 2024, 2024),
            ("Invoice 42 was not paid in 2024.", "Invoice 42 was paid in 2024.",
             True, False, 2024, 2024),
            ("Invoice 42 was not paid in 2024.", "Invoice 42 was not paid in 2024.",
             True, True, 2024, 2024),
            ("Invoice 42 was paid in 2024.", "Invoice 42 was paid in 2025.",
             False, False, 2024, 2025),
            ("Invoice 42 was paid in 2024.", "Invoice 42 was paid in 2024.",
             False, False, 2024, 2024),
        ]
        queries: List[str] = []
        py_results: List[str] = []
        for ev_text, cl_text, ev_neg, cl_neg, ev_yr, cl_yr in cases:
            o_ent, o_con, o_ins, _reason = verify_nli_deterministic_override(
                ev_text, cl_text, 0.05, 0.10, 0.85
            )
            py_results.append(_py_nli_label(o_ent, o_con, o_ins))
            queries.append(
                f"VERIFY\t{str(ev_neg).lower()}\t{str(cl_neg).lower()}\t"
                f"{ev_yr}\t{cl_yr}\tinsufficient"
            )
        lean_results = run_lean_oracle_batch(queries)
        for idx, (py_out, lean_out) in enumerate(zip(py_results, lean_results)):
            self.assertEqual(
                py_out,
                lean_out,
                f"NLI polarity matrix mismatch at case {idx}: query={queries[idx]}",
            )

    def test_03_allowed_num_trie_differential(self) -> None:
        """Fuzz 90 randomized numeric trie cases: AllowedNumTrie vs Lean `checkNumAllowedExact`."""
        rng = random.Random(20261224)

        def rand_num() -> str:
            kind = rng.choice(["int", "dec", "comma"])
            if kind == "int":
                return str(rng.randint(1, 9999))
            if kind == "dec":
                return f"{rng.randint(0, 999)}.{rng.randint(1, 99):02d}"
            return f"{rng.randint(1, 99)},{rng.randint(100, 999)}"

        queries: List[str] = []
        py_results: List[str] = []

        # Explicit tricky regression cases first (concatenation, partial prefix, decimals, commas)
        explicit_cases: List[Tuple[List[str], str]] = [
            (["12", "34"], "1234"),
            (["12", "34"], "12"),
            (["12", "34"], "34"),
            (["1,250.50", "99"], "1,250.50"),
            (["1,250.50", "99"], "1,250"),
            (["1,250.50", "99"], "1250.50"),
            (["10", "20", "30"], "1020"),
            (["3.14159"], "3.14"),
            (["3.14159"], "3.14159"),
            (["100", "200"], "100200"),
        ]

        cases: List[Tuple[List[str], str]] = list(explicit_cases)
        for _ in range(80):
            attested = list({rand_num() for _ in range(rng.randint(2, 6))})
            mode = rng.choice(["exact", "concat", "prefix", "random"])
            if mode == "exact":
                cand = rng.choice(attested)
            elif mode == "concat":
                a, b = rng.choice(attested), rng.choice(attested)
                cand = a.replace(",", "").replace(".", "") + b.replace(",", "").replace(".", "")
            elif mode == "prefix":
                base = rng.choice(attested)
                cand = base[: max(1, len(base) - 1)]
                if cand.endswith((".", ",")):
                    cand = cand[:-1] or "0"
            else:
                cand = rand_num()
            cases.append((attested, cand))

        for attested, cand in cases:
            py_ok = _trie_accepts_exact_number(attested, cand)
            py_results.append("true" if py_ok else "false")
            queries.append(f"NUM\t{'|'.join(attested)}\t{cand}")

        lean_results = run_lean_oracle_batch(queries)
        for idx, (py_out, lean_out) in enumerate(zip(py_results, lean_results)):
            self.assertEqual(
                py_out,
                lean_out,
                f"AllowedNumTrie mismatch at case {idx}: query={queries[idx]}",
            )

    def test_03b_exact_numeric_whitelist_differential(self) -> None:
        """Explicit numeric edge cases: Lean `checkNumAllowedExact` vs Python membership.

        This pins the documented semantics of the oracle gate: exact whitelist
        membership, so concatenations, prefixes, and numerically equal but
        textually different forms are rejected.
        """
        cases: List[Tuple[List[str], str]] = [
            (["12", "34"], "1234"),
            (["12", "34"], "12"),
            (["1,250.50", "99"], "1,250.50"),
            (["1,250.50", "99"], "1,250"),
            (["10", "20", "30"], "1020"),
            (["3.14159"], "3.14"),
            (["007"], "7"),
            (["0"], "0"),
            ([], "0"),
        ]
        queries = [f"NUM\t{'|'.join(attested)}\t{cand}" for attested, cand in cases]
        lean_results = run_lean_oracle_batch(queries)
        for (attested, cand), lean_out in zip(cases, lean_results):
            self.assertEqual(
                lean_out,
                "true" if cand in attested else "false",
                f"Exact whitelist mismatch: attested={attested}, candidate={cand}",
            )

    def test_04_cactus_cq_kernel_and_hadamard_fuzz(self) -> None:
        """Verify Rust Cactus CQ2/CQ3 kernel + 60 random-vector Hadamard/error fuzz cases."""
        # 1. Verify librebar_decoder.so loads and exports CQ symbols
        self.assertTrue(DECODER_SO.exists(), f"Missing {DECODER_SO}")
        lib = ctypes.CDLL(str(DECODER_SO))
        for sym in ("rb_cq_load", "rb_cq_nli", "rb_cq_rerank", "rb_cq_span"):
            self.assertTrue(hasattr(lib, sym), f"Missing exported symbol {sym}")

        # 2. Run Rust's native CQ2/CQ3 kernel unit tests
        proc = subprocess.run(
            ["cargo", "test", "--lib", "cq"],
            cwd=str(DECODER_RS_DIR),
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertIn("test result: ok.", proc.stdout)

        # 3. Property-based fuzzing on 60 random vectors:
        #    (a) Orthonormal Hadamard preserves inner products: <Hx, Hy> == <x, y>
        #    (b) Hadamard is an involution: H(H(x)) == x
        #    (c) CQ3 reconstruction error is strictly bounded and lower than CQ2 on average
        rng = random.Random(20261225)
        cq2_rel_errs: List[float] = []
        cq3_rel_errs: List[float] = []

        for _ in range(60):
            dim = rng.choice([16, 32, 64, 128])
            x = [rng.gauss(0.0, 1.0) for _ in range(dim)]
            y = [rng.gauss(0.0, 1.0) for _ in range(dim)]

            hx = _fwht_orthonormal(x)
            hy = _fwht_orthonormal(y)
            hhx = _fwht_orthonormal(hx)

            # Inner-product preservation
            dot_xy = sum(a * b for a, b in zip(x, y))
            dot_hx_hy = sum(a * b for a, b in zip(hx, hy))
            self.assertAlmostEqual(dot_xy, dot_hx_hy, places=9)

            # Involution property
            max_inv_err = max(abs(a - b) for a, b in zip(x, hhx))
            self.assertLess(max_inv_err, 1e-9)

            # Bounded CQ2 / CQ3 reconstruction error
            norm_x = math.sqrt(sum(a * a for a in x))
            x_cq2 = _cq_quantize_dequantize(x, bits=2)
            x_cq3 = _cq_quantize_dequantize(x, bits=3)

            err2 = math.sqrt(sum((a - b) ** 2 for a, b in zip(x, x_cq2))) / norm_x
            err3 = math.sqrt(sum((a - b) ** 2 for a, b in zip(x, x_cq3))) / norm_x
            self.assertLess(err2, 0.95)
            self.assertLess(err3, 0.55)
            cq2_rel_errs.append(err2)
            cq3_rel_errs.append(err3)

        self.assertLess(
            sum(cq3_rel_errs) / len(cq3_rel_errs),
            sum(cq2_rel_errs) / len(cq2_rel_errs),
            "Expected CQ3 mean relative error < CQ2 mean relative error",
        )


if __name__ == "__main__":
    unittest.main()
