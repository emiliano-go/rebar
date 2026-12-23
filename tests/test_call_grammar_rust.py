"""Parity tests: Rust ``CallGrammar`` mask vs the Python reference FSM."""

from __future__ import annotations

import os
import random
import unittest
from unittest import mock

from model.call_grammar_rust import RustCallGrammar, rust_grammar_available
from model.pointer_copy_gen_head import (
    CallGrammar,
    CallGrammarSpec,
    ToolParam,
    ToolSpec,
)

# Deliberately nasty pieces: empty, whitespace runs, quotes, escapes, brackets,
# multi-char tokens crossing state boundaries, unicode digits.
PARITY_PIECES = [
    "", "<pad>", "<eos>", "<call>", "</call>", "<none>", " ", "\n", "\t", "  ",
    "@0", "@1", "fn", "other", "arg", "color", "count", "flag", "obj",
    "(", ")", "(", ")", "=", ",", ":", "'", '"', "\\", "\\'", "\\\"",
    "'x'", '"y"', "'", "'a'", '"b"', "{", "}", "[", "]", "{{", "}}", "}}}",
    ")))", "42", "9", "3.14", "1,2", "-", "--", "True", "False", "None",
    "abc", "x y", "x,y", "é", "²", "½", "٣", "<", ">", "/", "call", "'>",
    "'c'", "'f'", "'red'", "'blue'", " 42", "42,", "='", "0", "1",
]


def _spec(pieces=None, query="weather in Paris 42 degrees, 3.14 and 1,2"):
    tools = [
        ToolSpec("fn", (
            ToolParam("arg", ("string",), required=True),
            ToolParam("color", ("string",), enum=("red", "blue")),
            ToolParam("count", ("integer", "number")),
            ToolParam("flag", ("boolean", "null")),
            ToolParam("obj", ("object",)),
        )),
        ToolSpec("other"),
    ]
    return CallGrammarSpec(
        tools=tools,
        pieces=list(PARITY_PIECES if pieces is None else pieces),
        query_text=query,
        eos_token_id=2,
    )


@unittest.skipUnless(rust_grammar_available(), "librebar_decoder.so grammar ABI not built")
class TestRustCallGrammarParity(unittest.TestCase):
    def assert_same(self, py: CallGrammar, rs: RustCallGrammar, where: str,
                    pieces: list[str] | None = None) -> None:
        pieces = PARITY_PIECES if pieces is None else pieces
        a = py.get_blocked_mask(eos_token_id=2).tolist()
        b = rs.get_blocked_mask(eos_token_id=2).tolist()
        if a != b:
            diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y][:10]
            detail = [
                (i, pieces[i], a[i], b[i]) for i in diff
            ]
            self.fail(
                f"mask mismatch at {where}: phase py={py.phase_name} "
                f"rs={rs.phase_name}, first diffs (id, piece, py, rs)={detail}")
        self.assertEqual(py.phase_name, rs.phase_name, where)
        self.assertEqual(py.is_complete(), rs.is_complete(), where)

    def _pair(self) -> tuple[CallGrammar, RustCallGrammar]:
        spec = _spec()
        return CallGrammar(spec), RustCallGrammar(spec)

    def _take(self, py: CallGrammar, rs: RustCallGrammar, text: str) -> None:
        tid = PARITY_PIECES.index(text)
        self.assert_same(py, rs, f"before {text!r}")
        self.assertIn(tid, py.allowed_token_ids(eos_token_id=2),
                      f"{text!r} should be allowed")
        py.advance(tid)
        rs.advance(tid)

    def test_scripted_call_matches_through_every_phase(self) -> None:
        py, rs = self._pair()
        for text in [
            "<call>", " ", "@0", "(", "arg", "=", "'a'", ",",
            "color", "=", "'red'", ",", "count", "=", "42", ",",
            "flag", "=", "True", ",", "obj", "=", "{", "}", ")",
            "</call>",
        ]:
            self._take(py, rs, text)
        self.assertTrue(py.is_complete())
        self.assertTrue(rs.is_complete())

    def test_scripted_index_and_exact_name(self) -> None:
        py, rs = self._pair()
        for text in ["<call>", "@1", "(", ")"]:
            self._take(py, rs, text)
        self._take(py, rs, "</call>")
        for text in ["<call>", "fn", "(", "arg", "=", "'x'", ")"]:
            self._take(py, rs, text)

    def test_random_allowed_walk_matches(self) -> None:
        rng = random.Random(11)
        py, rs = self._pair()
        for _ in range(60):
            self.assert_same(py, rs, "random walk")
            allowed = [int(i) for i in (~py.get_blocked_mask(eos_token_id=2))
                       .nonzero(as_tuple=False).flatten().tolist()]
            if 2 in allowed and rng.random() < 0.1:
                break  # EOS is legal only at a terminal state
            tid = rng.choice(allowed)
            py.advance(tid)
            rs.advance(tid)

    def test_eos_override_and_completion(self) -> None:
        py, rs = self._pair()
        for text in ["<call>", "@1", "(", ")"]:
            self._take(py, rs, text)
        # At close_lit the block is not complete yet: EOS stays blocked.
        self.assertEqual(py.get_blocked_mask(eos_token_id=2).tolist(),
                         rs.get_blocked_mask(eos_token_id=2).tolist())
        for text in ["</call>"]:
            self._take(py, rs, text)
        self.assertEqual(py.get_blocked_mask(eos_token_id=2).tolist(),
                         rs.get_blocked_mask(eos_token_id=2).tolist())

    def test_allow_none_and_empty_vocab_piece(self) -> None:
        py, rs = self._pair()
        # <none> is a legal whole answer, and the empty piece stays blocked.
        self.assertIn(5, py.allowed_token_ids(eos_token_id=2))
        self.assertNotIn(0, py.allowed_token_ids(eos_token_id=2))
        self.assertNotIn(0, rs.allowed_token_ids(eos_token_id=2))
        self._take(py, rs, "<none>")
        self.assertTrue(py.is_complete())
        self.assertTrue(rs.is_complete())

    def test_random_walk_across_many_seeds(self) -> None:
        for seed in (1, 2, 3, 5, 8):
            rng = random.Random(seed)
            py, rs = self._pair()
            for _ in range(25):
                self.assert_same(py, rs, f"seed {seed}")
                allowed = [int(i) for i in (~py.get_blocked_mask(eos_token_id=2))
                           .nonzero(as_tuple=False).flatten().tolist()]
                if not allowed:
                    break
                tid = rng.choice(allowed)
                py.advance(tid)
                rs.advance(tid)

    def test_larger_synthetic_vocab_matches(self) -> None:
        pieces = list(PARITY_PIECES)
        alphabet = "abc019 .,'\"(){}[]=<>/\\"
        seen = set(pieces)
        i = 0
        while len(pieces) < 1200:
            k = i
            chars = []
            for _ in range(1 + (i % 6)):
                chars.append(alphabet[k % len(alphabet)])
                k //= len(alphabet)
            piece = "".join(chars)
            if piece not in seen:
                seen.add(piece)
                pieces.append(piece)
            i += 1
        spec = _spec(pieces=pieces)
        py, rs = CallGrammar(spec), RustCallGrammar(spec)
        rng = random.Random(23)
        for _ in range(20):
            self.assert_same(py, rs, "large vocab", pieces)
            allowed = [int(i) for i in (~py.get_blocked_mask(eos_token_id=2))
                       .nonzero(as_tuple=False).flatten().tolist()]
            if not allowed:
                break
            tid = rng.choice(allowed)
            py.advance(tid)
            rs.advance(tid)

    def test_pointer_copy_generate_accepts_rust_grammar(self) -> None:
        import torch

        from model.pointer_copy_gen_head import PointerCopyConfig, PointerCopyGenHead

        torch.manual_seed(3)
        cfg = PointerCopyConfig(
            vocab_size=len(PARITY_PIECES), enc_dim=768, d_model=64, d_emb=32,
            n_layers=2, n_heads=4, d_ff=128, dropout=0.0,
            bos_token_id=1, eos_token_id=2, pad_token_id=0,
        )
        model = PointerCopyGenHead(cfg)
        gen = model.generate(
            enc_hidden=torch.randn(1, 5, 768),
            src_input_ids=torch.tensor([[13, 6, 32, 6, 44]], dtype=torch.long),
            max_new_tokens=40,
            grammar=RustCallGrammar(_spec()),
            eos_token_id=2,
        )
        replay = RustCallGrammar(_spec())
        for tid in gen["token_ids"][0].tolist():
            if tid == 2:
                break
            self.assertIn(tid, replay.allowed_token_ids(eos_token_id=2))
            replay.advance(tid)

    def test_build_call_grammar_selects_rust_backend(self) -> None:
        from model.schema_call_decoder import build_call_grammar

        specs = [{
            "name": "fn",
            "parameters": {
                "type": "object",
                "properties": {"arg": {"type": "string"}},
                "required": ["arg"],
            },
        }]
        with mock.patch.dict(os.environ, {"REBAR_GRAMMAR_BACKEND": "rust"}):
            grammar = build_call_grammar("query", specs, PARITY_PIECES, eos_token_id=2)
        self.assertIsInstance(grammar, RustCallGrammar)
        with mock.patch.dict(os.environ, {"REBAR_GRAMMAR_BACKEND": "python"}):
            grammar = build_call_grammar("query", specs, PARITY_PIECES, eos_token_id=2)
        self.assertIs(type(grammar), CallGrammar)


if __name__ == "__main__":
    unittest.main()
