"""Unit and end-to-end tests for `training.songe_sleep_cycle`."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from training.songe_sleep_cycle import (
    BATTERY_EPS,
    MIN_MOMENTS,
    POINTER_FILENAME,
    compare_moment_outcomes,
    contains_secret,
    decide_promotion,
    freeze_encoder_for_nrem,
    load_scrubbed_jsonl,
    main as cli_main,
    mix_rem_rehearsal,
    pointer_path,
    promote_checkpoint,
    read_active_pointer,
    rollback,
    run_nrem_consolidation,
    run_sleep_cycle,
    scrub_personal_rows,
    trainable_head_parameters,
)


# ---------------------------------------------------------------------------
# Lightweight tokenizer + ModernBert4Head-compatible test double
# ---------------------------------------------------------------------------


class _FakeBatchEncoding(dict):
    def __init__(self, data: dict, seq_ids: List[List[int]]):
        super().__init__(data)
        self._seq_ids = seq_ids

    def sequence_ids(self, idx: int) -> List[int]:
        return self._seq_ids[idx]

    def to(self, device: torch.device) -> "_FakeBatchEncoding":
        for k, v in list(self.items()):
            if isinstance(v, torch.Tensor):
                self[k] = v.to(device)
        return self


class _TinyCharWordTokenizer:
    """Deterministic lightweight tokenizer supporting `return_offsets_mapping`."""

    def __init__(self, vocab_size: int = 256):
        self.vocab_size = vocab_size

    def _tok_with_offsets(self, text: str) -> List[Tuple[int, int, int]]:
        out: List[Tuple[int, int, int]] = []
        i = 0
        n = len(text)
        while i < n:
            while i < n and text[i].isspace():
                i += 1
            if i >= n:
                break
            j = i
            while j < n and not text[j].isspace():
                j += 1
            tok_str = text[i:j].lower()
            tid = 3 + (sum((k + 1) * ord(ch) for k, ch in enumerate(tok_str)) % (self.vocab_size - 4))
            out.append((tid, i, j))
            i = j
        return out

    def __call__(
        self,
        a: List[str],
        b: List[str] | None = None,
        *,
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: object = True,
        max_length: int = 64,
        return_offsets_mapping: bool = False,
    ) -> _FakeBatchEncoding:
        ids_list: List[List[int]] = []
        seq_ids_list: List[List[int]] = []
        offsets_list: List[List[Tuple[int, int]]] = []

        for idx, text_a in enumerate(a):
            toks_a = self._tok_with_offsets(text_a)
            ids = [1]  # CLS
            sids = [None]
            offs = [(0, 0)]
            for tid, s, e in toks_a[: max_length - 3]:
                ids.append(tid)
                sids.append(0)
                offs.append((s, e))
            ids.append(2)  # SEP
            sids.append(None)
            offs.append((0, 0))

            if b is not None:
                toks_b = self._tok_with_offsets(b[idx])
                rem = max(0, max_length - len(ids) - 1)
                for tid, s, e in toks_b[:rem]:
                    ids.append(tid)
                    sids.append(1)
                    offs.append((s, e))
                ids.append(2)
                sids.append(None)
                offs.append((0, 0))

            ids_list.append(ids)
            seq_ids_list.append(sids)
            offsets_list.append(offs)

        max_len = max(len(x) for x in ids_list) if ids_list else 1
        padded_ids = []
        masks = []
        padded_offs = []
        padded_sids = []
        for ids, sids, offs in zip(ids_list, seq_ids_list, offsets_list):
            pad = max_len - len(ids)
            padded_ids.append(ids + [0] * pad)
            masks.append([1] * len(ids) + [0] * pad)
            padded_offs.append(offs + [(0, 0)] * pad)
            padded_sids.append(sids + [None] * pad)

        data = {
            "input_ids": torch.tensor(padded_ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }
        if return_offsets_mapping:
            data["offset_mapping"] = torch.tensor(padded_offs, dtype=torch.long)
        return _FakeBatchEncoding(data, padded_sids)


class _TinyEncoder(nn.Module):
    def __init__(self, vocab_size: int = 256, d_model: int = 32):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        h = self.norm(torch.tanh(self.proj(self.emb(input_ids))))
        return SimpleNamespace(last_hidden_state=h)


class _TinyModernBert4Head(nn.Module):
    """Same parameter layout & forward API as `ModernBert4Head`, tiny for fast CPU tests."""

    def __init__(self, vocab_size: int = 256, d_model: int = 32):
        super().__init__()
        self.encoder = _TinyEncoder(vocab_size=vocab_size, d_model=d_model)
        self.d_model = d_model

        self.pool_gate = nn.Linear(d_model, 1, bias=False)
        self.rerank_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        self.span_start_end = nn.Linear(d_model, 2)
        self.span_answerable = nn.Linear(d_model, 1)
        self.tool_proj = nn.Linear(d_model, d_model, bias=False)
        self.tool_logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))
        self.nli_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 3))

        self.register_buffer("nli_temperature", torch.tensor(1.0))
        self.register_buffer("abstain_temperature", torch.tensor(1.0))
        self.register_buffer("abstain_threshold", torch.tensor(0.5))

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        gate = self.pool_gate(h).squeeze(-1).masked_fill(~attention_mask.bool(), -1e9)
        w = F.softmax(gate.float(), dim=-1).to(h.dtype).unsqueeze(-1)
        pooled = (h * w).sum(dim=1)
        return h, pooled

    def forward_rerank(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        _, pooled = self.encode(input_ids, attention_mask)
        return self.rerank_head(pooled).squeeze(-1)

    def forward_span(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        h, pooled = self.encode(input_ids, attention_mask)
        se = self.span_start_end(h)
        mask = ~attention_mask.bool()
        s = se[..., 0].masked_fill(mask, -1e9)
        e = se[..., 1].masked_fill(mask, -1e9)
        ans = self.span_answerable(pooled).squeeze(-1)
        return {"start_logits": s, "end_logits": e, "answerable_logit": ans}

    def encode_for_tool(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        _, pooled = self.encode(input_ids, attention_mask)
        return F.normalize(self.tool_proj(pooled).float(), p=2, dim=-1)

    def score_tools(self, q_emb: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        return self.tool_logit_scale.exp().clamp(max=50.0) * (q_emb @ t_emb.T)

    def forward_nli(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        _, pooled = self.encode(input_ids, attention_mask)
        return self.nli_head(pooled)


def _sample_multitask_rows() -> List[dict]:
    return [
        {"task": "rerank", "query": "open calendar", "text": "schedule meeting tomorrow", "label": 1},
        {"task": "rerank", "query": "open calendar", "text": "banana smoothie recipe", "label": 0},
        {"task": "rerank", "query": "deploy server", "text": "run production deployment script", "label": 1},
        {"task": "rerank", "query": "deploy server", "text": "watercolor painting tips", "label": 0},
        {
            "task": "span",
            "query": "where is the office",
            "context": "the office is located in tokyo japan",
            "char_start": 25,
            "char_end": 30,
            "is_answerable": 1,
        },
        {
            "task": "span",
            "query": "what is the moon weight",
            "context": "the office is located in tokyo japan",
            "char_start": 0,
            "char_end": 0,
            "is_answerable": 0,
        },
        {"task": "nli", "evidence": "alice bought a red bicycle", "claim": "alice has a bicycle", "label": 0},
        {"task": "nli", "evidence": "alice bought a red bicycle", "claim": "alice sold her boat", "label": 1},
        {"task": "nli", "evidence": "alice bought a red bicycle", "claim": "alice lives in paris", "label": 2},
        {
            "task": "tool",
            "query": "search files for budget",
            "tool_descriptions": ["search workspace files", "send calendar invite"],
            "target_tool_idx": 0,
        },
        {
            "task": "tool",
            "query": "book meeting with team",
            "tool_descriptions": ["search workspace files", "send calendar invite"],
            "target_tool_idx": 1,
        },
    ]


# ---------------------------------------------------------------------------
# Test Suites
# ---------------------------------------------------------------------------


class TestSecretScrubbing(unittest.TestCase):
    def test_drops_all_secret_patterns(self) -> None:
        secret_rows = [
            {"task": "rerank", "query": "use key sk-proj1234567890abcdef", "text": "ok", "label": 1},
            {"task": "rerank", "query": "google key AIzaSyD1234567890abcdefghijk", "text": "ok", "label": 1},
            {"task": "rerank", "query": "aws AKIAIOSFODNN7EXAMPLE", "text": "ok", "label": 1},
            {"task": "rerank", "query": "ghp_1234567890abcdefghijklmnop", "text": "ok", "label": 1},
            {"task": "rerank", "query": "Authorization: Bearer abcdef1234567890_XYZ", "text": "ok", "label": 1},
            {
                "task": "span",
                "query": "cert",
                "context": "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA",
                "is_answerable": 0,
            },
            {"task": "nli", "evidence": "my password is hunter2", "claim": "login", "label": 0},
            {
                "task": "nli",
                "evidence": "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
                "claim": "session",
                "label": 0,
            },
            {
                "task": "tool",
                "query": "call api",
                "tool_descriptions": ["nested secret: xoxb-1234567890-abcdef", "other"],
                "target_tool_idx": 0,
            },
        ]
        clean_rows = [
            {"task": "rerank", "query": "my postal code is 11000", "text": "shipping address", "label": 1},
            {"task": "nli", "evidence": "the meeting starts at 3pm", "claim": "meeting at 3pm", "label": 0},
        ]

        kept, dropped = scrub_personal_rows(secret_rows + clean_rows)
        self.assertEqual(dropped, len(secret_rows))
        self.assertEqual(kept, clean_rows)
        for row in secret_rows:
            self.assertTrue(contains_secret(row), f"Expected secret detection for {row}")
        for row in clean_rows:
            self.assertFalse(contains_secret(row), f"Unexpected secret detection for {row}")

    def test_load_scrubbed_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "personal.jsonl"
            rows = [
                {"task": "rerank", "query": "clean query", "text": "clean doc", "label": 1},
                {"task": "rerank", "query": "Bearer supersecrettoken123456", "text": "doc", "label": 1},
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            kept, dropped = load_scrubbed_jsonl(p)
            self.assertEqual(len(kept), 1)
            self.assertEqual(dropped, 1)
            self.assertEqual(kept[0]["query"], "clean query")


class TestNremFrozenEncoder(unittest.TestCase):
    def test_encoder_bit_for_bit_frozen_while_heads_update(self) -> None:
        torch.manual_seed(7)
        model = _TinyModernBert4Head(vocab_size=256, d_model=32)
        tok = _TinyCharWordTokenizer(vocab_size=256)

        encoder_before = {
            name: p.detach().clone() for name, p in model.encoder.named_parameters()
        }
        heads_before = {
            name: p.detach().clone()
            for name, p in model.named_parameters()
            if not name.startswith("encoder.")
        }

        rows = _sample_multitask_rows()
        mixed = mix_rem_rehearsal(rows, rows, anchor_ratio=0.5, seed=7)
        summary = run_nrem_consolidation(
            model,
            mixed,
            tok,
            epochs=4,
            batch_size=4,
            lr=1e-2,
            max_seq_len=64,
            seed=7,
            device=torch.device("cpu"),
        )

        # 100% of encoder params frozen, eval mode, bit-for-bit equal
        self.assertFalse(model.encoder.training)
        self.assertGreater(summary["freeze"]["frozen_params"], 0)
        self.assertGreater(summary["freeze"]["trainable_params"], 0)
        for name, p in model.encoder.named_parameters():
            self.assertFalse(p.requires_grad, f"Encoder param {name} should have requires_grad=False")
            self.assertIsNone(p.grad, f"Encoder param {name} should not accumulate gradients")
            self.assertTrue(
                torch.equal(encoder_before[name], p.detach()),
                f"Encoder param {name} changed during NREM sleep step!",
            )

        # Heads + pool_gate must actually update
        changed_heads = [
            name
            for name, p in model.named_parameters()
            if not name.startswith("encoder.") and not torch.equal(heads_before[name], p.detach())
        ]
        self.assertIn("pool_gate.weight", changed_heads)
        self.assertTrue(any(n.startswith("rerank_head.") for n in changed_heads))
        self.assertTrue(any(n.startswith("nli_head.") for n in changed_heads))
        self.assertTrue(any(n.startswith("span_answerable.") for n in changed_heads))
        self.assertTrue(any(n.startswith("tool_proj.") for n in changed_heads))

    def test_trainable_head_parameters_guard_raises_if_encoder_unfrozen(self) -> None:
        model = _TinyModernBert4Head()
        freeze_encoder_for_nrem(model)
        # Deliberately break the NREM invariant
        next(model.encoder.parameters()).requires_grad = True
        with self.assertRaises(RuntimeError):
            trainable_head_parameters(model)


class TestDualVetoGate(unittest.TestCase):
    def setUp(self) -> None:
        self.inc = {"rerank_acc": 0.90, "nli_acc": 0.88, "precision_none": 0.92}

    def test_rejects_insufficient_moments(self) -> None:
        dec = decide_promotion(
            {"measured": MIN_MOMENTS - 1, "wins": 4, "losses": 0},
            self.inc,
            dict(self.inc),
        )
        self.assertFalse(dec["promote"])
        self.assertEqual(dec["veto_reason"], "insufficient_moments")
        self.assertIn("insufficient_moments", dec["veto_reasons"])

    def test_rejects_moments_regression_and_ties(self) -> None:
        for wins, losses in [(2, 3), (3, 3), (0, 0)]:
            dec = decide_promotion(
                {"measured": 6, "wins": wins, "losses": losses},
                self.inc,
                dict(self.inc),
            )
            self.assertFalse(dec["promote"])
            self.assertEqual(dec["veto_reason"], "moments_regression")
            self.assertIn("moments_regression", dec["veto_reasons"])

    def test_rejects_battery_regression_beyond_epsilon(self) -> None:
        for metric in ("rerank_acc", "nli_acc", "precision_none"):
            cand = dict(self.inc)
            cand[metric] = self.inc[metric] - (BATTERY_EPS + 0.001)
            dec = decide_promotion({"measured": 8, "wins": 5, "losses": 1}, self.inc, cand)
            self.assertFalse(dec["promote"], f"Expected veto on {metric} drop")
            self.assertEqual(dec["veto_reason"], "battery_regression")
            self.assertIn("battery_regression", dec["veto_reasons"])

    def test_promotes_on_valid_win_and_battery_hold_within_eps(self) -> None:
        # Exact epsilon boundary drop (<= 0.005) must still pass
        cand = {
            "rerank_acc": self.inc["rerank_acc"] - BATTERY_EPS,
            "nli_acc": self.inc["nli_acc"],
            "precision_none": self.inc["precision_none"] + 0.01,
        }
        dec = decide_promotion({"measured": 5, "wins": 3, "losses": 2}, self.inc, cand)
        self.assertTrue(dec["promote"])
        self.assertIsNone(dec["veto_reason"])
        self.assertEqual(dec["veto_reasons"], [])

    def test_reports_both_vetoes_when_both_gates_fail(self) -> None:
        cand = dict(self.inc, nli_acc=self.inc["nli_acc"] - 0.05)
        dec = decide_promotion({"measured": 3, "wins": 2, "losses": 0}, self.inc, cand)
        self.assertFalse(dec["promote"])
        self.assertEqual(dec["veto_reasons"], ["insufficient_moments", "battery_regression"])


class TestAtomicPromoteAndRollback(unittest.TestCase):
    def test_promote_idempotent_and_rollback_swaps_atomically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "songe_out"
            out_dir.mkdir()
            ckpt_base = out_dir / "base.pt"
            ckpt_v1 = out_dir / "v1.pt"
            ckpt_v2 = out_dir / "v2.pt"
            rbcq_v1 = out_dir / "v1.rbcq"
            rbcq_v2 = out_dir / "v2.rbcq"
            for p in (ckpt_base, ckpt_v1, ckpt_v2, rbcq_v1, rbcq_v2):
                p.write_bytes(b"weights")

            # Promote v1 with default_previous=base
            r1 = promote_checkpoint(out_dir, ckpt_v1, rbcq_path=rbcq_v1, default_previous=ckpt_base)
            self.assertTrue(r1["ok"])
            self.assertEqual(r1["ckpt"], str(ckpt_v1.resolve()))
            self.assertEqual(r1["previous"], str(ckpt_base.resolve()))
            self.assertEqual(r1["rbcq"], str(rbcq_v1.resolve()))
            self.assertTrue(pointer_path(out_dir).exists())
            self.assertEqual(pointer_path(out_dir).name, POINTER_FILENAME)

            # No leftover temp files
            self.assertEqual(list(out_dir.glob("*.tmp")), [])

            # Re-promoting v1 must NOT clobber `previous`
            r1_dup = promote_checkpoint(out_dir, ckpt_v1, rbcq_path=rbcq_v1)
            self.assertTrue(r1_dup["ok"])
            self.assertTrue(r1_dup.get("unchanged"))
            self.assertEqual(read_active_pointer(out_dir)["previous"], str(ckpt_base.resolve()))

            # Promote v2 -> previous becomes v1
            r2 = promote_checkpoint(out_dir, ckpt_v2, rbcq_path=rbcq_v2)
            self.assertTrue(r2["ok"])
            self.assertEqual(r2["ckpt"], str(ckpt_v2.resolve()))
            self.assertEqual(r2["previous"], str(ckpt_v1.resolve()))
            self.assertEqual(r2["previous_rbcq"], str(rbcq_v1.resolve()))

            # Rollback -> restores v1 + rbcq_v1
            rb = rollback(out_dir)
            self.assertTrue(rb["ok"])
            self.assertEqual(rb["ckpt"], str(ckpt_v1.resolve()))
            self.assertEqual(rb["rbcq"], str(rbcq_v1.resolve()))
            self.assertEqual(rb["previous"], str(ckpt_v2.resolve()))

            # CLI --rollback swaps back to v2
            rc = cli_main(["--rollback", "--out-dir", str(out_dir)])
            self.assertEqual(rc, 0)
            self.assertEqual(read_active_pointer(out_dir)["ckpt"], str(ckpt_v2.resolve()))

    def test_rollback_fails_cleanly_when_no_previous(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res = rollback(Path(tmp))
            self.assertFalse(res["ok"])
            self.assertIn("no previous", res["reason"])


class TestEndToEndSleepCycle(unittest.TestCase):
    def test_end_to_end_veto_leaves_pointer_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_dir = tmp_dir / "out"
            personal_path = tmp_dir / "personal.jsonl"
            anchor_path = tmp_dir / "anchor.jsonl"

            # Only 2 clean personal rows + 1 secret row -> < 5 measurable moments -> veto!
            personal_rows = [
                {"task": "rerank", "query": "open calendar", "text": "schedule meeting", "label": 1},
                {"task": "rerank", "query": "open calendar", "text": "banana smoothie", "label": 0},
                {"task": "rerank", "query": "my api key is sk-1234567890abcdef", "text": "leak", "label": 1},
            ]
            anchor_rows = _sample_multitask_rows()
            personal_path.write_text("\n".join(json.dumps(r) for r in personal_rows) + "\n", encoding="utf-8")
            anchor_path.write_text("\n".join(json.dumps(r) for r in anchor_rows) + "\n", encoding="utf-8")

            torch.manual_seed(0)
            model = _TinyModernBert4Head()
            tok = _TinyCharWordTokenizer()
            enc_before = {k: v.detach().clone() for k, v in model.encoder.named_parameters()}

            report = run_sleep_cycle(
                personal_jsonl=personal_path,
                anchor_jsonl=anchor_path,
                out_dir=out_dir,
                epochs=2,
                batch_size=4,
                lr=5e-3,
                max_seq_len=64,
                model=model,
                tok=tok,
                device=torch.device("cpu"),
            )

            self.assertEqual(report["scrubbed"]["personal_dropped"], 1)
            self.assertEqual(report["scrubbed"]["personal_kept"], 2)
            self.assertFalse(report["decision"]["promote"])
            self.assertEqual(report["decision"]["veto_reason"], "insufficient_moments")
            self.assertIsNone(report["promotion"])
            self.assertFalse(pointer_path(out_dir).exists())
            for k, v in model.encoder.named_parameters():
                self.assertTrue(torch.equal(enc_before[k], v.detach()))

    def test_end_to_end_promote_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_dir = tmp_dir / "out"
            out_dir.mkdir()
            base_ckpt = out_dir / "base.pt"
            personal_path = tmp_dir / "personal.jsonl"
            anchor_path = tmp_dir / "anchor.jsonl"

            # 6 clearly separable personal rerank moments + 1 secret row
            personal_rows = [
                {"task": "rerank", "query": "alpha beta", "text": "alpha beta match", "label": 1},
                {"task": "rerank", "query": "alpha gamma", "text": "alpha gamma match", "label": 1},
                {"task": "rerank", "query": "alpha delta", "text": "alpha delta match", "label": 1},
                {"task": "rerank", "query": "zeta omega", "text": "unrelated noise one", "label": 0},
                {"task": "rerank", "query": "zeta sigma", "text": "unrelated noise two", "label": 0},
                {"task": "rerank", "query": "zeta theta", "text": "unrelated noise three", "label": 0},
                {"task": "rerank", "query": "password is secret123", "text": "drop me", "label": 1},
            ]
            anchor_rows = _sample_multitask_rows()
            personal_path.write_text("\n".join(json.dumps(r) for r in personal_rows) + "\n", encoding="utf-8")
            anchor_path.write_text("\n".join(json.dumps(r) for r in anchor_rows) + "\n", encoding="utf-8")

            torch.manual_seed(123)
            model = _TinyModernBert4Head()
            # Bias rerank head strongly negative initially so incumbent misses positive personal moments
            with torch.no_grad():
                model.rerank_head[-1].bias.fill_(-3.0)
            torch.save(model.state_dict(), base_ckpt)
            tok = _TinyCharWordTokenizer()
            enc_before = {k: v.detach().clone() for k, v in model.encoder.named_parameters()}

            report = run_sleep_cycle(
                personal_jsonl=personal_path,
                anchor_jsonl=anchor_path,
                out_dir=out_dir,
                ckpt=base_ckpt,
                epochs=25,
                batch_size=4,
                lr=2e-2,
                anchor_ratio=0.5,
                max_seq_len=64,
                seed=123,
                model=model,
                tok=tok,
                device=torch.device("cpu"),
            )

            # Secret scrubbed, encoder untouched
            self.assertEqual(report["scrubbed"]["personal_dropped"], 1)
            for k, v in model.encoder.named_parameters():
                self.assertTrue(torch.equal(enc_before[k], v.detach()))

            # Should win on personal moments and hold on anchor battery -> promoted!
            self.assertGreaterEqual(report["moments"]["measured"], 5)
            self.assertGreater(report["moments"]["wins"], report["moments"]["losses"])
            self.assertTrue(report["decision"]["promote"], f"Unexpected veto: {report['decision']}")
            self.assertIsNotNone(report["promotion"])
            self.assertTrue(pointer_path(out_dir).exists())

            ptr = read_active_pointer(out_dir)
            self.assertTrue(Path(ptr["ckpt"]).exists())
            self.assertEqual(ptr["previous"], str(base_ckpt.resolve()))

            # Instant rollback returns to base_ckpt
            rb = rollback(out_dir)
            self.assertTrue(rb["ok"])
            self.assertEqual(read_active_pointer(out_dir)["ckpt"], str(base_ckpt.resolve()))


if __name__ == "__main__":
    unittest.main()
