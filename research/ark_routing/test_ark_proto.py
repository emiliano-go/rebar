"""Unit tests for the Ark reference mixer.

Run:  python -m pytest research/ark_routing/test_ark_proto.py -q
 or:  python -m unittest research.ark_routing.test_ark_proto -v   (from the repo root)
"""
from __future__ import annotations

import os
import sys
import unittest

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from ark_proto import ArkBlock, ArkLM, Cfg, count_params, memory_scalars  # noqa: E402


def _cfg(**kw) -> Cfg:
    base = dict(vocab=64, d=64, layers=2, heads=4, kv_heads=2, head_dim=16,
                mlp_hidden=96, seq=32, mode="ark", lora_rank=4)
    base.update(kw)
    return Cfg(**base)


class TestBranchEquivalence(unittest.TestCase):
    def test_all_retained_equals_softmax(self):
        torch.manual_seed(0)
        cfg = _cfg()
        blk = ArkBlock(cfg, 0).eval()
        x = torch.randn(2, 32, cfg.d)
        with torch.no_grad():
            out_ark = blk(x, retain_override=torch.ones(2, 32, cfg.kv_heads, dtype=torch.bool))
            cfg.mode = "softmax"
            out_sm = blk(x)
        self.assertTrue(torch.allclose(out_ark, out_sm, atol=1e-5, rtol=1e-4),
                        (out_ark - out_sm).abs().max().item())

    def test_none_retained_equals_linear(self):
        torch.manual_seed(0)
        cfg = _cfg()
        blk = ArkBlock(cfg, 0).eval()
        x = torch.randn(2, 32, cfg.d)
        with torch.no_grad():
            out_ark = blk(x, retain_override=torch.zeros(2, 32, cfg.kv_heads, dtype=torch.bool))
            cfg.mode = "linear"
            out_lin = blk(x)
        self.assertTrue(torch.allclose(out_ark, out_lin, atol=1e-5, rtol=1e-4),
                        (out_ark - out_lin).abs().max().item())

    def test_causal(self):
        torch.manual_seed(0)
        cfg = _cfg()
        blk = ArkBlock(cfg, 0).eval()
        x = torch.randn(2, 32, cfg.d)
        y = x.clone()
        y[:, 20:] = torch.randn_like(y[:, 20:])
        with torch.no_grad():
            o1, o2 = blk(x), blk(y)
        self.assertTrue(torch.allclose(o1[:, :20], o2[:, :20], atol=1e-6),
                        (o1[:, :20] - o2[:, :20]).abs().max().item())

    def test_deterministic_eval(self):
        torch.manual_seed(0)
        cfg = _cfg()
        blk = ArkBlock(cfg, 0).eval()
        x = torch.randn(2, 32, cfg.d)
        with torch.no_grad():
            self.assertTrue(torch.equal(blk(x), blk(x)))


class TestRouterObjective(unittest.TestCase):
    def test_router_gradient_only_from_aux(self):
        torch.manual_seed(0)
        cfg = _cfg()
        blk = ArkBlock(cfg, 0)
        x = torch.randn(2, 32, cfg.d)
        blk(x).sum().backward()          # LM path: router gets no gradient
        self.assertIsNone(blk.mixer.router_proj.weight.grad)
        blk.zero_grad(set_to_none=True)
        aux, keep, kl = blk.aux_loss(x)
        aux.backward()
        self.assertIsNotNone(blk.mixer.router_proj.weight.grad)
        self.assertGreater(blk.mixer.router_proj.weight.grad.abs().sum().item(), 0.0)
        # The backbone is detached from the router loss.
        self.assertIsNone(blk.mixer.q_proj.weight.grad)

    def test_budget_floor_after_training(self):
        """The budget penalty must push retention toward the target, without
        collapsing every entry into the recurrent state."""
        torch.manual_seed(0)
        cfg = _cfg(vocab=16, d=32, layers=2, heads=4, kv_heads=2, head_dim=8,
                   mlp_hidden=64, seq=32, target_linear=0.75, alignment_weight=0.01)
        model = ArkLM(cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        gen = torch.Generator().manual_seed(0)
        for _ in range(60):
            ids = torch.randint(0, 16, (8, 32), generator=gen)
            lm = torch.nn.functional.cross_entropy(
                model(ids).reshape(-1, 16), ids.reshape(-1))
            aux, keep, _ = model.aux_loss(ids)
            opt.zero_grad()
            (lm + aux).backward()
            opt.step()
        keep = sum(model.retention_per_layer()) / cfg.layers
        self.assertLess(keep, 1.0 - cfg.target_linear + 0.15)  # met the budget
        self.assertGreater(keep, 0.0)                          # not collapsed


class TestMemoryAccounting(unittest.TestCase):
    def test_ark_wins_only_past_crossover(self):
        cfg = _cfg(layers=8, heads=4, kv_heads=2, head_dim=32, d=128)
        short = memory_scalars(Cfg(**{**cfg.__dict__, "seq": 128}), 0.1)
        long = memory_scalars(Cfg(**{**cfg.__dict__, "seq": 32768}), 0.1)
        sm_long = memory_scalars(Cfg(**{**cfg.__dict__, "seq": 32768, "mode": "softmax"}), 1.0)
        self.assertGreater(short["kv"] + short["state"], 0)
        # At 32K the routed memory is far below full attention.
        self.assertLess(long["kv"] + long["state"], 0.15 * (sm_long["kv"] + sm_long["state"]))
        # Crossover where 10% KV equals the fixed state.
        state = long["state"]
        kv_per_tok = cfg.kv_heads * cfg.head_dim * 2 * cfg.layers
        crossover = state / (0.9 * kv_per_tok)
        self.assertGreater(crossover, 10)
        self.assertLess(crossover, 100)

    def test_param_count_is_finite(self):
        self.assertGreater(count_params(ArkLM(_cfg())), 10_000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
