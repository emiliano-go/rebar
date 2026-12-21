#!/usr/bin/env python3
"""Unit tests for the whitened-attention intervention.

Run: python3 whiten_test.py
"""
import math
import os
import sys
import unittest

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from whiten import WhitenedAttention, anisotropy, whitener_from_cov  # noqa: E402


def ref_sdpa(q, k, v, mask=None, scale=None, temp=None):
    scale = scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])
    s = q @ k.transpose(-2, -1) * scale
    if temp is not None:
        s = s * temp
    if mask is not None:
        s = s.masked_fill(~mask, float("-inf"))
    return torch.softmax(s, dim=-1) @ v


class WhitenerTest(unittest.TestCase):
    def test_whitened_covariance_is_identity(self):
        torch.manual_seed(0)
        d = 8
        a = torch.randn(d, d)
        cov = a @ a.T + 0.1 * torch.eye(d)          # anisotropic, well conditioned
        L = torch.linalg.cholesky(cov)
        x = torch.randn(20000, d) @ L.T
        C = x.T @ x / x.shape[0]
        W = whitener_from_cov(C[None])[0]
        y = x @ W
        Cy = y.T @ y / y.shape[0]
        self.assertLess((Cy - torch.eye(d)).abs().max().item(), 0.05)

    def test_rank_deficient_covariance_stays_finite(self):
        W = whitener_from_cov(torch.zeros(1, 4, 4))
        self.assertTrue(bool(torch.isfinite(W).all()))

    def test_anisotropy_one_for_isotropic(self):
        self.assertAlmostEqual(float(anisotropy(torch.eye(16))), 1.0, places=5)

    def test_anisotropy_is_d_for_rank_one(self):
        v = torch.randn(16)
        self.assertAlmostEqual(float(anisotropy(v[:, None] @ v[None, :])), 16.0,
                               places=4)


class AttentionParityTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.B, self.H, self.T, self.K, self.hd = 2, 2, 5, 7, 4
        self.layers = 2
        self.q = torch.randn(self.B, self.H, self.T, self.hd)
        self.k = torch.randn(self.B, self.H, self.K, self.hd)
        self.v = torch.randn(self.B, self.H, self.K, self.hd)
        self.mask = torch.ones(self.T, self.K, dtype=torch.bool)
        self.mask[:, :2] = False

    def make(self, mode="base", temp=False):
        p = WhitenedAttention(self.layers, self.H, self.hd, mode=mode, temp=temp)
        p.eval()
        p.reset()
        return p

    def test_base_matches_sdpa(self):
        p = self.make()
        got = p._sdpa(self.q, self.k, self.v, attn_mask=self.mask)
        want = ref_sdpa(self.q, self.k, self.v, self.mask)
        self.assertLess((got - want).abs().max().item(), 1e-6)

    def test_base_temperature_matches_manual(self):
        p = self.make(temp=True)
        with torch.no_grad():
            p.log_temp[0, :] = 0.3
        got = p._sdpa(self.q, self.k, self.v, attn_mask=self.mask)
        want = ref_sdpa(self.q, self.k, self.v, self.mask,
                        temp=math.exp(0.3))
        self.assertLess((got - want).abs().max().item(), 1e-6)

    def test_white_first_call_is_mahalanobis(self):
        # After one training call the buffer equals the batch covariance, so
        # the whitened scores must equal q^T Sigma^-1 k / sqrt(hd).
        p = self.make(mode="white")
        p.train()
        p._sdpa(self.q, self.k, self.v, attn_mask=self.mask)
        C = p.cov[0].clone()
        ridge = p.ridge * C.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
        C = C + ridge[:, None, None] * torch.eye(self.hd)
        Sinv = torch.linalg.inv(C)
        want = ref_sdpa(self.q @ Sinv, self.k @ Sinv, self.v, self.mask,
                        scale=1.0 / math.sqrt(self.hd))
        # the two whitened sides share W = Sigma^-1/2, so q^T W W k = q^T Sigma^-1 k
        # only up to the same scale; compare against the direct W form instead.
        W = whitener_from_cov(p.cov[0], p.ridge)
        want = ref_sdpa(self.q @ W, self.k @ W, self.v, self.mask,
                        scale=1.0 / math.sqrt(self.hd))
        p.eval()
        p.reset()
        got = p._sdpa(self.q, self.k, self.v, attn_mask=self.mask)
        self.assertLess((got - want).abs().max().item(), 1e-5)

    def test_covariance_updates_only_in_train_mode(self):
        p = self.make(mode="white")
        p.train()
        p._sdpa(self.q, self.k, self.v, attn_mask=self.mask)
        c1 = p.cov[0].clone()
        p.eval()
        p.reset()
        p._sdpa(self.q, self.k, self.v, attn_mask=self.mask)
        self.assertTrue(torch.equal(c1, p.cov[0]))
        self.assertEqual(int(p.cov_n[0, 0]), 1)

    def test_ema_after_first_update(self):
        p = self.make(mode="white")
        p.momentum = 0.9
        p.train()
        p._sdpa(self.q, self.k, self.v, attn_mask=self.mask)
        first = p.cov[0].clone()
        p.reset()
        p._sdpa(self.q, self.k, self.v, attn_mask=self.mask)
        self.assertFalse(torch.equal(first, p.cov[0]))
        self.assertEqual(int(p.cov_n[0, 0]), 2)

    def test_eval_is_deterministic(self):
        p = self.make(mode="white")
        p.train()
        p._sdpa(self.q, self.k, self.v, attn_mask=self.mask)
        p.eval()
        p.reset()
        a = p._sdpa(self.q, self.k, self.v, attn_mask=self.mask)
        p.reset()
        b = p._sdpa(self.q, self.k, self.v, attn_mask=self.mask)
        self.assertTrue(torch.equal(a, b))

    def test_layers_are_indexed_in_call_order(self):
        p = self.make(mode="white")
        p.train()
        for _ in range(self.layers):
            p._sdpa(self.q, self.k, self.v, attn_mask=self.mask)
        self.assertEqual(int(p.cov_n[0, 0]), 1)
        self.assertEqual(int(p.cov_n[1, 0]), 1)
        p.reset()
        p._sdpa(self.q, self.k, self.v, attn_mask=self.mask)
        self.assertEqual(int(p.cov_n[0, 0]), 2)

    def test_temperature_receives_gradient(self):
        p = WhitenedAttention(self.layers, self.H, self.hd, mode="white", temp=True)
        p.train()
        p.reset()
        out = p._sdpa(self.q, self.k, self.v, attn_mask=self.mask)
        out.sum().backward()
        self.assertIsNotNone(p.log_temp.grad)
        self.assertGreater(float(p.log_temp.grad.abs().sum()), 0.0)

    def test_query_and_key_receive_gradient_in_white_mode(self):
        p = WhitenedAttention(self.layers, self.H, self.hd, mode="white", temp=False)
        p.train()
        p.reset()
        q = self.q.clone().requires_grad_(True)
        k = self.k.clone().requires_grad_(True)
        p._sdpa(q, k, self.v, attn_mask=self.mask).sum().backward()
        self.assertGreater(float(q.grad.abs().sum()), 0.0)
        self.assertGreater(float(k.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
