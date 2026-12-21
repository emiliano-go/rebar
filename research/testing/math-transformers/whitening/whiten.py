#!/usr/bin/env python3
"""Whitened attention scores for the Rebar arm: the M1 intervention.

Only the score/read map inside ``F.scaled_dot_product_attention`` changes:

  base        q k^T / sqrt(hd)
  base_temp   q k^T / sqrt(hd) * exp(log_temp[layer, head])
  white       (q W) (k W)^T / sqrt(hd),  W = Sigma^-1/2
  white_temp  white * exp(log_temp[layer, head])

``Sigma`` is a running per-head key covariance (EMA over training batches,
frozen in eval), so the whitening is a fixed linear map at inference time and
folds into the q/k projections. The covariance is detached: gradients reach q
and k through ``W`` but never through the eigen-decomposition.

The temperature is one learned scalar per (layer, head), initialised at 0
(multiplier 1). It is what separates "whitening" from "recalibration": the
pre-registered kill (M1) is that whitening without it loses to the plain
temperature baseline, and that whitening with it improves CE by < 1%.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def whitener_from_cov(cov, ridge=1e-3):
    """Inverse square root of a batch of covariance matrices.

    cov: (H, d, d), symmetric PSD (rank deficient allowed). The ridge is
    relative to the mean eigenvalue so it is scale free.
    """
    d = cov.shape[-1]
    eye = torch.eye(d, dtype=cov.dtype, device=cov.device)
    tr = cov.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
    C = cov + (ridge * tr)[:, None, None] * eye
    lam, evec = torch.linalg.eigh(C)
    inv = lam.clamp_min(1e-12).rsqrt()
    return evec @ (inv[..., None] * evec.transpose(-2, -1))


def anisotropy(cov):
    """A = d * sum(lam^2) / (sum lam)^2 for one covariance matrix (1 = isotropic)."""
    lam = torch.linalg.eigvalsh(cov).clamp_min(0)
    d = lam.numel()
    tr = lam.sum()
    return d * (lam ** 2).sum() / tr.clamp_min(1e-12) ** 2


class WhitenedAttention(nn.Module):
    """Drop-in replacement for ``F.scaled_dot_product_attention``.

    ``install()`` monkeypatches the functional call, which is the single
    attention site of the arm's block (model/v5.py RebarBlock5.forward), and
    wraps ``model.forward`` so the per-call layer counter resets each pass.
    """

    def __init__(self, layers, heads, hd, mode="white", temp=False,
                 ridge=1e-3, momentum=0.9):
        super().__init__()
        if mode not in ("base", "white"):
            raise ValueError("mode must be base|white, got %r" % (mode,))
        self.layers, self.heads, self.hd = int(layers), int(heads), int(hd)
        self.mode, self.ridge, self.momentum = mode, float(ridge), float(momentum)
        self.log_temp = (nn.Parameter(torch.zeros(self.layers, self.heads))
                         if temp else None)
        self.register_buffer("cov", torch.zeros(self.layers, self.heads,
                                               self.hd, self.hd))
        self.register_buffer("cov_n", torch.zeros(self.layers, self.heads,
                                                 dtype=torch.long))
        self._call = 0
        self._orig_forward = None

    # -- plumbing ---------------------------------------------------------
    def reset(self):
        self._call = 0

    def install(self, model):
        self._model = model
        self._orig_forward = model.forward
        outer = self

        def forward(*a, **kw):
            outer.reset()
            return outer._orig_forward(*a, **kw)

        model.forward = forward
        self._orig_sdpa = F.scaled_dot_product_attention
        F.scaled_dot_product_attention = self._sdpa
        return self

    def uninstall(self):
        if getattr(self, "_orig_sdpa", None) is not None:
            F.scaled_dot_product_attention = self._orig_sdpa
            self._orig_sdpa = None
        if self._orig_forward is not None and getattr(self, "_model", None) is not None:
            self._model.forward = self._orig_forward
            self._orig_forward = None

    # -- the intervention --------------------------------------------------
    def _update_cov(self, li, k):
        with torch.no_grad():
            x = k.detach().float()                       # (B, H, K, hd)
            B, H, K, hd = x.shape
            xc = x - x.mean(dim=(0, 2), keepdim=True)
            xm = xc.transpose(0, 1).reshape(H, B * K, hd)
            C = torch.bmm(xm.transpose(1, 2), xm) / max(1, B * K)
            if int(self.cov_n[li, 0]) == 0:
                self.cov[li] = C.to(self.cov.dtype)
            else:
                self.cov[li] = (self.momentum * self.cov[li]
                               + (1.0 - self.momentum) * C.to(self.cov.dtype))
            self.cov_n[li] += 1

    def _sdpa(self, q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False,
              scale=None, enable_gqa=False):
        li = self._call % self.layers
        self._call += 1
        hd = q.shape[-1]
        scale = scale if scale is not None else 1.0 / math.sqrt(hd)
        if self.mode == "white":
            if self.training:
                self._update_cov(li, k)
            W = whitener_from_cov(self.cov[li].to(q.dtype), self.ridge)
            q = q @ W
            k = k @ W
        s = q @ k.transpose(-2, -1) * scale
        if self.log_temp is not None:
            s = s * self.log_temp[li].exp().to(s.dtype).view(1, -1, 1, 1)
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                s = s.masked_fill(~attn_mask, float("-inf"))
            else:
                s = s + attn_mask
        a = torch.softmax(s, dim=-1)
        return a @ v

    # -- reporting ---------------------------------------------------------
    def covariance_anisotropy(self):
        """A per (layer, head) of the running key covariance, as a list."""
        out = []
        for li in range(self.layers):
            for h in range(self.heads):
                if int(self.cov_n[li, h]) == 0:
                    continue
                out.append({"layer": li, "head": h,
                            "A": float(anisotropy(self.cov[li, h])),
                            "n": int(self.cov_n[li, h])})
        return out
