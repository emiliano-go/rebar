"""Arm E3 prototype: batched + tuned inference for the semantic router.

Prototype only; the production module is organ/semantic_route.py (untouched).
Reuses organ.semantic_route.normalize_text / _negated / _text_too_long so the
input policy is identical.
"""
import os, sys, time
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
sys.path.insert(0, REPO)
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch
import organ.semantic_route as sr
_model_dir = os.path.join(REPO, 'model')
if _model_dir not in sys.path:
    sys.path.insert(0, _model_dir)
from loader import load_arm  # noqa: E402

EOT = sr.EOT
TOOL_PREFIX = sr.TOOL_PREFIX


class FastRouter:
    def __init__(self, head_path=None, ckpt_path=None):
        self.head = sr._load_head(head_path or sr._head_path())
        ckpt = ckpt_path or sr._ckpt_path()
        sr._verify_ckpt_binding(self.head["ckpt_binding"], ckpt)
        self.model = sr._load_model(ckpt)
        self.cap = []
        self.handle = self.model.norm.register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        self.cap.append(inp[0].detach())

    def close(self):
        self.handle.remove()

    def _ids(self, norms):
        return [[EOT] + list(sr._encode(n)) + TOOL_PREFIX for n in norms]

    def _head_apply(self, self_hidden):
        x = (self_hidden.astype(np.float32) - self.head["mu"]) / self.head["sd"]
        logits = x @ self.head["W"].T + self.head["b"]
        z = logits - np.max(logits, axis=1, keepdims=True)
        e = np.exp(z)
        probs = e / e.sum(axis=1, keepdims=True)
        order = np.argsort(-probs, axis=1)
        C = probs.shape[1]
        p1 = probs[np.arange(len(probs)), order[:, 0]]
        p2 = probs[np.arange(len(probs)), order[:, 1]] if C > 1 else np.zeros(len(probs))
        labels = [self.head["classes"][int(i)] for i in order[:, 0]]
        return labels, p1, p1 - p2

    def route_many(self, texts, tools=None, batch_size=32, inference_mode=True, threads=None):
        if threads:
            torch.set_num_threads(int(threads))
        norms = []
        results = [None] * len(texts)
        for i, t in enumerate(texts):
            n = sr.normalize_text(t)
            if n is None or sr._text_too_long(n) or sr._negated(n):
                continue
            norms.append((i, n))
        out = [None] * len(texts)
        ctx = torch.inference_mode() if inference_mode else torch.no_grad()
        for start in range(0, len(norms), batch_size):
            chunk = norms[start:start + batch_size]
            ids_list = self._ids([n for _, n in chunk])
            T = max(len(x) for x in ids_list)
            pad = 0
            ids = torch.full((len(ids_list), T), pad, dtype=torch.long)
            lens = []
            for r, seq in enumerate(ids_list):
                ids[r, :len(seq)] = torch.tensor(seq, dtype=torch.long)
                lens.append(len(seq))
            with ctx:
                self.cap.clear()
                self.model(ids)
            h = self.cap[-1]  # (B, T, d)
            # The head declares its own feature (last position, or the
            # l2(last)||l2(mean) pool the production module builds): reading
            # h[-1] alone left a 128-d row against a 256-d head.
            last = np.stack([
                sr._row_feature(self.head,
                                h[r, :lens[r]].to(torch.float32).numpy())
                for r in range(len(chunk))])
            labels, p1, marg = self._head_apply(last)
            for r, (idx, _norm) in enumerate(chunk):
                p = float(p1[r]); m = float(marg[r])
                if labels[r] == "none:none":
                    continue
                parts = labels[r].split(":")
                if len(parts) != 2 or not parts[0] or not parts[1]:
                    continue
                if p < self.head["threshold"] or m < self.head["margin"]:
                    continue
                if tools is not None:
                    allowed = set(tools.keys()) if hasattr(tools, "keys") else set(tools)
                    if parts[0] not in {sr._as_text(t) for t in allowed}:
                        continue
                out[idx] = {"tool": parts[0], "action": parts[1], "confidence": p, "margin": m}
        return out
