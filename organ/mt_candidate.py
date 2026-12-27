"""Non-generative bi-encoder candidate generator for offered tool schemas.

Scores every offered schema (no hard top-k gate) using a small pretrained
encoder.  Downstream decision models rank complete calls; retrieval is only
the candidate/scoring organ.
"""
from __future__ import annotations

import os
from functools import lru_cache

import torch

from organ.mt_retrieval import _doc_parts


def _spec_text(spec):
    return " ".join(_doc_parts(spec))[:1024]


class CandidateEncoder:
    def __init__(self, model_name=None, device=None):
        self.model_name = model_name or os.environ.get(
            "REBAR_MT_CANDIDATE_MODEL", "intfloat/e5-small-v2")
        device = device or os.environ.get("REBAR_MT_CANDIDATE_DEVICE", "cuda")
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        from transformers import AutoModel, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, local_files_only=True)
        self.model = AutoModel.from_pretrained(
            self.model_name, local_files_only=True).to(self.device).eval()
        self._cache: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def _embed(self, texts, prefix=""):
        out = []
        for i in range(0, len(texts), 64):
            batch = [prefix + str(t) for t in texts[i:i + 64]]
            tok = self.tokenizer(batch, padding=True, truncation=True,
                                 max_length=192, return_tensors="pt")
            tok = {k: v.to(self.device) for k, v in tok.items()}
            hidden = self.model(**tok).last_hidden_state
            mask = tok["attention_mask"].unsqueeze(-1).float()
            emb = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            out.append(torch.nn.functional.normalize(emb, dim=-1).cpu())
        return torch.cat(out) if out else torch.zeros((0, 384))

    def _doc_emb(self, spec):
        text = _spec_text(spec)
        if text not in self._cache:
            self._cache[text] = self._embed([text], "passage: ")[0]
        return self._cache[text]

    def score_specs(self, query, specs) -> dict[str, float]:
        names = list((specs or {}).keys())
        if not names:
            return {}
        q = self._embed([str(query or "")], "query: ")[0]
        docs = torch.stack([self._doc_emb(specs[n]) for n in names])
        return {n: float((docs[i] * q).sum().item())
                for i, n in enumerate(names)}


@lru_cache(maxsize=1)
def get_candidate_encoder():
    return CandidateEncoder()


def score_all(query, specs):
    return get_candidate_encoder().score_specs(query, specs)
