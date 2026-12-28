"""A small cross-attention VQA head over frozen encoder states.

The encoder is not fine-tuned. The head attends from the question's token
states to the image's patch states, pools the attended question, and predicts
one answer from a fixed vocabulary. It is deliberately small - a few hundred
thousand parameters - so it can be trained on a sample and measured against a
trivial baseline without pretending to be a generative model.

The answer vocabulary and the training split are supplied by the caller; the
head itself knows nothing about any benchmark's answers.
"""
from __future__ import annotations

import os
from pathlib import Path
from core_py.loud import fell_back as _fell_back
from typing import Any, Dict, Optional

try:
    import torch
    from torch import nn
    import torch.nn.functional as F
    _TORCH = True
except Exception:  # the organ must import without torch
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    _TORCH = False


if _TORCH:

    class CrossAttentionVqaHead(nn.Module):
        """Question tokens attend to image patch tokens, then classify."""

        def __init__(self, dim: int, n_answers: int, hidden: int = 256,
                     heads: int = 4, dropout: float = 0.1):
            super().__init__()
            self.q_proj = nn.Linear(dim, hidden)
            self.k_proj = nn.Linear(dim, hidden)
            self.v_proj = nn.Linear(dim, hidden)
            self.attn = nn.MultiheadAttention(hidden, heads,
                                             dropout=dropout, batch_first=True)
            self.norm = nn.LayerNorm(hidden)
            self.drop = nn.Dropout(dropout)
            self.cls = nn.Sequential(
                nn.Linear(hidden, hidden), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(hidden, n_answers))

        def forward(self, question, question_mask, image, image_mask):
            """question [B,M,D], image [B,N,D]; masks are True for real tokens."""
            q = self.q_proj(question)
            k = self.k_proj(image)
            v = self.v_proj(image)
            attended, _w = self.attn(
                q, k, v, key_padding_mask=~(image_mask.bool()),
                need_weights=False)
            x = self.norm(q + attended)
            mask = question_mask.unsqueeze(-1).float()
            pooled = (x * mask).sum(1) / mask.sum(1).clamp(min=1.0)
            return self.cls(self.drop(pooled))

    class PooledFusionVqaHead(nn.Module):
        """Pool question/img states, attend patches to the question, classify.

        Unlike the token-to-token cross-attention head this keeps the global
        pooled image and question vectors, a question-weighted patch pool, and
        their products.  That is a stronger low-data prior for a frozen encoder
        and matches the pooled-feature training path.
        """

        def __init__(self, dim: int, n_answers: int, hidden: int = 1536,
                     dropout: float = 0.3):
            super().__init__()
            self.dim = int(dim)
            self.hidden = int(hidden)
            self.n_answers = int(n_answers)
            self.dropout = float(dropout)
            self.net = nn.Sequential(
                nn.LayerNorm(6 * self.dim),
                nn.Linear(6 * self.dim, self.hidden), nn.GELU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden, max(1, self.hidden // 2)), nn.GELU(),
                nn.Dropout(self.dropout),
                nn.Linear(max(1, self.hidden // 2), self.n_answers),
            )

        def forward(self, question, question_mask, image, image_mask):
            """question [B,M,D], image [B,N,D]; masks are True for real tokens."""
            if image_mask is not None:
                imask = image_mask.unsqueeze(-1).float()
                ip = (image * imask).sum(1) / imask.sum(1).clamp(min=1.0)
            else:
                ip = image.mean(1)
            ip = F.normalize(ip, p=2, dim=-1)
            qmask = question_mask.unsqueeze(-1).float()
            qn = (question * qmask).sum(1) / qmask.sum(1).clamp(min=1.0)
            qn = F.normalize(qn, p=2, dim=-1)
            pn = F.normalize(image, p=2, dim=-1)
            scores = (pn * qn.unsqueeze(1)).sum(-1)
            weights = torch.softmax(scores * 5.0, dim=-1)
            att = F.normalize((weights.unsqueeze(-1) * pn).sum(1), p=2, dim=-1)
            fused = torch.cat([ip, qn, att, ip * qn, att * qn, ip * att], dim=-1)
            return self.net(fused)

else:

    class CrossAttentionVqaHead:  # type: ignore[no-redef]
        def __init__(self, *_args: Any, **_kwargs: Any):
            raise RuntimeError("CrossAttentionVqaHead requires torch")

    class PooledFusionVqaHead:  # type: ignore[no-redef]
        def __init__(self, *_args: Any, **_kwargs: Any):
            raise RuntimeError("PooledFusionVqaHead requires torch")


def build_vqa_head(dim: int, n_answers: int, hidden: int = 256,
                   heads: int = 4, arch: str = "cross_attention",
                   dropout: float = 0.1) -> "nn.Module":
    if arch == "pooled_fusion":
        return PooledFusionVqaHead(dim=dim, n_answers=n_answers,
                                   hidden=hidden, dropout=dropout)
    return CrossAttentionVqaHead(dim=dim, n_answers=n_answers,
                                 hidden=hidden, heads=heads, dropout=dropout)


def save_head(head: "CrossAttentionVqaHead", path: str,
              meta: Optional[Dict[str, Any]] = None) -> None:
    import json

    torch.save({"state_dict": head.state_dict(), "meta": meta or {}}, path)
    if meta is not None:
        with open(path + ".json", "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=1)


def load_head(path: str, dim: int, n_answers: int,
              hidden: int = 256, heads: int = 4, arch: Optional[str] = None,
              dropout: Optional[float] = None) -> "nn.Module":
    meta: Dict[str, Any] = {}
    meta_path = path + ".json"
    if (arch is None or dropout is None) and os.path.isfile(meta_path):
        try:
            import json

            meta = json.load(open(meta_path, encoding="utf-8"))
        except Exception:
            _fell_back(f"unreadable VQA head metadata {meta_path}; using defaults")
            meta = {}
    arch = arch or meta.get("arch") or "cross_attention"
    if dropout is None:
        dropout = float(meta.get("dropout", 0.3 if arch == "pooled_fusion" else 0.1))
    head = build_vqa_head(dim=dim, n_answers=n_answers, hidden=hidden,
                          heads=heads, arch=arch, dropout=dropout)
    blob = torch.load(path, map_location="cpu", weights_only=False)
    head.load_state_dict(blob["state_dict"])
    head.eval()
    return head


_RUNTIME: Dict[str, Any] = {}


def default_head_path() -> Optional[str]:
    """Shipped VQA-head checkpoint, or the env override.

    The checkpoint is copied to ``models/vision_head/vqa_head.pt`` with its
    answer-vocabulary JSON; ``REBAR_VQA_HEAD`` may point at another pair.
    """
    env = (os.environ.get("REBAR_VQA_HEAD") or "").strip()
    if env and os.path.isfile(env):
        return env
    root = Path(__file__).resolve().parent.parent
    cand = root / "models" / "vision_head" / "vqa_head.pt"
    return str(cand) if cand.is_file() else None


def _load_runtime(head_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    if not _TORCH:
        return None
    path = head_path or default_head_path()
    if not path or not os.path.isfile(path + ".json"):
        return None
    key = os.path.abspath(path)
    hit = _RUNTIME.get(key)
    if hit is not None:
        return hit
    import json

    meta = json.load(open(path + ".json", encoding="utf-8"))
    vocab = list(meta.get("vocab") or [])
    if not vocab:
        return None
    dim = int(meta.get("dim") or 768)
    head = load_head(path, dim, len(vocab),
                     int(meta.get("hidden") or 256), int(meta.get("heads") or 4),
                     arch=meta.get("arch"), dropout=meta.get("dropout"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    head = head.to(device).eval()
    state = {"path": key, "vocab": vocab, "head": head, "device": device,
             "max_question_tokens": int(meta.get("max_question_tokens") or 32),
             "dim": dim}
    _RUNTIME[key] = state
    return state


def predict_vqa(image: Any, question: str, head_path: Optional[str] = None,
                top_k: int = 5) -> Optional[Dict[str, Any]]:
    """Run the shipped cross-attention VQA head on one image + question.

    Returns the predicted answer, its softmax confidence and the top-k
    alternatives, plus the checkpoint path. The head is frozen and only
    classifies; it never generates text. Returns ``None`` when torch, the
    local vision encoder, or the checkpoint is missing.
    """
    if not _TORCH:
        return None
    state = _load_runtime(head_path)
    if state is None:
        return None
    try:
        from organ.visual_encoding import (_image_to_pixel_values,
                                           _load_local_clip)
    except Exception:
        _fell_back("VQA head: image/text helpers unavailable")
        return None
    backend, model, tokenizer, device, preproc = _load_local_clip()
    if backend is None or model is None or tokenizer is None or preproc is None:
        return None
    try:
        import torch

        px = _image_to_pixel_values(image, preproc, device)
        steps = int(state["max_question_tokens"])
        tok = tokenizer(
            [question or ""], padding="max_length", max_length=steps,
            truncation=True, return_tensors="pt", return_attention_mask=True)
        tok = {k: v.to(device) for k, v in tok.items()}
        if "attention_mask" not in tok:
            tok["attention_mask"] = (
                tok["input_ids"] != tokenizer.pad_token_id).long()
        with torch.no_grad():
            img = model.vision_model(pixel_values=px).last_hidden_state
            q = model.text_model(**tok).last_hidden_state
            logits = state["head"](q, tok["attention_mask"].bool(), img,
                                   torch.ones(img.shape[:2], dtype=torch.bool,
                                              device=device))
            probs = logits.softmax(dim=-1)[0].detach().cpu()
        vals, idxs = probs.topk(min(top_k, len(state["vocab"])))
        ranked = [{"answer": state["vocab"][int(i)], "confidence": round(float(v), 4)}
                  for v, i in zip(vals, idxs)]
        return {"answer": ranked[0]["answer"],
                "confidence": ranked[0]["confidence"],
                "top_k": ranked,
                "checkpoint": state["path"],
                "backend": f"torch:{backend}"}
    except Exception:
        _fell_back("VQA head inference failed")
        return None
