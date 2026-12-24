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
from typing import Any, Dict, Optional

try:
    import torch
    from torch import nn
    _TORCH = True
except Exception:  # the organ must import without torch
    torch = None  # type: ignore
    nn = None  # type: ignore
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

else:

    class CrossAttentionVqaHead:  # type: ignore[no-redef]
        def __init__(self, *_args: Any, **_kwargs: Any):
            raise RuntimeError("CrossAttentionVqaHead requires torch")


def build_vqa_head(dim: int, n_answers: int, hidden: int = 256,
                   heads: int = 4) -> "CrossAttentionVqaHead":
    return CrossAttentionVqaHead(dim=dim, n_answers=n_answers,
                                 hidden=hidden, heads=heads)


def save_head(head: "CrossAttentionVqaHead", path: str,
              meta: Optional[Dict[str, Any]] = None) -> None:
    import json

    torch.save({"state_dict": head.state_dict(), "meta": meta or {}}, path)
    if meta is not None:
        with open(path + ".json", "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=1)


def load_head(path: str, dim: int, n_answers: int,
              hidden: int = 256, heads: int = 4) -> "CrossAttentionVqaHead":
    head = CrossAttentionVqaHead(dim=dim, n_answers=n_answers,
                                 hidden=hidden, heads=heads)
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
                     int(meta.get("hidden") or 256), int(meta.get("heads") or 4))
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
        return None
