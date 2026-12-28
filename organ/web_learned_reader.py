"""Lazy T5-small reader trained on open HotpotQA question+passages."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, List, Sequence


_MODEL = None
_TOKENIZER = None
_DEVICE = None
_MAX_INPUT = 512
_MAX_TARGET = 32


def _ckpt_path() -> str:
    return os.environ.get(
        "REBAR_WEB_READER_CKPT",
        str(Path(__file__).resolve().parents[1] / "models/web_reader/t5_small_reader.pt"))


def enabled() -> bool:
    raw = os.environ.get("REBAR_WEB_LEARNED_READER", "0")
    return raw.strip().lower() not in ("0", "false", "off", "no")


def _load():
    global _MODEL, _TOKENIZER, _DEVICE, _MAX_INPUT, _MAX_TARGET
    if _MODEL is not None:
        return _MODEL, _TOKENIZER, _DEVICE
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    path = _ckpt_path()
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    ckpt = torch.load(path, map_location="cpu")
    base = ckpt.get("base_model", "google-t5/t5-small")
    _MAX_INPUT = int(ckpt.get("max_input", 512))
    _MAX_TARGET = int(ckpt.get("max_target", 32))
    _TOKENIZER = AutoTokenizer.from_pretrained(base)
    _MODEL = AutoModelForSeq2SeqLM.from_pretrained(base)
    _MODEL.load_state_dict(ckpt["state_dict"], strict=True)
    _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _MODEL.to(_DEVICE)
    _MODEL.eval()
    return _MODEL, _TOKENIZER, _DEVICE


def answer(question: str, passages: Sequence[Any],
           max_chars: int = 1800) -> str:
    model, tok, device = _load()
    import torch
    parts = []
    for p in list(passages)[:4]:
        title = str(getattr(p, "title", "") or "")
        text = str(getattr(p, "text", "") or "")
        if text:
            parts.append(("[%s] %s" % (title, text)).strip())
    context = " ".join(parts)[:max_chars]
    src = "question: %s || context: %s" % (question, context)
    enc = tok([src], return_tensors="pt", truncation=True,
              max_length=_MAX_INPUT)
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        out = model.generate(
            **enc, max_new_tokens=_MAX_TARGET,
            num_beams=1, do_sample=False)
    return tok.batch_decode(out, skip_special_tokens=True)[0].strip()


__all__ = ["enabled", "answer"]
