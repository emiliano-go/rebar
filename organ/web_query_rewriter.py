"""Lazy T5-small state-conditioned query rewriter for looped web search.

Input format matches bench/build_query_rewriter_data.py exactly:

    question: <Q> || hop: <n> || queries: <q1> | <q2> ||
    resolved: <a1> | <a2> || evidence: <e1> || <e2>

The rewriter proposes the next search query given the loop state.  There is
no <DONE> token: the loop stops by attempting the original question over the
accumulated pool after every hop (reader-confidence stop gate in the loop
harness), because a DONE target measurably hurt the earlier planner.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

_MODEL = None
_TOKENIZER = None
_DEVICE = None
_MAX_INPUT = 512
_MAX_TARGET = 96


def _ckpt_path() -> str:
    return os.environ.get(
        "REBAR_WEB_REWRITER_CKPT",
        str(Path(__file__).resolve().parents[1] / "models/web_query_rewriter/t5_small_rewriter.pt"))


def enabled() -> bool:
    raw = os.environ.get("REBAR_WEB_QUERY_REWRITER", "0")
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
    _MAX_TARGET = int(ckpt.get("max_target", 96))
    _TOKENIZER = AutoTokenizer.from_pretrained(base)
    _MODEL = AutoModelForSeq2SeqLM.from_pretrained(base)
    _MODEL.load_state_dict(ckpt["state_dict"], strict=True)
    _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _MODEL.to(_DEVICE)
    _MODEL.eval()
    return _MODEL, _TOKENIZER, _DEVICE


def build_input(question: str, hop: int, queries: Sequence[str],
                resolved: Sequence[str], evidence: Sequence[str]) -> str:
    return (
        "question: %s || hop: %d || queries: %s || resolved: %s "
        "|| evidence: %s" % (
            str(question).strip(),
            int(hop),
            " | ".join(str(x) for x in queries if str(x)) or "none",
            " | ".join(str(x) for x in resolved if str(x)) or "none",
            " || ".join(str(x) for x in evidence if str(x)) or "none",
        ))


def next_query(question: str, queries: Sequence[str] = (),
               resolved: Sequence[str] = (), evidence: Sequence[str] = (),
               hop: int = 1) -> str:
    model, tok, device = _load()
    import torch
    src = build_input(question, hop, queries, resolved, evidence)
    enc = tok([src], return_tensors="pt", truncation=True,
              max_length=_MAX_INPUT)
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        out = model.generate(
            **enc, max_new_tokens=_MAX_TARGET,
            num_beams=1, do_sample=False)
    return tok.batch_decode(out, skip_special_tokens=True)[0].strip()


__all__ = ["build_input", "enabled", "next_query"]
