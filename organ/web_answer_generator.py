"""Lazy T5-small verbose grounded answer generator (the LM half).

Input: question, the reader's short answer and the cited evidence rows.
Output: a verbose grounded answer that restates the short answer, quotes a
supporting evidence sentence and cites [S<n>].  Enabled by default
(REBAR_WEB_ANSWER_GENERATOR=1); set REBAR_WEB_ANSWER_GENERATOR=0 to
disable and use the deterministic card; checkpoint via
REBAR_WEB_ANSWER_GENERATOR_CKPT (default models/web_answer_generator/
t5_small_generator_rl.pt; RL checkpoint is better on open val).  The
short answer the pipeline returns is never
changed by this organ.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Sequence

_MODEL = None
_TOKENIZER = None
_DEVICE = None
_MAX_INPUT = 512
_MAX_TARGET = 128
_STYLE_CONTROL = False

# Control codes for the v2 SL checkpoint: T5 collapses to one template
# without an explicit style marker (mode collapse), so the source carries
# a style token chosen deterministically from (question, answer).  The
# token is only added for checkpoints trained with style_control=True so
# the older RL checkpoint keeps its original source format.
STYLE_LABELS = (
    "answer-first",
    "based-evidence",
    "bare-answer",
    "evidence-quote",
    "according-quote",
    "answer-long",
    "bare-short",
    "source-quote",
)


def select_style(question: str, answer: str) -> str:
    key = ("%s || %s" % (str(question or ""), str(answer or ""))).strip().lower()
    digest = hashlib.md5(key.encode("utf-8")).digest()
    return STYLE_LABELS[int.from_bytes(digest[:4], "big") % len(STYLE_LABELS)]


def _ckpt_path() -> str:
    return os.environ.get(
        "REBAR_WEB_ANSWER_GENERATOR_CKPT",
        str(Path(__file__).resolve().parents[1] / "models/web_answer_generator/t5_small_generator_rl.pt"))


def enabled() -> bool:
    raw = os.environ.get("REBAR_WEB_ANSWER_GENERATOR", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def _load():
    global _MODEL, _TOKENIZER, _DEVICE, _MAX_INPUT, _MAX_TARGET
    global _STYLE_CONTROL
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
    _MAX_TARGET = int(ckpt.get("max_target", 128))
    _STYLE_CONTROL = bool(ckpt.get("style_control", False))
    _TOKENIZER = AutoTokenizer.from_pretrained(base)
    _MODEL = AutoModelForSeq2SeqLM.from_pretrained(base)
    _MODEL.load_state_dict(ckpt["state_dict"], strict=True)
    _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _MODEL.to(_DEVICE)
    _MODEL.eval()
    return _MODEL, _TOKENIZER, _DEVICE


def build_source(question: str, answer: str,
                 evidence: Sequence[Any], style: str = "") -> str:
    parts: List[str] = []
    for i, item in enumerate(list(evidence)[:2]):
        if isinstance(item, dict):
            cite = item.get("citation") or (i + 1)
            title = str(item.get("title") or "")
            text = str(item.get("text") or "")[:300]
            # Training sources ("[S1] <sentence>") have no page title in
            # the evidence row; keep inference identical so the model
            # quotes the sentence instead of title+sentence.
            body = text or title[:300]
            parts.append("[S%s] %s" % (cite, body))
        else:
            parts.append("[S%d] %s" % (i + 1, str(item)[:300]))
    body = "question: %s || answer: %s || evidence: %s" % (
        question, answer, " ".join(parts))
    if style:
        return "style: %s || %s" % (style, body)
    return body


_RUST_META: Dict[str, Any] = {}


def _rust_meta() -> Dict[str, Any]:
    if _RUST_META:
        return _RUST_META
    from organ import web_cpu_runtime as _rt
    meta = _rt.t5_meta()
    _RUST_META.update(meta)
    return _RUST_META


def generate(question: str, answer: str,
             evidence: Sequence[Any]) -> str:
    from organ import web_cpu_runtime as _rt
    if _rt.runtime() == "rust":
        meta = _rust_meta()
        style = select_style(question, answer) if meta.get("style_control") else ""
        src = build_source(question, answer, evidence, style=style)
        return _rt.generate(src).strip()
    model, tok, device = _load()
    import torch
    style = select_style(question, answer) if _STYLE_CONTROL else ""
    src = build_source(question, answer, evidence, style=style)
    enc = tok([src], return_tensors="pt", truncation=True,
              max_length=_MAX_INPUT)
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=_MAX_TARGET,
                             num_beams=1, do_sample=False)
    return tok.batch_decode(out, skip_special_tokens=True)[0].strip()


def project_short(text: str) -> str:
    """Short answer projected from a verbose grounded answer."""
    t = str(text or "").strip()
    m = re.search(
        r"(?i)(?:the answer is|answer:)\s*(.+?)(?:\s*\[S\d+\]|[.;](?:\s|$)|$)", t)
    if m:
        return m.group(1).strip(" .\"'")
    lead = re.sub(
        r"(?i)^(?:based on the evidence|according to the source|"
        r"the source confirms this|the evidence shows that)\s*[:,]?\s*",
        "", t)
    m = re.match(r"(.*?)\s*\[S\d+\]", lead)
    if m:
        return m.group(1).strip(" .\"'")
    return lead.split(".")[0].strip(" .\"'")
