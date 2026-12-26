"""Small listwise selector over web-search answer candidates.

The heuristic and QA readers produce competing spans.  This module turns
those candidates into a compact feature vector and learns which one to keep.
Training lives in ``training/train_web_selector.py``; inference is opt-in
with REBAR_WEB_SELECTOR=1.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
from torch import nn

from organ.web_reasoning import candidates_for, content_words

_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_CKPT = _ROOT / "models" / "web_selector" / "web_candidate_selector.pt"
_MODEL = None

KINDINGS = ("person", "place", "org", "number", "name")

FEATURE_NAMES = (
    "hw_score",
    "qa_score",
    "is_qa",
    "support_count",
    "source_count",
    "support_hops",
    "best_rank_inv",
    "max_passage_score",
    "title_hit",
    "in_question",
    "token_len",
    "is_numeric",
    "is_date",
    "kind_match",
    "source_match",
    "kind_person",
    "kind_place",
    "kind_org",
    "kind_number",
    "kind_name",
    "kind_boolean",
)


def norm_key(text: str) -> str:
    text = re.sub(r"\([^)]*\)", " ", text or "")
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def matches_gold(value: str, gold: str) -> bool:
    """Conservative match used for teacher labels, not benchmark scoring."""
    v = norm_key(value)
    g = norm_key(gold)
    if not v or not g:
        return False
    if v == g or g in v:
        return True
    vt = set(v.split())
    gt = set(g.split())
    return len(vt) >= 2 and vt == gt


def _add_support(rec: Dict[str, Any], passages: Sequence[Any]) -> None:
    seen = {(getattr(p, "url", ""), getattr(p, "text", ""))
            for p in rec["support"]}
    for p in passages:
        key = (getattr(p, "url", ""), getattr(p, "text", ""))
        if key not in seen:
            seen.add(key)
            rec["support"].append(p)


def build_candidate_pool(
        ranked: Sequence[Any], question: str, expected_kind: str,
        qa_candidates: Sequence[Dict[str, Any]],
        modifiers: Sequence[str] = ()) -> List[Dict[str, Any]]:
    """Merge QA spans and heuristic candidates into one value-keyed pool."""
    pool: Dict[str, Dict[str, Any]] = {}

    def ensure(value: str, kind: str) -> Dict[str, Any]:
        key = norm_key(value)
        rec = pool.get(key)
        if rec is None:
            rec = {"value": value, "kinds": set(), "score": 0.0,
                   "qa_score": 0.0, "support": []}
            pool[key] = rec
        rec["kinds"].add(kind)
        return rec

    for c in qa_candidates or []:
        value = str(c.get("answer") or c.get("value") or "").strip()
        if not value:
            continue
        rec = ensure(value, "qa")
        rec["qa_score"] = max(rec["qa_score"], float(c.get("score") or 0.0))
        passage = c.get("passage")
        if passage is not None:
            _add_support(rec, [passage])

    for kind in KINDINGS:
        try:
            found = candidates_for(
                ranked, kind, question=question, target_hop=None)
        except Exception:
            found = []
        for cand in found:
            value = str(getattr(cand, "value", "") or "").strip()
            if not value:
                continue
            rec = ensure(value, kind)
            rec["score"] = max(rec["score"], float(getattr(cand, "score", 0.0)))
            _add_support(rec, list(getattr(cand, "support", []) or []))

    if expected_kind == "boolean":
        for passage in ranked:
            text = str(getattr(passage, "text", "") or "")
            for value in ("yes", "no"):
                if re.search(r"\b%s\b" % value, text, re.I):
                    rec = ensure(value, "boolean")
                    rec["score"] = max(rec["score"], 0.5)
                    _add_support(rec, [passage])
    return list(pool.values())


def _source_tokens(modifiers: Sequence[str]) -> List[str]:
    out = []
    for m in modifiers or []:
        for t in content_words(str(m)):
            if t not in out:
                out.append(t)
    return out


def feature_vector(rec: Dict[str, Any], question: str,
                   expected_kind: str,
                   modifiers: Sequence[str] = ()) -> List[float]:
    value = str(rec.get("value") or "")
    support = list(rec.get("support") or [])
    titles = " ".join(str(getattr(p, "title", "")) for p in support).lower()
    urls = " ".join(str(getattr(p, "url", "")) for p in support).lower()
    kinds = set(rec.get("kinds") or ())
    ranks = [float(getattr(p, "rank", 0)) for p in support]
    hops = {getattr(p, "hop", 0) for p in support}
    p_scores = [float(getattr(p, "score", 0.0)) for p in support]
    src_tokens = _source_tokens(modifiers)
    source_match = 0.0
    if src_tokens:
        hay = titles + " " + urls
        source_match = 1.0 if any(t in hay for t in src_tokens) else 0.0
    token_count = len(value.split())
    vlow = value.lower()
    return [
        float(rec.get("score") or 0.0),
        float(rec.get("qa_score") or 0.0),
        1.0 if "qa" in kinds else 0.0,
        float(len(support)),
        float(len({getattr(p, "url", "") for p in support})),
        float(len(hops)),
        1.0 / (1.0 + min(ranks)) if ranks else 0.0,
        max(p_scores) if p_scores else 0.0,
        1.0 if vlow and vlow in titles else 0.0,
        1.0 if vlow and vlow in (question or "").lower() else 0.0,
        min(1.0, token_count / 10.0),
        1.0 if re.search(r"\d", value) else 0.0,
        1.0 if re.search(r"(?i)\b(1\d{3}|20\d{2}|january|february|march|"
                         r"april|may|june|july|august|september|october|"
                         r"november|december|bc|ce)\b", value) else 0.0,
        1.0 if expected_kind and expected_kind in kinds else 0.0,
        source_match,
        1.0 if "person" in kinds else 0.0,
        1.0 if "place" in kinds else 0.0,
        1.0 if "org" in kinds else 0.0,
        1.0 if "number" in kinds else 0.0,
        1.0 if "name" in kinds else 0.0,
        1.0 if "boolean" in kinds else 0.0,
    ]


class CandidateSelector(nn.Module):
    def __init__(self, input_dim: int = len(FEATURE_NAMES),
                 hidden: int = 32) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden = hidden
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    @torch.no_grad()
    def select(self, pool: Sequence[Dict[str, Any]], question: str,
               expected_kind: str,
               modifiers: Sequence[str] = ()
               ) -> Optional[Dict[str, Any]]:
        if not pool:
            return None
        feats = torch.tensor([
            feature_vector(r, question, expected_kind, modifiers)
            for r in pool
        ], dtype=torch.float32)
        logits = self.forward(feats)
        probs = torch.softmax(logits, dim=0)
        idx = int(torch.argmax(probs).item())
        out = dict(pool[idx])
        out["_prob"] = float(probs[idx].item())
        return out


def save_selector(model: CandidateSelector, path: str | os.PathLike[str]
                  ) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "feature_names": list(FEATURE_NAMES),
        "input_dim": model.input_dim,
        "hidden": model.hidden,
    }, path)


def load_selector(path: str | os.PathLike[str]) -> Optional[CandidateSelector]:
    p = Path(path)
    if not p.is_file():
        return None
    try:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        model = CandidateSelector(
            int(ck.get("input_dim", len(FEATURE_NAMES))),
            int(ck.get("hidden", 32)))
        model.load_state_dict(ck.get("state_dict") or ck)
        model.eval()
        return model
    except Exception:
        return None


def enabled() -> bool:
    return os.environ.get("REBAR_WEB_SELECTOR", "0").strip().lower() not in (
        "0", "false", "no", "off", "")


def get_selector() -> Optional[CandidateSelector]:
    global _MODEL
    if not enabled():
        return None
    if _MODEL is None:
        path = os.environ.get("REBAR_WEB_SELECTOR_CKPT", str(_DEFAULT_CKPT))
        _MODEL = load_selector(path)
    return _MODEL


__all__ = [
    "FEATURE_NAMES",
    "CandidateSelector",
    "build_candidate_pool",
    "enabled",
    "feature_vector",
    "get_selector",
    "load_selector",
    "matches_gold",
    "norm_key",
    "save_selector",
]
