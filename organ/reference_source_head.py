"""Top-level learned reference-source head, generalized across APIs.

Given a clause, a parameter name, and ordered candidate values (each tagged
with a generic source such as ``prior_result``, ``state``, or
``current_span``), the head selects the candidate the clause refers to or
abstains (``missing``).  It is deliberately domain-neutral: no filesystem,
travel, or file-name code lives here, and the organ supplies the candidate
pool.  Common text/ordinal/demonstrative/state reference forms are learned
from broad synthetic examples across many parameter names, value kinds and
languages.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

_DIM = 4096
_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT = _ROOT / "models" / "reference_source_head" / "reference_source_head.pt"
_SOURCES = ["prior_result", "state", "current_span", "missing"]
_MODEL = None
_META = None
_LOCK = threading.Lock()


def _candidate_dicts(candidates: Iterable[Any]) -> List[Dict[str, Any]]:
    out = []
    for item in candidates or ():
        if isinstance(item, dict):
            if "value" in item:
                out.append({"value": item.get("value"),
                            "source": str(item.get("source") or "prior_result"),
                            "meta": item.get("meta") or {}})
        elif item is not None:
            out.append({"value": item, "source": "prior_result", "meta": {}})
    return out


def _dense(clause: str, param: str, cand: Dict[str, Any], index: int,
           count: int) -> List[float]:
    value = str(cand.get("value", ""))
    low = str(clause or "").lower()
    source = str(cand.get("source") or "prior_result")
    return [
        -1.0 if source == "missing" else (index / max(1, count - 1)),
        min(1.0, count / 8.0),
        1.0 if value and value.lower() in low else 0.0,
        1.0 if str(param or "").lower() in low else 0.0,
        min(1.0, len(value) / 40.0),
        1.0 if source == "prior_result" else 0.0,
        1.0 if source == "state" else 0.0,
        1.0 if source == "current_span" else 0.0,
        1.0 if source == "missing" else 0.0,
    ]


def _near_param(clause: str, param: str) -> str:
    """A generic local window around the parameter word.

    Ordinal words often modify another noun in the same clause (“the last
    line of the first file”); the head gets the tokens near the parameter
    word so it can bind the ordinal to the parameter, not the nearest
    globally.
    """
    import re
    tokens = re.findall(r"[\w']+", str(clause or "").lower())
    parts = [w for w in re.split(r"[^a-z0-9]+", str(param or "").lower()) if w]
    if not tokens or not parts:
        return ""
    pos = None
    for part in parts:
        for i, tok in enumerate(tokens):
            if tok == part or tok.startswith(part[:5]):
                pos = i
                break
        if pos is not None:
            break
    if pos is None:
        return ""
    return " ".join(tokens[max(0, pos - 4): min(len(tokens), pos + len(parts) + 2)])


def _text(clause: str, param: str, cand: Dict[str, Any],
          index: Optional[int] = None) -> str:
    near = _near_param(clause, param)
    bind = ""
    if index is not None:
        bind = " ".join("bind_%s_%s" % (tok, index)
                        for tok in near.split())
    return "%s || parameter=%s || near=%s || bind=%s || candidate=%s || source=%s" % (
        clause, param, near, bind,
        cand.get("value", ""), cand.get("source", ""))


def _load():
    global _MODEL, _META
    if _MODEL is not None:
        return _MODEL, _META
    import torch
    from organ.conversation_head import feature_indices
    path = os.environ.get("REBAR_REFERENCE_SOURCE_HEAD_CKPT") or _DEFAULT
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = ReferenceModel(ck["dim"], ck["hidden"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    _MODEL, _META = model, ck
    return _MODEL, _META


class ReferenceModel:
    pass


def _build_model():
    import torch
    class Model(torch.nn.Module):
        def __init__(self, dim, hidden):
            super().__init__()
            self.bag = torch.nn.EmbeddingBag(2 * dim, hidden, mode="sum")
            self.net = torch.nn.Sequential(
                torch.nn.Linear(hidden + 9, hidden), torch.nn.ReLU(),
                torch.nn.Linear(hidden, 1))
        def forward(self, indices, offsets, dense):
            h = torch.relu(self.bag(indices, offsets))
            return self.net(torch.cat([h, dense], dim=-1)).squeeze(-1)
    return Model


try:
    ReferenceModel = _build_model()
except Exception:
    ReferenceModel = None


def _pack(texts, dense):
    import torch
    from organ.conversation_head import feature_indices
    flat, offsets = [], []
    for text in texts:
        idx = feature_indices(text)
        offsets.append(len(flat))
        flat.extend(idx)
    return (torch.tensor(flat, dtype=torch.long),
            torch.tensor(offsets, dtype=torch.long),
            torch.tensor(dense, dtype=torch.float32))


def enabled() -> bool:
    try:
        from organ import head_registry as H
        return H.head_enabled("reference_source_head")
    except Exception:
        return False


def resolve(clause: str, param: str, candidates: Iterable[Any],
            explicit: Any = None) -> dict:
    """Select a candidate or return ``missing``.

    ``candidates`` may be raw values or ``{"value", "source"}`` dicts.  An
    ``explicit`` literal, when supplied, is added as a ``current_span``
    candidate so the head can choose explicit mention over stored state.
    """
    if not enabled():
        return {"source": "missing", "index": None, "value": None,
                "confidence": 0.0}
    cands = _candidate_dicts(candidates)
    if explicit is not None:
        cands.append({"value": explicit, "source": "current_span", "meta": {}})
    cands.append({"value": "", "source": "missing", "meta": {}})
    if not cands:
        return {"source": "missing", "index": None, "value": None,
                "confidence": 0.0}
    try:
        import torch
        model, _meta = _load()
        texts = [_text(str(clause or ""), str(param or ""), c, i)
                 for i, c in enumerate(cands)]
        dense = [_dense(str(clause or ""), str(param or ""), c, i, len(cands))
                 for i, c in enumerate(cands)]
        x, off, d = _pack(texts, dense)
        with torch.no_grad():
            logits = model(x, off, d)
            probs = torch.softmax(logits, dim=-1).tolist()
        best = max(range(len(probs)), key=probs.__getitem__)
        chosen = cands[best]
        source = str(chosen.get("source") or "prior_result")
        idx = None if source == "missing" else best
        return {"source": source, "index": idx,
                "value": None if source == "missing" else chosen.get("value"),
                "confidence": float(probs[best])}
    except Exception:
        return {"source": "missing", "index": None, "value": None,
                "confidence": 0.0}


def threshold() -> float:
    try:
        return float(os.environ.get("REBAR_REFERENCE_SOURCE_THRESHOLD", "0.80"))
    except Exception:
        return 0.80
