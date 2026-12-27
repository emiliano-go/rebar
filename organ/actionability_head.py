"""Top-level schema-conditioned actionability head.

Given one request unit and the *currently offered* method schemas, decide:
- action: call / no_call / clarify
- capability: satisfiable / missing_method / missing_param

The model is trained only on open function-calling rows, open tool
descriptions, and open conversation-type rows.  It never reads BFCL episodes
or BFCL gold calls.  Capability labels are learned from counterfactual schema
masking, so the head generalizes to tools it has not seen by name.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

from organ.conversation_head import feature_indices
from organ.method_choice_head import features as method_features

_DIM = 4096
_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT = _ROOT / "models" / "actionability_head" / "actionability_head.pt"
_MODEL = None
_META = None
_PAIR_MODEL = None
_PAIR_TOK = None
_PAIR_DEFAULT = _ROOT / "models" / "actionability_head" / "pair_encoder"
ACTION_LABELS = ["call", "no_call", "clarify"]
CAP_LABELS = ["satisfiable", "missing_method", "missing_param"]


def enabled() -> bool:
    raw = os.environ.get("REBAR_ACTIONABILITY_HEAD")
    if raw is not None:
        return str(raw).strip().lower() not in ("0", "false", "off", "no")
    try:
        from organ import head_registry as H
        return H.head_enabled("actionability_head")
    except Exception:
        return False


def _spec_dict(spec: Any) -> Dict[str, Any]:
    if isinstance(spec, dict):
        fn = spec.get("function") if isinstance(spec.get("function"), dict) else spec
        params = fn.get("parameters") or {}
        props = params.get("properties") or {}
        return {
            "name": str(fn.get("name") or ""),
            "description": str(fn.get("description") or ""),
            "parameters": params,
            "required": list(params.get("required") or []),
            "props": props,
        }
    # BFCL Method object.
    params = {"type": "dict", "properties": getattr(spec, "properties", {}) or {},
              "required": list(getattr(spec, "required", []) or [])}
    return {
        "name": str(getattr(spec, "name", "") or ""),
        "description": str(getattr(spec, "description", "") or ""),
        "parameters": params,
        "required": list(getattr(spec, "required", []) or []),
        "props": getattr(spec, "properties", {}) or {},
    }


def _compact(spec: Dict[str, Any]) -> Dict[str, Any]:
    desc = spec.get("description") or ""
    if "tool description:" in desc.lower():
        desc = desc.split("Tool description:", 1)[1].strip()
    return {
        "name": spec.get("name", ""),
        "description": desc[:260],
        "required": list(spec.get("required") or []),
        "props": {k: str((v or {}).get("type", "any"))
                  for k, v in (spec.get("props") or {}).items()},
    }


def _tools_text(tools: Sequence[Dict[str, Any]]) -> str:
    lines = ["<tools>"]
    for t in tools:
        c = _compact(t)
        params = ", ".join(
            ("%s:%s" % (k, v)) for k, v in (c.get("props") or {}).items())
        req = ",".join(c.get("required") or [])
        lines.append("- %s | %s | required=%s | params=%s" % (
            c.get("name", ""), (c.get("description", "") or "")[:140],
            req, params))
    return "\n".join(lines)


def _tokens(text: str) -> List[str]:
    import re
    return re.findall(r"[a-z0-9]+", str(text or "").lower())


def _pair_model():
    global _PAIR_MODEL, _PAIR_TOK
    if _PAIR_MODEL is not None:
        return _PAIR_MODEL, _PAIR_TOK
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    path = os.environ.get("REBAR_ACTIONABILITY_PAIR_CKPT") or str(_PAIR_DEFAULT)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev).eval()
    _PAIR_MODEL, _PAIR_TOK = model, tok
    return _PAIR_MODEL, _PAIR_TOK


def pair_scores(query: str, tools: Sequence[Any], state: str = "") -> List[float]:
    """Cross-encoder relevance of the request to every offered schema."""
    specs = [_spec_dict(t) for t in tools if _spec_dict(t).get("name")]
    if not specs:
        return []
    try:
        import torch
        model, tok = _pair_model()
        descs = [(_compact(s).get("description") or
                  str(s.get("name", "")).replace("_", " ")) for s in specs]
        q = (str(state or "") + " " + str(query or "")).strip()
        dev = next(model.parameters()).device
        vals = []
        for start in range(0, len(descs), 64):
            b = tok([q] * len(descs[start:start + 64]), descs[start:start + 64],
                    padding=True, truncation=True, max_length=256,
                    return_tensors="pt").to(dev)
            with torch.no_grad():
                out = model(**b).logits.squeeze(-1).reshape(-1)
            vals.extend(out.detach().cpu().tolist())
        return [float(v) for v in vals]
    except Exception:
        return [0.0] * len(specs)


def _numeric(query: str, tools: Sequence[Dict[str, Any]],
             pair: Sequence[float] | None = None) -> np.ndarray:
    q = _tokens(query)
    qset = set(q)
    feats = []
    if tools:
        rows = np.asarray([method_features(query, t) for t in tools],
                          dtype=np.float64)
        # Keep the best, average, top-2 mean, and worst schema overlap; these
        # are the aggregate signals a set encoder would learn.
        rows_sorted = np.sort(rows, axis=0)
        maxv = rows.max(axis=0)
        meanv = rows.mean(axis=0)
        top2 = rows_sorted[-min(2, rows.shape[0]):].mean(axis=0)
        minv = rows.min(axis=0)
        feats.extend(maxv.tolist())
        feats.extend(meanv.tolist())
        feats.extend(top2.tolist())
        feats.extend(minv.tolist())
        all_schema_tokens = set()
        for t in tools:
            c = _compact(t)
            all_schema_tokens.update(_tokens(c.get("name", "")))
            all_schema_tokens.update(_tokens(c.get("description", "")))
            for k in (c.get("props") or {}):
                all_schema_tokens.update(_tokens(k))
            for k in (c.get("required") or []):
                all_schema_tokens.update(_tokens(k))
        cover = len(qset & all_schema_tokens) / max(1, len(qset))
        name_tokens = set()
        desc_covers = []
        for t in tools:
            c = _compact(t)
            name_tokens.update(_tokens(c.get("name", "")))
            desc_covers.append(len(qset & set(_tokens(c.get("description", "")))) /
                               max(1, len(qset)))
        name_cover = len(qset & name_tokens) / max(1, len(qset))
        desc_cover = max(desc_covers) if desc_covers else 0.0
        n_req_cov = [len(qset & set(_tokens(k)))
                     for t in tools for k in (t.get("required") or [])]
        max_req_cov = max(n_req_cov) if n_req_cov else 0.0
    else:
        feats.extend([0.0] * 60)
        cover = 0.0
        max_req_cov = 0.0
        name_cover = 0.0
        desc_cover = 0.0
    feats.extend([
        min(1.0, len(q) / 40.0),
        min(1.0, len(tools) / 12.0),
        cover,
        min(1.0, max_req_cov / 2.0),
        name_cover,
        desc_cover,
    ])
    if pair is not None and len(pair):
        vals = sorted(float(x) for x in pair)
        maxp = vals[-1]
        top2 = sum(vals[-min(2, len(vals)):]) / min(2, len(vals))
        meanp = sum(vals) / len(vals)
        # pair scores can be negative; squash with a stable logistic.
        sig = lambda z: 1.0 / (1.0 + np.exp(-max(-20.0, min(20.0, float(z)))))
        feats.extend([sig(maxp), sig(top2), sig(meanp), sig(maxp - meanp)])
    else:
        feats.extend([0.0, 0.0, 0.0, 0.0])
    return np.asarray(feats, dtype=np.float64)


def build_input(query: str, tools: Sequence[Any], state: str = "",
                pair: Sequence[float] | None = None):
    specs = [_spec_dict(t) for t in tools if _spec_dict(t).get("name")]
    text = (str(state or "") + "\n" + str(query or "") + "\n"
            + _tools_text(specs))
    if pair is None:
        pair = [0.0] * len(specs)
    return text, _numeric(str(query or ""), specs, pair)


class _Model:
    pass


def _build_model_cls():
    import torch

    class Model(torch.nn.Module):
        def __init__(self, dim: int, hidden: int, n_numeric: int):
            super().__init__()
            self.bag = torch.nn.EmbeddingBag(2 * dim, hidden, mode="sum")
            self.norm = torch.nn.LayerNorm(n_numeric)
            self.net = torch.nn.Sequential(
                torch.nn.Linear(hidden + n_numeric, hidden),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.1),
                torch.nn.Linear(hidden, hidden),
                torch.nn.ReLU(),
            )
            self.action = torch.nn.Linear(hidden, len(ACTION_LABELS))
            self.capability = torch.nn.Linear(hidden, len(CAP_LABELS))

        def forward(self, indices, offsets, numeric):
            h = torch.relu(self.bag(indices, offsets))
            x = torch.cat([h, self.norm(numeric)], dim=-1)
            z = self.net(x)
            return self.action(z), self.capability(z)

    return Model


try:
    _Model = _build_model_cls()
except Exception:
    _Model = None


def _load():
    global _MODEL, _META
    if _MODEL is not None:
        return _MODEL, _META
    import torch
    path = os.environ.get("REBAR_ACTIONABILITY_HEAD_CKPT") or str(_DEFAULT)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = _Model(ck["dim"], ck["hidden"], ck["n_numeric"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    _MODEL, _META = model, ck
    return _MODEL, _META


def _pack_texts(texts):
    import torch
    flat, offsets = [], []
    for text in texts:
        idx = feature_indices(text)
        offsets.append(len(flat))
        flat.extend(idx)
    return (torch.tensor(flat, dtype=torch.long),
            torch.tensor(offsets, dtype=torch.long))


def classify(query: str, tools: Sequence[Any], state: str = "") -> Dict[str, Any]:
    """Return action/capability predictions; safe default is call/satisfiable."""
    default = {"action": "call", "capability": "satisfiable",
               "confidence": 0.0, "action_probs": {}, "capability_probs": {}}
    if not enabled():
        return default
    try:
        import torch
        model, meta = _load()
        tools_list = list(tools) if tools is not None else []
        ps = pair_scores(query, tools_list, state)
        text, numeric = build_input(query, tools_list, state, ps)
        idx, offsets = _pack_texts([text])
        mean = np.asarray(meta["mean"], dtype=np.float32)
        std = np.asarray(meta["std"], dtype=np.float32)
        std[std < 1e-6] = 1.0
        num = torch.tensor(((numeric - mean) / std)[None, :], dtype=torch.float32)
        with torch.no_grad():
            a_logits, c_logits = model(idx, offsets, num)
            ap = torch.softmax(a_logits.squeeze(0), dim=-1).tolist()
            cp = torch.softmax(c_logits.squeeze(0), dim=-1).tolist()
        ai = max(range(len(ap)), key=ap.__getitem__)
        ci = max(range(len(cp)), key=cp.__getitem__)
        return {
            "action": ACTION_LABELS[ai], "capability": CAP_LABELS[ci],
            "confidence": float(min(ap[ai], cp[ci])),
            "action_probs": {ACTION_LABELS[i]: float(ap[i])
                             for i in range(len(ap))},
            "capability_probs": {CAP_LABELS[i]: float(cp[i])
                                 for i in range(len(cp))},
        }
    except Exception:
        return default


def is_missing_method(query: str, tools: Sequence[Any], state: str = "",
                      threshold: float = 0.55) -> bool:
    r = classify(query, tools, state)
    p = r["capability_probs"].get("missing_method", 0.0)
    return r["capability"] == "missing_method" and p >= threshold
