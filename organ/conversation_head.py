"""Multilingual conversation-type head trained on open dialogue datasets.

MASSIVE 1.1 supplies 60 assistant intents over 51 languages; MRDA/SILICONE
supplies five general dialogue acts.  Features are hashed Unicode character
n-grams plus word n-grams, so the head is not tied to English keywords.
"""
from __future__ import annotations

import hashlib, os, re, unicodedata

_DIM = 4096
_BUCKETS = 2 * _DIM
_MODEL = None
_META = None
_DEFAULT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "models", "conversation_head", "conversation_head.pt")


def enabled() -> bool:
    raw = os.environ.get("REBAR_CONVERSATION_HEAD")
    if raw is not None:
        return str(raw).strip().lower() not in ("0", "false", "off", "no")
    try:
        from organ import head_registry as H
        return H.head_enabled("conversation_head")
    except Exception:
        return _DEFAULT_IS_FILE if "_DEFAULT_IS_FILE" in globals() else True


def _norm(text):
    text = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return " " + re.sub(r"\s+", " ", text).strip() + " "


def feature_indices(text):
    """Signed hashed character/word n-gram buckets in [0, 2*dim)."""
    s = _norm(text)
    feats = []
    for n in (2, 3, 4):
        for i in range(0, max(0, len(s) - n + 1)):
            feats.append(s[i:i + n])
    words = re.findall(r"[\w']+", s, flags=re.UNICODE)
    feats.extend("w:" + w for w in words)
    for a, b in zip(words, words[1:]):
        feats.append("b:" + a + "_" + b)
    out = []
    for f in feats:
        h = hashlib.blake2b(f.encode("utf-8", "ignore"), digest_size=8).digest()
        value = int.from_bytes(h, "little")
        idx = value % _DIM
        out.append(idx if ((value >> 63) & 1) else idx + _DIM)
    return out


def _load():
    global _MODEL, _META
    if _MODEL is not None:
        return _MODEL, _META
    import torch
    path = os.environ.get("REBAR_CONVERSATION_HEAD_CKPT") or _DEFAULT
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = ConversationModel(ck["dim"], ck["hidden"], ck["label_sizes"])
    model.load_state_dict(ck["state_dict"]); model.eval()
    _MODEL, _META = model, ck
    return _MODEL, _META


class ConversationModel:
    """Lazy torch module class, defined in build() to keep import light."""
    pass


def _build_model_cls():
    import torch
    class Model(torch.nn.Module):
        def __init__(self, dim, hidden, task_sizes):
            super().__init__()
            self.bag = torch.nn.EmbeddingBag(2 * dim, hidden, mode="sum")
            self.heads = torch.nn.ModuleDict(
                {task: torch.nn.Linear(hidden, int(n))
                 for task, n in task_sizes.items()})
        def forward(self, indices, offsets, task):
            h = torch.relu(self.bag(indices, offsets))
            return self.heads[task](h)
    return Model


# bind module-level class after torch is available in _load
try:
    ConversationModel = _build_model_cls()
except Exception:
    ConversationModel = None


def _pack(texts):
    import torch
    flat, offsets = [], []
    for text in texts:
        idx = feature_indices(text)
        offsets.append(len(flat))
        flat.extend(idx)
    return (torch.tensor(flat, dtype=torch.long),
            torch.tensor(offsets, dtype=torch.long))


def _predict(text):
    import torch
    model, meta = _load()
    idx, offsets = _pack([text])
    labels = meta["labels"]
    out = {}
    with torch.no_grad():
        for task in (meta.get("task_sizes") or meta["label_sizes"]):
            probs = torch.softmax(model(idx, offsets, task).squeeze(0), dim=-1).tolist()
            best = max(range(len(probs)), key=probs.__getitem__)
            out[task] = {"label": labels[task][best], "probability": float(probs[best]),
                         "probs": {labels[task][i]: float(probs[i])
                                   for i in range(len(probs))}}
    return out, meta


def classify(text):
    """Return fine intent, fine act, coarse type and probabilities."""
    if not enabled():
        return {"label": "request", "type": "request", "probability": 0.0,
                "probs": {}, "intent": "", "intent_probability": 0.0,
                "act": "", "act_probability": 0.0}
    try:
        out, meta = _predict(text)
        intent = out["intent"]; act = out["act"]; coarse = out["coarse"]
        ctype = coarse["label"]; prob = coarse["probability"]
        if act["label"] == "b" and act["probability"] >= 0.75:
            ctype, prob = "social", act["probability"]
        return {"label": ctype, "type": ctype, "probability": prob,
                "probs": coarse["probs"],
                "intent": intent["label"], "intent_probability": intent["probability"],
                "act": act["label"], "act_probability": act["probability"]}
    except Exception:
        return {"label": "request", "type": "request", "probability": 0.0,
                "probs": {}, "intent": "", "intent_probability": 0.0,
                "act": "", "act_probability": 0.0}


def _threshold():
    try:
        return float(os.environ.get("REBAR_CONVERSATION_THRESHOLD", "0.60"))
    except Exception:
        return 0.60


def is_nonaction(text):
    if not enabled():
        return False
    try:
        r = classify(text)
        return r["type"] in ("social", "preference") and r["probability"] >= _threshold()
    except Exception:
        return False


def is_statement(text):
    if not enabled():
        return False
    try:
        r = classify(text)
        return r["type"] in ("social", "statement") and r["probability"] >= _threshold()
    except Exception:
        return False


def is_preference(text):
    if not enabled():
        return False
    try:
        r = classify(text)
        return r["type"] == "preference" and r["probability"] >= _threshold()
    except Exception:
        return False
