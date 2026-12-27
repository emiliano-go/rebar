"""Trained clause role tagger (DeBERTa-v3-small, schema-synthetic labels)."""
from __future__ import annotations

import os
import threading
from pathlib import Path

_ROLES = ["action", "argument", "context", "pending"]
_RULE_ROLES = ["action", "argument", "context"]
_CACHE = {}
_MODEL = None
_TOK = None
_META = None
_LOCK = None
_torch = None


def _torch_mod():
    global _torch
    if _torch is None:
        import torch
        _torch = torch
    return _torch


def _build_model(base_model, pooling="cls", use_rule=False):
    torch = _torch_mod()
    nn = torch.nn
    from transformers import AutoModel

    class ClauseTagger(nn.Module):
        def __init__(self, base, pooling, use_rule):
            super().__init__()
            self.pooling = pooling
            self.use_rule = use_rule
            self.encoder = AutoModel.from_pretrained(base, local_files_only=True)
            hidden = self.encoder.config.hidden_size
            self.dropout = nn.Dropout(0.1)
            if use_rule:
                self.rule_embed = nn.Embedding(len(_RULE_ROLES), hidden)
                self.role_head = nn.Linear(hidden * 2, len(_ROLES))
            else:
                self.role_head = nn.Linear(hidden, len(_ROLES))
            self.span_head = nn.Linear(hidden, 3)

        def forward(self, input_ids, attention_mask, rule_ids=None):
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            h = out.last_hidden_state
            if self.pooling == "mean":
                m = attention_mask.unsqueeze(-1).float()
                pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            else:
                pooled = h[:, 0]
            if self.use_rule:
                if rule_ids is None:
                    rule_ids = torch.zeros(
                        pooled.shape[0], dtype=torch.long, device=pooled.device)
                pooled = torch.cat([pooled, self.rule_embed(rule_ids)], dim=-1)
            return self.role_head(self.dropout(pooled)), self.span_head(self.dropout(h))

    return ClauseTagger(base_model, pooling, use_rule)


def _load():
    global _MODEL, _TOK, _META, _LOCK
    flag = os.environ.get("REBAR_CLAUSE_TAGGER", "0").strip().lower()
    if flag in ("", "0", "off", "false", "no"):
        return None
    ckpt = os.environ.get("REBAR_CLAUSE_TAGGER_CKPT") or str(
        Path(__file__).resolve().parents[1] / "models" / "clause_tagger" /
        "clause_tagger.pt")
    if not os.path.isfile(ckpt):
        return None
    if _MODEL is not None:
        return _MODEL
    if _LOCK is None:
        _LOCK = threading.Lock()
    with _LOCK:
        if _MODEL is not None:
            return _MODEL
        torch = _torch_mod()
        from transformers import AutoTokenizer
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        _TOK = AutoTokenizer.from_pretrained(
            ck["base_model"], local_files_only=True)
        use_rule = bool(ck.get("use_rule", False))
        model = _build_model(ck["base_model"], ck.get("pooling", "cls"), use_rule)
        model.load_state_dict(ck["state_dict"], strict=True)
        model.eval()
        _MODEL = model.to(os.environ.get("REBAR_CLAUSE_TAGGER_DEVICE", "cpu"))
        _META = {"max_length": int(ck.get("max_length", 128)),
                 "base_model": ck.get("base_model", ""),
                 "use_rule": use_rule}
    return _MODEL


def reset():
    global _MODEL, _TOK, _META
    _MODEL = _TOK = _META = None
    _CACHE.clear()


def predict(clause):
    model = _load()
    if model is None:
        return None
    torch = _torch_mod()
    text = str(clause or "")
    if text in _CACHE:
        return _CACHE[text]
    enc = _TOK(text, return_tensors="pt", truncation=True,
               max_length=_META["max_length"], return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")[0]
    rule_ids = None
    if _META.get("use_rule"):
        try:
            from organ.mt_method_search import _rule_clause_role
            rr = _rule_clause_role(None, text)
        except Exception:
            rr = "context"
        rule_ids = torch.tensor(
            [_RULE_ROLES.index(rr) if rr in _RULE_ROLES else 2],
            dtype=torch.long)
    device = next(model.parameters()).device
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    if rule_ids is not None:
        rule_ids = rule_ids.to(device)
    with torch.no_grad():
        role_logits, span_logits = model(input_ids, attention_mask, rule_ids)
    role = _ROLES[int(role_logits[0].argmax())]
    tags = [int(x) for x in span_logits[0].argmax(-1)]
    spans = []
    cur = None
    for ti, tag in enumerate(tags):
        if ti >= len(offsets):
            break
        a, b = int(offsets[ti][0]), int(offsets[ti][1])
        if b <= a:
            continue
        if tag == 1:
            if cur is not None:
                spans.append(cur)
            cur = [a, b]
        elif tag == 2 and cur is not None:
            cur[1] = b
        elif cur is not None:
            spans.append(cur)
            cur = None
    if cur is not None:
        spans.append(cur)
    out = []
    for a, b in spans:
        while a < b and (text[a].isspace() or text[a] in "'\""):
            a += 1
        while b > a and (text[b - 1].isspace() or text[b - 1] in "'\""):
            b -= 1
        if b > a:
            out.append({"start": a, "end": b, "text": text[a:b]})
    result = {"role": role, "spans": out}
    if len(_CACHE) < 4096:
        _CACHE[text] = result
    return result
