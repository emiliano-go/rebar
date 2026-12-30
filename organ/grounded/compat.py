"""Learned question–sentence/span compatibility features and runtime scorer.

The model is an open-domain artifact (compat.npz) trained on varied prose and
synthetic grounded rows. It scores whether a candidate sentence/span answers a
question, replacing brittle type-only rules as the primary compatibility signal.
Runtime feature extraction is regex-free and deterministic.
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import math
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts" / "neural"
MODEL_PATH = ARTIFACT_DIR / "compat.npz"
META_PATH = ARTIFACT_DIR / "compat.json"
HASH_Q, HASH_S, HASH_P = 128, 128, 64


def _hand_features(question: str, sentence: str, span: str) -> list[float]:
    from organ.grounded import neural

    qw = neural.tokenize(question.lower())
    sw = neural.tokenize(sentence.lower())
    pw = neural.tokenize(span.lower()) if span else []
    qset, sset, pset = set(qw), set(sw), set(pw)
    qlead = qw[0] if qw else ""
    text = question.lower()
    span_types = neural._span_types(span) if span else neural._span_types(sentence)
    q_cues = [
        1.0 if qlead == "who" or qlead in ("whom", "whose") else 0.0,
        1.0 if qlead == "where" else 0.0,
        1.0 if qlead == "when" else 0.0,
        1.0 if qlead == "why" else 0.0,
        1.0 if qlead == "how" and len(qw) > 1 and qw[1] == "many" else 0.0,
        1.0 if qlead == "how" and len(qw) > 1 and qw[1] == "much" else 0.0,
        1.0 if qlead in ("what", "which") else 0.0,
        1.0 if any(w in {"define", "definition", "meaning", "means", "refers"} for w in qw) else 0.0,
        1.0 if any(w in {"do", "did", "does", "happen", "happened"} for w in qw) else 0.0,
    ]
    shape_ids = [
        1.0 if "money" in span_types else 0.0,
        1.0 if "time" in span_types else 0.0,
        1.0 if "count" in span_types else 0.0,
        1.0 if "date" in span_types else 0.0,
        1.0 if "person" in span_types or "place" in span_types else 0.0,
        1.0 if any(ch.isdigit() for ch in span) else 0.0,
        1.0 if len(pw) >= 2 else 0.0,
        1.0 if len(pw) >= 2 and not span_types else 0.0,
    ]
    type_cross = [c * s for c in q_cues for s in shape_ids]
    overlap = [
        len(qset & sset) / max(1, min(len(qset), len(sset))),
        len(qset & sset) / max(1, len(qset | sset)),
        len(qset & pset) / max(1, min(len(qset), len(pset) or 1)),
        len(pset) / max(1, len(sw)),
        min(1.0, math.log1p(len(pw)) / 4.0),
        min(1.0, len(sw) / 40.0),
        min(1.0, len(qw) / 20.0),
    ]
    span_shape = [
        1.0 if any(ch.isdigit() for ch in span) else 0.0,
        1.0 if span and span[:1].isupper() else 0.0,
        1.0 if span and span.isupper() else 0.0,
        1.0 if span and len(pw) <= 2 else 0.0,
        1.0 if span and pset & {"dollar", "dollars", "euro", "euros", "pound", "pounds"} else 0.0,
        1.0 if span and pset & {"day", "days", "year", "years", "hour", "hours", "week", "weeks"} else 0.0,
    ]
    return [*q_cues, *shape_ids, *type_cross, *overlap, *span_shape]


def features(question: str, sentence: str, span: str = "") -> np.ndarray:
    from organ.grounded import neural

    q = neural.hash_features(question, HASH_Q)
    s = neural.hash_features(sentence, HASH_S)
    p = neural.hash_features(span, HASH_P) if span else np.zeros(HASH_P, np.float32)
    hand = np.asarray(_hand_features(question, sentence, span), dtype=np.float32)
    return np.concatenate([q, s, p, hand]).astype(np.float32)


@lru_cache(maxsize=1)
def _model():
    if not MODEL_PATH.is_file():
        return None
    from organ.grounded import neural as _neural
    try:
        return _neural._MLP(MODEL_PATH)
    except Exception:
        _fell_back()
        return None


def available() -> bool:
    return _model() is not None


@lru_cache(maxsize=8192)
def probability(question: str, sentence: str, span: str = "") -> float | None:
    model = _model()
    if model is None:
        return None
    x = features(question, sentence, span)
    return float(model.probability(x[None, :])[0, 0])


def clear_cache() -> None:
    _model.cache_clear()
    probability.cache_clear()


@lru_cache(maxsize=1)
def thresholds() -> dict:
    data = json.loads(META_PATH.read_text())
    return {str(k): float(v) for k, v in (data.get("thresholds") or {}).items()
            if isinstance(v, (int, float))}     # the file also keeps notes on how they were set


def threshold(name: str, default: float) -> float:
    return float(thresholds().get(name, default))
