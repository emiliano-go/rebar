"""Passage-level answerability decision.

The sentence gate asks whether one sentence alone looks strong. This module
asks whether the retrieved passage contains valid answerable evidence,
combining deterministic evidence checks with frozen reader/ranker/verifier
features. The model is a small logistic head calibrated on open data only.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

from organ.grounded import evidence

ARTIFACT = (
    Path(__file__).resolve().parent
    / "artifacts" / "answerability" / "v1.json"
)

FEATURES = (
    "max_reader", "max_ranker", "max_wanted", "max_bias", "max_verifier",
    "top_score", "second_score", "score_gap", "log_n",
    "any_value", "any_value_anchor", "top_has_value", "top_missing_anchors",
    "max_relation_overlap", "any_anchor_ok", "value_sentence_fraction",
    "max_value_count", "top_value_anchor",
)

ENSEMBLE_FEATURES = (
    tuple("base_" + name for name in FEATURES)
    + tuple("candidate_" + name for name in FEATURES)
)

_STOP = {
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "is", "are", "was", "were", "do", "does", "did", "the", "a", "an", "of",
    "in", "on", "at", "to", "for", "from", "by", "with", "and", "or", "has",
    "have", "had", "this", "that", "these", "those", "it", "he", "she",
    "they", "his", "her", "their", "you", "me", "my", "we", "us", "be",
    "been", "being", "shall", "will", "can", "could", "would", "should",
}


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, value))))


def _content_words(question: str) -> set[str]:
    return {
        word for word in re.findall(r"[a-z]+", question.lower())
        if word not in _STOP and len(word) > 2
    }


def _sentence_words(sentence: str) -> set[str]:
    return set(re.findall(r"[a-z]+", sentence.lower()))


def passage_features(question: str, sentences: list[str], rows, weights) -> list[float]:
    if not rows:
        return []
    weights = [float(w) for w in weights]
    scores = []
    for row in rows:
        total = sum(weights[i] * float(row[i]) for i in range(min(5, len(row), len(weights))))
        scores.append(_sigmoid(total))
    order = sorted(range(len(rows)), key=lambda i: -scores[i])
    top = order[0]
    second = order[1] if len(order) > 1 else top
    content = _content_words(question)
    values = [evidence.extract_answer_values(question, sentence) for sentence in sentences]
    anchors_ok = [not evidence.missing_anchors(question, sentence) for sentence in sentences]
    overlaps = [
        len(content & _sentence_words(sentence)) / max(1, len(content))
        for sentence in sentences
    ]
    top_sentence = sentences[top] if top < len(sentences) else ""
    top_values = values[top] if top < len(values) else []
    top_missing = len(evidence.missing_anchors(question, top_sentence))
    top_anchor = anchors_ok[top] if top < len(anchors_ok) else False
    feature = [max(float(row[k]) for row in rows) for k in range(5)]
    feature.extend([
        scores[top],
        scores[second],
        scores[top] - scores[second],
        math.log1p(len(rows)),
        float(any(values)),
        float(any(values[i] and anchors_ok[i] for i in range(len(rows)))),
        float(bool(top_values)),
        float(top_missing),
        max(overlaps) if overlaps else 0.0,
        float(any(anchors_ok)),
        sum(bool(value) for value in values) / max(1, len(rows)),
        float(max(len(value) for value in values)) if any(values) else 0.0,
        float(bool(top_values) and top_anchor),
    ])
    return feature


_model_cache: dict[str, dict] = {}


def load_model(path: str | Path | None = None) -> dict:
    artifact = Path(path) if path is not None else ARTIFACT
    key = str(artifact)
    if key not in _model_cache:
        data = json.loads(artifact.read_text(encoding="utf-8"))
        allowed = (FEATURES, ENSEMBLE_FEATURES)
        if tuple(data.get("features", ())) not in allowed:
            raise ValueError("answerability artifact feature mismatch")
        _model_cache[key] = data
    return _model_cache[key]


def probability(model: dict, feature: list[float]) -> float:
    if not feature:
        return 0.0
    total = 0.0
    for value, mean, scale, weight in zip(
            feature, model["mean"], model["scale"], model["weights"]):
        total += ((float(value) - float(mean)) / float(scale)) * float(weight)
    return _sigmoid(float(model["intercept"]) + total)


def assess(question: str, sentences: list[str], rows, weights,
           path: str | Path | None = None, alt_rows=None) -> dict:
    try:
        model = load_model(path)
        feature = passage_features(question, sentences, rows, weights)
        if tuple(model.get("features", ())) == ENSEMBLE_FEATURES:
            if alt_rows is None:
                raise ValueError("ensemble model requires candidate feature rows")
            feature = feature + passage_features(
                question, sentences, alt_rows, weights)
        prob = probability(model, feature)
        threshold = float(model["threshold"])
        return {
            "answerable": prob >= threshold,
            "probability": prob,
            "threshold": threshold,
            "model_version": model.get("version", "unknown"),
            "features": feature,
        }
    except Exception as exc:
        return {
            "answerable": False,
            "error": f"{type(exc).__name__}: {exc}",
            "model_version": "unavailable",
        }
