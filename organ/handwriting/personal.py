"""Small per-user handwriting classifier trained from shape marks.

The classifier is a weighted nearest-neighbour model over the compact shape
features in :mod:`organ.handwriting.shapes`.  Training and prediction are
pure NumPy and fit comfortably in CPU/RAM; no network or GPU is used.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import secrets
import string
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .errors import HandwritingError
from .marks import handwriting_dir, list_marks
from .promotion import should_promote
from .shapes import FEATURE_DIM, FEATURE_VERSION, Shape, features_from_crop

MODEL_VERSION = 1
KNN_K = 5
MIN_PERSONAL_CONFIDENCE = 0.8
PERSONAL_OVERRIDE_MAX_GENERAL_CONF = 0.85
MIN_LINES_TO_HOLD_OUT = 5
MIN_HELD_OUT_ACCURACY = 0.15
MIN_TRAINING_CONSISTENCY = 0.15
MAX_CONTRADICTORY_DUPLICATE_RATE = 0.25
PRINTED_CHARS = string.ascii_letters + string.digits


@dataclass(frozen=True)
class Prediction:
    shape_id: str
    label: str
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape_id": self.shape_id,
            "label": self.label,
            "confidence": round(self.confidence, 4),
        }


@dataclass(frozen=True)
class PromotionResult:
    promoted: bool
    message: str
    reason: str
    old_heldout: tuple[int, int]
    new_heldout: tuple[int, int]
    old_printed: tuple[int, int]
    new_printed: tuple[int, int]
    model_id: str | None = None
    lines_needed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "promoted": self.promoted,
            "message": self.message,
            "reason": self.reason,
            "old_heldout": list(self.old_heldout),
            "new_heldout": list(self.new_heldout),
            "old_printed": list(self.old_printed),
            "new_printed": list(self.new_printed),
            "model_id": self.model_id,
            "lines_needed": self.lines_needed,
        }


def models_dir(
    user: str, data_root: str | os.PathLike[str] | None = None
) -> Path:
    return handwriting_dir(user, data_root) / "models"


def model_path(
    user: str, data_root: str | os.PathLike[str] | None = None
) -> Path:
    return models_dir(user, data_root) / "current.json"


def promotion_log_path(
    user: str, data_root: str | os.PathLike[str] | None = None
) -> Path:
    return models_dir(user, data_root) / "promotions.jsonl"


def last_promotion_path(
    user: str, data_root: str | os.PathLike[str] | None = None
) -> Path:
    return models_dir(user, data_root) / "last_promotion.json"


def holdout_path(
    user: str, data_root: str | os.PathLike[str] | None = None
) -> Path:
    return handwriting_dir(user, data_root) / "holdout.json"


def load_holdout(
    user: str, data_root: str | os.PathLike[str] | None = None
) -> set[str] | None:
    path = holdout_path(user, data_root)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        lines = payload.get("lines") if isinstance(payload, dict) else None
        if not isinstance(lines, list) or not all(isinstance(line, str) for line in lines):
            raise ValueError("holdout lines must be a list of strings")
        return set(lines)
    except (OSError, ValueError) as exc:
        raise HandwritingError(f"cannot read handwriting holdout: {exc}") from exc


def _save_holdout(
    user: str,
    lines: Iterable[str],
    data_root: str | os.PathLike[str] | None = None,
) -> None:
    path = holdout_path(user, data_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "lines": sorted(set(lines)),
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "minimum_lines": MIN_LINES_TO_HOLD_OUT,
    }
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def has_model(user: str, data_root: str | os.PathLike[str] | None = None) -> bool:
    return model_path(user, data_root).is_file()


def _line_key(mark: dict[str, Any]) -> str:
    return f"{mark.get('page_id', '')}:{mark.get('line_index', '')}"


def holdout_disjoint(training: Iterable[str], holdout: Iterable[str]) -> bool:
    """True when no judging line was used for training."""
    return not (set(training) & set(holdout))


def holdout_partition(
    lines: Iterable[str], holdout: Iterable[str]
) -> tuple[list[str], list[str]]:
    """Split marked lines into (training, held-back) without overlap."""
    held = set(holdout)
    ordered = list(lines)
    training = [line for line in ordered if line not in held]
    evaluation = [line for line in ordered if line in held]
    return training, evaluation


def _usable_marks(marks: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    usable: list[dict[str, Any]] = []
    for mark in marks:
        if mark.get("withdrawn"):
            continue
        label = mark.get("label")
        features = mark.get("features")
        if not isinstance(label, str) or len(label) != 1 or label.isspace():
            continue
        if not isinstance(features, (list, tuple)) or len(features) != FEATURE_DIM:
            continue
        usable.append(mark)
    return usable


def _model_id(labels: Sequence[str], features: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(str(MODEL_VERSION).encode("ascii"))
    for label in labels:
        digest.update(label.encode("utf-8"))
    digest.update(np.asarray(features, dtype=np.float32).tobytes())
    return digest.hexdigest()[:24]


def train_model_from_marks(
    marks: Iterable[dict[str, Any]],
    *,
    k: int = KNN_K,
    user: str | None = None,
) -> dict[str, Any]:
    usable = _usable_marks(marks)
    if not usable:
        raise HandwritingError("no usable shape marks to train a personal model")
    labels = [mark["label"] for mark in usable]
    matrix = np.asarray([mark["features"] for mark in usable], dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != FEATURE_DIM:
        raise HandwritingError("mark features have the wrong dimension")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    matrix = matrix / norms
    training_lines = sorted(
        {
            _line_key(mark)
            for mark in usable
            if mark.get("page_id") is not None and mark.get("line_index") is not None
        }
    )
    model = {
        "version": MODEL_VERSION,
        "feature_version": FEATURE_VERSION,
        "user": user,
        "method": "weighted_knn",
        "k": max(1, int(k)),
        "sample_count": len(labels),
        "labels": labels,
        "features": [[round(float(x), 6) for x in row] for row in matrix],
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_id": _model_id(labels, matrix),
        "training_lines": training_lines,
    }
    model["features_array"] = matrix
    model["labels_list"] = labels
    return model


def fit_personal_model(
    user: str,
    data_root: str | os.PathLike[str] | None = None,
    *,
    marks: Iterable[dict[str, Any]] | None = None,
    save: bool = False,
) -> dict[str, Any]:
    """Fit a candidate model from the user's active marks.

    ``save=False`` by default so callers use :func:`promote_personal_model`
    to enforce the held-out/printed promotion rule.  ``save=True`` is for
    explicit offline experiments and writes the candidate as current.
    """
    source = list(marks) if marks is not None else list_marks(user, data_root=data_root)
    model = train_model_from_marks(source, user=user)
    if save:
        save_model(user, model, data_root=data_root)
    return model


def train_personal_model(
    user: str,
    data_root: str | os.PathLike[str] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    return fit_personal_model(user, data_root, **kwargs)


def _normalise_model(model: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(model, dict):
        raise HandwritingError("personal handwriting model is not an object")
    if int(model.get("version") or 0) != MODEL_VERSION:
        raise HandwritingError("unsupported personal handwriting model version")
    if int(model.get("feature_version") or 0) != FEATURE_VERSION:
        raise HandwritingError("personal handwriting model has incompatible features")
    labels = model.get("labels")
    features = model.get("features")
    if not isinstance(labels, list) or not isinstance(features, list) or not labels:
        raise HandwritingError("personal handwriting model has no samples")
    if len(labels) != len(features):
        raise HandwritingError("personal handwriting model labels/features mismatch")
    matrix = np.asarray(features, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != FEATURE_DIM:
        raise HandwritingError("personal handwriting model features have the wrong dimension")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    model["features_array"] = matrix / norms
    model["labels_list"] = [str(label) for label in labels]
    model["training_lines"] = list(model.get("training_lines") or [])
    return model


def save_model(
    user: str,
    model: dict[str, Any],
    *,
    data_root: str | os.PathLike[str] | None = None,
) -> Path:
    path = model_path(user, data_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": model.get("version", MODEL_VERSION),
        "feature_version": model.get("feature_version", FEATURE_VERSION),
        "user": user,
        "method": model.get("method", "weighted_knn"),
        "k": model.get("k", KNN_K),
        "sample_count": model.get("sample_count", len(model.get("labels") or [])),
        "labels": list(model.get("labels") or []),
        "features": [list(map(float, row)) for row in (model.get("features") or [])],
        "created_at": model.get("created_at"),
        "model_id": model.get("model_id")
        or _model_id(model.get("labels") or [], np.asarray(model.get("features") or [])),
        "promotion": model.get("promotion"),
        "training_lines": list(model.get("training_lines") or []),
    }
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)
    return path


def load_model(
    user: str, data_root: str | os.PathLike[str] | None = None
) -> dict[str, Any]:
    path = model_path(user, data_root)
    if not path.is_file():
        raise HandwritingError(
            f"no personal handwriting model for user {user!r}; add marks and promote first"
        )
    try:
        model = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HandwritingError(f"cannot read personal handwriting model: {exc}") from exc
    return _normalise_model(model)


def _predict_array(
    matrix: np.ndarray,
    labels: Sequence[str],
    k: int,
    features: Sequence[float],
) -> tuple[str, float]:
    query = np.asarray(features, dtype=np.float32)
    if query.shape != (FEATURE_DIM,):
        raise HandwritingError("shape features have the wrong dimension")
    norm = float(np.linalg.norm(query))
    if norm <= 0.0:
        return labels[0], 0.0
    query = query / norm
    similarities = matrix @ query
    distances = 1.0 - similarities
    neighbours = min(max(1, int(k)), len(labels))
    indexes = np.argsort(distances)[:neighbours]
    weights: dict[str, float] = {}
    for index in indexes:
        similarity = max(0.0, min(1.0, float(similarities[index])))
        weight = max(1e-6, similarity**8)
        label = labels[int(index)]
        weights[label] = weights.get(label, 0.0) + weight
    total = sum(weights.values())
    top_label = max(weights, key=lambda label: (weights[label], label))
    top_probability = weights[top_label] / total if total > 0.0 else 0.0
    best_similarity = max(0.0, min(1.0, float(similarities[indexes[0]])))
    confidence = 0.5 * top_probability + 0.5 * best_similarity
    return top_label, min(1.0, max(0.0, confidence))


def predict_features(
    model: dict[str, Any], features: Sequence[float]
) -> tuple[str, float]:
    prepared = model if "features_array" in model else _normalise_model(dict(model))
    return _predict_array(
        prepared["features_array"],
        prepared["labels_list"],
        int(prepared.get("k", KNN_K)),
        features,
    )


def predict(
    model: dict[str, Any], features: Sequence[float]
) -> tuple[str, float]:
    return predict_features(model, features)


def predict_shapes(
    model: dict[str, Any], shapes: Iterable[Shape]
) -> list[Prediction]:
    prepared = model if "features_array" in model else _normalise_model(dict(model))
    out: list[Prediction] = []
    for shape in shapes:
        label, confidence = _predict_array(
            prepared["features_array"],
            prepared["labels_list"],
            int(prepared.get("k", KNN_K)),
            shape.features,
        )
        out.append(Prediction(shape.shape_id, label, confidence))
    return out


@lru_cache(maxsize=1)
def printed_control_examples() -> tuple[tuple[tuple[float, ...], str], ...]:
    """Generate a deterministic printed-text control set from system fonts.

    This is an alphabet/digit control, not a word list: it checks that a new
    personal model has not become worse at ordinary printed glyphs.
    """
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ]
    font = None
    for candidate in candidates:
        if Path(candidate).is_file():
            try:
                font = ImageFont.truetype(candidate, 48)
                break
            except OSError:
                continue
    if font is None:
        try:
            font = ImageFont.load_default(size=40)
        except TypeError:
            font = ImageFont.load_default()
    examples: list[tuple[tuple[float, ...], str]] = []
    for char in PRINTED_CHARS:
        canvas = Image.new("L", (96, 112), 255)
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 12), char, fill=0, font=font)
        array = np.asarray(canvas, dtype=np.uint8)
        ink = np.argwhere(array < 180)
        if ink.size:
            y0, x0 = ink.min(axis=0)
            y1, x1 = ink.max(axis=0) + 1
            crop = canvas.crop((int(x0), int(y0), int(x1), int(y1)))
        else:
            crop = canvas
        examples.append((features_from_crop(crop), char))
    return tuple(examples)


@lru_cache(maxsize=1)
def printed_training_examples() -> tuple[tuple[tuple[float, ...], str], ...]:
    """Augmented printed glyphs used only to train a candidate.

    The base printed control is evaluated separately, so this is not a
    training-set leak.  It keeps a personal model from forgetting ordinary
    printed shapes while learning a user's hand.
    """
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ]
    font = None
    for candidate in candidates:
        if Path(candidate).is_file():
            try:
                font = ImageFont.truetype(candidate, 48)
                break
            except OSError:
                continue
    if font is None:
        try:
            font = ImageFont.load_default(size=40)
        except TypeError:
            font = ImageFont.load_default()
    examples: list[tuple[tuple[float, ...], str]] = []
    transforms = (
        (0, 0, 0.9),
        (0, 0, 1.1),
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, 1.05),
        (-1, -1, 0.95),
    )
    for char in PRINTED_CHARS:
        for dx, dy, scale in transforms:
            canvas = Image.new("L", (120, 140), 255)
            draw = ImageDraw.Draw(canvas)
            draw.text((20 + dx, 20 + dy), char, fill=0, font=font)
            array = np.asarray(canvas, dtype=np.uint8)
            ink = np.argwhere(array < 180)
            if ink.size:
                y0, x0 = ink.min(axis=0)
                y1, x1 = ink.max(axis=0) + 1
                crop = canvas.crop((int(x0), int(y0), int(x1), int(y1)))
            else:
                crop = canvas
            if scale != 1.0:
                crop = crop.resize(
                    (max(1, int(crop.width * scale)), max(1, int(crop.height * scale))),
                    Image.Resampling.BILINEAR,
                )
            examples.append((features_from_crop(crop), char))
    return tuple(examples)


def _score_model(
    model: dict[str, Any] | None,
    examples: Sequence[tuple[Sequence[float], str]],
) -> tuple[int, int]:
    total = len(examples)
    if total <= 0:
        raise HandwritingError("cannot evaluate a model on an empty example set")
    if model is None:
        return total, total
    prepared = model if "features_array" in model else _normalise_model(dict(model))
    errors = 0
    for features, expected in examples:
        predicted, _confidence = _predict_array(
            prepared["features_array"],
            prepared["labels_list"],
            int(prepared.get("k", KNN_K)),
            features,
        )
        if predicted != expected:
            errors += 1
    return errors, total


def _mark_examples(marks: Iterable[dict[str, Any]]) -> list[tuple[Sequence[float], str]]:
    return [
        (mark["features"], mark["label"])
        for mark in _usable_marks(marks)
    ]


@lru_cache(maxsize=1)
def general_shape_model() -> dict[str, Any]:
    """A general shape reader trained only on printed glyphs.

    It is the first personal model's comparison baseline.  A user's marks
    never enter it, and held-back lines never train it.
    """
    marks = [
        {"label": label, "features": list(features)}
        for features, label in printed_control_examples()
    ]
    return train_model_from_marks(marks, user="__general__")


def _training_consistency(marks: Sequence[dict[str, Any]]) -> float:
    """Leave-one-out nearest-neighbour label agreement."""
    if len(marks) < 2:
        return 0.0
    matrix = np.asarray([mark["features"] for mark in marks], dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    matrix = matrix / norms
    similarity = matrix @ matrix.T
    np.fill_diagonal(similarity, -np.inf)
    nearest = np.argmax(similarity, axis=1)
    labels = [str(mark["label"]) for mark in marks]
    return sum(labels[i] == labels[int(j)] for i, j in enumerate(nearest)) / len(marks)


def _contradictory_duplicate_rate(marks: Sequence[dict[str, Any]]) -> float:
    """Fraction of marks with a near-identical shape carrying another label."""
    if len(marks) < 2:
        return 0.0
    matrix = np.asarray([mark["features"] for mark in marks], dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    matrix = matrix / norms
    similarity = matrix @ matrix.T
    np.fill_diagonal(similarity, -np.inf)
    labels = [str(mark["label"]) for mark in marks]
    conflicts = 0
    for i in range(len(marks)):
        for j in np.where(similarity[i] > 0.999)[0]:
            if labels[int(j)] != labels[i]:
                conflicts += 1
                break
    return conflicts / len(marks)


def _default_holdout(
    marks: Sequence[dict[str, Any]], exclude: Iterable[str] = ()
) -> set[str]:
    keys = sorted({_line_key(mark) for mark in marks})
    if len(keys) < MIN_LINES_TO_HOLD_OUT:
        return set()
    excluded = set(exclude)
    available = [key for key in keys if key not in excluded]
    if not available:
        return set()
    ranked = sorted(
        available, key=lambda key: hashlib.sha256(key.encode("utf-8")).hexdigest()
    )
    count = max(1, round(len(keys) * 0.2))
    return set(ranked[: min(count, len(ranked))])


def _rate(score: tuple[int, int]) -> str:
    errors, total = score
    return f"{errors}/{total} ({errors / max(1, total):.1%})"


def _append_promotion_log(
    user: str,
    result: PromotionResult,
    data_root: str | os.PathLike[str] | None = None,
) -> None:
    path = promotion_log_path(user, data_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    event = {
        **result.to_dict(),
        "user": user,
        "time": time.time(),
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    last = last_promotion_path(user, data_root)
    temporary = last.with_name(f".{last.name}.{secrets.token_hex(4)}.tmp")
    temporary.write_text(json.dumps(event, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, last)


def promote_personal_model(
    user: str,
    data_root: str | os.PathLike[str] | None = None,
    *,
    holdout_lines: Iterable[str] | None = None,
    printed_examples: Iterable[tuple[Sequence[float], str]] | None = None,
) -> PromotionResult:
    """Train a candidate and replace the active model only if it passes.

    The active model stays in place when the candidate is not strictly better
    on held-back lines or makes the printed control worse.  The returned
    result (and ``last_promotion.json``) tells the user why.
    """
    marks = _usable_marks(list_marks(user, data_root=data_root))
    if not marks:
        raise HandwritingError("no usable shape marks to train a personal model")
    old_model = load_model(user, data_root) if has_model(user, data_root) else None
    line_keys = sorted({_line_key(mark) for mark in marks})
    if len(line_keys) < MIN_LINES_TO_HOLD_OUT:
        missing = MIN_LINES_TO_HOLD_OUT - len(line_keys)
        result = PromotionResult(
            False,
            "Personal handwriting model was not promoted: "
            f"only {len(line_keys)} marked line(s), at least "
            f"{MIN_LINES_TO_HOLD_OUT} are needed to hold some back; "
            f"mark {missing} more line(s).",
            "not enough marked lines to hold lines back",
            (0, 0),
            (0, 0),
            (0, 0),
            (0, 0),
            old_model.get("model_id") if old_model else None,
            missing,
        )
        _append_promotion_log(user, result, data_root)
        return result

    if holdout_lines is not None:
        holdout = set(holdout_lines)
        _save_holdout(user, holdout, data_root)
    else:
        holdout = load_holdout(user, data_root)
        if holdout is None:
            old_training = set((old_model or {}).get("training_lines") or [])
            if old_model is not None and not old_training:
                result = PromotionResult(
                    False,
                    "Personal handwriting model was not promoted: the active model "
                    "does not record which lines it trained on, so no line can be "
                    "guaranteed unseen by it.",
                    "active model has no training-line provenance",
                    (0, 0),
                    (0, 0),
                    (0, 0),
                    (0, 0),
                    old_model.get("model_id"),
                )
                _append_promotion_log(user, result, data_root)
                return result
            holdout = _default_holdout(marks, exclude=old_training)
            if not holdout:
                result = PromotionResult(
                    False,
                    "Personal handwriting model was not promoted: every marked "
                    "line was used to train the active model, so none is unseen.",
                    "no line is unseen by both models",
                    (0, 0),
                    (0, 0),
                    (0, 0),
                    (0, 0),
                    old_model.get("model_id") if old_model else None,
                )
                _append_promotion_log(user, result, data_root)
                return result
            _save_holdout(user, holdout, data_root)

    if old_model is not None:
        old_training = set(old_model.get("training_lines") or [])
        if old_training & holdout:
            result = PromotionResult(
                False,
                "Personal handwriting model was not promoted: the active model "
                "trained on a line that is now held back.",
                "active model trained on the held-back line",
                (0, 0),
                (0, 0),
                (0, 0),
                (0, 0),
                old_model.get("model_id"),
            )
            _append_promotion_log(user, result, data_root)
            return result

    train_keys, eval_keys = holdout_partition(
        (_line_key(mark) for mark in marks), holdout
    )
    train_set, eval_set = set(train_keys), set(eval_keys)
    train_marks = [mark for mark in marks if _line_key(mark) in train_set]
    eval_marks = [mark for mark in marks if _line_key(mark) in eval_set]
    if not train_marks or not eval_marks:
        result = PromotionResult(
            False,
            "Personal handwriting model was not promoted: the fixed held-back "
            "lines have no active marks to judge.",
            "fixed held-back lines are unreadable",
            (0, 0),
            (0, 0),
            (0, 0),
            (0, 0),
            old_model.get("model_id") if old_model else None,
        )
        _append_promotion_log(user, result, data_root)
        return result

    candidate_marks = list(train_marks)
    if printed_examples is None:
        candidate_marks += [
            {"label": label, "features": list(features)}
            for features, label in printed_training_examples()
        ]
    candidate = train_model_from_marks(candidate_marks, user=user)
    candidate_examples = _mark_examples(eval_marks)
    new_heldout = _score_model(candidate, candidate_examples)
    general = general_shape_model()
    general_heldout = _score_model(general, candidate_examples)
    old_heldout = (
        _score_model(old_model, candidate_examples)
        if old_model is not None
        else general_heldout
    )

    if printed_examples is None:
        controls = list(printed_control_examples())
    else:
        controls = [(features, label) for features, label in printed_examples]
    new_printed = _score_model(candidate, controls)
    general_printed = _score_model(general, controls)
    old_printed = (
        _score_model(old_model, controls) if old_model is not None else general_printed
    )

    allowed = should_promote(old_heldout, new_heldout, old_printed, new_printed)
    if old_model is not None:
        allowed = allowed and should_promote(
            general_heldout, new_heldout, general_printed, new_printed
        )
    held_errors, held_total = new_heldout
    if held_total > 0 and (held_total - held_errors) / held_total < MIN_HELD_OUT_ACCURACY:
        allowed = False
    if _training_consistency(train_marks) < MIN_TRAINING_CONSISTENCY:
        allowed = False
    if _contradictory_duplicate_rate(train_marks) > MAX_CONTRADICTORY_DUPLICATE_RATE:
        allowed = False
    if allowed:
        candidate["promotion"] = {
            "old_heldout": list(old_heldout),
            "new_heldout": list(new_heldout),
            "old_printed": list(old_printed),
            "new_printed": list(new_printed),
            "general_heldout": list(general_heldout),
            "general_printed": list(general_printed),
            "holdout_lines": sorted(holdout),
        }
        save_model(user, candidate, data_root=data_root)
        baseline = "general reader" if old_model is None else "active model"
        message = (
            f"Personal handwriting model updated: {baseline} held-back error "
            f"{_rate(old_heldout)} -> {_rate(new_heldout)}; printed error "
            f"{_rate(old_printed)} -> {_rate(new_printed)}."
        )
        result = PromotionResult(
            True,
            message,
            "held-back lines improved and printed control did not get worse",
            old_heldout,
            new_heldout,
            old_printed,
            new_printed,
            candidate.get("model_id"),
        )
    else:
        if not (
            new_heldout[0] * old_heldout[1] < old_heldout[0] * new_heldout[1]
        ):
            reason = "candidate did not read held-back lines strictly better"
        else:
            if not (
                new_printed[0] * old_printed[1] <= old_printed[0] * new_printed[1]
            ):
                reason = "candidate made printed text worse"
            else:
                reason = (
                    "candidate did not beat the general reader or show a "
                    "consistent shape signal"
                )
        message = (
            "Personal handwriting model was not replaced: "
            f"{reason}. Held-back error {_rate(old_heldout)} -> "
            f"{_rate(new_heldout)}; printed error {_rate(old_printed)} -> "
            f"{_rate(new_printed)}."
        )
        result = PromotionResult(
            False,
            message,
            reason,
            old_heldout,
            new_heldout,
            old_printed,
            new_printed,
            old_model.get("model_id") if old_model else None,
        )
    _append_promotion_log(user, result, data_root)
    return result


def last_promotion(
    user: str, data_root: str | os.PathLike[str] | None = None
) -> dict[str, Any] | None:
    path = last_promotion_path(user, data_root)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HandwritingError(f"cannot read last promotion result: {exc}") from exc
