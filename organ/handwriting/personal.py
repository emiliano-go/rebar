"""Small per-user handwriting classifier trained from shape marks.

The classifier is a weighted nearest-neighbour model over the compact shape
features in :mod:`organ.handwriting.shapes`.  Training and prediction are
pure NumPy and fit comfortably in CPU/RAM; no network or GPU is used.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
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
from .shapes import (
    FEATURE_DIM,
    FEATURE_VERSION,
    Shape,
    features_from_crop,
    load_page_image,
    segment_line,
    segment_page,
)

MODEL_VERSION = 1
KNN_K = 5
HOLD_EVERY = 5          # every fifth line a person marks is kept for judging
MIN_HELD = 2            # with fewer than this nothing is judged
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
def printed_lines() -> tuple[tuple[Image.Image, str], ...]:
    """Printed lines the reader must not get worse at: the alphabet and digits, in the font that ships
    with Pillow, so every machine draws the same ones."""
    out = []
    for text in (PRINTED_CHARS[i:i + 13] for i in range(0, len(PRINTED_CHARS), 13)):
        image = Image.new("L", (40 + 34 * len(text), 90), 255)
        ImageDraw.Draw(image).text((20, 16), text, fill=0, font=ImageFont.load_default(size=44))
        out.append((image, text))
    return tuple(out)


@lru_cache(maxsize=1)
def printed_control_examples() -> tuple[tuple[tuple[float, ...], str], ...]:
    """The printed characters one by one, for measuring the shapes alone (training/handwriting_measure.py)."""
    out = []
    for char in PRINTED_CHARS:
        canvas = Image.new("L", (96, 112), 255)
        ImageDraw.Draw(canvas).text((12, 12), char, fill=0, font=ImageFont.load_default(size=48))
        ink = np.argwhere(np.asarray(canvas) < 180)
        (y0, x0), (y1, x1) = ink.min(axis=0), ink.max(axis=0) + 1
        out.append((features_from_crop(canvas.crop((int(x0), int(y0), int(x1), int(y1)))), char))
    return tuple(out)


def held_back(place: int) -> bool:
    """Is the line marked at this place (0, 1, 2 ...) kept for judging? Its place never changes, so no
    model, old or new, has learned from a line that judges one. proofs/RebarPersonalModelPromotion.lean."""
    return place % HOLD_EVERY == HOLD_EVERY - 1


@lru_cache(maxsize=1)
def printed_training_examples() -> tuple[tuple[tuple[float, ...], str], ...]:
    """Augmented printed glyphs used only to train a candidate.

    The base printed control is evaluated separately, so this is not a
    training-set leak.  It keeps a personal model from forgetting ordinary
    printed shapes while learning a user's hand.
    """
    font = ImageFont.load_default(size=48)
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


def line_places(marks: Iterable[dict[str, Any]]) -> dict[str, int]:
    """Each line's place in the order lines were first marked. Withdrawn marks count, or places would move."""
    out: dict[str, int] = {}
    for mark in marks:
        out.setdefault(_line_key(mark), len(out))
    return out


def general_line(image: Image.Image) -> dict[str, Any]:
    """The general handwriting reader on one line: {"text", "confidence"}."""
    from organ.htr_organ import htr_available, recognize_line
    from organ.visual_image import load_image_input

    if not htr_available():
        raise HandwritingError("the general handwriting reader is not installed: nothing to compare a personal model with")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    got = recognize_line(load_image_input(buffer.getvalue()))
    if got is None:
        raise HandwritingError("the general handwriting reader failed on a line")
    return {"text": str(got.get("text") or ""), "confidence": float(got.get("confidence") or 0.0)}


def _general_readings(user: str, images: Sequence[Image.Image], data_root: Any) -> list[dict[str, Any]]:
    """Read once, kept beside the models: marking a line must not read every earlier one again."""
    path = models_dir(user, data_root) / "general_lines.json"
    kept = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    keys = [hashlib.sha256(repr(image.size).encode() + image.tobytes()).hexdigest()[:32] for image in images]
    if fresh := {k: general_line(image) for k, image in zip(keys, images) if k not in kept}:
        kept.update(fresh)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
        temporary.write_text(json.dumps(kept, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, path)
    return [kept[k] for k in keys]


def _distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


def _errors(model: dict[str, Any] | None, lines: Sequence[tuple[Image.Image, str]], general: Sequence[dict[str, Any]]) -> tuple[int, int]:
    """(wrong characters, characters) of the whole reader, as a page is read: the general reader joined
    with this model, or by itself when there is none."""
    from .read import join_lines

    wrong = total = 0
    for (image, text), said in zip(lines, general):
        want = " ".join(text.split())
        read = said["text"] if model is None else join_lines([{**said, "line_index": 1, "bbox": None}], [segment_line(image)], model)[0].text
        wrong += min(len(want), _distance(" ".join(read.split()), want))
        total += len(want)
    return wrong, total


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
    marks: Sequence[dict[str, Any]],
    exclude: Iterable[str] = (),
    places: dict[str, int] | None = None,
) -> set[str]:
    """Lines kept for judging: by place (every fifth marked line, see ``held_back``), never a line an
    active model trained on. Each line keeps its place, so the choice does not move as marks are added."""
    keys = sorted({_line_key(mark) for mark in marks})
    if len(keys) < MIN_LINES_TO_HOLD_OUT:
        return set()
    excluded = set(exclude)
    if places is None:
        places = line_places(marks)
    return {key for key in keys if key not in excluded and held_back(places[key])}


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


def _held_lines(user: str, marks: Sequence[dict[str, Any]], data_root: Any) -> list[tuple[Image.Image, str]]:
    """The held-back lines whose whole text was typed, cut from their saved pages."""
    from .marks import page_path

    typed = {_line_key(m): m for m in marks if m.get("text")}
    out = []
    for mark in typed.values():
        page = load_page_image(page_path(user, mark["page_id"], data_root))
        line = next(x for x in segment_page(page).lines if x.line_index == mark["line_index"])
        x, y, w, h = line.bbox
        out.append((page.crop((max(0, x - 8), max(0, y - 8), min(page.width, x + w + 8), min(page.height, y + h + 8))), mark["text"]))
    return out


def lines_needed(marked: int) -> int:
    """How many more marked lines until at least MIN_HELD are held back and MIN_LINES_TO_HOLD_OUT marked."""
    more = 0
    while sum(held_back(p) for p in range(marked + more)) < MIN_HELD or marked + more < MIN_LINES_TO_HOLD_OUT:
        more += 1
    return more


def _refuse(user: str, model_id: Any, reason: str, message: str, data_root: Any, lines_needed: int = 0) -> PromotionResult:
    result = PromotionResult(
        False, "Personal handwriting model was not promoted: " + message, reason,
        (0, 0), (0, 0), (0, 0), (0, 0), model_id, lines_needed)
    _append_promotion_log(user, result, data_root)
    return result


def promote_personal_model(
    user: str,
    data_root: str | os.PathLike[str] | None = None,
    *,
    holdout_lines: Iterable[str] | None = None,
    printed_examples: Iterable[tuple[Sequence[float], str]] | None = None,
) -> PromotionResult:
    """Train a candidate and make it the active model only if it is better on lines it never learned from.

    Two judges must both pass (the stricter rule wins): the shape reader, compared with the active model
    or with the general shape reader when there is none; and the whole reader (the general reader joined
    with the model, as a page is read) on the typed held-back lines. Printed text must not get worse.
    The held-back lines persist in ``holdout.json``, so a model never trains on a line it is judged on.
    The result, and ``last_promotion.json``, say why.
    """
    marks = _usable_marks(list_marks(user, data_root=data_root))
    if not marks:
        raise HandwritingError("no usable shape marks to train a personal model")
    old_model = load_model(user, data_root) if has_model(user, data_root) else None
    model_id = old_model.get("model_id") if old_model else None
    places = line_places(list_marks(user, include_withdrawn=True, data_root=data_root))
    line_keys = sorted({_line_key(mark) for mark in marks})
    if len(line_keys) < MIN_LINES_TO_HOLD_OUT:
        missing = lines_needed(len(line_keys))
        return _refuse(user, model_id, "not enough marked lines to hold lines back",
                       f"only {len(line_keys)} marked line(s), at least {MIN_LINES_TO_HOLD_OUT} are needed "
                       f"to hold some back; mark {missing} more line(s).", data_root, missing)

    if holdout_lines is not None:
        holdout = set(holdout_lines)
        _save_holdout(user, holdout, data_root)
    else:
        stored = load_holdout(user, data_root)
        holdout = set(stored or ())
        old_training = set((old_model or {}).get("training_lines") or [])
        if old_model is not None and not old_training:
            return _refuse(user, model_id, "active model has no training-line provenance",
                           "the active model does not record which lines it trained on, so no line "
                           "can be guaranteed unseen by it.", data_root)
        # The held-back set only grows: a line judged once is never trained on afterwards.
        added = _default_holdout(marks, exclude=old_training | holdout, places=places)
        holdout |= added
        if not holdout:
            return _refuse(user, model_id, "no line is unseen by both models",
                           "every marked line was used to train the active model, so none is unseen.",
                           data_root)
        if added or stored is None:
            _save_holdout(user, holdout, data_root)

    if old_model is not None and set(old_model.get("training_lines") or []) & holdout:
        return _refuse(user, model_id, "active model trained on the held-back line",
                       "the active model trained on a line that is now held back.", data_root)

    train_keys, eval_keys = holdout_partition((_line_key(mark) for mark in marks), holdout)
    train_set, eval_set = set(train_keys), set(eval_keys)
    train_marks = [mark for mark in marks if _line_key(mark) in train_set]
    eval_marks = [mark for mark in marks if _line_key(mark) in eval_set]
    if not train_marks or not eval_marks:
        return _refuse(user, model_id, "fixed held-back lines are unreadable",
                       "the fixed held-back lines have no active marks to judge.", data_root)
    lines = _held_lines(user, eval_marks, data_root)
    if len(lines) < MIN_HELD:
        need = lines_needed(len(places))
        return _refuse(user, model_id, "too few typed held-back lines to judge the whole reader",
                       f"kept; {need} more typed line{'s' * (need != 1)} must be held back before a "
                       "personal model can be judged.", data_root, need)

    candidate_marks = list(train_marks)
    if printed_examples is None:
        candidate_marks += [
            {"label": label, "features": list(features)}
            for features, label in printed_training_examples()
        ]
    candidate = train_model_from_marks(candidate_marks, user=user)

    # Shape judge (per-shape scoring, general shape reader as the baseline when there is no model).
    candidate_examples = _mark_examples(eval_marks)
    new_heldout = _score_model(candidate, candidate_examples)
    general = general_shape_model()
    general_heldout = _score_model(general, candidate_examples)
    old_heldout = (
        _score_model(old_model, candidate_examples) if old_model is not None else general_heldout
    )
    if printed_examples is None:
        controls = list(printed_control_examples())
    else:
        controls = [(features, label) for features, label in printed_examples]
    new_printed = _score_model(candidate, controls)
    general_printed = _score_model(general, controls)
    old_printed = _score_model(old_model, controls) if old_model is not None else general_printed

    shape_ok = should_promote(old_heldout, new_heldout, old_printed, new_printed)
    if old_model is not None:
        shape_ok = shape_ok and should_promote(general_heldout, new_heldout, general_printed, new_printed)
    held_errors, held_total = new_heldout
    if held_total > 0 and (held_total - held_errors) / held_total < MIN_HELD_OUT_ACCURACY:
        shape_ok = False
    if _training_consistency(train_marks) < MIN_TRAINING_CONSISTENCY:
        shape_ok = False
    if _contradictory_duplicate_rate(train_marks) > MAX_CONTRADICTORY_DUPLICATE_RATE:
        shape_ok = False

    # Whole-reader judge on the typed held-back lines, and on printed lines.
    printed = list(printed_lines())
    general_reads = _general_readings(user, [image for image, _ in lines + printed], data_root)
    of_held, of_printed = general_reads[:len(lines)], general_reads[len(lines):]
    whole_old_held = _errors(old_model, lines, of_held)
    whole_new_held = _errors(candidate, lines, of_held)
    whole_old_printed = _errors(old_model, printed, of_printed)
    whole_new_printed = _errors(candidate, printed, of_printed)
    whole_ok = should_promote(whole_old_held, whole_new_held, whole_old_printed, whole_new_printed)

    allowed = shape_ok and whole_ok
    before = "the active model" if old_model is not None else "the general reader alone"
    figures = (f"Shape held-back error {_rate(old_heldout)} ({'active model' if old_model else 'general reader'}) -> "
               f"{_rate(new_heldout)}; printed {_rate(old_printed)} -> {_rate(new_printed)}. "
               f"Whole reader on typed held-back lines: {_rate(whole_old_held)} with {before}, "
               f"{_rate(whole_new_held)} with this one; printed {_rate(whole_old_printed)} -> {_rate(whole_new_printed)}.")
    if allowed:
        candidate["promotion"] = {
            "old_heldout": list(old_heldout),
            "new_heldout": list(new_heldout),
            "old_printed": list(old_printed),
            "new_printed": list(new_printed),
            "general_heldout": list(general_heldout),
            "general_printed": list(general_printed),
            "holdout_lines": sorted(holdout),
            "whole_old_heldout": list(whole_old_held),
            "whole_new_heldout": list(whole_new_held),
        }
        save_model(user, candidate, data_root=data_root)
        reason = "held-back lines improved and printed control did not get worse"
        message = "Personal handwriting model updated. " + figures
    else:
        if not shape_ok:
            if not (new_heldout[0] * old_heldout[1] < old_heldout[0] * new_heldout[1]):
                reason = "candidate did not read held-back lines strictly better"
            elif not (new_printed[0] * old_printed[1] <= old_printed[0] * new_printed[1]):
                reason = "candidate made printed text worse"
            else:
                reason = "candidate did not beat the general reader or show a consistent shape signal"
            judge = "shape reader"
        else:
            if not (whole_new_held[0] * whole_old_held[1] < whole_old_held[0] * whole_new_held[1]):
                reason = "candidate did not read held-back lines strictly better"
            else:
                reason = "candidate made printed text worse"
            judge = "whole reader"
        message = f"Personal handwriting model was not replaced: {reason} ({judge}). {figures}"
    kept = candidate if allowed else old_model
    result = PromotionResult(allowed, message, reason, old_heldout, new_heldout, old_printed, new_printed,
                             kept.get("model_id") if kept else None)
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
