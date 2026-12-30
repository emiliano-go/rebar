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
from .shapes import FEATURE_DIM, FEATURE_VERSION, Shape, load_page_image, segment_line, segment_page

MODEL_VERSION = 1
KNN_K = 5
HOLD_EVERY = 5          # every fifth line a person marks is kept for judging
MIN_HELD = 2            # with fewer than this nothing is judged
MIN_PERSONAL_CONFIDENCE = 0.8
PERSONAL_OVERRIDE_MAX_GENERAL_CONF = 0.85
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


def has_model(user: str, data_root: str | os.PathLike[str] | None = None) -> bool:
    return model_path(user, data_root).is_file()


def _line_key(mark: dict[str, Any]) -> str:
    return f"{mark.get('page_id', '')}:{mark.get('line_index', '')}"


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


def _held_lines(user: str, marks: Sequence[dict[str, Any]], places: dict[str, int], data_root: Any) -> list[tuple[Image.Image, str]]:
    """The lines kept for judging whose whole text was typed, cut from their saved pages."""
    from .marks import page_path

    typed = {_line_key(m): m for m in marks if m.get("text") and held_back(places[_line_key(m)])}
    out = []
    for mark in typed.values():
        page = load_page_image(page_path(user, mark["page_id"], data_root))
        line = next(x for x in segment_page(page).lines if x.line_index == mark["line_index"])
        x, y, w, h = line.bbox
        out.append((page.crop((max(0, x - 8), max(0, y - 8), min(page.width, x + w + 8), min(page.height, y + h + 8))), mark["text"]))
    return out


def promote_personal_model(user: str, data_root: str | os.PathLike[str] | None = None) -> PromotionResult:
    """Train a candidate and make it the active model only if the whole reader gets better with it.

    Judged on lines it never learned from, against the active model, or against the general reader alone
    when there is none; and printed text must not get worse. With too few lines nothing is judged and
    nothing changes. The result, and ``last_promotion.json``, say why.
    """
    marks = _usable_marks(list_marks(user, data_root=data_root))
    if not marks:
        raise HandwritingError("no usable shape marks to train a personal model")
    places = line_places(list_marks(user, include_withdrawn=True, data_root=data_root))
    learn = [mark for mark in marks if not held_back(places[_line_key(mark)])]
    lines = _held_lines(user, marks, places, data_root)
    old_model = load_model(user, data_root) if has_model(user, data_root) else None
    if len(lines) < MIN_HELD or not learn:
        need = max(1, MIN_HELD * HOLD_EVERY - len(places))
        result = PromotionResult(
            False, f"Kept. About {need} more typed line{'s' * (need != 1)} before a personal model can be judged.",
            "too few lines to hold any back", (0, 0), (0, 0), (0, 0), (0, 0),
            old_model.get("model_id") if old_model else None)
        _append_promotion_log(user, result, data_root)
        return result
    candidate, printed = train_model_from_marks(learn, user=user), list(printed_lines())
    general = _general_readings(user, [image for image, _ in lines + printed], data_root)
    of_held, of_printed = general[:len(lines)], general[len(lines):]
    old_heldout, new_heldout = _errors(old_model, lines, of_held), _errors(candidate, lines, of_held)
    old_printed, new_printed = _errors(old_model, printed, of_printed), _errors(candidate, printed, of_printed)
    allowed = should_promote(old_heldout, new_heldout, old_printed, new_printed)
    before = "the model before" if old_model else "the general reader alone"
    figures = (f"Held-back lines: {_rate(old_heldout)} wrong with {before}, {_rate(new_heldout)} with this one. "
               f"Printed: {_rate(old_printed)} and {_rate(new_printed)}.")
    if allowed:
        candidate["promotion"] = {"old_heldout": list(old_heldout), "new_heldout": list(new_heldout),
                                  "old_printed": list(old_printed), "new_printed": list(new_printed)}
        save_model(user, candidate, data_root=data_root)
        reason, message = "held-back lines improved and printed control did not get worse", "Personal handwriting model updated. " + figures
    else:
        better = new_heldout[0] * old_heldout[1] < old_heldout[0] * new_heldout[1]
        reason = "candidate made printed text worse" if better else "candidate did not read held-back lines strictly better"
        message = f"Personal handwriting model was not replaced: {reason}. {figures}"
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
