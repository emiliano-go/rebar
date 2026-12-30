"""Per-user, append-only handwriting marks and pages.

Every mark event and withdrawal is appended to ``marks.jsonl`` under the
user's own ``ocr_personal/handwriting`` directory.  A withdrawal never edits
or removes an earlier event; it appends a new event that hides the mark from
the active list.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import os
import re
import secrets
import time
from pathlib import Path
from typing import Any, Iterable

from .errors import HandwritingError
from .shapes import (
    FEATURE_DIM,
    LineShapes,
    Shape,
    align_text_to_shapes,
    features_from_crop,
    load_page_image,
    segment_page,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SAFE_USER = re.compile(r"^[A-Za-z0-9._-]+$")
_PAGE_ID = re.compile(r"^[0-9a-f]{8,64}$")


def _data_root(data_root: str | os.PathLike[str] | None = None) -> Path:
    if data_root is not None:
        return Path(data_root)
    env_root = os.environ.get("REBAR_DATA_ROOT")
    if env_root:
        return Path(env_root)
    return _REPO_ROOT / "tool_system" / "rebartools" / "tool_data"


def person(user: str | None) -> str:
    """The folder name for whoever is signed in. A name with other characters (an email) gets a mark of
    its own, so two people never share one folder."""
    name = (user or "default").strip() or "default"
    if _SAFE_USER.fullmatch(name) and name not in (".", ".."):
        return name
    return "%s-%s" % (re.sub(r"[^A-Za-z0-9_-]", "_", name), hashlib.sha256(name.encode("utf-8")).hexdigest()[:10])


def mark_page(user: str, page: Any, text: str, data_root: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """A page and what is written on it, line by line: every line becomes marks, and the model is judged
    once at the end. The lines typed must be the lines on the page, or the letters would be learned wrong."""
    typed = [line.strip() for line in text.splitlines() if line.strip()]
    page_id, image = _resolve_page(user, page, data_root)
    lines = segment_page(image).lines
    if len(typed) != len(lines):
        raise HandwritingError(f"{len(typed)} lines were typed and {len(lines)} were found on the page: type one line for each written line")
    marked = [add_line_mark(user, page_id, line, words, data_root=data_root, auto_promote=False) for line, words in zip(lines, typed)]
    result = _auto_promote(user, data_root)
    return {"page_id": page_id, "lines": len(lines), "letters": sum(map(len, marked)), "model": result.to_dict() if result else None}


def _check_user(user: str) -> str:
    if not isinstance(user, str) or not user.strip():
        raise HandwritingError("user must be a non-empty name")
    name = user.strip()
    if name in (".", "..") or not _SAFE_USER.fullmatch(name):
        raise HandwritingError(
            "user must contain only letters, digits, dot, underscore, or dash"
        )
    return name


def handwriting_dir(
    user: str, data_root: str | os.PathLike[str] | None = None
) -> Path:
    return _data_root(data_root) / "users" / _check_user(user) / "ocr_personal" / "handwriting"


def pages_dir(user: str, data_root: str | os.PathLike[str] | None = None) -> Path:
    return handwriting_dir(user, data_root) / "pages"


def marks_path(user: str, data_root: str | os.PathLike[str] | None = None) -> Path:
    return handwriting_dir(user, data_root) / "marks.jsonl"


def page_path(
    user: str, page_id: str, data_root: str | os.PathLike[str] | None = None
) -> Path:
    if not isinstance(page_id, str) or not _PAGE_ID.fullmatch(page_id):
        raise HandwritingError("invalid page id")
    return pages_dir(user, data_root) / f"{page_id}.png"


def save_page(
    user: str, page: Any, data_root: str | os.PathLike[str] | None = None
) -> str:
    """Copy a page into the user's folder and return its content id."""
    image = load_page_image(page)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    data = buffer.getvalue()
    page_id = hashlib.sha256(data).hexdigest()[:24]
    destination = page_path(user, page_id, data_root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.is_file():
        temporary = destination.with_suffix(".tmp")
        temporary.write_bytes(data)
        os.replace(temporary, destination)
    return page_id


def _resolve_page(
    user: str,
    page: Any,
    data_root: str | os.PathLike[str] | None,
) -> tuple[str, Any]:
    if isinstance(page, str) and _PAGE_ID.fullmatch(page):
        candidate = page_path(user, page, data_root)
        if candidate.is_file():
            return page, load_page_image(candidate)
    page_id = save_page(user, page, data_root)
    return page_id, load_page_image(page_path(user, page_id, data_root))


def _read_events(
    user: str, data_root: str | os.PathLike[str] | None = None
) -> list[dict[str, Any]]:
    path = marks_path(user, data_root)
    if not path.is_file():
        return []
    events: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except ValueError as exc:
                raise HandwritingError(
                    f"corrupt handwriting mark log at line {number}: {exc}"
                ) from exc
            if not isinstance(event, dict):
                raise HandwritingError(
                    f"corrupt handwriting mark log at line {number}: not an object"
                )
            events.append(event)
    return events


def _append_event(
    user: str, event: dict[str, Any], data_root: str | os.PathLike[str] | None = None
) -> None:
    path = marks_path(user, data_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _validate_label(label: Any) -> str:
    if not isinstance(label, str) or len(label) != 1 or label.isspace():
        raise HandwritingError("a shape mark label must be exactly one non-space character")
    return label


def _validate_bbox(bbox: Any) -> tuple[int, int, int, int]:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise HandwritingError("shape bbox must be [x, y, width, height]")
    try:
        x, y, width, height = (int(v) for v in bbox)
    except (TypeError, ValueError) as exc:
        raise HandwritingError("shape bbox must contain four integers") from exc
    if width < 1 or height < 1 or x < 0 or y < 0:
        raise HandwritingError("shape bbox must have non-negative x/y and positive width/height")
    return (x, y, width, height)


def _features_for_bbox(image: Any, bbox: tuple[int, int, int, int]) -> list[float]:
    x, y, width, height = bbox
    gray = image.convert("L")
    crop = gray.crop(
        (x, y, min(gray.width, x + width), min(gray.height, y + height))
    )
    return [round(value, 6) for value in features_from_crop(crop)]


def _auto_promote(
    user: str, data_root: str | os.PathLike[str] | None = None
) -> Any:
    if not list_marks(user, data_root=data_root):
        return None
    from .personal import promote_personal_model

    return promote_personal_model(user, data_root=data_root)


def _coerce_shape(shape: Any) -> tuple[str | None, int | None, tuple[int, int, int, int] | None, list[float] | None]:
    if isinstance(shape, Shape):
        return shape.shape_id, shape.line_index, shape.bbox, list(shape.features)
    if isinstance(shape, dict):
        return (
            str(shape["shape_id"]) if shape.get("shape_id") else None,
            int(shape["line_index"]) if shape.get("line_index") is not None else None,
            _validate_bbox(shape["bbox"]) if shape.get("bbox") is not None else None,
            [float(x) for x in shape["features"]] if shape.get("features") is not None else None,
        )
    if isinstance(shape, str):
        return shape, None, None, None
    return None, None, None, None


def _create_mark(
    user: str,
    page_id: str,
    image: Any,
    *,
    label: str,
    bbox: tuple[int, int, int, int],
    line_index: int,
    shape_id: str,
    features: Iterable[float] | None = None,
    source: str = "shape",
    origin: str = "handwritten",
    text: str | None = None,
    data_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    label = _validate_label(label)
    bbox = _validate_bbox(bbox)
    values = list(features or [])
    if len(values) != FEATURE_DIM:
        values = _features_for_bbox(image, bbox)
    if len(values) != FEATURE_DIM:
        raise HandwritingError("shape features have the wrong dimension")
    record = {
        "type": "mark",
        "mark_id": "m_" + secrets.token_hex(8),
        "user": _check_user(user),
        "page_id": page_id,
        "line_index": int(line_index),
        "shape_id": shape_id,
        "bbox": list(bbox),
        "label": label,
        "source": source,
        "origin": origin,
        "features": [round(float(x), 6) for x in values],
        "text": text,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "timestamp": time.time(),
    }
    _append_event(user, record, data_root)
    return record


def add_mark(
    user: str,
    page: Any,
    shape: Any = None,
    label: str | None = None,
    *,
    shape_id: str | None = None,
    bbox: Iterable[int] | None = None,
    line_index: int | None = None,
    features: Iterable[float] | None = None,
    source: str = "shape",
    origin: str = "handwritten",
    text: str | None = None,
    data_root: str | os.PathLike[str] | None = None,
    auto_promote: bool = True,
) -> dict[str, Any]:
    """Append one shape mark, creating the page copy if needed.

    ``shape`` may be a :class:`Shape`, a dict, or a shape id.  A saved page id
    may be passed as ``page``; otherwise the page image is stored first.
    """
    shape_id_parsed, line_parsed, bbox_parsed, features_parsed = _coerce_shape(shape)
    shape_id = shape_id or shape_id_parsed
    if line_index is None:
        line_index = line_parsed
    if bbox is not None:
        bbox_parsed = _validate_bbox(bbox)
    if features is not None:
        features_parsed = [float(x) for x in features]
    page_id, image = _resolve_page(user, page, data_root)
    if bbox_parsed is None:
        # A bare shape id can be resolved against the stored page.
        found = None
        for line in segment_page(image).lines:
            for candidate in line.shapes:
                if candidate.shape_id == shape_id or candidate.id == shape_id:
                    found = candidate
                    break
            if found is not None:
                break
        if found is None:
            raise HandwritingError(f"shape {shape_id!r} was not found on the page")
        bbox_parsed = found.bbox
        line_index = line_index if line_index is not None else found.line_index
        if features_parsed is None or len(features_parsed) != FEATURE_DIM:
            features_parsed = list(found.features)
    if line_index is None:
        line_index = 1
    if shape_id is None:
        shape_id = f"L{line_index}-S0"
    record = _create_mark(
        user,
        page_id,
        image,
        label=label or "",
        bbox=bbox_parsed,
        line_index=int(line_index),
        shape_id=shape_id,
        features=features_parsed,
        source=source,
        origin=origin,
        text=text,
        data_root=data_root,
    )
    if auto_promote:
        _auto_promote(user, data_root)
    return record


def add_line_mark(
    user: str,
    page: Any,
    line: int | LineShapes,
    text: str,
    *,
    data_root: str | os.PathLike[str] | None = None,
    origin: str = "handwritten",
    auto_promote: bool = True,
) -> list[dict[str, Any]]:
    """Store a typed line transcription as shape marks for the line."""
    page_id, image = _resolve_page(user, page, data_root)
    page_shapes = segment_page(image)
    line_index = line.line_index if isinstance(line, LineShapes) else int(line)
    line_obj = next(
        (candidate for candidate in page_shapes.lines if candidate.line_index == line_index),
        None,
    )
    if line_obj is None:
        raise HandwritingError(f"line {line_index} was not found on the page")
    aligned = align_text_to_shapes(line_obj, text, image=image)
    records = [
        _create_mark(
            user,
            page_id,
            image,
            label=item.char,
            bbox=item.bbox,
            line_index=line_obj.line_index,
            shape_id="+".join(item.shape_ids),
            features=item.features,
            source="line",
            origin=origin,
            text=text,
            data_root=data_root,
        )
        for item in aligned
    ]
    if auto_promote and records:
        _auto_promote(user, data_root)
    return records


def list_marks(
    user: str,
    *,
    include_withdrawn: bool = False,
    data_root: str | os.PathLike[str] | None = None,
) -> list[dict[str, Any]]:
    """Return active marks in append order (or all marks, with status)."""
    events = _read_events(user, data_root)
    by_id: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for event in events:
        kind = event.get("type")
        mark_id = event.get("mark_id")
        if kind == "mark" and mark_id:
            record = dict(event)
            record["withdrawn"] = False
            by_id[mark_id] = record
            order.append(mark_id)
        elif kind == "withdraw" and mark_id and mark_id in by_id:
            record = by_id[mark_id]
            record["withdrawn"] = True
            record["withdrawn_at"] = event.get("withdrawn_at")
            record["withdraw_reason"] = event.get("reason")
    marks = [by_id[mark_id] for mark_id in order]
    if include_withdrawn:
        return marks
    return [mark for mark in marks if not mark["withdrawn"]]


def active_marks(
    user: str, data_root: str | os.PathLike[str] | None = None
) -> list[dict[str, Any]]:
    return list_marks(user, data_root=data_root)


def withdraw_mark(
    user: str,
    mark_id: str,
    *,
    reason: str | None = None,
    data_root: str | os.PathLike[str] | None = None,
    auto_promote: bool = True,
) -> dict[str, Any]:
    """Withdraw a mark by appending a withdrawal event; never edits history."""
    active = {mark["mark_id"]: mark for mark in list_marks(user, data_root=data_root)}
    if mark_id not in active:
        raise HandwritingError(f"mark {mark_id!r} does not exist or is already withdrawn")
    event = {
        "type": "withdraw",
        "mark_id": mark_id,
        "user": _check_user(user),
        "reason": reason,
        "withdrawn_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "timestamp": time.time(),
    }
    _append_event(user, event, data_root)
    result = dict(active[mark_id])
    result["withdrawn"] = True
    result["reason"] = reason
    if auto_promote:
        _auto_promote(user, data_root)
    return result
