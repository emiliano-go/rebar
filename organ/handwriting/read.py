"""Read a page with the general HTR head and the user's personal model.

Every word in the result says which reader decided it: ``general`` or
``personal``.  A missing personal model, missing general HTR model, or
unreadable image is a clear error, never a silent fallback.
"""
from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from PIL import Image

from .errors import HandwritingError
from .marks import page_path
from .personal import (
    MIN_PERSONAL_CONFIDENCE,
    PERSONAL_OVERRIDE_MAX_GENERAL_CONF,
    load_model,
    predict_shapes,
)
from .shapes import LineShapes, PageShapes, load_page_image, segment_page

_PAGE_ID = re.compile(r"^[0-9a-f]{8,64}$")


@dataclass
class WordReading:
    text: str
    source: str  # "general" or "personal"
    confidence: float
    bbox: tuple[int, int, int, int] | None = None

    @property
    def decided_by(self) -> str:
        return self.source

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "source": self.source,
            "decided_by": self.source,
            "confidence": round(self.confidence, 4),
            "bbox": list(self.bbox) if self.bbox is not None else None,
        }


@dataclass
class LineReading:
    line_index: int
    text: str
    words: list[WordReading] = field(default_factory=list)
    bbox: tuple[int, int, int, int] | None = None
    confidence: float = 0.0
    source: str = "general"

    def to_dict(self) -> dict[str, Any]:
        return {
            "line_index": self.line_index,
            "text": self.text,
            "words": [word.to_dict() for word in self.words],
            "bbox": list(self.bbox) if self.bbox is not None else None,
            "confidence": round(self.confidence, 4),
            "source": self.source,
            "decided_by": self.source,
        }


def _page_source(page: Any) -> Any:
    if isinstance(page, Image.Image):
        buffer = io.BytesIO()
        page.save(buffer, format="PNG")
        return buffer.getvalue()
    return page


def _default_general_reader(page: Any) -> dict[str, Any]:
    from organ.htr_organ import htr_available, recognize_page
    from organ.visual_image import load_image_input

    if not htr_available():
        raise HandwritingError(
            "general HTR model is not available; install rebar-htr and its model dir"
        )
    try:
        payload = load_image_input(_page_source(page))
        result = recognize_page(payload)
    except Exception as exc:
        raise HandwritingError(f"general HTR reader failed: {exc}") from exc
    if not result or not result.get("lines"):
        raise HandwritingError("general HTR reader returned no lines")
    return result


def _normalise_general(result: Any) -> list[dict[str, Any]]:
    if result is None:
        raise HandwritingError("general reader returned no result")
    if isinstance(result, dict):
        raw = result.get("lines")
    elif hasattr(result, "lines"):
        raw = result.lines
    elif isinstance(result, list):
        raw = result
    else:
        raise HandwritingError("general reader returned an unsupported result type")
    if not raw:
        raise HandwritingError("general reader returned no lines")
    lines: list[dict[str, Any]] = []
    for index, item in enumerate(raw, start=1):
        if isinstance(item, dict):
            text = item.get("text")
            if text is None:
                text = item.get("htr_text", item.get("raw_text", ""))
            confidence = item.get(
                "confidence",
                item.get("htr_confidence", item.get("mean_confidence", 0.0)),
            )
            bbox = item.get("bbox")
            line_index = item.get("line_index", item.get("line", index))
        else:
            text = getattr(item, "text", "")
            confidence = getattr(item, "confidence", 0.0)
            bbox = getattr(item, "bbox", None)
            line_index = getattr(item, "line_index", index)
        try:
            confidence = float(confidence or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        if confidence > 1.0:
            confidence /= 100.0
        confidence = max(0.0, min(1.0, confidence))
        box: tuple[int, int, int, int] | None = None
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            try:
                box = tuple(int(v) for v in bbox)  # type: ignore[assignment]
            except (TypeError, ValueError):
                box = None
        try:
            line_no = int(line_index)
        except (TypeError, ValueError):
            line_no = index
        lines.append(
            {
                "line_index": line_no,
                "text": str(text or ""),
                "confidence": confidence,
                "bbox": box,
            }
        )
    return lines


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ax1, ay1, bx1, by1 = ax0 + aw, ay0 + ah, bx0 + bw, by0 + bh
    iw = max(0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _match_lines(
    general: list[dict[str, Any]], page: PageShapes
) -> list[tuple[dict[str, Any], LineShapes | None]]:
    available = list(page.lines)
    matched: list[tuple[dict[str, Any], LineShapes | None]] = []
    for index, line in enumerate(general):
        best = None
        best_score = 0.0
        if line["bbox"] is not None:
            for candidate in available:
                score = _iou(line["bbox"], candidate.bbox)
                if score > best_score:
                    best_score = score
                    best = candidate
        if best is None and len(general) == len(page.lines):
            candidate = page.lines[index]
            if candidate in available:
                best = candidate
        if best is not None and best in available:
            available.remove(best)
        matched.append((line, best))
    return matched


def _personal_words(
    line: LineShapes | None, model: dict[str, Any]
) -> list[WordReading]:
    if line is None or not line.shapes:
        return []
    predictions = predict_shapes(model, line.shapes)
    heights = sorted(max(1, shape.bbox[3]) for shape in line.shapes)
    median_height = heights[len(heights) // 2]
    gap_threshold = max(3.0, 0.42 * median_height)
    groups: list[list[tuple[Any, Any]]] = []
    current: list[tuple[Any, Any]] = []
    for shape, prediction in zip(line.shapes, predictions):
        if current:
            previous = current[-1][0]
            gap = shape.bbox[0] - (previous.bbox[0] + previous.bbox[2])
            if gap > gap_threshold:
                groups.append(current)
                current = []
        current.append((shape, prediction))
    if current:
        groups.append(current)
    words: list[WordReading] = []
    for group in groups:
        text = "".join(prediction.label for _shape, prediction in group)
        confidence = min(prediction.confidence for _shape, prediction in group)
        x0 = min(shape.bbox[0] for shape, _prediction in group)
        y0 = min(shape.bbox[1] for shape, _prediction in group)
        x1 = max(shape.bbox[0] + shape.bbox[2] for shape, _prediction in group)
        y1 = max(shape.bbox[1] + shape.bbox[3] for shape, _prediction in group)
        words.append(WordReading(text, "personal", confidence, (x0, y0, x1 - x0, y1 - y0)))
    return words


def _decide_word(
    general: WordReading, personal: WordReading | None
) -> WordReading:
    if personal is None or personal.text == general.text:
        return general
    if len(personal.text) != len(general.text):
        # A whole-word replacement is only trusted when both readers agree on
        # the length; a length change is more often a segmentation error.
        return general
    if (
        personal.confidence >= MIN_PERSONAL_CONFIDENCE
        and general.confidence < PERSONAL_OVERRIDE_MAX_GENERAL_CONF
    ):
        return personal
    return general


def _join_line(
    line_index: int,
    general_line: dict[str, Any],
    personal_words: list[WordReading],
) -> LineReading:
    general_text = general_line["text"] or ""
    general_words = [
        WordReading(
            token,
            "general",
            general_line["confidence"],
            general_line["bbox"],
        )
        for token in general_text.split()
    ]
    if not general_words:
        words = list(personal_words)
    else:
        words = list(general_words)
        if personal_words:
            import difflib

            matcher = difflib.SequenceMatcher(
                a=[word.text for word in general_words],
                b=[word.text for word in personal_words],
                autojunk=False,
            )
            for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                if tag != "replace":
                    continue
                paired = min(i2 - i1, j2 - j1)
                for offset in range(paired):
                    words[i1 + offset] = _decide_word(
                        general_words[i1 + offset],
                        personal_words[j1 + offset],
                    )
    if not words:
        source = "general"
    elif all(word.source == "personal" for word in words):
        source = "personal"
    elif all(word.source == "general" for word in words):
        source = "general"
    else:
        source = "mixed"
    confidence = (
        sum(word.confidence for word in words) / len(words) if words else 0.0
    )
    return LineReading(
        line_index=line_index,
        text=" ".join(word.text for word in words),
        words=words,
        bbox=general_line["bbox"],
        confidence=confidence,
        source=source,
    )


def read(
    page: Any,
    user: str,
    *,
    general_reader: Any | None = None,
    data_root: str | os.PathLike[str] | None = None,
) -> list[LineReading]:
    """Read one page, joining the general reader and the user's model.

    ``page`` may be a path, bytes, PIL image, or one of the user's saved page
    ids.  ``general_reader`` may be supplied for an explicit alternate head;
    otherwise the installed Rust HTR page reader is required.
    """
    if isinstance(page, str) and _PAGE_ID.fullmatch(page):
        saved = page_path(user, page, data_root)
        if saved.is_file():
            page = saved
    image = load_page_image(page)
    model = load_model(user, data_root)
    page_shapes = segment_page(image)
    raw_general = (
        general_reader(page) if general_reader is not None else _default_general_reader(page)
    )
    general_lines = _normalise_general(raw_general)
    return join_lines(general_lines, [shapes for _line, shapes in _match_lines(general_lines, page_shapes)], model)


def join_lines(general_lines: Sequence[dict[str, Any]], shapes: Sequence[LineShapes | None], model: dict[str, Any]) -> list[LineReading]:
    """The general reader's lines, each with the shapes cut from the same place, joined with one person's model."""
    results: list[LineReading] = []
    for index, (general_line, line_shapes) in enumerate(zip(general_lines, shapes), start=1):
        personal_words = _personal_words(line_shapes, model)
        results.append(
            _join_line(
                general_line.get("line_index", index),
                general_line,
                personal_words,
            )
        )
    return results


read_page = read
