"""Cut a page into lines and single handwriting shapes.

The segmenter is deliberately independent of any word list and of the HTR
model: thresholding, connected components and row projection are general
image operations.  A shape carries its place on the page and a compact feature
vector used by the personal classifier.
"""
from __future__ import annotations

import io
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image, UnidentifiedImageError

from .errors import HandwritingError

FEATURE_VERSION = 1
FEATURE_SIDE = 16
FEATURE_DIM = FEATURE_SIDE * FEATURE_SIDE + 8  # pixels + aspect/density/2x2 zones


@dataclass(frozen=True)
class Shape:
    """One connected shape (or merged broken stroke) on a line."""

    shape_id: str
    line_index: int
    bbox: tuple[int, int, int, int]  # left, top, width, height
    area: int = 0
    ink_fraction: float = 0.0
    features: tuple[float, ...] = ()

    @property
    def id(self) -> str:
        return self.shape_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape_id": self.shape_id,
            "line_index": self.line_index,
            "bbox": list(self.bbox),
            "area": self.area,
            "ink_fraction": round(self.ink_fraction, 4),
            "features": [round(x, 5) for x in self.features],
        }


@dataclass(frozen=True)
class LineShapes:
    line_index: int
    bbox: tuple[int, int, int, int]
    shapes: tuple[Shape, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "line_index": self.line_index,
            "bbox": list(self.bbox),
            "shapes": [shape.to_dict() for shape in self.shapes],
        }


@dataclass(frozen=True)
class PageShapes:
    width: int
    height: int
    lines: tuple[LineShapes, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "lines": [line.to_dict() for line in self.lines],
        }


@dataclass(frozen=True)
class AlignedChar:
    """One character of a typed line aligned to one or more shapes."""

    char: str
    bbox: tuple[int, int, int, int]
    shape_ids: tuple[str, ...]
    features: tuple[float, ...]


def load_page_image(page: Any) -> Image.Image:
    """Load a page from a path, bytes, ImagePayload, or PIL image.

    Any unreadable input becomes ``HandwritingError``; there is no silent
    fallback to an empty page.
    """
    try:
        if isinstance(page, Image.Image):
            image = page.copy()
        elif isinstance(page, (bytes, bytearray, memoryview)):
            image = Image.open(io.BytesIO(bytes(page)))
        elif hasattr(page, "data") and isinstance(page.data, (bytes, bytearray)):
            image = Image.open(io.BytesIO(bytes(page.data)))
        elif isinstance(page, (str, os.PathLike)):
            path = Path(page)
            if not path.is_file():
                raise HandwritingError(f"unreadable image: file not found: {path}")
            image = Image.open(path)
        else:
            raise HandwritingError(
                "unreadable image: expected a path, bytes, image payload, or PIL image"
            )
        image.load()
        if image.mode in ("RGBA", "LA") or (
            image.mode == "P" and "transparency" in image.info
        ):
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            image = Image.alpha_composite(background, rgba).convert("L")
        else:
            image = image.convert("L")
        if image.width < 1 or image.height < 1:
            raise HandwritingError("unreadable image: image has no pixels")
        return image
    except HandwritingError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HandwritingError(f"unreadable image: {exc}") from exc


def _otsu_threshold(gray: np.ndarray) -> int:
    histogram = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = float(gray.size)
    if total <= 0:
        return 128
    sum_total = float(np.dot(np.arange(256, dtype=np.float64), histogram))
    sum_back = 0.0
    weight_back = 0.0
    best_variance = -1.0
    threshold = 128
    for value in range(256):
        weight_back += histogram[value]
        if weight_back <= 0.0:
            continue
        weight_fore = total - weight_back
        if weight_fore <= 0.0:
            break
        sum_back += value * histogram[value]
        mean_back = sum_back / weight_back
        mean_fore = (sum_total - sum_back) / weight_fore
        variance = weight_back * weight_fore * (mean_back - mean_fore) ** 2
        if variance > best_variance:
            best_variance = variance
            threshold = value
    return threshold


def _ink_mask(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    gray = np.asarray(image, dtype=np.uint8)
    if float(np.median(gray)) < 127.0:
        gray = 255 - gray
    threshold = _otsu_threshold(gray)
    mask = gray < threshold if threshold > 0 else np.zeros_like(gray, dtype=bool)
    return gray, mask.astype(bool)


def _fallback_components(mask: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """8-connected components without SciPy, used only if SciPy is unavailable."""
    height, width = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    boxes: list[tuple[int, int, int, int, int]] = []
    for y in range(height):
        for x in range(width):
            if not mask[y, x] or seen[y, x]:
                continue
            stack = [(x, y)]
            seen[y, x] = True
            x0 = x1 = x
            y0 = y1 = y
            area = 0
            while stack:
                cx, cy = stack.pop()
                area += 1
                x0, x1 = min(x0, cx), max(x1, cx)
                y0, y1 = min(y0, cy), max(y1, cy)
                for ny in range(max(0, cy - 1), min(height, cy + 2)):
                    for nx in range(max(0, cx - 1), min(width, cx + 2)):
                        if mask[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            stack.append((nx, ny))
            boxes.append((x0, y0, x1 + 1, y1 + 1, area))
    return boxes


def _components(mask: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    if not mask.any():
        return []
    try:
        from scipy import ndimage  # type: ignore

        labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
        if count <= 0:
            return []
        areas = np.bincount(labels.ravel())
        objects = ndimage.find_objects(labels)
        boxes: list[tuple[int, int, int, int, int]] = []
        for label, slices in enumerate(objects, start=1):
            if slices is None:
                continue
            ys, xs = slices
            area = int(areas[label])
            if area < 2:
                continue
            boxes.append((xs.start, ys.start, xs.stop, ys.stop, area))
        return boxes
    except Exception:
        return [box for box in _fallback_components(mask) if box[4] >= 2]


def _merge_boxes(boxes: list[tuple[int, int, int, int, int]]) -> list[tuple[int, int, int, int, int]]:
    """Merge broken pieces (notably i/j dots) that belong to one shape."""
    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        out: list[tuple[int, int, int, int, int]] = []
        used = [False] * len(merged)
        for i, a in enumerate(merged):
            if used[i]:
                continue
            ax0, ay0, ax1, ay1, aa = a
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                bx0, by0, bx1, by1, ba = merged[j]
                overlap = max(0, min(ax1, bx1) - max(ax0, bx0))
                min_w = max(1, min(ax1 - ax0, bx1 - bx0))
                max_h = max(ay1 - ay0, by1 - by0)
                vgap = max(0, max(ay0, by0) - min(ay1, by1))
                same_column = overlap / min_w >= 0.5 and vgap <= max(2, int(0.45 * max_h))
                if same_column:
                    ax0, ay0 = min(ax0, bx0), min(ay0, by0)
                    ax1, ay1 = max(ax1, bx1), max(ay1, by1)
                    aa += ba
                    used[j] = True
                    changed = True
            used[i] = True
            out.append((ax0, ay0, ax1, ay1, aa))
        merged = out
    merged.sort(key=lambda box: (box[0], box[1]))
    return merged


def features_from_crop(crop: Any) -> tuple[float, ...]:
    """Compact, fixed-size feature vector for one shape crop."""
    if isinstance(crop, Image.Image):
        arr = np.asarray(crop.convert("L"), dtype=np.float32)
    else:
        arr = np.asarray(crop, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    if arr.size == 0:
        return tuple(0.0 for _ in range(FEATURE_DIM))
    if float(arr.max()) > 1.0:
        arr = arr / 255.0
    ink = 1.0 - np.clip(arr, 0.0, 1.0)
    if float(ink.mean()) > 0.5:
        ink = 1.0 - ink
    height, width = ink.shape
    side = max(height, width, 1)
    canvas = np.zeros((side, side), dtype=np.uint8)
    y0 = (side - height) // 2
    x0 = (side - width) // 2
    canvas[y0:y0 + height, x0:x0 + width] = np.clip(ink * 255.0, 0, 255).astype(np.uint8)
    resized = Image.fromarray(canvas).resize(
        (FEATURE_SIDE, FEATURE_SIDE), Image.Resampling.BILINEAR
    )
    small = np.asarray(resized, dtype=np.float32).ravel() / 255.0
    density = float(ink.mean())
    aspect = float(width) / max(1.0, float(height))
    binary = ink > 0.35
    half_h = max(1, height // 2)
    half_w = max(1, width // 2)
    zones = []
    for ys, ye in ((0, half_h), (half_h, height)):
        for xs, xe in ((0, half_w), (half_w, width)):
            cell = binary[ys:ye, xs:xe]
            zones.append(float(cell.mean()) if cell.size else 0.0)
    extra = np.asarray(
        [min(4.0, aspect) / 4.0, min(4.0, 1.0 / max(aspect, 1e-6)) / 4.0,
         density, min(1.0, density * 2.0), *zones],
        dtype=np.float32,
    )
    vector = np.concatenate([small, extra]).astype(np.float32)
    norm = float(np.linalg.norm(vector))
    if norm > 0.0:
        vector = vector / norm
    return tuple(float(x) for x in vector)


def _shape_from_box(
    gray: np.ndarray,
    box: tuple[int, int, int, int, int],
    line_index: int,
    shape_index: int,
    y_offset: int = 0,
) -> Shape:
    x0, y0, x1, y1, area = box
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(gray.shape[1], x1), min(gray.shape[0], y1)
    width, height = max(1, x1 - x0), max(1, y1 - y0)
    crop = gray[y0:y1, x0:x1]
    return Shape(
        shape_id=f"L{line_index}-S{shape_index}",
        line_index=line_index,
        bbox=(int(x0), int(y0 + y_offset), int(width), int(height)),
        area=int(area),
        ink_fraction=min(1.0, float(area) / max(1, width * height)),
        features=features_from_crop(crop),
    )


def _line_from_mask(
    gray: np.ndarray,
    mask: np.ndarray,
    line_index: int,
    y_offset: int = 0,
    x_offset: int = 0,
) -> LineShapes | None:
    boxes = _merge_boxes(_components(mask))
    if not boxes:
        return None
    shapes = []
    for index, box in enumerate(boxes):
        shape = _shape_from_box(gray, box, line_index, index, y_offset=0)
        # Boxes are relative to the band/line crop; translate into page space.
        bx, by, bw, bh = shape.bbox
        shapes.append(
            Shape(
                shape_id=shape.shape_id,
                line_index=line_index,
                bbox=(bx + x_offset, by + y_offset, bw, bh),
                area=shape.area,
                ink_fraction=shape.ink_fraction,
                features=shape.features,
            )
        )
    min_x = min(shape.bbox[0] for shape in shapes)
    min_y = min(shape.bbox[1] for shape in shapes)
    max_x = max(shape.bbox[0] + shape.bbox[2] for shape in shapes)
    max_y = max(shape.bbox[1] + shape.bbox[3] for shape in shapes)
    return LineShapes(
        line_index=line_index,
        bbox=(min_x, min_y, max_x - min_x, max_y - min_y),
        shapes=tuple(shapes),
    )


def segment_page(page: Any) -> PageShapes:
    """Cut one page image into lines, then each line into shapes."""
    image = load_page_image(page)
    gray, mask = _ink_mask(image)
    if not mask.any():
        return PageShapes(width=image.width, height=image.height, lines=())
    rows = mask.sum(axis=1) > 0
    bands: list[tuple[int, int]] = []
    start = None
    for y, on in enumerate(rows):
        if on and start is None:
            start = y
        elif not on and start is not None:
            bands.append((start, y))
            start = None
    if start is not None:
        bands.append((start, len(rows)))
    # Merge tiny gaps inside a line (dots, ascenders, broken strokes).
    merged_bands: list[tuple[int, int]] = []
    for band in bands:
        if merged_bands and band[0] - merged_bands[-1][1] <= 2:
            merged_bands[-1] = (merged_bands[-1][0], band[1])
        else:
            merged_bands.append(band)
    lines: list[LineShapes] = []
    for y0, y1 in merged_bands:
        if y1 - y0 < 2 or int(mask[y0:y1].sum()) < 3:
            continue
        line = _line_from_mask(gray[y0:y1], mask[y0:y1], len(lines) + 1, y_offset=y0)
        if line is not None and line.shapes:
            lines.append(line)
    return PageShapes(width=image.width, height=image.height, lines=tuple(lines))


def segment_line(page: Any) -> LineShapes:
    """Cut a single already-cropped line image into shapes."""
    image = load_page_image(page)
    gray, mask = _ink_mask(image)
    line = _line_from_mask(gray, mask, 1)
    if line is None:
        return LineShapes(line_index=1, bbox=(0, 0, image.width, image.height), shapes=())
    return line


def _group_bbox(shapes: Sequence[Shape]) -> tuple[int, int, int, int]:
    x0 = min(shape.bbox[0] for shape in shapes)
    y0 = min(shape.bbox[1] for shape in shapes)
    x1 = max(shape.bbox[0] + shape.bbox[2] for shape in shapes)
    y1 = max(shape.bbox[1] + shape.bbox[3] for shape in shapes)
    return (x0, y0, max(1, x1 - x0), max(1, y1 - y0))


def _merge_features(shapes: Sequence[Shape]) -> tuple[float, ...]:
    if len(shapes) == 1:
        return shapes[0].features
    weights = np.asarray([max(1, shape.area) for shape in shapes], dtype=np.float32)
    matrix = np.asarray([shape.features for shape in shapes], dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != FEATURE_DIM:
        return shapes[0].features
    if weights.sum() <= 0:
        weights = np.ones_like(weights)
    vector = (matrix * weights[:, None]).sum(axis=0) / weights.sum()
    norm = float(np.linalg.norm(vector))
    if norm > 0:
        vector = vector / norm
    return tuple(float(x) for x in vector)


def _group_features(
    shapes: Sequence[Shape], image: Image.Image | None = None
) -> tuple[float, ...]:
    if len(shapes) == 1:
        return shapes[0].features
    if image is not None:
        bbox = _group_bbox(shapes)
        gray = np.asarray(image.convert("L"), dtype=np.uint8)
        x, y, w, h = bbox
        crop = gray[max(0, y):min(gray.shape[0], y + h), max(0, x):min(gray.shape[1], x + w)]
        if crop.size:
            return features_from_crop(crop)
    return _merge_features(shapes)


def align_text_to_shapes(
    line: LineShapes,
    text: str,
    image: Any | None = None,
) -> list[AlignedChar]:
    """Align a typed line transcription to the line's shapes.

    Whitespace is ignored.  If a line has more components than characters
    (broken strokes), they are grouped left-to-right; if it has fewer (joined
    strokes), the supplied line image is split into equal character cells.
    The result is deterministic and does not consult a dictionary.
    """
    chars = [char for char in (text or "") if not char.isspace()]
    if not chars:
        raise HandwritingError("cannot mark a line with no characters")
    shapes = list(line.shapes)
    gray_image = load_page_image(image) if image is not None else None
    aligned: list[AlignedChar] = []
    if len(shapes) == len(chars):
        for shape, char in zip(shapes, chars):
            aligned.append(
                AlignedChar(
                    char=char,
                    bbox=shape.bbox,
                    shape_ids=(shape.shape_id,),
                    features=shape.features,
                )
            )
        return aligned
    if len(shapes) > len(chars):
        expected = sum(shape.bbox[2] for shape in shapes) / max(1, len(chars))
        index = 0
        for char_index, char in enumerate(chars):
            left_chars = len(chars) - char_index - 1
            left_shapes = len(shapes) - index - 1
            if left_chars == 0:
                take = len(shapes) - index
            else:
                max_take = max(1, len(shapes) - index - left_chars)
                take = 1
                while take < max_take:
                    group = shapes[index:index + take]
                    width = _group_bbox(group)[2]
                    if width >= expected:
                        break
                    take += 1
            group = shapes[index:index + take]
            index += take
            aligned.append(
                AlignedChar(
                    char=char,
                    bbox=_group_bbox(group),
                    shape_ids=tuple(shape.shape_id for shape in group),
                    features=_group_features(group, gray_image),
                )
            )
        return aligned
    # More characters than detected shapes: split the line into words and
    # characters using the ink projection.  This handles cursive writing where
    # one connected component spans a whole word.
    if gray_image is None:
        raise HandwritingError(
            "typed line has more characters than detected shapes; pass the page image"
        )
    gray = np.asarray(gray_image, dtype=np.uint8)
    _normalized_gray, ink_mask = _ink_mask(gray_image)
    x, y, width, height = line.bbox
    x = max(0, min(gray.shape[1] - 1, x))
    y = max(0, min(gray.shape[0] - 1, y))
    width = max(1, min(width, gray.shape[1] - x))
    height = max(1, min(height, gray.shape[0] - y))
    words = (text or "").split()

    def _column_runs(region_mask: np.ndarray) -> list[tuple[int, int]]:
        columns = region_mask.any(axis=0)
        runs: list[tuple[int, int]] = []
        start = None
        for column, active in enumerate(columns):
            if active and start is None:
                start = column
            elif not active and start is not None:
                runs.append((start, column))
                start = None
        if start is not None:
            runs.append((start, len(columns)))
        return runs

    line_mask = ink_mask[y:y + height, x:x + width]
    runs = _column_runs(line_mask)
    regions: list[tuple[int, int]] | None = None
    if words and len(runs) >= len(words):
        if len(words) == 1:
            regions = [(runs[0][0], runs[-1][1])]
        else:
            gaps = [runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1)]
            boundary_indexes = sorted(
                np.argsort(gaps)[-(len(words) - 1):].tolist()
            )
            regions = []
            start_index = 0
            for boundary in boundary_indexes:
                regions.append((runs[start_index][0], runs[boundary][1]))
                start_index = boundary + 1
            regions.append((runs[start_index][0], runs[-1][1]))

    def _split_word_region(region_x0: int, region_x1: int, count: int) -> list[tuple[int, int]]:
        region_width = max(1, region_x1 - region_x0)
        if count <= 1:
            return [(region_x0, region_x1)]
        if region_width < count:
            return [
                (region_x0 + (region_width * i) // count,
                 region_x0 + (region_width * (i + 1)) // count)
                for i in range(count)
            ]
        column_ink = ink_mask[y:y + height, x + region_x0:x + region_x1].sum(axis=0)
        cuts: list[int] = []
        window = max(1, region_width // (2 * count))
        for index in range(1, count):
            expected = round(region_width * index / count)
            low = max((cuts[-1] + 1) if cuts else 1, expected - window)
            high = min(region_width - (count - index), expected + window)
            if high < low:
                high = low
            cut = min(
                range(low, high + 1),
                key=lambda pos: (float(column_ink[pos]), abs(pos - expected)),
            )
            cuts.append(cut)
        boundaries = [0] + cuts + [region_width]
        return [
            (region_x0 + boundaries[i], region_x0 + boundaries[i + 1])
            for i in range(count)
        ]

    cell_regions: list[tuple[int, int]] = []
    if regions is not None and words:
        for word, (region_x0, region_x1) in zip(words, regions):
            cell_regions.extend(_split_word_region(region_x0, region_x1, len(word)))
    if len(cell_regions) != len(chars):
        cell_regions = [
            (round(width * i / len(chars)), round(width * (i + 1) / len(chars)))
            for i in range(len(chars))
        ]
        used_cells: list[tuple[int, int]] = []
        for left, right in cell_regions:
            left = min(width - 1, left)
            right = max(left + 1, min(width, right))
            used_cells.append((left, right))
        cell_regions = used_cells
    for char_index, char in enumerate(chars):
        left, right = cell_regions[char_index]
        x0 = x + left
        x1 = x + max(left + 1, right)
        box = (max(0, x0), max(0, y), max(1, min(gray.shape[1], x1) - x0), max(1, height))
        crop = gray[box[1]:min(gray.shape[0], box[1] + box[3]),
                    box[0]:min(gray.shape[1], box[0] + box[2])]
        aligned.append(
            AlignedChar(
                char=char,
                bbox=box,
                shape_ids=(f"L{line.line_index}-cell{char_index}",),
                features=features_from_crop(crop),
            )
        )
    return aligned
