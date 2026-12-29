"""Pretrained object detectors: D-FINE small for the 80 COCO classes, OWLv2 for any other word.

``detect(image, labels)`` returns ``[(label, score, x0, y0, x1, y1), ...]`` in pixels of
the upright image (EXIF orientation applied), best score first. ``labels=None`` asks
D-FINE for every COCO class it sees. With labels, each returned ``label`` is the caller's
own word. ``locate(image, labels)`` is the same result as ``organ.internal.scene``
``Detection`` values (the ``Locator`` protocol); score thresholds are applied here, per
detector, so pass ``min_score=0.0`` to ``scene_from_image``.

Which detector answers a label is decided by the label alone: words in the COCO table go
to D-FINE, every other word goes to OWLv2. A label whose detector is switched off is not
returned at all (the caller reports it missing). Nothing loads until a label needs it, and
a detector that is switched on but cannot load raises ``DetectorError``.

Environment:
  REBAR_DETECT        "0" switches D-FINE off (default on)
  REBAR_DETECT_OPEN   "1" switches OWLv2 on (default off: does not fit the RAM budget)

The models are the ONNX exports `dfine` and `owlv2` under REBAR_ONNX_MODELS
(made once; the converter left with PyTorch), run by the Rust encoder library.
"""
from __future__ import annotations

import io
import os
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, List, Optional, Tuple

from organ.internal.scene import Detection

#: the folders of the exports under REBAR_ONNX_MODELS
DFINE_NAME = "dfine"
OWL_NAME = "owlv2"
DFINE_SIDE, DFINE_QUERIES = 640, 300
OWL_SIDE, OWL_PATCHES, OWL_TOKENS = 960, 3600, 16
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

#: Score thresholds, chosen for best F1 on Open Images train-split images (200 for
#: D-FINE, 50 for OWLv2; precision over images where the class is boxed), never on the
#: held-out images. At 0.1 OWLv2 also reports about one unboxed word in ten.
DFINE_MIN_SCORE = 0.5
OWL_MIN_SCORE = 0.1
#: Same-label boxes overlapping more than this are one object.
DFINE_NMS_IOU = 0.8
OWL_NMS_IOU = 0.5
OWL_PROMPT = "a photo of a {}"

Box = Tuple[str, float, int, int, int, int]


class DetectorError(RuntimeError):
    """A detector that is switched on could not be loaded or run."""


#: COCO class names as the D-FINE checkpoint spells them.
COCO = (
    "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "sofa", "pottedplant", "bed", "diningtable", "toilet", "tvmonitor", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)

#: Other words for a COCO class. Words that name only part of a class in a way the user
#: would count separately (man, woman, boy, girl) are left to the open detector.
SYNONYMS = {
    "people": "person", "human": "person", "kitten": "cat", "puppy": "dog",
    "bike": "bicycle", "motorcycle": "motorbike", "airplane": "aeroplane",
    "plane": "aeroplane", "couch": "sofa", "tv": "tvmonitor", "television": "tvmonitor",
    "monitor": "tvmonitor", "potted plant": "pottedplant", "dining table": "diningtable",
    "phone": "cell phone", "mobile phone": "cell phone", "cellphone": "cell phone",
    "fridge": "refrigerator", "doughnut": "donut", "ski": "skis", "hair dryer": "hair drier",
    "tennis racquet": "tennis racket", "remote control": "remote",
}

_IRREGULAR = {"people": "people", "men": "man", "women": "woman", "children": "child",
              "mice": "mouse", "knives": "knife", "geese": "goose", "feet": "foot",
              "teeth": "tooth", "leaves": "leaf", "shelves": "shelf", "skis": "skis",
              "scissors": "scissors", "glasses": "glasses", "sunglasses": "sunglasses",
              "jeans": "jeans", "shorts": "shorts", "buses": "bus"}


def singular(phrase: str) -> str:
    """Singular form of the last word of a noun phrase."""
    words = phrase.lower().split()
    if not words:
        return ""
    w = words[-1]
    if w in _IRREGULAR:
        w = _IRREGULAR[w]
    elif w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith(("ches", "shes", "xes", "sses", "oes")) and w != "shoes":
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    return " ".join(words[:-1] + [w])


def coco_class(label: str) -> Optional[str]:
    """The COCO class a label names, or None when D-FINE does not cover it."""
    low = " ".join(label.lower().split())
    for form in (low, singular(low)):
        if form in SYNONYMS:
            return SYNONYMS[form]
        if form in COCO:
            return form
    return None


def _flag(name: str, default: bool) -> bool:
    value = os.environ.get(name, "").strip().lower()
    if not value:
        return default
    return value not in ("0", "off", "false", "none", "no")


def closed_enabled() -> bool:
    return _flag("REBAR_DETECT", True)


def open_enabled() -> bool:
    return _flag("REBAR_DETECT_OPEN", False)


def covers(label: str) -> bool:
    """Whether a switched-on detector can look for this label."""
    return closed_enabled() if coco_class(label) else open_enabled()


_LOCK = threading.Lock()
_LOADED: dict[str, Any] = {}


def _session(name: str) -> Any:
    """The exported detector `name`, loaded once."""
    from model.rust_detector import Session
    from model.rust_encoder import ONNX_ROOT

    path = ONNX_ROOT / name / "model.onnx"
    if not path.is_file():
        raise DetectorError(f"detector export not found: {path}; the converter left with PyTorch (git history: scripts/export_detectors.py)")
    with _LOCK:
        if name not in _LOADED:
            try:
                _LOADED[name] = Session(path)
            except Exception as exc:
                raise DetectorError(f"{name} failed to load from {path}: {exc}") from exc
        return _LOADED[name]


def _owl_tokenizer() -> Any:
    """CLIP's tokenizer, padded with "!" to the 16 positions OWLv2 reads."""
    from tokenizers import Tokenizer

    from model.rust_encoder import ONNX_ROOT

    with _LOCK:
        if "owl_tokenizer" not in _LOADED:
            tokenizer = Tokenizer.from_file(str(ONNX_ROOT / OWL_NAME / "tokenizer.json"))
            tokenizer.enable_truncation(OWL_TOKENS)
            tokenizer.enable_padding(length=OWL_TOKENS, pad_id=tokenizer.token_to_id("!"),
                                     pad_token="!")
            _LOADED["owl_tokenizer"] = tokenizer
        return _LOADED["owl_tokenizer"]


def dfine_pixels(pil: Any) -> Any:
    """[3, 640, 640] in [0, 1]: a plain bilinear resize, as RT-DETR's processor does it."""
    import numpy as np
    from PIL import Image

    small = pil.resize((DFINE_SIDE, DFINE_SIDE), Image.BILINEAR)
    return (np.asarray(small, np.float64) / 255).astype(np.float32).transpose(2, 0, 1)


def owl_pixels(pil: Any) -> Any:
    """[3, 960, 960]: pad bottom and right to a square with 0, smooth, resize, normalise.

    The same steps as transformers' numpy Owlv2 processor (scipy, mirrored edges).
    """
    import numpy as np
    from scipy import ndimage

    image = (np.asarray(pil, np.float64) / 255).astype(np.float32)
    height, width = image.shape[:2]
    side = max(height, width)
    image = np.pad(image, ((0, side - height), (0, side - width), (0, 0)))
    factor = side / OWL_SIDE
    sigma = max(0.0, (factor - 1) / 2)
    smooth = ndimage.gaussian_filter(image, (sigma, sigma, 0), cval=0, mode="mirror")
    out = ndimage.zoom(smooth, (1 / factor, 1 / factor, 1), order=1, mode="mirror", cval=0,
                       grid_mode=True)
    out = np.clip(out, image.min(), image.max())
    out = (out - np.asarray(CLIP_MEAN, np.float32)) / np.asarray(CLIP_STD, np.float32)
    return out.astype(np.float32).transpose(2, 0, 1)


def _sigmoid(x: Any) -> Any:
    import numpy as np

    return 1.0 / (1.0 + np.exp(-x.astype(np.float64)))


def open_image(image: Any) -> Any:
    """Bytes, path or PIL image -> upright RGB PIL image."""
    from PIL import Image, ImageOps

    if isinstance(image, (bytes, bytearray)):
        image = Image.open(io.BytesIO(bytes(image)))
    elif isinstance(image, (str, Path)):
        image = Image.open(image)
    return ImageOps.exif_transpose(image).convert("RGB")


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    inter = (max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
             * max(0.0, min(a[3], b[3]) - max(a[1], b[1])))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _finish(raw: List[Tuple[str, float, Sequence[float]]], width: int, height: int,
            nms_iou: float) -> List[Box]:
    """Clip to the image, drop empty boxes, then non-maximum suppression per label."""
    out: List[Box] = []
    for label, score, box in sorted(raw, key=lambda r: -r[1]):
        x0, x1 = (int(round(min(max(v, 0.0), width))) for v in (box[0], box[2]))
        y0, y1 = (int(round(min(max(v, 0.0), height))) for v in (box[1], box[3]))
        if x1 <= x0 or y1 <= y0:
            continue
        if any(o[0] == label and _iou(o[2:], (x0, y0, x1, y1)) > nms_iou for o in out):
            continue
        out.append((label, float(score), x0, y0, x1, y1))
    return out


def dfine_boxes(pil: Any, classes: Optional[Sequence[str]] = None,
                min_score: float = DFINE_MIN_SCORE) -> List[Box]:
    """D-FINE on an upright RGB image. Labels are COCO class names."""
    import numpy as np

    count = len(COCO)
    logits, boxes = _session(DFINE_NAME).run(dfine_pixels(pil), DFINE_QUERIES * count,
                                             DFINE_QUERIES * 4)
    boxes = boxes.reshape(DFINE_QUERIES, 4)
    scores = _sigmoid(logits)  # (queries * classes), flat
    best = np.argsort(-scores, kind="stable")[:DFINE_QUERIES]
    raw = []
    for i in best:
        if scores[i] <= min_score:
            break
        name = COCO[i % count]
        if classes is None or name in classes:
            cx, cy, w, h = (float(v) for v in boxes[i // count])
            raw.append((name, float(scores[i]),
                        ((cx - w / 2) * pil.width, (cy - h / 2) * pil.height,
                         (cx + w / 2) * pil.width, (cy + h / 2) * pil.height)))
    return _finish(raw, pil.width, pil.height, DFINE_NMS_IOU)


def owl_boxes(pil: Any, labels: Sequence[str], min_score: float = OWL_MIN_SCORE) -> List[Box]:
    """OWLv2 on an upright RGB image, one text query per label."""
    import numpy as np

    if not labels:
        return []
    encoded = _owl_tokenizer().encode_batch(
        [OWL_PROMPT.format(singular(x)) for x in labels])
    ids = np.asarray([e.ids for e in encoded], np.int64)
    mask = np.asarray([e.attention_mask for e in encoded], np.int64)
    logits, boxes = _session(OWL_NAME).run(owl_pixels(pil), OWL_PATCHES * len(labels),
                                           OWL_PATCHES * 4, ids, mask)
    scores = _sigmoid(logits).reshape(OWL_PATCHES, len(labels))
    boxes = boxes.reshape(OWL_PATCHES, 4)  # cx, cy, w, h relative to the padded square
    side = float(max(pil.width, pil.height))  # the image is padded bottom/right
    raw = []
    for q, label in enumerate(labels):
        for i in np.nonzero(scores[:, q] >= min_score)[0]:
            cx, cy, w, h = (float(v) * side for v in boxes[i])
            raw.append((label, float(scores[i, q]),
                        (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)))
    return _finish(raw, pil.width, pil.height, OWL_NMS_IOU)


def detect(image: Any, labels: Optional[Sequence[str]] = None) -> List[Box]:
    """(label, score, x0, y0, x1, y1) for what the switched-on detectors find."""
    if labels is None:
        return dfine_boxes(open_image(image)) if closed_enabled() else []
    closed: dict[str, List[str]] = {}
    other: List[str] = []
    for label in labels:
        if not covers(label):
            continue
        name = coco_class(label)
        if name:
            closed.setdefault(name, []).append(label)
        else:
            other.append(label)
    if not closed and not other:
        return []
    pil = open_image(image)
    out: List[Box] = []
    if closed:
        for name, *rest in dfine_boxes(pil, classes=set(closed)):
            out.extend((asked, *rest) for asked in closed[name])
    if other:
        out.extend(owl_boxes(pil, other))
    return sorted(out, key=lambda r: -r[1])


#: Checkpoint class names that differ from the usual COCO spelling.
_USUAL = {"motorbike": "motorcycle", "aeroplane": "airplane", "sofa": "couch",
          "pottedplant": "potted plant", "diningtable": "dining table", "tvmonitor": "tv"}


def _stored(box: Sequence[float], orientation: int, width: int, height: int) -> Tuple[float, ...]:
    """An upright box back on the stored pixel grid (width, height as stored)."""
    def point(x: float, y: float) -> Tuple[float, float]:
        return {2: (width - x, y), 3: (width - x, height - y), 4: (x, height - y),
                5: (y, x), 6: (y, height - x), 7: (width - y, height - x),
                8: (width - y, x)}.get(orientation, (x, y))

    (ax, ay), (bx, by) = point(box[0], box[1]), point(box[2], box[3])
    return min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)


def spatial_detect(image: bytes, names: Sequence[str] = ()) -> List[Any]:
    """The ``organ.visual_boxes.Detector`` form: boxes on the stored pixel grid.

    Every COCO object D-FINE sees, plus, when OWLv2 is on, the asked names it has no
    class for.
    """
    from PIL import Image

    from organ.visual_boxes import Box as ObjectBox

    found: List[Box] = []
    other = [n for n in names if not coco_class(n)] if open_enabled() else []
    if not closed_enabled() and not other:
        return []
    with Image.open(io.BytesIO(image)) as raw:
        orientation, width, height = int(raw.getexif().get(274, 1)), raw.width, raw.height
    pil = open_image(image)
    if closed_enabled():
        found += [(_USUAL.get(label, label), *rest) for label, *rest in dfine_boxes(pil)]
    if other:
        found += owl_boxes(pil, other)
    return [ObjectBox(label, min(1.0, max(0.0, score)),
                      *_stored((x0, y0, x1, y1), orientation, width, height))
            for label, score, x0, y0, x1, y1 in found]


def locate(image: bytes, labels: Sequence[str]) -> List[Detection]:
    """The ``organ.internal.scene.Locator`` form of :func:`detect`."""
    return [Detection(label, (x0, y0, x1, y1), min(1.0, max(0.0, score)))
            for label, score, x0, y0, x1, y1 in detect(image, labels)]
