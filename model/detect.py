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
  REBAR_DETECTOR_DIR  directory holding the two model directories
"""
from __future__ import annotations

import io
import os
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, List, Optional, Tuple

from organ.internal.scene import Detection

DEFAULT_DIR = ""
DFINE_NAME = "dfine-small-obj2coco"
OWL_NAME = "owlv2-base-patch16-ensemble"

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


def _model_dir(name: str) -> str:
    base = os.environ.get("REBAR_DETECTOR_DIR") or DEFAULT_DIR
    if not base:
        raise DetectorError("REBAR_DETECTOR_DIR is not set")
    path = Path(base) / name
    if not (path / "model.safetensors").is_file():
        raise DetectorError(f"detector weights not found: {path / 'model.safetensors'}")
    return str(path)


_LOCK = threading.Lock()
_LOADED: dict[str, Any] = {}


def _load_dfine() -> Tuple[Any, Any]:
    with _LOCK:
        if "dfine" not in _LOADED:
            path = _model_dir(DFINE_NAME)
            try:
                from transformers import AutoImageProcessor, DFineForObjectDetection

                proc = AutoImageProcessor.from_pretrained(path, local_files_only=True)
                model = DFineForObjectDetection.from_pretrained(
                    path, local_files_only=True).eval()
            except Exception as exc:
                raise DetectorError(f"D-FINE failed to load from {path}: {exc}") from exc
            names = tuple(model.config.id2label[i] for i in range(len(model.config.id2label)))
            if names != COCO:
                raise DetectorError(f"D-FINE at {path} does not have the expected 80 classes")
            _LOADED["dfine"] = (proc, model)
        return _LOADED["dfine"]


def _load_owl(int8: bool = False) -> Tuple[Any, Any]:
    key = "owl_int8" if int8 else "owl_fp32"
    with _LOCK:
        if key not in _LOADED:
            path = _model_dir(OWL_NAME)
            try:
                import torch
                from transformers import Owlv2ForObjectDetection, Owlv2Processor

                proc = Owlv2Processor.from_pretrained(path, local_files_only=True)
                model = Owlv2ForObjectDetection.from_pretrained(
                    path, local_files_only=True, dtype=torch.float32).eval()
                if int8:
                    # Measured only, not used: held-out mAP on other words fell from
                    # 0.54 to 0.37 and peak RAM rose. Per-tensor int8 over every layer
                    # was worse still (no cat boxes on the kittens photo).
                    quant = torch.ao.quantization
                    encoders = {name: quant.per_channel_dynamic_qconfig
                                for name, mod in model.named_modules()
                                if name.startswith("owlv2.") and isinstance(mod, torch.nn.Linear)}
                    quant.quantize_dynamic(model, encoders, inplace=True)
            except Exception as exc:
                raise DetectorError(f"OWLv2 failed to load from {path}: {exc}") from exc
            _LOADED[key] = (proc, model)
        return _LOADED[key]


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
    import torch

    proc, model = _load_dfine()
    with torch.inference_mode():
        out = model(**proc(images=pil, return_tensors="pt"))
    res = proc.post_process_object_detection(
        out, threshold=min_score, target_sizes=[(pil.height, pil.width)])[0]
    raw = []
    for score, label, box in zip(res["scores"].tolist(), res["labels"].tolist(),
                                 res["boxes"].tolist()):
        name = COCO[label]
        if classes is None or name in classes:
            raw.append((name, score, box))
    return _finish(raw, pil.width, pil.height, DFINE_NMS_IOU)


def owl_boxes(pil: Any, labels: Sequence[str], min_score: float = OWL_MIN_SCORE,
              int8: bool = False) -> List[Box]:
    """OWLv2 on an upright RGB image, one text query per label."""
    import torch

    if not labels:
        return []
    proc, model = _load_owl(int8)
    text = [OWL_PROMPT.format(singular(x)) for x in labels]
    inputs = proc(text=[text], images=pil, return_tensors="pt", truncation=True)
    with torch.inference_mode():
        out = model(**inputs)
    scores = torch.sigmoid(out.logits[0])  # (patches, labels)
    boxes = out.pred_boxes[0]  # cx, cy, w, h relative to the padded square
    side = float(max(pil.width, pil.height))  # the processor pads bottom/right
    raw = []
    for q, label in enumerate(labels):
        for i in torch.nonzero(scores[:, q] >= min_score).flatten().tolist():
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
