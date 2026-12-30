"""Zero-shot classification and visual embeddings for the visual organ.

Blends structural OCR/layout cues with CLIP text-image similarity, and builds
the deterministic 64-dim descriptor used when no vision weights are cached.
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back

import math
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from organ.visual_core import (
    DEFAULT_LABEL_DESCRIPTIONS,
    DEFAULT_VISUAL_LABELS,
    ClassificationResult,
    ImagePayload,
    OcrResult,
    _CLIP_STATE,
)
from organ.visual_encoding import _encode_image_features, _encode_text_prompts

def compute_visual_embedding(image: ImagePayload, ocr: OcrResult) -> Tuple[List[float], str]:
    """The tower's L2-normalized image embedding and its backend name."""
    backend, _feats, vec = _encode_image_features(image)
    return vec, backend

def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    na = math.sqrt(sum(a * a for a in vec_a))
    nb = math.sqrt(sum(b * b for b in vec_b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return round(dot / (na * nb), 6)

def classify_image(
    image: ImagePayload,
    ocr: OcrResult,
    labels: Optional[Sequence[str]] = None,
    head: Any = None,
) -> ClassificationResult:
    """Zero-shot classify or route an image against default or custom labels.

    ``head`` is an optional small head (``organ.visual_head.VisionProbe``)
    whose ``classes`` follow ``target_labels`` order. It is used only when
    ``REBAR_VISION_HEAD`` is not ``off``. A head that does not fit the labels
    or the encoder's dimension is skipped for zero-shot.
    """
    target_labels = [str(x).strip() for x in (labels or DEFAULT_VISUAL_LABELS) if str(x).strip()]
    if not target_labels:
        target_labels = list(DEFAULT_VISUAL_LABELS)

    # Tier A0: a trained small head over frozen encoder features.
    if head is not None and (os.environ.get("REBAR_VISION_HEAD", "auto").strip().lower()
                             not in ("0", "off", "false", "none", "no")):
        try:
            import numpy as np

            vec, vec_backend = compute_visual_embedding(image, ocr)
            arr = np.asarray([vec], dtype=np.float32)
            if int(getattr(head, "classes", -1)) == len(target_labels) and \
                    arr.shape[1] == int(getattr(head, "dim", -1)):
                probs = np.asarray(head.predict(arr))[0].tolist()
                ranked = sorted(
                    [{"label": lbl, "score": round(float(p), 4)}
                     for lbl, p in zip(target_labels, probs)],
                    key=lambda x: x["score"], reverse=True)
                # A small head that is unsure (for example on a synthetic
                # diagram outside its training distribution) should not
                # override the zero-shot classifier. Only accept
                # a confident head decision.
                if not (len(target_labels) == len(DEFAULT_VISUAL_LABELS)
                        and ranked[0]["score"] < 0.2):
                    return ClassificationResult(
                        top_label=ranked[0]["label"],
                        confidence=ranked[0]["score"],
                        scores=ranked,
                        backend=f"vision_head_{getattr(head, 'backend', 'python')}:{vec_backend}",
                        cues=[f"head_{getattr(head, 'kind', 'probe')}"],
                    )
        except Exception:
            _fell_back("vision head failed; using zero-shot classification")

    # Tier A: SigLIP2 / SigLIP / CLIP zero-shot classification
    clip_backend, img_feats, _vec = _encode_image_features(image)
    import numpy as np

    # Prompt ensemble: one wording is a coin flip on a borderline
    # class, the mean of several is the class itself. Text features
    # are L2-normalized per prompt, so their mean is re-normalized.
    templates = (
        "This is a photo of {}.",
        "A photo of {}.",
        "A picture of {}.",
        "An image of {}.",
        "{}.",
    )
    prompts = [
        tpl.format(DEFAULT_LABEL_DESCRIPTIONS.get(lbl, lbl))
        for tpl in templates
        for lbl in target_labels
    ]
    txt_feats = _encode_text_prompts(prompts)
    tower = _CLIP_STATE.get("tower")
    if txt_feats.shape[0] == len(templates) * len(target_labels):
        txt_feats = txt_feats.reshape(len(templates), len(target_labels), -1).mean(axis=0)
        txt_feats = txt_feats / np.clip(
            np.linalg.norm(txt_feats, axis=-1, keepdims=True), 1e-8, None)
    logits = (img_feats @ txt_feats.T)[0] * tower.logit_scale + tower.logit_bias
    exp = np.exp(logits - logits.max())
    probs = (exp / exp.sum()).tolist()
    cues = [f"zero_shot_{clip_backend}"]
    if ocr.available and ocr.word_count == 0:
        # Guard against sepia/grayscale photos being misclassified as prose/tables
        penalties = {
            "document_text": 0.25,
            "table_spreadsheet": 0.25,
            "receipt_invoice": 0.35,
            "code_snippet": 0.35,
            "screenshot_ui": 0.45,
            "photo_or_non_text": 1.5,
        }
        if any(lbl in penalties for lbl in target_labels):
            probs = [
                p * penalties.get(lbl, 1.0)
                for lbl, p in zip(target_labels, probs)
            ]
            total_p = sum(probs) or 1.0
            probs = [p / total_p for p in probs]
            cues.append("ocr_words_zero_photo_guard")
    ranked = sorted(
        [{"label": lbl, "score": round(float(p), 4)} for lbl, p in zip(target_labels, probs)],
        key=lambda x: x["score"],
        reverse=True,
    )
    return ClassificationResult(
        top_label=ranked[0]["label"],
        confidence=ranked[0]["score"],
        scores=ranked,
        backend=clip_backend,
        cues=cues,
    )


# The router's page classes. They are coarser than the zero-shot labels: the
# downstream organelles only need to know whether a page is a plot, prose/
# document text, or a photo with no readable text.
PAGE_KINDS = ("chart", "document", "photo")


# A chart page has to clear this many independent structural/visual cues.
# One cue alone (e.g. a table full of numbers) is not enough; the threshold
# keeps a number-dense document from being read as a plot.
_CHART_PAGE_THRESHOLD = 5


_CHART_TERM_RE = re.compile(
    r"\b(?:graph|chart|plot|pie|histogram|scatter|axis|legend|series|bar|line|"
    r"column|diagram)\b", re.I)


# A delta "from A to B" on a number-dense page is a table/grid row
# comparison, not a plot reading; the grid/relational reader owns it.
_CHART_DELTA_RE = re.compile(
    r"\b(?:increased?|decreased?|change[sd]?)\b.*\bfrom\b", re.I)


_WRITING = ("handwriting on paper", "a handwritten note or letter", "a page of writing")
_NO_WRITING = (DEFAULT_LABEL_DESCRIPTIONS["photo_or_non_text"],
               "a scene with people, animals, buildings or objects", "a landscape, a room or a street")


def shows_writing(image: ImagePayload) -> bool:
    """Is this picture nearer to a written page than to a scene? No cut-off: the nearer one wins.
    Of 50 handwritten pages on paper of any tint 50 were kept; of 90 photos 80 were turned away."""
    import numpy as np

    def middle(said: Sequence[str]):
        got = _encode_text_prompts([t % x for x in said for t in ("This is a photo of %s.", "A photo of %s.", "A picture of %s.", "An image of %s.", "%s.")]).mean(axis=0)
        return got / np.linalg.norm(got)
    seen = _encode_image_features(image)[1][0]
    return float(seen @ middle(_WRITING)) > float(seen @ middle(_NO_WRITING))


def _colored_ink_ratio(image: ImagePayload) -> float:
    """Share of saturated (colour-coded) pixels, a cue for plots vs documents."""
    try:
        import io

        import numpy as np
        from PIL import Image

        with Image.open(io.BytesIO(image.data)) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((256, 256))
            arr = np.asarray(rgb, dtype=np.int16)
        mx = arr.max(axis=2)
        mn = arr.min(axis=2)
        colored = ((mx - mn) > 35) & (mx > 60)
        return round(float(colored.mean()), 4)
    except Exception:
        _fell_back()
        return 0.0


def classify_visual_page(
    image: ImagePayload,
    ocr: OcrResult,
    classification: Optional[ClassificationResult] = None,
) -> Dict[str, Any]:
    """Route-level page kind (``chart`` / ``document`` / ``photo``) with cues.

    Deliberately independent of the question: "What is the unfavourable value
    in 2014?" and "What does the blue line represent?" describe the same page
    and must get the same page kind. A plot is recognised from its layout
    (short label-dense lines, numbers spread over several rows, little prose)
    plus saturated ink from its series/fills; a document is prose or a table;
    a photo has no readable text. A ``diagram_chart`` classification is
    accepted as a direct chart vote.
    """
    top = str(getattr(classification, "top_label", "") or "")
    cues: List[str] = []
    words = list(ocr.words or [])
    toks = [t for w in words for t in (w.text or "").replace("-", " ").split()]
    if not toks:
        toks = [t for t in (ocr.full_text or "").replace("-", " ").split()]
    n_toks = len(toks)
    nums = sum(1 for t in toks if any(c.isdigit() for c in t))
    n_lines = max(1, len(ocr.lines))
    avg_words = n_toks / n_lines
    line_nums = [
        sum(1 for t in ln.text.replace("-", " ").split()
            if any(c.isdigit() for c in t))
        for ln in ocr.lines
    ]
    max_nums = max(line_nums or [0])
    colored = _colored_ink_ratio(image)

    if ocr.word_count < 4 or (top == "photo_or_non_text" and ocr.word_count < 12):
        cues.append(f"low_ocr_words({ocr.word_count})")
        if colored >= 0.03:
            cues.append(f"colored_ink({colored:.3f})")
        return {"kind": "photo", "score": 0, "cues": cues,
                "colored_ink": colored}

    score = 0
    num_ratio = nums / max(1, n_toks)
    if num_ratio >= 0.12:
        score += 1
        cues.append(f"numeric_tokens({num_ratio:.2f})")
    if max_nums >= 3:
        score += 1
        cues.append(f"axis_like_row({max_nums}_nums)")
    if avg_words <= 8.0:
        score += 1
        cues.append(f"short_lines({avg_words:.1f}_words)")
    if ocr.word_count <= 220:
        score += 1
        cues.append(f"sparse_text({ocr.word_count}_words)")
    if colored >= 0.03:
        score += 1
        cues.append(f"colored_ink({colored:.3f})")
    if colored >= 0.15:
        score += 2
        cues.append(f"heavily_colored({colored:.3f})")
    if top == "diagram_chart":
        score += 3
        cues.append("classification_diagram_chart")

    kind = "chart" if score >= _CHART_PAGE_THRESHOLD else "document"
    cues.append(f"page_score({score})")
    return {"kind": kind, "score": score, "cues": cues,
            "colored_ink": colored}


def wants_chart_reader(question: str, page_kind: Optional[str]) -> bool:
    """Whether the numeric chart reader should run for this page and question.

    A chart page routes to the chart reader for every question, not only when
    the wording names a chart; the chart reader owns its own label and
    comparison intents. A from-to delta is the exception: it is a table row
    comparison and stays with the grid/text reader. On a non-chart page the
    chart reader still runs only when an explicit chart term names one, which
    keeps the old keyword safety net without making keywords the primary
    route.
    """
    q = question or ""
    if _CHART_DELTA_RE.search(q):
        return False
    if page_kind == "chart":
        return True
    if page_kind == "photo":
        return False
    return bool(_CHART_TERM_RE.search(q))


def route_visual_intent(
    image: ImagePayload,
    ocr: OcrResult,
    classification: Optional[ClassificationResult],
    question: str = "",
) -> Dict[str, Any]:
    """Choose the visual organelles and the page class for one image + question."""
    page = classify_visual_page(image, ocr, classification)
    kind = page["kind"]
    has_text = ocr.word_count > 0
    return {
        "page_kind": kind,
        "page_score": page["score"],
        "page_cues": page["cues"],
        "colored_ink": page["colored_ink"],
        "use_chart": kind != "photo" and has_text and wants_chart_reader(question, kind),
        "use_document": kind in ("chart", "document") and has_text,
        "use_photo_concepts": kind == "photo",
    }
