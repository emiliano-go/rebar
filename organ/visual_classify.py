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
    SUPPORTED_FORMATS,
    ClassificationResult,
    ImagePayload,
    OcrResult,
    _CLIP_STATE,
    _CODE_HINT_RE,
    _CURRENCY_RE,
    _DATE_RE,
    _DIAGRAM_HINT_RE,
    _RECEIPT_HINT_RE,
    _UI_HINT_RE,
    _WORD_RE,
)
from organ.visual_encoding import _encode_image_features, _encode_text_prompts

def compute_visual_embedding(image: ImagePayload, ocr: OcrResult) -> Tuple[List[float], str]:
    """Compute an L2-normalized image embedding (local SigLIP2/SigLIP/CLIP if cached, else 64-d structural)."""
    try:
        backend, _feats, vec = _encode_image_features(image)
        if backend is not None and vec is not None:
            return vec, backend
    except Exception:
        pass

    # Deterministic 64-dim visual + spatial layout + OCR descriptor
    vec = [0.0] * 64
    w = max(1, image.width)
    h = max(1, image.height)
    vec[0] = min(3.0, image.aspect_ratio) / 3.0
    vec[1] = min(1.0, math.log2(max(2, w)) / 13.0)
    vec[2] = min(1.0, math.log2(max(2, h)) / 13.0)
    vec[3] = 1.0 if image.orientation == "landscape" else 0.0
    vec[4] = 1.0 if image.orientation == "portrait" else 0.0
    vec[5] = 1.0 if image.orientation == "square" else 0.0

    if image.pixel_stats is not None:
        vec[6], vec[7], vec[8] = image.pixel_stats.mean_rgb
        vec[9] = image.pixel_stats.luminance
        vec[10] = image.pixel_stats.contrast_std
        vec[11] = 1.0 if image.pixel_stats.theme == "light" else 0.0
        vec[12] = 1.0 if image.pixel_stats.theme == "dark" else 0.0
        vec[13] = 1.0 if image.pixel_stats.theme == "midtone" else 0.0

    # OCR density & confidence
    vec[14] = min(1.0, ocr.word_count / 200.0)
    vec[15] = min(1.0, len(ocr.lines) / 50.0)
    vec[16] = max(0.0, min(1.0, ocr.mean_confidence / 100.0))

    # 4x4 spatial text occupancy grid (dims 17..32)
    for ln in ocr.lines:
        lx, ly, lw, lh = ln.bbox
        cx = (lx + lw * 0.5) / w
        cy = (ly + lh * 0.5) / h
        gx = min(3, max(0, int(cx * 4)))
        gy = min(3, max(0, int(cy * 4)))
        vec[17 + gy * 4 + gx] += 1.0
    grid_max = max(vec[17:33]) if any(vec[17:33]) else 1.0
    for idx in range(17, 33):
        vec[idx] /= grid_max

    # Textual / structural cue densities (dims 33..47)
    txt = ocr.full_text
    n_chars = max(1, len(txt))
    vec[33] = sum(1 for c in txt if c.isdigit()) / n_chars
    vec[34] = sum(1 for c in txt if c in "{}[]();:=<>_") / n_chars
    vec[35] = sum(1 for c in txt if c.isupper()) / n_chars
    vec[36] = min(1.0, len(_CURRENCY_RE.findall(txt)) / 8.0)
    vec[37] = min(1.0, len(_DATE_RE.findall(txt)) / 8.0)
    vec[38] = min(1.0, len(_CODE_HINT_RE.findall(txt)) / 8.0)
    vec[39] = min(1.0, len(_UI_HINT_RE.findall(txt)) / 6.0)
    vec[40] = min(1.0, len(_DIAGRAM_HINT_RE.findall(txt)) / 6.0)
    vec[41] = min(1.0, len(_RECEIPT_HINT_RE.findall(txt)) / 6.0)

    # Line length distribution & tabular alignment (dims 42..47)
    if ocr.lines:
        avg_words = ocr.word_count / len(ocr.lines)
        vec[42] = min(1.0, avg_words / 15.0)
        left_buckets = len({ln.bbox[0] // max(1, w // 12) for ln in ocr.lines})
        vec[43] = min(1.0, left_buckets / 6.0)
        wide_lines = sum(1 for ln in ocr.lines if ln.word_count >= 8) / len(ocr.lines)
        vec[44] = wide_lines
        short_lines = sum(1 for ln in ocr.lines if ln.word_count <= 3) / len(ocr.lines)
        vec[45] = short_lines

    # Format one-hot (dims 48..52)
    if image.fmt in SUPPORTED_FORMATS:
        vec[48 + SUPPORTED_FORMATS.index(image.fmt)] = 1.0

    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [round(v / norm, 6) for v in vec], "structural_64d"

def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    na = math.sqrt(sum(a * a for a in vec_a))
    nb = math.sqrt(sum(b * b for b in vec_b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return round(dot / (na * nb), 6)

def _structural_category_scores(
    image: ImagePayload,
    ocr: OcrResult,
) -> Tuple[Dict[str, float], List[str]]:
    """Score default visual categories strictly from verified image + OCR cues."""
    txt = ocr.full_text
    cues: List[str] = []
    scores: Dict[str, float] = {lbl: 0.05 for lbl in DEFAULT_VISUAL_LABELS}

    wc = ocr.word_count
    n_lines = len(ocr.lines)

    if wc < 4:
        scores["photo_or_non_text"] += 0.85
        cues.append(f"low_ocr_words({wc})")
        return scores, cues

    currency_hits = len(_CURRENCY_RE.findall(txt))
    date_hits = len(_DATE_RE.findall(txt))
    code_hits = len(_CODE_HINT_RE.findall(txt))
    ui_hits = len(_UI_HINT_RE.findall(txt))
    diag_hits = len(_DIAGRAM_HINT_RE.findall(txt))
    receipt_hits = len(_RECEIPT_HINT_RE.findall(txt))

    # UI screenshot cues
    if ui_hits >= 1:
        scores["screenshot_ui"] += min(0.65, 0.20 * ui_hits)
        cues.append(f"ui_chrome_terms({ui_hits})")
    if image.orientation == "landscape" and image.width >= 1000 and n_lines >= 8:
        scores["screenshot_ui"] += 0.20
        cues.append(f"desktop_aspect({image.width}x{image.height})")
    # Sidebar-like left column + main pane
    if ocr.lines:
        left_col = sum(1 for ln in ocr.lines if ln.bbox[0] < image.width * 0.25)
        right_col = sum(1 for ln in ocr.lines if ln.bbox[0] >= image.width * 0.25)
        if left_col >= 4 and right_col >= 4:
            scores["screenshot_ui"] += 0.18
            cues.append("two_pane_layout")

    # Receipt / invoice / expense ledger cues
    if currency_hits >= 2:
        scores["receipt_invoice"] += min(0.55, 0.12 * currency_hits)
        scores["table_spreadsheet"] += min(0.35, 0.07 * currency_hits)
        cues.append(f"currency_amounts({currency_hits})")
    if receipt_hits >= 2:
        scores["receipt_invoice"] += min(0.45, 0.12 * receipt_hits)
        cues.append(f"financial_terms({receipt_hits})")
    if date_hits >= 2 and currency_hits >= 2:
        scores["receipt_invoice"] += 0.18
        scores["table_spreadsheet"] += 0.22
        cues.append(f"dated_rows({date_hits})")

    # Code snippet cues
    if code_hits >= 2:
        scores["code_snippet"] += min(0.75, 0.18 * code_hits)
        cues.append(f"code_tokens({code_hits})")
    punct_ratio = sum(1 for c in txt if c in "{}[]();:=<>_") / max(1, len(txt))
    if punct_ratio >= 0.045:
        scores["code_snippet"] += 0.22
        cues.append(f"code_punct_ratio({punct_ratio:.3f})")

    # Diagram / chart cues
    if diag_hits >= 2:
        scores["diagram_chart"] += min(0.65, 0.16 * diag_hits)
        cues.append(f"diagram_terms({diag_hits})")

    # Document text cues
    if n_lines >= 3:
        avg_w = wc / n_lines
        if avg_w >= 7.0 and code_hits < 2 and currency_hits < 2:
            scores["document_text"] += 0.48
            cues.append(f"prose_line_avg({avg_w:.1f}_words)")
        elif wc >= 15:
            scores["document_text"] += 0.18

    # Table / spreadsheet cues
    if n_lines >= 4:
        numeric_lines = sum(1 for ln in ocr.lines if re.search(r"\d+(?:[.,]\d+)?", ln.text))
        if numeric_lines >= 3 and (numeric_lines / n_lines) >= 0.35:
            scores["table_spreadsheet"] += 0.30
            cues.append(f"numeric_rows({numeric_lines}/{n_lines})")

    return scores, cues

def classify_image(
    image: ImagePayload,
    ocr: OcrResult,
    labels: Optional[Sequence[str]] = None,
    cq_backend: Any = None,
    head: Any = None,
) -> ClassificationResult:
    """Zero-shot classify or route an image against default or custom labels.

    ``head`` is an optional small head (``organ.visual_head.VisionProbe``)
    whose ``classes`` follow ``target_labels`` order. It is used only when
    ``REBAR_VISION_HEAD`` is not ``off``; without an encoder it runs on the
    structural 64-d descriptor, so the caller decides whether the dimension
    matches. A head that does not fit falls through to zero-shot.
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
                # override the zero-shot/structural classifier. Only accept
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

    # Tier A: Local SigLIP2 / SigLIP / CLIP zero-shot classification if weights are cached
    try:
        clip_backend, img_feats, _vec = _encode_image_features(image)
        if clip_backend is not None and img_feats is not None:
            import torch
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
            model = _CLIP_STATE.get("model")
            if txt_feats is not None and model is not None:
                if not hasattr(img_feats, "t"):
                    img_feats = torch.from_numpy(np.asarray(img_feats, dtype=np.float32))
                if txt_feats.shape[0] == len(templates) * len(target_labels):
                    txt_feats = txt_feats.view(len(templates), len(target_labels), -1).mean(dim=0)
                    txt_feats = txt_feats / txt_feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                with torch.no_grad():
                    scale = model.logit_scale.exp() if hasattr(model, "logit_scale") else 1.0
                    logits = (img_feats @ txt_feats.t()) * scale
                    if getattr(model, "logit_bias", None) is not None:
                        logits = logits + model.logit_bias
                    probs = logits.softmax(dim=-1)[0].detach().cpu().tolist()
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
    except Exception:
        pass

    # Tier B: Grounded structural + OCR + optional CQ core semantic routing
    struct_scores, cues = _structural_category_scores(image, ocr)
    using_default = all(lbl in DEFAULT_LABEL_DESCRIPTIONS for lbl in target_labels)

    if using_default:
        raw = [struct_scores.get(lbl, 0.05) for lbl in target_labels]
        total = sum(raw) or 1.0
        ranked = sorted(
            [{"label": lbl, "score": round(val / total, 4)} for lbl, val in zip(target_labels, raw)],
            key=lambda x: x["score"],
            reverse=True,
        )
        return ClassificationResult(
            top_label=ranked[0]["label"],
            confidence=ranked[0]["score"],
            scores=ranked,
            backend="tesseract+structural" if ocr.available else "structural",
            cues=cues,
        )

    # Custom caller-supplied labels: score against grounded visual + OCR summary
    summary = (
        f"{image.fmt} {image.width}x{image.height} {image.orientation} "
        f"{(image.pixel_stats.theme if image.pixel_stats else '')} "
        f"{ocr.full_text[:600]}"
    ).strip()

    backend_used = "tesseract+structural" if ocr.available else "structural"
    raw_scores: List[float] = []
    if cq_backend is not None and hasattr(cq_backend, "route_tool"):
        try:
            _best, cq_scores = cq_backend.route_tool(summary, target_labels)
            raw_scores = [max(0.0, float(s)) for s in cq_scores]
            backend_used = "tesseract+structural+cq"
        except Exception:
            raw_scores = []

    if not raw_scores:
        q_toks = {m.group(0).lower() for m in _WORD_RE.finditer(summary) if len(m.group(0)) > 1}
        for lbl in target_labels:
            l_toks = {m.group(0).lower() for m in _WORD_RE.finditer(lbl) if len(m.group(0)) > 1}
            if not q_toks or not l_toks:
                raw_scores.append(0.0)
            else:
                inter = len(q_toks & l_toks)
                raw_scores.append(inter / math.sqrt(len(q_toks) * len(l_toks)))

    # Softmax / normalize cleanly
    total = sum(raw_scores)
    if total > 0:
        norm_scores = [s / total for s in raw_scores]
    else:
        norm_scores = [1.0 / len(target_labels)] * len(target_labels)
    ranked = sorted(
        [{"label": lbl, "score": round(float(sc), 4)} for lbl, sc in zip(target_labels, norm_scores)],
        key=lambda x: x["score"],
        reverse=True,
    )
    return ClassificationResult(
        top_label=ranked[0]["label"],
        confidence=ranked[0]["score"],
        scores=ranked,
        backend=backend_used,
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
