"""Grounded Visual Organ for Rebar (100% permissive open-source, verify-first).

Provides real local visual capabilities with zero fabrication:
  1. Pure-Python image header inspection (PNG, JPEG, GIF, WEBP, BMP) + fast
     color/luminance statistics via Pillow or ImageMagick (`magick`).
  2. Local OCR text & bounding-box extraction via Tesseract (`tesseract` TSV)
     with word-level confidence scores and line-level `EvidenceSpan`s.
  3. Visual embedding & zero-shot visual classification / routing:
     - Uses a locally cached CLIP/SigLIP model via `open_clip` or `transformers`
       if `REBAR_VISION_MODEL` (or a cached local snapshot) is available offline.
     - Falls back gracefully to a deterministic 64-dim visual+layout+OCR
       descriptor and hybrid structural + Rust Cactus CQ semantic router.
  4. Verify-first grounded Q&A over extracted OCR + image metadata (plus
     optional cross-referencing against the user's Rebar records), with honest
     abstention whenever a requested visual fact is not grounded.

The implementation is split into ``organ.visual_*`` modules (core state and
types, prompts, encoding, image input, OCR, concepts, classification, the
OCR reader and grounded answering). This module is the facade: it keeps the
chat/analysis entry points and re-exports every moved name for compatibility.
"""
from __future__ import annotations
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union
from organ.visual_core import (  # noqa: F401 - compatibility re-exports
    MAX_IMAGE_BYTES,
    OCR_TIMEOUT_S,
    SUPPORTED_FORMATS,
    DEFAULT_VISUAL_LABELS,
    DEFAULT_LABEL_DESCRIPTIONS,
    _DATA_URI_RE,
    _WORD_RE,
    _CURRENCY_RE,
    _AMOUNT_LINE_RE,
    _DATE_RE,
    _CODE_HINT_RE,
    _UI_HINT_RE,
    _DIAGRAM_HINT_RE,
    _RECEIPT_HINT_RE,
    _STOPWORDS,
    _REPO_ROOT,
    _LOCAL_VISION_CACHE_DIR,
    _CONCEPT_BANK_PATH,
    _STATUS_LOCK,
    _CACHED_STATUS,
    _CLIP_LOCK,
    _CLIP_STATE,
    PixelStats,
    ImagePayload,
    OcrLine,
    OcrResult,
    ClassificationResult,
    VisualAnswer,
    _has_pil,
    _magick_bin,
    _tesseract_bin,
    _has_vision_runtime,
    _is_valid_vision_dir,
    _probe_local_clip_model,
    _detect_vision_backend,
    visual_organ_status,
)
from organ.visual_prompts import (  # noqa: F401 - compatibility re-exports
    _CONCEPT_BANK,
)
from organ.visual_encoding import (  # noqa: F401 - compatibility re-exports
    _read_preproc_config,
    _load_local_clip,
    _image_to_pixel_values,
    _crop_regions_to_pixel_batch,
    _extract_pooler,
    _encode_image_features,
    _encode_text_prompts,
)
from organ.visual_image import (  # noqa: F401 - compatibility re-exports
    _parse_image_header,
    _compute_pixel_stats,
    load_image_input,
)
from organ.visual_concepts import (  # noqa: F401 - compatibility re-exports
    _concept_bank_hash,
    _load_or_build_concept_bank,
    _join_concept_phrases,
    lookup_visual_concepts,
    describe_spatial_regions,
    describe_visual_concepts,
)
from organ.visual_classify import (  # noqa: F401 - compatibility re-exports
    compute_visual_embedding,
    cosine_similarity,
    _structural_category_scores,
    classify_image,
)
from organ.visual_ocr import (  # noqa: F401 - compatibility re-exports
    _PRICE_CONTEXT_EXCLUDE_RE,
    _contextual_ocr_correct,
    _prepare_ocr_image,
    extract_ocr,
)
from organ.visual_reader import (  # noqa: F401 - compatibility re-exports
    _content_tokens,
    _group_ocr_rows,
    _ocr_spans,
    _ANSWER_UNIT_WORDS,
    _STREET_WORD_RE,
    _NAME_SUFFIX_RE,
    _trim_span,
    _strip_label,
    _cap_phrase,
    _answer_type,
    _ocr_evidence_units,
    _rank_ocr_units,
    _typed_spans,
    _answer_from_ocr_units,
    _cross_reference_records,
)
from organ.visual_answer import (  # noqa: F401 - compatibility re-exports
    _format_image_header,
    _answer_metadata_question,
    _answer_classification_question,
    _answer_transcription,
    _answer_general_description,
    _answer_spatial_query,
    _answer_specific_question,
    answer_visual_question,
)


def analyze_image(
    source: Union[str, bytes, Dict[str, Any]],
    question: str = "",
    labels: Optional[Sequence[str]] = None,
    lang: str = "eng",
    include_embedding: bool = False,
    ctl: Any = None,
    cq_backend: Any = None,
    user: str = "default",
    head: Any = None,
) -> Dict[str, Any]:
    """Full grounded visual organ analysis pipeline for one image.

    ``head`` is an optional trained small head (see ``organ.visual_head``)
    that replaces the zero-shot classifier when ``REBAR_VISION_HEAD`` is on
    and its class order matches ``labels``.
    """
    t0 = time.perf_counter()
    image = load_image_input(source)
    ocr = extract_ocr(image, lang=lang, user=user)
    if head is None:
        head = _default_vision_head(labels)
    classification = classify_image(image, ocr, labels=labels,
                                    cq_backend=cq_backend, head=head)
    embedding_vec: Optional[List[float]] = None
    embedding_backend = "structural_64d"
    if include_embedding:
        embedding_vec, embedding_backend = compute_visual_embedding(image, ocr)
    qa = answer_visual_question(
        image,
        ocr,
        classification,
        question=question,
        ctl=ctl,
        cq_backend=cq_backend,
    )
    image_organ_row = _image_organ_candidate(image, question)
    vqa_head_row = None
    if qa.abstained:
        try:
            from organ.visual_vqa_head import predict_vqa

            vqa_head_row = predict_vqa(image, question)
        except Exception:
            vqa_head_row = None
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    out: Dict[str, Any] = {
        "ok": True,
        "image": image.to_metadata_dict(),
        "ocr": ocr.to_dict(),
        "classification": classification.to_dict(),
        "answered": qa.answered,
        "abstained": qa.abstained,
        "reason": qa.reason,
        "answer": qa.answer,
        "markdown": qa.markdown,
        "citations": qa.citations,
        "matched_records": qa.matched_records,
        "image_organ": image_organ_row,
        "vqa_head": vqa_head_row,
        "latency_ms": total_ms,
        "engine": classification.backend,
    }
    if include_embedding and embedding_vec is not None:
        out["embedding"] = {
            "dim": len(embedding_vec),
            "backend": embedding_backend,
            "vector": embedding_vec,
        }
    if qa.visual_concepts is not None:
        out["visual_concepts"] = qa.visual_concepts
    return out

def _default_vision_head(labels: Optional[Sequence[str]]) -> Any:
    """Auto-load a shipped probe whose saved labels match the requested ones.

    Every ``*.npz`` probe under ``models/vision_head`` is a candidate; the
    default-label probe is tried first, then the rest in name order. A probe
    is only used when its saved label order matches the requested labels
    exactly (``load_probe``); otherwise classification falls back to the
    frozen encoder's zero-shot decision. ``REBAR_VISION_HEAD=off`` disables
    this path, and ``REBAR_VISION_HEAD_PATH`` pins one explicit file.
    """
    if (os.environ.get("REBAR_VISION_HEAD", "auto").strip().lower()
            in ("0", "off", "false", "none", "no")):
        return None
    target = [str(x).strip() for x in (labels or DEFAULT_VISUAL_LABELS)
              if str(x).strip()]
    if not target:
        target = list(DEFAULT_VISUAL_LABELS)
    override = os.environ.get("REBAR_VISION_HEAD_PATH", "").strip()
    if override:
        candidates = [override]
    else:
        root = Path(_REPO_ROOT) / "models" / "vision_head"
        default = root / "classifier_head.npz"
        candidates = [str(default)] if default.is_file() else []
        if root.is_dir():
            candidates.extend(str(p) for p in sorted(root.glob("*.npz"))
                              if str(p) != str(default))
    try:
        from organ.visual_head import load_probe
    except Exception:
        return None
    for path in candidates:
        if not os.path.isfile(path):
            continue
        try:
            head = load_probe(path, target)
        except Exception:
            head = None
        if head is not None:
            return head
    return None

def _image_organ_candidate(image: ImagePayload, text: str) -> Optional[Dict[str, Any]]:
    """Run the default-on image organ and return its canonical-command row.

    The candidate is reported separately from the grounded visual answer: the
    measured action-EM is low, so it is a confirmation chip/abstention, never
    an override of an OCR-grounded answer. With ``REBAR_IMAGE_ORGAN=0`` the row
    is ``disabled``; a missing encoder is ``abstain/backend_unavailable``.
    """
    try:
        from organ import image_organ
    except Exception:
        return None
    suffix = ".jpg" if image.fmt == "jpeg" else f".{image.fmt}"
    fd, path = tempfile.mkstemp(prefix="rebar_image_organ_", suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(image.data)
        return image_organ.describe(path, text or "")
    except Exception as exc:
        return {"status": "error", "reason": "image_organ_failed:%s" % str(exc)[:120],
                "command": None, "template": None}
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def _extract_receipt_total(res: Dict[str, Any]) -> Optional[str]:
    """Extract a clean numeric total string from a visual analysis result if grounded."""
    reason = str(res.get("reason") or "")
    answer = str(res.get("answer") or "")
    if reason == "ocr_numeric_grounded":
        m = re.search(r":\s*(\d+(?:\.\d{1,2})?)\b", answer)
        if m:
            return m.group(1)
    ocr_dict = res.get("ocr") or {}
    lines = ocr_dict.get("lines") or []
    # Prefer an explicit total/grand total/amount due line
    for ln in reversed(lines):
        txt = str(ln.get("text") or "")
        if re.search(r"\b(?:grand\s+total|total|amount\s+due|balance\s+due)\b", txt, re.I):
            m = _AMOUNT_LINE_RE.search(txt)
            if m:
                val = (m.group(1) or m.group(2) or "").replace(",", "")
                if val:
                    return val
    # Fallback: sum currency amounts on receipt_invoice if multiple exist
    top_label = str((res.get("classification") or {}).get("top_label") or "")
    if top_label == "receipt_invoice":
        vals: List[float] = []
        for ln in lines:
            txt = str(ln.get("text") or "")
            m = _AMOUNT_LINE_RE.search(txt)
            if m:
                raw = (m.group(1) or m.group(2) or "").replace(",", "")
                try:
                    vals.append(float(raw))
                except ValueError:
                    pass
        if vals:
            return f"{sum(vals):.2f}"
    return None

def _build_visual_action_chips(results: Sequence[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Build structured drop-to-action UI chips for visual chat turns."""
    if not results:
        return []
    primary = results[0]
    top_label = str((primary.get("classification") or {}).get("top_label") or "")
    ocr_dict = primary.get("ocr") or {}
    word_count = int(ocr_dict.get("word_count") or 0)
    total_str = _extract_receipt_total(primary)

    chips: List[Dict[str, str]] = []
    if top_label == "receipt_invoice" or total_str is not None:
        if total_str is not None:
            chips.append({
                "label": "Add to Expenses",
                "send": f"add expense {total_str} from receipt",
                "kind": "next",
            })
        else:
            chips.append({
                "label": "Add to Expenses",
                "send": "add expense from receipt",
                "kind": "next",
            })
        chips.append({
            "label": "Save to Archive",
            "send": "save this receipt to my archive",
            "kind": "next",
        })
    elif top_label in ("document_text", "code_snippet", "screenshot_ui", "table_spreadsheet", "diagram_chart") and word_count > 0:
        chips.append({
            "label": "Save to Archive",
            "send": "save this document to my archive",
            "kind": "next",
        })
        chips.append({
            "label": "Summarize text",
            "send": "summarize the extracted text from this image",
            "kind": "next",
        })
    return chips

def handle_visual_chat_turn(
    images: Sequence[Union[str, Dict[str, Any]]],
    text: str,
    ctl: Any = None,
    cq_backend: Any = None,
    on_event: Any = None,
) -> Dict[str, Any]:
    """Route a multimodal `/v1/chat/completions` turn through the visual organ.

    Returns a standard Rebar `handle()` dict (`status`, `tool`, `markdown`,
    `ask`, `vision`, `reason`) ready for `render(r)`.
    """
    t0 = time.perf_counter()
    if cq_backend is None:
        try:
            from organ.cq_core_backend import get_cq_backend
            cq_backend = get_cq_backend()
        except Exception:
            cq_backend = None

    if on_event is not None:
        try:
            on_event({
                "step": "visual_organ",
                "verdict": f"analyzing {len(images)} attached image(s)",
            })
        except Exception:
            pass

    results: List[Dict[str, Any]] = []
    errors: List[str] = []
    for idx, img_src in enumerate(images[:4], 1):
        try:
            res = analyze_image(
                img_src,
                question=text,
                ctl=ctl,
                cq_backend=cq_backend,
            )
            results.append(res)
        except Exception as exc:
            errors.append(f"Image {idx}: {exc}")

    if not results:
        msg = "I could not read the attached image(s): " + "; ".join(errors or ["invalid image"])
        return {
            "status": "abstain",
            "tool": "vision",
            "reason": "invalid_image",
            "ask": text,
            "reply": msg,
            "markdown": msg,
            "vision": {"errors": errors, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)},
        }

    any_answered = any(r["answered"] for r in results)
    sections = []
    for idx, r in enumerate(results, 1):
        prefix = f"### Image {idx}\n" if len(results) > 1 else ""
        sections.append(prefix + r["markdown"])
    if errors:
        sections.append("**Unreadable attachments:** " + "; ".join(errors))
    combined_md = "\n\n---\n\n".join(sections)

    if on_event is not None:
        try:
            top = results[0]
            on_event({
                "step": "visual_organ",
                "verdict": (
                    f"{top['classification']['top_label']} · "
                    f"{top['ocr']['word_count']} OCR words · "
                    f"{'grounded' if any_answered else 'abstained'}"
                ),
            })
        except Exception:
            pass

    ui_chips = _build_visual_action_chips(results)
    out: Dict[str, Any] = {
        "status": "done" if any_answered else "abstain",
        "tool": "vision",
        "reason": results[0]["reason"],
        "ask": text,
        "reply": results[0]["answer"] if len(results) == 1 else combined_md,
        "markdown": combined_md,
        "vision": {
            "count": len(results),
            "results": results,
            "errors": errors,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        },
    }
    if ui_chips:
        out["ui"] = ui_chips
    return out
