"""OCR/HTR Quality Organ.

Multi-pass / multi-region OCR orchestration around ``organ.visual_ocr``.

The organ drives ``visual_ocr.extract_ocr`` over the full page and over
named region crops (header/footer/date/amount), collects optional alternate
PSM passes, fuses the per-pass candidates by confidence and agreement, hooks
the HTR head, and emits a structured quality report. The fusion and report
logic is pure and deterministic; only the actual Tesseract/HTR runs depend
on an installed engine, so unit tests exercise selection and fusion with
synthetic OCR results and never touch Tesseract.
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from organ.visual_core import ImagePayload, OcrLine, OcrResult


# ---------------------------------------------------------------------------
# Candidate structures
# ---------------------------------------------------------------------------


@dataclass
class RegionCandidate:
    """One OCR candidate produced for a named region or a PSM pass."""

    region: str
    text: str
    confidence: float
    source: str = "ocr"
    words: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "region": self.region,
            "text": self.text,
            "confidence": round(self.confidence, 2),
            "source": self.source,
            "words": self.words,
        }


# ---------------------------------------------------------------------------
# Region crops
# ---------------------------------------------------------------------------


DEFAULT_REGIONS = ("header", "footer", "date", "amount")


def _region_bbox(region: str, image: ImagePayload) -> Optional[Tuple[int, int, int, int]]:
    """A (left, top, width, height) crop for a named region, or None.

    The default layout is a coarse document heuristic: header is the top 18%,
    footer the bottom 12%, date the top-right quarter, amount the bottom-right
    quarter. Deterministic; callers can override with a custom crop map.
    """
    w, h = image.width, image.height
    if region == "header":
        return (0, 0, w, max(1, int(h * 0.18)))
    if region == "footer":
        return (0, max(1, int(h * 0.88)), w, max(1, int(h * 0.12)))
    if region == "date":
        return (int(w * 0.55), 0, max(1, int(w * 0.45)), max(1, int(h * 0.25)))
    if region == "amount":
        return (int(w * 0.5), int(h * 0.6), max(1, int(w * 0.5)),
                max(1, int(h * 0.4)))
    return None


def _crop_payload(image: ImagePayload, bbox: Tuple[int, int, int, int],
                  label: str) -> Optional[ImagePayload]:
    """Crop ``image`` to ``bbox`` via Pillow when available; else None.

    The crop inherits the parent's digest is not recomputed (the bytes are the
    source bytes only when the crop is a no-op). This is a convenience for
    callers that run real OCR on crops; the fusion path never requires it.
    """
    try:
        from organ.visual_core import _has_pil  # noqa: F401
        if not _has_pil():
            return None
        from PIL import Image as PILImage
        import io
        left, top, w, h = bbox
        bio = io.BytesIO(image.data)
        with PILImage.open(bio) as im:
            im = im.convert("RGB")
            box = (left, top, min(left + w, im.width), min(top + h, im.height))
            cropped = im.crop(box)
            out = io.BytesIO()
            cropped.save(out, format="PNG")
            return ImagePayload(
                data=out.getvalue(), fmt="png",
                width=box[2] - box[0], height=box[3] - box[1],
                byte_size=len(out.getvalue()), sha256="",
                source_kind="bytes", source_label=f"{image.source_label}:{label}",
                file_path=None, pixel_stats=image.pixel_stats)
    except Exception:
        _fell_back()
        return None


# ---------------------------------------------------------------------------
# Candidate extraction
# ---------------------------------------------------------------------------


def extract_region_candidates(
    image: ImagePayload,
    result: OcrResult,
    regions: Sequence[str] = DEFAULT_REGIONS,
    crop_map: Optional[Dict[str, Tuple[int, int, int, int]]] = None,
) -> List[RegionCandidate]:
    """Split an :class:`OcrResult`'s lines into per-region candidates.

    Lines are assigned to the region whose crop bbox contains the line's box
    centre. The full-page text is always kept as an additional ``page``
    candidate. Pure: no engine, no image decoding.
    """
    boxes = {}
    for region in regions:
        bbox = (crop_map or {}).get(region) or _region_bbox(region, image)
        if bbox is not None:
            boxes[region] = bbox
    by_region: Dict[str, List[OcrLine]] = {r: [] for r in boxes}
    for ln in result.lines:
        lx, ly, lw, lh = ln.bbox
        cx, cy = lx + lw / 2.0, ly + lh / 2.0
        # A line may sit inside several coarse crops (header and date overlap).
        # Assign it to the smallest containing crop: the most specific region.
        hits = []
        for region, (left, top, bw, bh) in boxes.items():
            if left <= cx <= left + bw and top <= cy <= top + bh:
                hits.append((bw * bh, region))
        if hits:
            hits.sort(key=lambda x: x[0])
            by_region[hits[0][1]].append(ln)
    out: List[RegionCandidate] = []
    for region in regions:
        lines = by_region.get(region, [])
        if not lines:
            continue
        text = " ".join(ln.text for ln in lines)
        conf = sum(ln.confidence for ln in lines) / len(lines)
        words = sum(ln.word_count for ln in lines)
        out.append(RegionCandidate(region, text, conf, words=words,
                                   extra={"line_indexes": [ln.line_index for ln in lines]}))
    # The full page is always a candidate.
    if result.full_text.strip():
        out.append(RegionCandidate("page", result.full_text, result.mean_confidence,
                                   words=result.word_count))
    return out


def select_region_candidate(
    candidates: Sequence[RegionCandidate],
    region: Optional[str] = None,
    prefer: Sequence[str] = ("date", "amount", "header", "footer", "page"),
) -> Optional[RegionCandidate]:
    """Pick the best candidate for a region (or the best region overall).

    ``region`` pins one named region; otherwise candidates are ranked by the
    ``prefer`` priority and, within a region, by confidence. Returns None when
    no candidate matches.
    """
    pool = list(candidates)
    if region is not None:
        pool = [c for c in pool if c.region == region]
    if not pool:
        return None
    rank = {r: i for i, r in enumerate(prefer)}
    pool.sort(key=lambda c: (rank.get(c.region, len(rank)), -c.confidence))
    return pool[0]


# ---------------------------------------------------------------------------
# Confidence-aware fusion
# ---------------------------------------------------------------------------


def _norm_text(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).split())


def merge_ocr_candidates(
    candidates: Sequence[RegionCandidate],
    min_confidence: float = 45.0,
    agreement_bonus: float = 8.0,
    prefer_higher: bool = True,
) -> RegionCandidate:
    """Fuse overlapping candidates into one confidence-aware winner.

    Candidates that normalize to the same text vote for one another: a reading
    repeated by several passes/regions outranks a lone higher-confidence one
    (``agreement_bonus`` per extra vote). The winner's confidence is the max
    source confidence plus the agreement bonus, capped at 100.

    Pure: no engine. Returns an empty candidate (empty text, 0.0 confidence)
    when the input is empty or every candidate falls below ``min_confidence``.
    """
    pool = [c for c in candidates if c.confidence >= min_confidence and _norm_text(c.text)]
    if not pool:
        return RegionCandidate("page", "", 0.0)
    votes: Dict[str, List[RegionCandidate]] = {}
    for c in pool:
        votes.setdefault(_norm_text(c.text), []).append(c)
    scored = []
    for norm, group in votes.items():
        best = max(group, key=lambda c: c.confidence)
        conf = best.confidence + agreement_bonus * (len(group) - 1)
        if not prefer_higher:
            conf = sum(c.confidence for c in group) / len(group) + \
                agreement_bonus * (len(group) - 1)
        scored.append((conf, best, len(group), norm))
    scored.sort(key=lambda x: (-x[0], -x[2]))
    conf, best, votes_n, norm = scored[0]
    winner = RegionCandidate(
        region=best.region, text=best.text,
        confidence=min(conf, 100.0), source="fusion",
        words=best.words,
        extra={"votes": votes_n, "norm": norm, "source": best.source})
    return winner


# ---------------------------------------------------------------------------
# HTR hook
# ---------------------------------------------------------------------------


def apply_htr_hook(
    image: ImagePayload,
    result: OcrResult,
    lang: str = "eng",
    enabled: bool = True,
) -> OcrResult:
    """Run the HTR head over ``result`` (delegating to ``visual_ocr``'s path).

    ``enabled=False`` returns ``result`` untouched. When the head is enabled
    this calls ``organ.visual_ocr._maybe_htr`` (the same auto/line-mode logic
    ``extract_ocr`` uses) and lets it decide; any import or runtime failure
    returns the base result rather than raising.
    """
    if not enabled:
        return result
    try:
        from organ.visual_ocr import _maybe_htr
        return _maybe_htr(image, result, lang)
    except Exception:
        _fell_back()
        return result


# ---------------------------------------------------------------------------
# Quality report
# ---------------------------------------------------------------------------


def ocr_quality_report(
    result: OcrResult,
    candidates: Optional[Sequence[RegionCandidate]] = None,
    question: Optional[str] = None,
) -> Dict[str, Any]:
    """A structured quality report over an OCR result and its candidates.

    Deterministic summary of availability, confidence, low-confidence lines,
    region coverage and (when ``question`` names a region) a best-candidate
    answer. No engine is invoked.
    """
    lines = result.lines or []
    n_lines = len(lines)
    n_words = result.word_count or sum(ln.word_count for ln in lines)
    mean_conf = result.mean_confidence or (
        sum(ln.confidence for ln in lines) / n_lines if n_lines else 0.0)
    low_lines = [ln for ln in lines if ln.confidence < 50.0]
    report: Dict[str, Any] = {
        "available": result.available,
        "backend": result.backend,
        "lang": result.lang,
        "line_count": n_lines,
        "word_count": n_words,
        "mean_confidence": round(mean_conf, 2),
        "low_confidence_lines": len(low_lines),
        "low_confidence_warning": bool(
            result.low_confidence_warning or len(low_lines) > 0),
        "error": result.error,
        "latency_ms": round(result.latency_ms, 2),
    }
    if candidates:
        report["regions"] = [c.to_dict() for c in candidates]
        report["region_coverage"] = sorted({c.region for c in candidates})
        best = select_region_candidate(candidates)
        if best is not None:
            report["best_candidate"] = best.to_dict()
        if question:
            m = re.search(r"\b(header|footer|date|amount)\b", question, re.I)
            if m:
                sel = select_region_candidate(candidates, region=m.group(1).lower())
                if sel is not None:
                    report["answer"] = {"region": sel.region, "text": sel.text,
                                        "confidence": round(sel.confidence, 2)}
    return report


# ---------------------------------------------------------------------------
# Top-level orchestration
# ---------------------------------------------------------------------------


def extract_quality_ocr(
    image: ImagePayload,
    question: Optional[str] = None,
    regions: Optional[Sequence[str]] = None,
    run_regions: bool = False,
    htr: bool = True,
) -> Dict[str, Any]:
    """Run ``visual_ocr.extract_ocr`` and return candidates plus a report.

    ``run_regions=False`` keeps the call single-pass: the full-page result is
    split into synthetic region candidates without decoding extra crops.
    ``run_regions=True`` additionally OCRs each region crop (requires Pillow
    and Tesseract) and merges those candidates in. ``htr=False`` disables the
    HTR hook. Always deterministic given the same image and environment.
    """
    try:
        from organ.visual_ocr import extract_ocr
    except Exception as exc:  # pragma: no cover - import guard
        return {"available": False, "error": f"visual_ocr unavailable: {exc}"}
    result = extract_ocr(image)
    if htr:
        result = apply_htr_hook(image, result, lang=result.lang or "eng", enabled=True)
    regs = list(regions) if regions is not None else list(DEFAULT_REGIONS)
    candidates = extract_region_candidates(image, result, regions=regs)
    if run_regions:
        for region in regs:
            bbox = _region_bbox(region, image)
            if bbox is None:
                continue
            crop = _crop_payload(image, bbox, region)
            if crop is None:
                continue
            sub = extract_ocr(crop)
            if sub.available and sub.full_text.strip():
                candidates.append(RegionCandidate(
                    region, sub.full_text, sub.mean_confidence,
                    source="crop", words=sub.word_count))
    merged = merge_ocr_candidates(candidates)
    report = ocr_quality_report(result, candidates=candidates, question=question)
    report["fused"] = merged.to_dict()
    return report
