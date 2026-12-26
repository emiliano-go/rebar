"""DOM region-of-interest hierarchy built with betterhtmlchunking.

betterhtmlchunking splits a page into DOM regions ("chunks").  They are too
coarse to read with the margin reader and too noisy to replace the proven
sentence stream directly (swapping the text path broke the guard slice:
60% -> 20% primary).  Instead we build them as an *additive* coarse layer:

    REBAR_WEB_ROI=0  off (default; every path is exactly the legacy one)
    REBAR_WEB_ROI=1  build ROIs and attach them to prose children as
                     metadata only (answers must be bit-identical)
    REBAR_WEB_ROI=2  coarse->fine: a decision model ranks ROIs and the
                     reader only sees children of the top ROIs

Each ROI carries its text, xpath and a filesystem-like path
(``page/roi/03``).  A prose child is attached to the ROI with the highest
token containment; children whose sentence spans ROI boundaries stay whole
and go to the best-overlapping ROI.
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List

_ROI_MAX_DEFAULT = 1000
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def roi_flag() -> int:
    raw = os.environ.get("REBAR_WEB_ROI", "0").strip().lower()
    if raw in ("1", "2"):
        return int(raw)
    if raw in ("true", "on", "yes"):
        return 1
    return 0


def roi_max_chars() -> int:
    raw = os.environ.get("REBAR_WEB_ROI_MAX", "").strip()
    try:
        return max(200, int(raw)) if raw else _ROI_MAX_DEFAULT
    except ValueError:
        return _ROI_MAX_DEFAULT


def build_page_rois(html: str, url: str = "", title: str = "",
                    max_chars: int | None = None) -> List[Dict[str, Any]]:
    """Coarse DOM regions for one fetched page (empty when unavailable)."""
    if not html or "<" not in html:
        return []
    try:
        from betterhtmlchunking import chunk_html
    except Exception:
        return []
    try:
        chunks = chunk_html(html, int(max_chars or roi_max_chars()),
                            by="text")
    except Exception:
        return []
    rois: List[Dict[str, Any]] = []
    for chunk in chunks:
        text = re.sub(r"\s+", " ", str(getattr(chunk, "text", "") or "")).strip()
        if not text:
            continue
        xpaths = tuple(getattr(chunk, "xpaths", ()) or ())
        index = len(rois)
        rois.append({
            "index": index,
            "text": text,
            "minor": len(text) < 30,
            "xpath": xpaths[-1] if xpaths else "",
            "path": "page/roi/%02d" % index,
            "url": url,
            "title": title,
        })
    return rois


def _tokens(text: str) -> set:
    return set(_TOKEN_RE.findall(str(text or "").lower()))


def attach_rois(children: List[Any], rois: List[Dict[str, Any]]) -> None:
    """Attach each prose child to the ROI that contains most of its tokens.

    Metadata only: child text, order and kind are untouched, so with
    REBAR_WEB_ROI=1 the downstream pipeline sees exactly the legacy stream.
    """
    if not rois or not children:
        return
    norm_rois = []
    for roi in rois:
        toks = _tokens(roi["text"])
        if toks:
            norm_rois.append((roi, toks))
    if not norm_rois:
        return
    for child in children:
        if getattr(child, "kind", "") != "prose":
            continue
        toks = _tokens(child.text)
        if not toks:
            continue
        lowered = str(child.text or "").lower()[:120]
        best, best_ratio, best_overlap = None, 0.0, 0
        best_sub = False
        for roi, rtoks in norm_rois:
            overlap = len(toks & rtoks)
            ratio = overlap / float(len(toks))
            sub = bool(lowered) and lowered in roi["text"].lower()
            # Prefer containment; substring is only a tiebreak.
            better = (ratio > best_ratio + 1e-9 or
                      (abs(ratio - best_ratio) <= 1e-9
                       and (sub and not best_sub)))
            if better:
                best, best_ratio, best_overlap, best_sub = (
                    roi, ratio, overlap, sub)
        # Require real token evidence, not one generic shared token.
        if (best is not None and best_ratio >= 0.5 and best_overlap >= 4):
            try:
                child.roi_index = int(best["index"])
                child.roi_path = str(best["path"])
                child.roi_text = str(best["text"])
            except Exception:
                pass


__all__ = ["attach_rois", "build_page_rois", "roi_flag", "roi_max_chars"]
