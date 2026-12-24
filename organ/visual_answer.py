"""Grounded question answering over image metadata, OCR and concepts.

Every reader returns a VisualAnswer only when the fact is verified from the
image header, the classifier, the OCR text or the concept bank; otherwise it
abstains. The dispatcher keeps the original precedence between readers.
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

from organ.non_generative_pipeline import NonGenerativePipeline
from organ.visual_classify import route_visual_intent
from organ.visual_concepts import describe_spatial_regions, lookup_visual_concepts
from organ.visual_core import (
    _AMOUNT_LINE_RE,
    ClassificationResult,
    ImagePayload,
    OcrLine,
    OcrResult,
    VisualAnswer,
)
from organ.visual_reader import (
    _answer_from_ocr_units,
    _content_tokens,
    _cross_reference_records,
    _group_ocr_rows,
    _ocr_spans,
)

def _format_image_header(image: ImagePayload, classification: ClassificationResult) -> str:
    color_part = ""
    if image.pixel_stats is not None:
        color_part = f", {image.pixel_stats.theme} theme (luminance {image.pixel_stats.luminance:.2f})"
    return (
        f"**Image**: `{image.fmt.upper()}` {image.width}x{image.height} "
        f"({image.orientation}{color_part}) · **Type**: `{classification.top_label}` "
        f"({classification.confidence:.0%}, `{classification.backend}`)"
    )

def _answer_metadata_question(image, q_low, header, matched_records):
    # 1. Explicit metadata / resolution / format / color question
    if re.search(
        r"\b(?:dimensions?|resolution|width|height|how big|file size|aspect ratio|"
        r"orientation|dark mode|light mode|theme)\b"
        r"|\b(?:image|file|picture|photo|screenshot)\s+(?:format)\b"
        r"|\bwhat\s+(?:is\s+the\s+)?format\b",
        q_low,
    ):
        ans = (
            f"The image is a {image.fmt.upper()} ({image.width}x{image.height} px, "
            f"{image.orientation}, {image.byte_size:,} bytes)."
        )
        if image.pixel_stats is not None:
            r, g, b = image.pixel_stats.mean_rgb
            ans += (
                f" Mean RGB is ({r:.2f}, {g:.2f}, {b:.2f}), luminance "
                f"{image.pixel_stats.luminance:.2f} ({image.pixel_stats.theme} theme)."
            )
        md = f"{header}\n\n{ans}"
        return VisualAnswer(
            answered=True,
            abstained=False,
            answer=ans,
            markdown=md,
            reason="metadata_grounded",
            citations=[{"source": "image:header", "text": ans}],
            matched_records=matched_records,
        )
    return None

def _ocr_document_title(ocr):
    """A document's own title/heading, when the OCR shows one near the top."""
    if ocr is None:
        return ""
    lines = [ln.text.strip() for ln in ocr.lines[:12] if ln.text.strip()]
    best = None
    for idx, text in enumerate(lines):
        words = text.split()
        if len(words) < 2 or len(words) > 12:
            continue
        if re.match(r"^(?:what|which|who|when|where|how|is|are|was|were)\b",
                    text, re.I):
            continue
        if (re.match(r"^\s*source\s*:", text, re.I)
                or re.search(r"https?://|www\.", text, re.I)):
            continue
        score = 0
        if text.isupper():
            score += 2
        if re.search(
                r"\b(?:report|accounts?|form|correspondence|letter|invoice|"
                r"statement|application|assignment|agreement|memorandum|memo|"
                r"summary|budget|financial|annual|project|inter-office|policy|"
                r"record|document)\b", text, re.I):
            score += 3
        if idx < 6:
            score += 1
        if len(words) <= 8:
            score += 1
        if re.search(r"\d{4}", text):
            score += 1
        if text.endswith((".", ",", ";")):
            score -= 1
        if best is None or score > best[0]:
            best = (score, idx, text)
    return best[2] if best is not None and best[0] >= 3 else ""

def _answer_classification_question(classification, q_low, header, matched_records,
                                    ocr=None):
    # 2. Explicit classification / category question
    q = (q_low or "").strip()
    asks_document_type = bool(
        re.match(
            r"^(?:what|which)\s+(?:type|kind)\s+(?:of\s+)?(?:a\s+|an\s+|the\s+)?"
            r"(?:document|image|picture|photo|file|form|financial\s+information|"
            r"communication|letter|report|page|chart|diagram|statement|invoice|"
            r"receipt|correspondence)\b", q)
        or re.match(r"^is\s+this\s+a\b", q)
        or re.search(r"\bclassify\s+(?:this|the)\s+(?:document|image|photo|file)\b", q)
    )
    if asks_document_type:
        title = _ocr_document_title(ocr)
        if title:
            md = f"{header}\n\n{title}"
            return VisualAnswer(
                answered=True,
                abstained=False,
                answer=title,
                markdown=md,
                reason="ocr_title",
                citations=[{"source": "image:ocr:title", "text": title}],
                matched_records=matched_records,
            )
        top3 = ", ".join(f"`{s['label']}` ({s['score']:.0%})" for s in classification.scores[:3])
        cues_str = ", ".join(classification.cues) if classification.cues else "image metadata"
        ans = f"Classified as `{classification.top_label}` ({classification.confidence:.0%}). Top scores: {top3}. Grounded cues: {cues_str}."
        md = f"{header}\n\n{ans}"
        return VisualAnswer(
            answered=True,
            abstained=False,
            answer=ans,
            markdown=md,
            reason="classification_grounded",
            citations=[{"source": f"image:classifier:{classification.backend}", "text": cues_str}],
            matched_records=matched_records,
        )
    return None

def _answer_transcription(ocr, q_low, header, matched_records):
    # 3. Explicit transcribe / read text request (only when not asking "say about <topic>")
    if re.search(
        r"\b(?:transcribe|ocr|extract text|read the text|what text)\b"
        r"|\bwhat is written\b"
        r"|\bwhat does (?:it|this|the image) say\s*[?!.]*$",
        q_low,
    ):
        if ocr.word_count == 0:
            ans = (
                "No readable text was detected in this image by local OCR (`tesseract`). "
                "I cannot transcribe text that is not present or legible."
            )
            return VisualAnswer(
                answered=False,
                abstained=True,
                answer=ans,
                markdown=f"{header}\n\n{ans}",
                reason="no_ocr_text",
                citations=[],
                matched_records=matched_records,
            )
        excerpt_lines = [f"- `[L{ln.line_index}]` {ln.text}" for ln in ocr.lines[:30]]
        more = f"\n- ... ({len(ocr.lines) - 30} more lines)" if len(ocr.lines) > 30 else ""
        # "What is written in the image?" wants the text, not every fragment
        # the page layout pass produced: on a sign or a screenshot the word
        # with the largest box is the text; a document transcription request
        # still gets the full page.
        short_form = bool(re.search(
            r"what is written|what does .* say|read the (?:text|word)|"
            r"what text", q_low)) and len(ocr.lines) > 1
        if short_form:
            best = max(
                (ln for ln in ocr.lines if re.search(r"[A-Za-z0-9]", ln.text)),
                key=lambda ln: (ln.bbox[2] * ln.bbox[3], ln.confidence),
                default=None)
            ans = best.text if best is not None else ocr.full_text[:1500]
        else:
            ans = ocr.full_text[:1500]
        md = (
            f"{header}\n\n"
            f"**Extracted text** ({ocr.word_count} words, {len(ocr.lines)} lines, "
            f"mean OCR confidence {ocr.mean_confidence:.1f}%):\n"
            + "\n".join(excerpt_lines)
            + more
        )
        cites = [{"source": f"image:ocr:L{ln.line_index}", "text": ln.text} for ln in ocr.lines[:10]]
        return VisualAnswer(
            answered=True,
            abstained=False,
            answer=ans,
            markdown=md,
            reason="ocr_transcription",
            citations=cites,
            matched_records=matched_records,
        )
    return None

def _answer_general_description(image, ocr, classification, q, q_low, header, matched_records):
    # 4. General description / no specific question
    is_general = (not q) or bool(
        re.match(
            r"^(?:(?:please\s+)?(?:describe|summarize|explain|inspect|analyze|look at|check)\s+"
            r"(?:(?:this|the)\s+(?:image|picture|photo|screenshot|attachment)|this|it|what(?:'s| is)\s+(?:in\s+)?(?:this|the)\s+(?:image|picture|photo|screenshot|attachment)|what\s+you\s+see)"
            r"|(?:tell\s+me\s+)?what(?:'s| is)(?:\s+shown)?(?:\s+(?:in|on))?\s+(?:this|the)\s+(?:image|picture|photo|screenshot|attachment)"
            r"|what\s+is\s+(?:this|shown(?:\s+here)?)"
            r"|what\s+do\s+you\s+see(?:\s+(?:in|on)\s+(?:this|the)\s+(?:image|picture|photo|screenshot|attachment))?)"
            r"(?:\s+please)?[.?!]*$",
            q_low,
        )
    )
    if is_general:
        if ocr.word_count == 0:
            vc = lookup_visual_concepts(image, top_k=4)
            if vc and vc.get("summary"):
                summary = vc["summary"]
                theme_note = (
                    f", {image.pixel_stats.theme} theme"
                    if image.pixel_stats is not None
                    else ""
                )
                spatial = describe_spatial_regions(image) if vc.get("subjects") else None
                if spatial is not None:
                    vc = dict(vc)
                    vc["spatial"] = spatial
                spatial_ans = (
                    f" Spatial layout: {spatial['summary']}."
                    if spatial and spatial.get("summary")
                    else ""
                )
                ans = (
                    f"{summary}{spatial_ans} ({image.fmt.upper()} {image.width}x{image.height}, "
                    f"{image.orientation}{theme_note}; local OCR detected no readable text.)"
                )
                concept_lines: List[str] = []
                cites: List[Dict[str, Any]] = []
                if vc.get("style"):
                    st = vc["style"]
                    concept_lines.append(
                        f"- **Style / Medium:** {st['label']} (`cos={st['cosine']:.3f}`, `cal={st['calibrated']:.2%}`)"
                    )
                    cites.append({
                        "source": f"image:concept_bank:{vc['backend']}",
                        "text": f"{st['label']} (cos={st['cosine']:.3f})",
                    })
                for subj in vc.get("subjects", []):
                    concept_lines.append(
                        f"- **Concept:** {subj['label']} (`cos={subj['cosine']:.3f}`, `cal={subj['calibrated']:.2%}`)"
                    )
                    cites.append({
                        "source": f"image:concept_bank:{vc['backend']}",
                        "text": f"{subj['label']} (cos={subj['cosine']:.3f})",
                    })
                if spatial and spatial.get("summary"):
                    concept_lines.append(
                        f"- **Spatial layout:** {spatial['summary']} (`{spatial['lookup_ms']:.2f} ms` lookup)"
                    )
                    cites.append({
                        "source": f"image:spatial_grid:{spatial['backend']}",
                        "text": spatial["summary"],
                    })
                cites.append({"source": "image:header", "text": f"{image.fmt} {image.width}x{image.height}"})
                concepts_block = "\n".join(concept_lines)
                md = (
                    f"{header}\n\n"
                    f"**Visual description (`{vc['backend']}` concept bank, {vc['lookup_ms']:.2f} ms):** {summary}\n\n"
                    f"{concepts_block}\n"
                    f"- **OCR note:** Local OCR (`{ocr.backend or 'tesseract'}`) detected no readable text in this image."
                )
                return VisualAnswer(
                    answered=True,
                    abstained=False,
                    answer=ans,
                    markdown=md,
                    reason="visual_concepts_grounded",
                    citations=cites,
                    matched_records=matched_records,
                    visual_concepts=vc,
                )

            has_vision_enc = classification.backend in ("siglip2", "siglip", "clip")
            if has_vision_enc:
                ans = (
                    f"Verified image metadata: {image.fmt.upper()} {image.width}x{image.height} "
                    f"({image.orientation}), zero-shot classified by `{classification.backend}` as "
                    f"`{classification.top_label}` ({classification.confidence:.0%}). "
                    "Local OCR detected no readable text, and no visual concept bank match exceeded threshold."
                )
            else:
                ans = (
                    f"Verified image metadata: {image.fmt.upper()} {image.width}x{image.height} "
                    f"({image.orientation}), classified as `{classification.top_label}`. "
                    "Local OCR detected no readable text, and no local CLIP/VLM weights are cached "
                    "for open-ended scene captioning — abstaining from describing unverified visual objects."
                )
            return VisualAnswer(
                answered=False,
                abstained=True,
                answer=ans,
                markdown=f"{header}\n\n{ans}",
                reason="no_ocr_text_no_vlm",
                citations=[{"source": "image:header", "text": f"{image.fmt} {image.width}x{image.height}"}],
                matched_records=matched_records,
                visual_concepts=vc,
            )

        vc_photo: Optional[Dict[str, Any]] = None
        if classification.top_label == "photo_or_non_text":
            vc_photo = lookup_visual_concepts(image, top_k=4)

        preview = [f"- `[L{ln.line_index}]` {ln.text}" for ln in ocr.lines[:12]]
        extra = f"\n- ... ({len(ocr.lines) - 12} more lines)" if len(ocr.lines) > 12 else ""
        rec_note = ""
        if matched_records:
            rec_note = f"\n\n**Matched Rebar records** ({len(matched_records)}): " + "; ".join(
                f"`{m['table']}` ({', '.join(m['overlap'])})" for m in matched_records[:3]
            )
        vc_prefix = ""
        vc_md = ""
        cites = [{"source": f"image:ocr:L{ln.line_index}", "text": ln.text} for ln in ocr.lines[:8]]
        if vc_photo and vc_photo.get("summary"):
            vc_prefix = f"{vc_photo['summary']} "
            vc_md = f"**Visual description (`{vc_photo['backend']}` concept bank):** {vc_photo['summary']}\n\n"
            cites.append({"source": f"image:concept_bank:{vc_photo['backend']}", "text": vc_photo["summary"]})
        ans = (
            f"{vc_prefix}{classification.top_label} ({image.width}x{image.height} {image.fmt.upper()}, "
            f"{ocr.word_count} OCR words, {ocr.mean_confidence:.1f}% mean confidence)."
        )
        md = (
            f"{header}\n\n"
            f"{vc_md}"
            f"**Grounded OCR excerpt** ({ocr.word_count} words, {ocr.mean_confidence:.1f}% confidence):\n"
            + "\n".join(preview)
            + extra
            + rec_note
        )
        return VisualAnswer(
            answered=True,
            abstained=False,
            answer=ans,
            markdown=md,
            reason="visual_summary_grounded",
            citations=cites,
            matched_records=matched_records,
            visual_concepts=vc_photo,
        )
    return None

def _answer_spatial_query(image, ocr, classification, q_low, header, matched_records):
    # 4b. Spatial region query on non-text photos / zero-OCR images
    is_spatial_query = bool(re.search(r"\b(?:left|right|center|middle|where|position|side)\b", q_low))
    if is_spatial_query and (
        ocr.word_count == 0
        or (
            classification.top_label == "photo_or_non_text"
            and re.search(r"\b(?:on the (?:left|right|center|middle)|left side|right side|spatial|layout)\b", q_low)
        )
    ):
        spatial = describe_spatial_regions(image)
        if spatial and spatial.get("summary"):
            vc = lookup_visual_concepts(image, top_k=4)
            vc_out = dict(vc or {})
            vc_out["spatial"] = spatial
            overall = f"{vc['summary']} " if (vc and vc.get("summary")) else ""
            no_text_note = (
                "local OCR detected no readable text"
                if ocr.word_count == 0
                else f"{ocr.word_count} OCR word(s) detected"
            )
            ans = (
                f"{overall}Spatial layout: {spatial['summary']}. "
                f"({image.fmt.upper()} {image.width}x{image.height}, {image.orientation}; {no_text_note}.)"
            )
            region_lines = []
            cites: List[Dict[str, Any]] = []
            for r_name in ("left", "center", "right"):
                r_info = spatial["regions"].get(r_name) or {}
                if r_info.get("top_label"):
                    region_lines.append(
                        f"- **{r_name.title()}:** {r_info['top_label']} (`cos={r_info['cosine']:.3f}`, `cal={r_info['calibrated']:.2%}`)"
                    )
                    cites.append({
                        "source": f"image:spatial_grid:{r_name}",
                        "text": f"{r_name}: {r_info['top_label']} (cos={r_info['cosine']:.3f})",
                    })
            cites.append({"source": "image:header", "text": f"{image.fmt} {image.width}x{image.height}"})
            md = (
                f"{header}\n\n"
                f"**Spatial layout (`{spatial['backend']}` 3-crop grid, {spatial['forward_ms']:.1f} ms forward / {spatial['lookup_ms']:.2f} ms lookup):** {spatial['summary']}\n\n"
                + "\n".join(region_lines)
                + f"\n- **OCR note:** Local OCR (`{ocr.backend or 'tesseract'}`) detected {ocr.word_count} readable word(s)."
            )
            return VisualAnswer(
                answered=True,
                abstained=False,
                answer=ans,
                markdown=md,
                reason="visual_spatial_grounded",
                citations=cites,
                matched_records=matched_records,
                visual_concepts=vc_out,
            )
    return None

def _answer_specific_question(image, ocr, classification, q, q_low, header, matched_records, cq_backend):
    # 5. Specific question over the image
    if ocr.word_count == 0:
        has_vision_enc = classification.backend in ("siglip2", "siglip", "clip")
        detail = (
            f"vision encoder (`{classification.backend}`) classified it as `{classification.top_label}` "
            f"({classification.confidence:.0%}), but no text is grounded for this specific factual query"
            if has_vision_enc
            else "no local vision-language model is loaded to inspect non-text scene details"
        )
        ans = (
            f"I cannot verify the answer to \"{q}\" from this image: local OCR found no readable text "
            f"and {detail}."
        )
        return VisualAnswer(
            answered=False,
            abstained=True,
            answer=ans,
            markdown=f"{header}\n\n{ans}",
            reason="no_ocr_text_abstain",
            citations=[],
            matched_records=matched_records,
        )

    # Group OCR lines sharing overlapping Y-bands into logical horizontal rows (left-to-right)
    grouped_rows = _group_ocr_rows(ocr.lines)

    # 5a. Numeric sum / total query when currency/amounts are present in OCR
    if re.search(r"\b(?:total|sum|how much|combined|all expenses|cost)\b", q_low):
        q_toks = set(_content_tokens(q)) - {"total", "sum", "much", "combined", "all", "expenses", "expense", "cost", "amount"}
        matched_lines: List[Tuple[OcrLine, float]] = []
        for ln in grouped_rows:
            m = _AMOUNT_LINE_RE.search(ln.text)
            if not m:
                continue
            val_str = (m.group(1) or m.group(2) or "").replace(",", "")
            try:
                val = float(val_str)
            except ValueError:
                continue
            if q_toks:
                ln_toks = set(_content_tokens(ln.text))
                if not (q_toks & ln_toks):
                    continue
            matched_lines.append((ln, val))
        if matched_lines:
            total_val = sum(v for _, v in matched_lines)
            cites = [
                {"source": f"image:ocr:L{ln.line_index}", "text": ln.text}
                for ln, _ in matched_lines[:12]
            ]
            rows_md = "\n".join(f"- `[L{ln.line_index}]` {ln.text}" for ln, _ in matched_lines[:12])
            ans = f"Grounded total across {len(matched_lines)} extracted line(s): {total_val:.2f}."
            md = f"{header}\n\n**{ans}**\n\n**Cited OCR lines:**\n{rows_md}"
            return VisualAnswer(
                answered=True,
                abstained=False,
                answer=ans,
                markdown=md,
                reason="ocr_numeric_grounded",
                citations=cites,
                matched_records=matched_records,
            )

    # 5b. Run verify-first span retrieval over row-grouped OCR lines (CQ core when loaded, else lexical)

    spans = _ocr_spans(ocr, max_spans=60, rows=grouped_rows)

    if cq_backend is not None and spans:
        try:
            class _ListRet:
                def retrieve(self, _query: str, limit: int = 20):
                    return spans[:limit]

            pipe = NonGenerativePipeline(
                retriever=_ListRet(),
                reranker=cq_backend,
                extractor=cq_backend,
                verifier=cq_backend,
            )
            res = pipe.answer(q, top_k=min(10, len(spans)))
            if res.answered and res.answer:
                cite_list = [
                    {
                        "source": f"image:ocr:{s.span_id}",
                        "text": s.text,
                    }
                    for s in (res.supporting_spans or [])[:5]
                ]
                cite_md = "\n".join(f"- `{c['source']}` {c['text']}" for c in cite_list)
                md = f"{header}\n\n**Grounded answer:** {res.answer}\n\n**Citations:**\n{cite_md}"
                return VisualAnswer(
                    answered=True,
                    abstained=False,
                    answer=res.answer,
                    markdown=md,
                    reason="cq_ocr_grounded",
                    citations=cite_list,
                    matched_records=matched_records,
                )
        except Exception:
            pass

    # Route on the page kind (chart/document/photo) plus the question, not on
    # question keywords alone: a plot page sends value questions to the chart
    # reader even when the wording never says "chart"/"line"/"bar".
    route = route_visual_intent(image, ocr, classification, q)
    # Deterministic reader: rank OCR row windows by IDF-weighted question
    # overlap and return the minimal typed span. It abstains only when no
    # content word of the question occurs in the OCR at all; otherwise the
    # best grounded span is the answer (an empty one scores as nothing).
    ans, did_abstain, why, cites = _answer_from_ocr_units(
        ocr, q, image=image, page_kind=route["page_kind"],
        classification=classification)
    if not did_abstain and ans:
        cite_md = "\n".join(f"- `{c['source']}` {c['text']}" for c in cites)
        md = f"{header}\n\n**Grounded answer:** {ans}"
        if cite_md:
            md += f"\n\n**Citations:**\n{cite_md}"
        return VisualAnswer(
            answered=True,
            abstained=False,
            answer=ans,
            markdown=md,
            reason=why,
            citations=cites,
            matched_records=matched_records,
        )

    # The specialised VQA readers are the fallback when the generic OCR reader
    # found no grounded span. They route form fields, table joins, chart
    # numbers and grids; running them after the generic reader keeps a correct
    # text answer from being replaced by a lower-precision layout guess.
    if os.environ.get("REBAR_VISION_VQA", "1") in ("1", "true", "on"):
        try:
            from organ.visual_vqa import answer_vqa

            vqa = answer_vqa(image, ocr, classification, q, min_confidence=0.6)
            if vqa is not None:
                md = f"{header}\n\n**Grounded answer:** {vqa.answer}"
                if vqa.citations:
                    md += "\n\n**Citations:**\n" + "\n".join(
                        f"- `{c['source']}` {c['text']}" for c in vqa.citations[:5])
                return VisualAnswer(
                    answered=True,
                    abstained=False,
                    answer=vqa.answer,
                    markdown=md,
                    reason=vqa.reason,
                    citations=vqa.citations,
                    matched_records=matched_records,
                )
        except Exception:
            pass

    # Last resort before abstaining: chart geometry. It only speaks when the
    # OCR readers found nothing, so a correct text answer can never be
    # replaced by a geometric guess; a grounded geometry answer can only add.
    if os.environ.get("REBAR_CHART_GEOM", "1").strip().lower() not in ("0", "false", "off", "no", ""):
        try:
            from organ.visual_chart_geom import answer_chart_geometry, looks_like_chart

            if looks_like_chart(q, ocr, classification):
                hit = answer_chart_geometry(image, ocr, q)
                if hit:
                    ans, why, cites = hit
                    md = f"{header}\n\n**Grounded answer:** {ans}"
                    if cites:
                        md += "\n\n**Citations:**\n" + "\n".join(
                            f"- `{c.get('source', '')}` {c.get('text', '')}"
                            for c in cites[:5])
                    return VisualAnswer(
                        answered=True,
                        abstained=False,
                        answer=ans,
                        markdown=md,
                        reason=why,
                        citations=cites,
                        matched_records=matched_records,
                    )
        except Exception:
            pass

    scene = _answer_scene_text_fallback(ocr, q)
    if scene is not None:
        span, _abstained, why, cites = scene
        md = f"{header}\n\n**Grounded answer:** {span}"
        if cites:
            md += "\n\n**Citations:**\n" + "\n".join(
                f"- `{c['source']}` {c['text']}" for c in cites[:5])
        return VisualAnswer(
            answered=True,
            abstained=False,
            answer=span,
            markdown=md,
            reason=why,
            citations=cites,
            matched_records=matched_records,
        )

    # Abstain honestly when nothing in OCR supports the question
    ans = (
        f"I cannot verify an answer to \"{q}\" from the extracted image text "
        f"({ocr.word_count} OCR words inspected, category `{classification.top_label}`). "
        "No matching evidence line was found."
    )
    return VisualAnswer(
        answered=False,
        abstained=True,
        answer=ans,
        markdown=f"{header}\n\n{ans}",
        reason="ungrounded_visual_query",
        citations=[],
        matched_records=matched_records,
    )

def _answer_scene_text_fallback(ocr, q):
    """Return the most prominent OCR line on a short scene-text page.

    A photograph of a sign or a product asks "what store is this?" while the
    OCR contains only the store name, so no question word occurs on the page.
    Only used after every typed/grounded reader abstained, and only when the
    page is short enough that its text is the scene itself.
    """
    if not ocr.lines or ocr.word_count > 20:
        return None
    if not re.match(r"^\s*(?:what|who|which|where|when)\b", q or "", re.I):
        return None
    # A short receipt or form also answers "what/who/where" questions; do not
    # turn an unsupported field lookup (passport number, total, date, ...)
    # into a scene-text answer just because the page has few OCR words.
    if re.search(
            r"\b(?:customer|passport|invoice|receipt|total|amount|price|cost|"
            r"date|address|phone|email|number|account|id|tax|subtotal|"
            r"quantity|item)\b", q or "", re.I):
        return None
    candidates = [
        ln for ln in ocr.lines
        if re.search(r"[A-Za-z0-9]", ln.text) and 1 <= len(ln.text.split()) <= 12
    ]
    if not candidates:
        return None
    best = max(candidates, key=lambda ln: (
        max(1, ln.bbox[2]) * max(1, ln.bbox[3]) * (ln.confidence + 10.0)))
    span = " ".join(best.text.split())
    if not span:
        return None
    return span, False, "ocr_scene_text", [
        {"source": f"image:ocr:L{best.line_index}", "text": best.text}]

def _answer_new_organs(
    image: ImagePayload,
    ocr: OcrResult,
    classification: ClassificationResult,
    question: str,
    header: str,
    matched_records: List[Dict[str, Any]],
) -> Optional[VisualAnswer]:
    """Fallback through the structure/chart/time organs when the reader abstains."""
    q_low = (question or "").lower()
    page_top = getattr(classification, "top_label", "") or ""
    if page_top == "diagram_chart" or re.search(
            r"\b(?:chart|graph|plot|axis|bar|pie|series|legend)\b", q_low):
        try:
            from organ.chart_to_table import answer_chart_table

            hit = answer_chart_table(ocr, question, image=image)
            if hit is not None:
                ans, reason, cites = hit
                return VisualAnswer(
                    answered=True, abstained=False, answer=ans,
                    markdown=f"{header}\n\n{ans}", reason=f"chart_table:{reason}",
                    citations=cites, matched_records=matched_records)
        except Exception:
            pass
    if re.search(
            r"\b(?:when|date|time|day|month|year|schedule|open|close|"
            r"start|end|today|tomorrow|yesterday)\b", q_low):
        try:
            from organ.time_schedule import answer_time_question

            hit = answer_time_question(question, ocr)
            if isinstance(hit, dict) and hit.get("answer"):
                ans = str(hit["answer"])
                cites = hit.get("cites") or [
                    {"source": "image:ocr", "text": ans}]
                return VisualAnswer(
                    answered=True, abstained=False, answer=ans,
                    markdown=f"{header}\n\n{ans}",
                    reason=f"time_schedule:{hit.get('kind', 'time')}",
                    citations=cites, matched_records=matched_records)
        except Exception:
            pass
    try:
        from organ.document_structure import answer_document_structure

        hit = answer_document_structure(ocr, question, image=image)
        if hit is not None:
            ans, reason, cites = hit
            return VisualAnswer(
                answered=True, abstained=False, answer=ans,
                markdown=f"{header}\n\n{ans}",
                reason=f"document_structure:{reason}",
                citations=cites, matched_records=matched_records)
    except Exception:
        pass
    return None


def answer_visual_question(
    image: ImagePayload,
    ocr: OcrResult,
    classification: ClassificationResult,
    question: str = "",
    ctl: Any = None,
    cq_backend: Any = None,
) -> VisualAnswer:
    """Answer a question strictly grounded in verified image metadata & OCR spans."""
    q = (question or "").strip()
    q_low = q.lower()
    header = _format_image_header(image, classification)
    matched_records = _cross_reference_records(ctl, ocr.full_text, q)

    # The order of these readers is the contract: an explicit metadata or
    # classification question outranks OCR, a transcription request outranks
    # the general summary, and the specific-question reader comes last.
    answer = _answer_metadata_question(image, q_low, header, matched_records)
    if answer is not None:
        return answer
    answer = _answer_classification_question(
        classification, q_low, header, matched_records, ocr=ocr)
    if answer is not None:
        return answer
    answer = _answer_transcription(ocr, q_low, header, matched_records)
    if answer is not None:
        return answer
    answer = _answer_general_description(
        image, ocr, classification, q, q_low, header, matched_records)
    if answer is not None:
        return answer
    answer = _answer_spatial_query(
        image, ocr, classification, q_low, header, matched_records)
    if answer is not None:
        return answer
    answer = _answer_specific_question(
        image, ocr, classification, q, q_low, header, matched_records,
        cq_backend)
    if answer.abstained:
        fallback = _answer_new_organs(
            image, ocr, classification, q, header, matched_records)
        if fallback is not None:
            return fallback
    return answer
