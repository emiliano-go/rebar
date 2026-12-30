"""Grounded question answering over image metadata, OCR and concepts.

Every reader returns a VisualAnswer only when the fact is verified from the
image header, the classifier, the OCR text or the concept bank; otherwise it
abstains. The dispatcher keeps the original precedence between readers.
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

import os
import re
from collections import Counter
from typing import Any, List, Tuple

from core_py import attest
from core_py.voice_lines import has, join_words, say
from organ import visual_table
from organ.visual_detect import _plural, answer_from_boxes
from organ.visual_classify import route_visual_intent
from organ.visual_concepts import describe_spatial_regions, lookup_visual_concepts
from organ.visual_core import (
    _AMOUNT_LINE_RE,
    ClassificationResult,
    ImagePayload,
    OcrLine,
    OcrResult,
    VisualAnswer,
    printed_total,
)
from organ.visual_relations import answer_relation_question
from organ.visual_reader import (
    _answer_from_ocr_units,
    _content_tokens,
    _cross_reference_records,
    _group_ocr_rows,
)

def _seen(value: Any) -> str:
    """A value measured in, or read from, the picture: the reply may quote it."""
    return attest.read("document", str(value))


def _kind(label: str) -> str:
    """The wording of one of our own kinds; a kind the caller named is said as they named it."""
    return say(None, "picture.kind." + label) if has("picture.kind." + label) else _seen(label)


def _with(answer: str, lines: Any = (), more: int = 0) -> str:
    """The answer, and under it the lines of the picture it rests on."""
    shown = "\n".join("> %s  " % _seen(line) for line in lines)
    rest = say(None, "picture.more_lines", count=_seen(more)) if more > 0 else ""
    return "\n\n".join(x for x in (answer, shown, rest) if x)

def _answer_metadata_question(image, q_low, matched_records):
    # 1. Explicit metadata / resolution / format / color question
    if re.search(
        r"\b(?:dimensions?|resolution|width|height|how big|file size|aspect ratio|"
        r"orientation|dark mode|light mode|theme)\b"
        r"|\b(?:image|file|picture|photo|screenshot)\s+(?:format)\b"
        r"|\bwhat\s+(?:is\s+the\s+)?format\b",
        q_low,
    ):
        ans = say(None, "picture.size", format=_seen(image.fmt.upper()), width=_seen(image.width),
                  height=_seen(image.height), bytes=_seen("{:,}".format(image.byte_size)),
                  shape=say(None, "picture.shape." + image.orientation))
        if image.pixel_stats is not None:
            ans += " " + say(None, "picture.theme." + image.pixel_stats.theme)
        md = ans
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

def _answer_classification_question(classification, q_low, matched_records):
    # 2. Explicit classification / category question
    if re.search(r"\b(?:what kind|what type|classify|category|is this a)\b", q_low):
        cues_str = ", ".join(classification.cues)
        ans = md = say(None, "picture.looks_like", kind=_kind(classification.top_label))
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

def _answer_transcription(ocr, q_low, matched_records):
    # 3. Explicit transcribe / read text request (only when not asking "say about <topic>")
    if re.search(
        r"\b(?:transcribe|ocr|extract text|read the text|what text)\b"
        r"|\bwhat is written\b"
        r"|\bwhat does (?:it|this|the image) say\s*[?!.]*$",
        q_low,
    ):
        if ocr.word_count == 0:
            ans = say(None, "picture.no_text")
            return VisualAnswer(
                answered=False,
                abstained=True,
                answer=ans,
                markdown=ans,
                reason="no_ocr_text",
                citations=[],
                matched_records=matched_records,
            )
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
        md = _with(say(None, "picture.says"), [ln.text for ln in ocr.lines[:30]], len(ocr.lines) - 30)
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

def _things(boxes: Any) -> str:
    """"2 cats and 1 train": what the detector found, most often seen first."""
    counts = Counter(box[0] for box in boxes)
    return join_words([say(None, "picture.count", count=_seen(n), what=_seen(_plural(name, n)))
                       for name, n in counts.most_common(6)])


def _describe(image, ocr, classification, matched_records) -> VisualAnswer:
    """What kind of picture it is, what is in it and what is written on it, each from its own
    reader. A part nobody found is left out; when nobody found anything, that is what is said."""
    from model import detect

    photo = classification.top_label == "photo_or_non_text" or ocr.word_count == 0
    concepts = lookup_visual_concepts(image, top_k=4) if photo else None
    boxes = detect.detect(image.data) if photo else []
    subjects = [_seen(s["label"]) for s in (concepts or {}).get("subjects") or []]
    style = (concepts or {}).get("style")
    said, cites = [], []
    if style and subjects:
        said.append(say(None, "picture.showing", style=_seen(style["label"]), what=join_words(subjects)))
    elif subjects:
        said.append(say(None, "picture.shows", what=join_words(subjects)))
    elif style:
        said.append(say(None, "picture.looks_like", kind=_seen(style["label"])))
    elif not photo:
        said.append(say(None, "picture.looks_like", kind=_kind(classification.top_label)))
    cites += [{"source": "image:concept_bank:%s" % concepts["backend"], "text": x} for x in subjects]
    if boxes:
        said.append(say(None, "picture.found", what=_things(boxes)))
        cites += [{"type": "detection", "label": b[0], "score": round(b[1], 3), "box": list(b[2:])} for b in boxes]
    found = bool(said)
    lines = [ln.text for ln in ocr.lines[:12]]
    said.append(say(None, "picture.says") if lines else say(None, "picture.no_text_short"))
    cites += [{"source": f"image:ocr:L{ln.line_index}", "text": ln.text} for ln in ocr.lines[:8]]
    if not found and not lines:
        answer = say(None, "picture.nothing")
        return VisualAnswer(answered=False, abstained=True, answer=answer, markdown=answer,
                            reason="no_ocr_text_no_vlm", citations=[], matched_records=matched_records,
                            visual_concepts=concepts)
    answer = " ".join(said)
    if matched_records:
        names = join_words([_seen(m["table"]) for m in matched_records[:3]])
        answer = "%s %s" % (say(None, "picture.records", where=names), answer)
    return VisualAnswer(
        answered=True, abstained=False, answer=" ".join([answer, *(lines and [_seen(" ".join(lines))])]),
        markdown=_with(answer, lines, len(ocr.lines) - 12),
        reason="visual_summary_grounded" if lines else "visual_concepts_grounded",
        citations=cites, matched_records=matched_records, visual_concepts=concepts)


def _answer_general_description(image, ocr, classification, q, q_low, matched_records):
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
        return _describe(image, ocr, classification, matched_records)
    return None

def _answer_spatial_query(image, ocr, classification, q_low, matched_records):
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
            cites = []
            places = []
            for name in ("left", "center", "right"):
                seen = (spatial["regions"].get(name) or {}).get("top_label")
                if seen:
                    places.append(say(None, "picture.side." + name, what=_seen(seen)))
                    cites.append({"source": f"image:spatial_grid:{name}", "text": "%s: %s" % (name, seen)})
            ans = md = "\n".join(places)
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

def _answer_specific_question(image, ocr, classification, q, q_low, matched_records):
    # 5. Specific question over the image
    if ocr.word_count == 0:
        ans = md = say(None, "picture.cannot_no_text")
        return VisualAnswer(
            answered=False,
            abstained=True,
            answer=ans,
            markdown=ans,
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
        stated = None if q_toks else printed_total([ln.text for ln in grouped_rows])
        if stated:          # the bill adds itself up: its lines are not counted again
            return VisualAnswer(
                answered=True, abstained=False, answer=say(None, "picture.stated_total", total=_seen(stated[0])),
                markdown=_with(say(None, "picture.stated_total", total=_seen(stated[0])), [stated[1]]),
                reason="ocr_total_stated", citations=[{"source": "image:ocr", "text": stated[1]}],
                matched_records=matched_records, total=stated[0])
        if matched_lines:
            total_val = sum(v for _, v in matched_lines)
            cites = [
                {"source": f"image:ocr:L{ln.line_index}", "text": ln.text}
                for ln, _ in matched_lines[:12]
            ]
            attest.total([v for _, v in matched_lines])
            ans = say(None, "picture.total", total="%.2f" % total_val)
            md = _with(ans, [ln.text for ln, _ in matched_lines[:12]])
            return VisualAnswer(
                answered=True,
                abstained=False,
                answer=ans,
                markdown=md,
                reason="ocr_numeric_grounded",
                total="%.2f" % total_val,
                citations=cites,
                matched_records=matched_records,
            )

    # 5b. Run verify-first span retrieval over row-grouped OCR lines (CQ core when loaded, else lexical)
    # 5a-bis. The VQA organ routes the question to its specialised reader
    # (layout fields, relational table joins, chart numbers) and only answers
    # when its confidence beats an honest abstention.
    if os.environ.get("REBAR_VISION_VQA", "0") in ("1", "true", "on"):
        try:
            from organ.visual_vqa import answer_vqa

            vqa = answer_vqa(image, ocr, classification, q, min_confidence=0.6)
            if vqa is not None:
                md = _with(vqa.answer, [c["text"] for c in vqa.citations[:5]])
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
            _fell_back()
            pass


    # Deterministic reader: rank OCR row windows by IDF-weighted question
    # overlap and return the minimal typed span. It abstains only when no
    # content word of the question occurs in the OCR at all; otherwise the
    # best grounded span is the answer (an empty one scores as nothing).
    ans, did_abstain, why, cites = _answer_from_ocr_units(
        ocr, q, image=image,
        page_kind=route_visual_intent(image, ocr, classification, q)["page_kind"])
    if not did_abstain and ans:
        md = _with(_seen(ans), [c["text"] for c in cites])
        return VisualAnswer(
            answered=True,
            abstained=False,
            answer=ans,
            markdown=md,
            reason=why,
            citations=cites,
            matched_records=matched_records,
        )

    # Last resort before abstaining: chart geometry. It only speaks when the
    # OCR readers found nothing, so a correct text answer can never be
    # replaced by a geometric guess; a grounded geometry answer can only add.
    if os.environ.get("REBAR_CHART_GEOM", "0").strip().lower() not in ("0", "false", "off", "no", ""):
        try:
            from organ.visual_chart_geom import answer_chart_geometry, looks_like_chart

            if looks_like_chart(q, ocr, classification):
                hit = answer_chart_geometry(image, ocr, q)
                if hit:
                    ans, why, cites = hit
                    md = _with(ans, [c.get("text", "") for c in cites[:5]])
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
            _fell_back()
            pass

    # Abstain honestly when nothing in OCR supports the question
    ans = say(None, "picture.cannot")
    return VisualAnswer(
        answered=False,
        abstained=True,
        answer=ans,
        markdown=ans,
        reason="ungrounded_visual_query",
        citations=[],
        matched_records=matched_records,
    )

def _answer_detected_objects(image, ocr, classification, q, matched_records):
    # Presence, count and where questions about objects: detector boxes.
    hit = answer_from_boxes(image, ocr, classification, q)
    if hit is None:
        return None
    return VisualAnswer(
        markdown=hit["answer"], matched_records=matched_records, **hit)


def answer_visual_question(
    image: ImagePayload,
    ocr: OcrResult,
    classification: ClassificationResult,
    question: str = "",
    ctl: Any = None,
) -> VisualAnswer:
    """Answer a question strictly grounded in verified image metadata & OCR spans."""
    q = (question or "").strip()
    q_low = q.lower()
    matched_records = _cross_reference_records(ctl, ocr.full_text, q)

    table = visual_table.answer(q, ocr.lines)       # sums, counts and gaps over rows that line up
    if table is not None:
        return VisualAnswer(answered=True, abstained=False, answer=table[0], reason="table_rows", citations=table[1],
                            markdown=_with(table[0], table[1]),
                            matched_records=matched_records)
    if ocr.word_count == 0 and re.search(r"\b(?:any|some) (?:text|writing|words?|letters?)\b", q_low):
        ans = say(None, "picture.no_text_asked")
        return VisualAnswer(answered=True, abstained=False, answer=ans, markdown=ans, reason="no_text", citations=[],
                            matched_records=matched_records)
    # The order of these readers is the contract: an explicit metadata or
    # classification question outranks OCR, a transcription request outranks
    # the general summary, and the specific-question reader comes last.
    # A relation between named things comes first: "what text is above X"
    # would otherwise read as a transcription request.
    answer = answer_relation_question(image, ocr, q, matched_records)
    if answer is not None:
        return answer
    answer = _answer_metadata_question(image, q_low, matched_records)
    if answer is not None:
        return answer
    answer = _answer_classification_question(
        classification, q_low, matched_records)
    if answer is not None:
        return answer
    answer = _answer_transcription(ocr, q_low, matched_records)
    if answer is not None:
        return answer
    answer = _answer_detected_objects(
        image, ocr, classification, q, matched_records)
    if answer is not None:
        return answer
    answer = _answer_general_description(
        image, ocr, classification, q, q_low, matched_records)
    if answer is not None:
        return answer
    answer = _answer_spatial_query(
        image, ocr, classification, q_low, matched_records)
    if answer is not None:
        return answer
    return _answer_specific_question(
        image, ocr, classification, q, q_low, matched_records)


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
