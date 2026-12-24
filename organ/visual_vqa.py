"""The visual question-answering organ.

One place that decides what kind of visual question is being asked and which
reader should answer it, instead of a chain of ifs: form fields go to the
layout key/value reader, table joins and comparisons to the relational
reader, plot numbers to the chart reader, and a cell lookup to the grid.
Each candidate carries a confidence, and the organ returns the best one
only when it is grounded enough to beat an honest abstention.

Pure OCR + classification in, a verified answer or None out. No local LLM.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from organ.visual_chart import answer_chart
from organ.visual_core import (
    ClassificationResult,
    ImagePayload,
    OcrResult,
    _STOPWORDS,
)
from organ.visual_grid import build_grid, grid_records, query_grid
from organ.visual_layout import analyze_layout, find_value
from organ.visual_relational import answer_relational

_FORM_RE = re.compile(
    r"\b(?:address|located|location|company|organisation|organization|dealer|"
    r"vendor|phone|telephone|email|e-mail|date|invoice|receipt|name|title)\b", re.I)
_TABLE_RE = re.compile(
    r"\b(?:no\.?|number of|how many|percentage|percent|%|held by|attended|"
    r"present|strength|committee|meeting|total|current year|previous year|"
    r"highest|lowest|maximum|minimum|difference|ratio|average)\b", re.I)
_CHART_RE = re.compile(
    r"\b(?:graph|chart|line|bar|axis|legend|plotted?|series|pie)\b", re.I)
_FORM_QUERY_STOP = {
    "invoice", "receipt", "document", "form", "page", "image", "picture",
    "photo", "screenshot", "attachment", "file",
}


@dataclass
class VqaAnswer:
    answer: str
    confidence: float
    reason: str
    citations: List[Dict[str, Any]] = field(default_factory=list)
    reader: str = ""

    def to_visual_tuple(self) -> Tuple[str, bool, str, List[Dict[str, Any]]]:
        return self.answer, False, self.reason, self.citations


@dataclass
class VqaIntent:
    kind: str  # form | table | chart | generic
    form: bool = False
    table: bool = False
    chart: bool = False


def classify_intent(question: str, ocr: OcrResult) -> VqaIntent:
    q = question or ""
    form = bool(_FORM_RE.search(q))
    table = bool(_TABLE_RE.search(q))
    if not table and ocr.words:
        # Two or more value-bearing rows is what a table looks like to OCR;
        # a prose page with one number does not.
        from organ.visual_grid import _group_word_rows

        rows = _group_word_rows(ocr.words)
        table = sum(1 for r in rows if any(re.search(r"\d", w.text) for w in r)) >= 2 \
            and bool(re.search(r"\b(?:what|which|who|how)\b", q, re.I))
    chart = bool(_CHART_RE.search(q))
    if chart:
        kind = "chart"
    elif table:
        kind = "table"
    elif form:
        kind = "form"
    else:
        kind = "generic"
    return VqaIntent(kind=kind, form=form, table=table, chart=chart)


def _candidates(image: ImagePayload, ocr: OcrResult,
                classification: ClassificationResult,
                question: str) -> List[VqaAnswer]:
    out: List[VqaAnswer] = []
    intent = classify_intent(question, ocr)

    if intent.form:
        terms = [t for t in re.findall(r"[A-Za-z]+", question or "")
                 if len(t) > 2 and t.lower() not in _STOPWORDS
                 and t.lower() not in _FORM_QUERY_STOP]
        pair = find_value(ocr, terms)
        if pair and pair.get("value"):
            out.append(VqaAnswer(pair["value"], 0.6, "vqa_form_field",
                                 [{"source": "image:layout:kv",
                                   "text": f"{pair['label']}: {pair['value']}"}],
                                 reader="layout"))

    # A chart question often carries table words ("highest", "total",
    # "difference") and the OCR grid of a plot can look like a table. The
    # relational/grid readers would then answer with a year or axis label
    # ("2005") instead of the plot value, so they only compete when the
    # question is not chart-directed.
    if intent.table and not intent.chart:
        rel = answer_relational(ocr, question)
        if rel is not None:
            out.append(VqaAnswer(rel.answer, rel.confidence, rel.reason,
                                 rel.citations, reader="relational"))

    if intent.chart:
        hit = answer_chart(ocr, question, image=image)
        if hit is not None:
            ans, why, cites = hit
            out.append(VqaAnswer(ans, 0.55, why, cites, reader="chart"))

    if intent.table and not intent.chart:
        grid = build_grid(ocr)
        if grid is not None:
            hit = query_grid(grid, question)
            if hit is not None:
                ans, why, cites = hit
                out.append(VqaAnswer(ans, 0.5, why, cites, reader="grid"))
    # The learned cross-attention VQA head runs by default for open-ended
    # questions, but only competes when its softmax is strong: it has no
    # OCR grounding and its measured accuracy is well below the layout/table
    # readers on documents. Lower-confidence predictions stay in metadata
    # only and never replace a grounded answer.
    if intent.kind == "generic":
        try:
            from organ.visual_vqa_head import predict_vqa

            pred = predict_vqa(image, question)
            if pred and pred.get("confidence", 0.0) >= 0.75:
                out.append(VqaAnswer(
                    pred["answer"], float(pred["confidence"]), "vqa_head",
                    [{"source": "image:vqa_head",
                      "text": pred.get("checkpoint", "vqa_head")}],
                    reader="vqa_head"))
        except Exception:
            pass
    return out


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9%]+", " ", (text or "").lower()).split())


def answer_vqa(image: ImagePayload, ocr: OcrResult,
               classification: ClassificationResult,
               question: str, min_confidence: float = 0.55) -> Optional[VqaAnswer]:
    """The best grounded answer from the visual readers, or None."""
    cands = _candidates(image, ocr, classification, question)
    if not cands:
        return None
    # Agreement between independent readers is evidence; take it first.
    for cand in cands:
        agree = [c for c in cands if _norm(c.answer) == _norm(cand.answer)]
        if len(agree) >= 2:
            best = max(agree, key=lambda c: c.confidence)
            return VqaAnswer(best.answer, min(1.0, best.confidence + 0.15),
                             best.reason + "_agreed", best.citations, best.reader)
    best = max(cands, key=lambda c: c.confidence)
    if best.confidence < min_confidence:
        return None
    return best


def vqa_summary(ocr: OcrResult, question: str) -> Dict[str, Any]:
    """Routing digest for debugging: what the organ thinks the question is."""
    intent = classify_intent(question, ocr)
    layout = analyze_layout(ocr)
    return {"intent": intent.kind, "layout": layout.summary(),
            "grid_records": len(grid_records(build_grid(ocr)) or []) if build_grid(ocr) else 0}
