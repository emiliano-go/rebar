"""Document layout analysis over OCR words.

The OCR result is a flat line list; a page has structure - a title, sections,
prose columns, tables, key/value fields, a footer - and the answer to a
document question depends on that structure. This module segments the lines
into blocks, names each block's role, decides the reading order (column by
column when the page is multi-column), and exposes the key/value pairs a form
or receipt states.

Pure OCR in, a layout out: no image, no model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from organ.visual_core import OcrLine, OcrResult, OcrWord

_SECTION_RE = re.compile(r"^[A-Z0-9][A-Z0-9 .,'&()/–-]{2,60}:?$")
_KV_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9 .&/'()#-]{1,40}?)\s*[:=]\s*(.+)$")
_NUM_RE = re.compile(r"[\(\-+]?(?:\$|€|£|₹)?\s*\d[\d,]*(?:\.\d+)?\s*%?\)?")


@dataclass
class Block:
    kind: str  # title | section | text | table | key_value | footer
    lines: List[OcrLine] = field(default_factory=list)
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)
    column: int = 0

    @property
    def text(self) -> str:
        return " ".join(ln.text for ln in self.lines)

    @property
    def y0(self) -> int:
        return self.bbox[1]

    @property
    def height(self) -> int:
        return self.bbox[3]

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "text": self.text[:300],
                "bbox": list(self.bbox), "column": self.column,
                "lines": len(self.lines)}


@dataclass
class Layout:
    blocks: List[Block]
    columns: int
    page_width: int
    page_height: int
    reading_order: List[int] = field(default_factory=list)

    def ordered_blocks(self) -> List[Block]:
        return [self.blocks[i] for i in self.reading_order
                if 0 <= i < len(self.blocks)]

    def of_kind(self, kind: str) -> List[Block]:
        return [b for b in self.blocks if b.kind == kind]

    def summary(self) -> Dict[str, Any]:
        return {
            "columns": self.columns,
            "blocks": len(self.blocks),
            "kinds": {k: sum(1 for b in self.blocks if b.kind == k)
                      for k in sorted({b.kind for b in self.blocks})},
            "page": [self.page_width, self.page_height],
        }


def _median(xs: Sequence[float]) -> float:
    if not xs:
        return 0.0
    ys = sorted(xs)
    n = len(ys)
    return float(ys[n // 2]) if n % 2 else (ys[n // 2 - 1] + ys[n // 2]) / 2.0


def _row_groups(lines: Sequence[OcrLine]) -> List[List[OcrLine]]:
    """Lines sharing a horizontal band, top to bottom, left to right."""
    if not lines:
        return []
    tol = max(4.0, 0.6 * _median([max(1, ln.bbox[3]) for ln in lines]))
    ordered = sorted(lines, key=lambda ln: (ln.bbox[1] + ln.bbox[3] / 2.0, ln.bbox[0]))
    rows: List[List[OcrLine]] = []
    centres: List[float] = []
    for ln in ordered:
        yc = ln.bbox[1] + ln.bbox[3] / 2.0
        for i, cy in enumerate(centres):
            if abs(yc - cy) <= tol:
                rows[i].append(ln)
                centres[i] = (centres[i] * (len(rows[i]) - 1) + yc) / len(rows[i])
                break
        else:
            rows.append([ln])
            centres.append(yc)
    for row in rows:
        row.sort(key=lambda ln: ln.bbox[0])
    return rows


def _row_bbox(row: Sequence[OcrLine]) -> Tuple[int, int, int, int]:
    x0 = min(ln.bbox[0] for ln in row)
    y0 = min(ln.bbox[1] for ln in row)
    x1 = max(ln.bbox[0] + ln.bbox[2] for ln in row)
    y1 = max(ln.bbox[1] + ln.bbox[3] for ln in row)
    return x0, y0, max(0, x1 - x0), max(0, y1 - y0)


def _row_kind(text: str, n_numeric: int, words: int) -> str:
    stripped = text.strip()
    if not stripped:
        return "text"
    if _SECTION_RE.match(stripped) and words <= 8:
        return "section"
    if n_numeric >= 2:
        return "table"
    if _KV_RE.match(stripped) and words >= 2:
        return "key_value"
    return "text"


def analyze_layout(ocr: OcrResult, page_height: Optional[int] = None) -> Layout:
    """Segment an OCR result into typed blocks with a reading order."""
    lines = list(ocr.lines)
    if not lines:
        return Layout(blocks=[], columns=1, page_width=0, page_height=0)
    rows = _row_groups(lines)
    page_w = max(ln.bbox[0] + ln.bbox[2] for ln in lines)
    page_h = page_height or max(ln.bbox[1] + ln.bbox[3] for ln in lines)
    row_h = _median([max(1, _row_bbox(r)[3]) for r in rows]) or 1.0

    blocks: List[Block] = []
    cur: List[OcrLine] = []
    cur_box = (0, 0, 0, 0)

    def flush() -> None:
        nonlocal cur, cur_box
        if not cur:
            return
        text = " ".join(ln.text for ln in cur)
        numerics = sum(len(_NUM_RE.findall(ln.text)) for ln in cur)
        kind = _row_kind(text, numerics, len(text.split()))
        if len(cur) >= 2 and numerics >= 2:
            kind = "table"
        if cur_box[1] + cur_box[3] > 0.92 * page_h:
            kind = "footer"
        elif cur_box[1] < 0.08 * page_h and len(cur) <= 2 and kind == "text":
            kind = "title"
        blocks.append(Block(kind=kind, lines=list(cur), bbox=cur_box))
        cur = []
        cur_box = (0, 0, 0, 0)

    for row in rows:
        box = _row_bbox(row)
        if not cur:
            cur, cur_box = list(row), box
            continue
        gap = box[1] - (cur_box[1] + cur_box[3])
        prev_x0, prev_x1 = cur_box[0], cur_box[0] + cur_box[2]
        row_x0, row_x1 = box[0], box[0] + box[2]
        overlap = max(0, min(prev_x1, row_x1) - max(prev_x0, row_x0))
        disjoint = overlap == 0
        if gap > 1.6 * row_h or disjoint:
            flush()
            cur, cur_box = list(row), box
        else:
            cur.extend(row)
            x0 = min(cur_box[0], box[0])
            y0 = min(cur_box[1], box[1])
            x1 = max(cur_box[0] + cur_box[2], box[0] + box[2])
            y1 = max(cur_box[1] + cur_box[3], box[1] + box[3])
            cur_box = (x0, y0, x1 - x0, y1 - y0)
    flush()

    # Columns: two x-clusters that each hold several blocks is a 2-column page.
    left = [b for b in blocks if b.bbox[0] < page_w * 0.45]
    right = [b for b in blocks if b.bbox[0] >= page_w * 0.45]
    columns = 2 if len(left) >= 3 and len(right) >= 3 else 1
    for b in blocks:
        b.column = 0 if columns == 1 or b.bbox[0] < page_w * 0.45 else 1

    order = sorted(range(len(blocks)),
                   key=lambda i: (blocks[i].column, blocks[i].bbox[1], blocks[i].bbox[0]))
    return Layout(blocks=blocks, columns=columns, page_width=page_w,
                  page_height=page_h, reading_order=order)


def key_value_pairs(ocr: OcrResult) -> List[Dict[str, str]]:
    """Label/value pairs stated on one line or on adjacent lines."""
    rows = _row_groups(list(ocr.lines))
    pairs: List[Dict[str, str]] = []
    for i, row in enumerate(rows):
        text = " ".join(ln.text for ln in row).strip()
        # A label and its value can share a band ("Total   975.00").
        if len(row) >= 2 and _NUM_RE.fullmatch(row[-1].text.strip() or ""):
            label = " ".join(ln.text for ln in row[:-1]).strip().rstrip(":")
            if label and not _NUM_RE.search(label):
                pairs.append({"label": label, "value": row[-1].text.strip()})
                continue
        m = _KV_RE.match(text)
        if m and m.group(2).strip():
            pairs.append({"label": m.group(1).strip(),
                          "value": m.group(2).strip()})
            continue
        if (len(text.split()) <= 6 and not re.search(r"\d{4,}", text)
                and i + 1 < len(rows)):
            nxt = " ".join(ln.text for ln in rows[i + 1]).strip()
            if nxt and (_NUM_RE.search(nxt) or re.match(r"[A-Z]", nxt)):
                pairs.append({"label": text.rstrip(":"), "value": nxt})
    return pairs


def find_value(ocr: OcrResult, label_terms: Sequence[str]) -> Optional[Dict[str, str]]:
    """The key/value pair whose label best matches the asked terms."""
    terms = {t.lower() for t in label_terms if t}
    if not terms:
        return None
    best = None
    for pair in key_value_pairs(ocr):
        toks = set(re.findall(r"[a-z0-9]+", pair["label"].lower()))
        score = len(toks & terms)
        if score and (best is None or score > best[0]):
            best = (score, pair)
    return best[1] if best else None


_DATE_ANY_RE = re.compile(
    r"\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b|\b\d{4}[/.-]\d{1,2}[/.-]\d{1,2}\b"
    r"|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2},?\s+\d{2,4}\b",
    re.I)
_ADDRESS_CUE_RE = re.compile(
    r"\b(?:no\.?|lot|jalan|jln|taman|street|st\.|road|rd\.|avenue|ave|blvd|"
    r"building|bldg|floor|fl\.|suite|industrial|kawasan|persiaran|"
    r"\d{5}\b)\b", re.I)
_FIELD_STOP_RE = re.compile(
    r"\b(?:tel|fax|phone|date|cashier|document|invoice|receipt|reg\.?\s*:?|"
    r"cash bill|member|gst|sst|tax invoice|credit|debit)\b", re.I)
_AMOUNT_ANY_RE = re.compile(r"(?:\$|RM|MYR)?\s?\d{1,6}[.,]\d{2}\b", re.I)


def _fix_confusables(text: str) -> str:
    """Repair the digit/letter swaps receipts OCR makes in legal names."""
    out = re.sub(r"\bSDN\s*[8B]\s*H\s*[D0]\b", "SDN BHD", text, flags=re.I)
    out = re.sub(r"\b[8B]\s*HD\b", "BHD", out)
    out = re.sub(r"\bSDN\b\.?", "SDN", out, flags=re.I)
    return re.sub(r"\s+", " ", out).strip()


def receipt_fields(ocr: OcrResult) -> Dict[str, str]:
    """Company, address, date and total of a receipt, read from its layout.

    The receipt is a form with a fixed shape: the merchant's name near the top,
    its address under it, then metadata and the totals at the bottom. Fields
    are read by position and label, not by a benchmark's answer key.
    """
    rows = [" ".join(ln.text for ln in row).strip()
            for row in _row_groups(list(ocr.lines))]
    rows = [r for r in rows if r]
    out = {"company": "", "address": "", "date": "", "total": ""}
    if not rows:
        return out

    company_idx = None
    best_score = -1e9
    for i, text in enumerate(rows[:8]):
        letters = len(re.findall(r"[A-Za-z]", text))
        if letters < 4 or _FIELD_STOP_RE.search(text):
            continue
        if len(_AMOUNT_ANY_RE.findall(text)) >= 2:
            continue
        # The merchant name is a lettered line near the top; an address line
        # is lettered too, so cue words and digits count against it.
        score = (letters - 2.0 * len(_ADDRESS_CUE_RE.findall(text))
                 - 0.5 * len(re.findall(r"\d", text)) - 0.1 * i)
        if score > best_score:
            best_score = score
            company_idx = i
    if company_idx is not None:
        company = _fix_confusables(rows[company_idx])
        company = re.sub(r"\s*[\(\[]?\s*co\.?\s*reg.*$", "", company, flags=re.I)
        out["company"] = company.strip(" ,;-")

    start = (company_idx + 1) if company_idx is not None else 0
    addr: List[str] = []
    for text in rows[start:start + 7]:
        if _FIELD_STOP_RE.search(text):
            break
        if _ADDRESS_CUE_RE.search(text) or (addr and re.search(r"\d", text)):
            addr.append(text.strip(" ,;"))
        elif addr and ("," in text or text.isupper()):
            addr.append(text.strip(" ,;"))
        elif addr:
            break
    out["address"] = ", ".join(a for a in addr if a)

    for text in rows[:12]:
        m = _DATE_ANY_RE.search(text)
        if m:
            out["date"] = m.group(0)
            break

    total = ""
    for text in reversed(rows):
        if re.search(r"\b(?:total|rounded|amount due|balance|grand)\b", text, re.I):
            amounts = _AMOUNT_ANY_RE.findall(text)
            if amounts:
                total = amounts[-1].strip()
                break
    if not total:
        for text in reversed(rows):
            amounts = _AMOUNT_ANY_RE.findall(text)
            if amounts:
                total = amounts[-1].strip()
                break
    out["total"] = total
    return out
