# Proven in proofs/RebarAttest.lean
# Proven in proofs/RebarWriter.lean
"""Executive SVG charting, ledger reconciliation, and attested business report export."""
from __future__ import annotations

import html
import json
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping, Sequence

from organ.graph.report_verifier import verify_report_attestation
from organ.graph.turn_graph import TurnGraph

_PREFIX_UNITS = frozenset("$€£¥₹")
_SERIES_PALETTE = (
    "#1e3a8a",  # executive navy
    "#0d9488",  # teal
    "#d97706",  # amber
    "#7c3aed",  # violet
    "#dc2626",  # crimson
    "#2563eb",  # royal blue
)
_FONT_STACK = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _trim_decimal(val: float, places: int = 1) -> str:
    formatted = f"{val:.{places}f}"
    if "." in formatted:
        formatted = formatted.rstrip("0").rstrip(".")
    return formatted


def format_metric(value: float, unit: str = "$") -> str:
    """Format numeric values cleanly for executive charts (e.g. `$1.2M`, `14.5%`)."""
    sign = "-" if value < 0 else ""
    abs_val = abs(float(value))

    if unit == "%":
        return f"{sign}{_trim_decimal(abs_val, 1)}%"

    prefix = unit if unit in _PREFIX_UNITS else ""
    suffix = "" if (not unit or unit in _PREFIX_UNITS) else f" {unit}"

    if abs_val >= 1_000_000_000:
        num = _trim_decimal(abs_val / 1_000_000_000, 1) + "B"
    elif abs_val >= 1_000_000:
        num = _trim_decimal(abs_val / 1_000_000, 1) + "M"
    elif abs_val >= 1_000:
        num = _trim_decimal(abs_val / 1_000, 1) + "K"
    elif abs_val == int(abs_val):
        num = str(int(abs_val))
    else:
        num = _trim_decimal(abs_val, 2)

    return f"{sign}{prefix}{num}{suffix}"


def _source_attr(source_nodes: Sequence[str], idx: int) -> str:
    if idx < len(source_nodes) and source_nodes[idx]:
        return f' data-source-node="{_esc(source_nodes[idx])}"'
    return ""


def render_bar_svg(
    title: str,
    labels: Sequence[str],
    values: Sequence[float],
    *,
    source_nodes: Sequence[str] = (),
    unit: str = "$",
) -> str:
    """Render a crisp, zero-dependency executive SVG bar chart with provenance attributes."""
    width, height = 720, 400
    pad_l, pad_r, pad_t, pad_b = 76, 32, 64, 68
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    n = min(len(labels), len(values))
    vals = [float(values[i]) for i in range(n)]
    lbls = [str(labels[i]) for i in range(n)]

    max_v = max(vals + [0.0]) if vals else 1.0
    min_v = min(vals + [0.0]) if vals else 0.0
    if max_v == min_v:
        max_v = min_v + 1.0
    span = max_v - min_v

    def y_of(v: float) -> float:
        return pad_t + plot_h * (max_v - v) / span

    zero_y = y_of(0.0)

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{_esc(title)}" '
        f'style="font-family:{_FONT_STACK};background:#ffffff;">',
        f'  <rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" rx="8"/>',
        f'  <text x="{pad_l}" y="36" font-size="18" font-weight="600" fill="#0f172a">{_esc(title)}</text>',
    ]

    # Horizontal gridlines (4 ticks)
    for step in range(5):
        tick_v = min_v + span * step / 4.0
        ty = y_of(tick_v)
        parts.append(
            f'  <line x1="{pad_l}" y1="{ty:.1f}" x2="{width - pad_r}" y2="{ty:.1f}" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'  <text x="{pad_l - 10}" y="{ty + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#64748b">{_esc(format_metric(tick_v, unit))}</text>'
        )

    # Baseline
    parts.append(
        f'  <line x1="{pad_l}" y1="{zero_y:.1f}" x2="{width - pad_r}" y2="{zero_y:.1f}" '
        f'stroke="#94a3b8" stroke-width="1.5"/>'
    )

    if n > 0:
        slot_w = plot_w / n
        bar_w = max(14.0, min(64.0, slot_w * 0.58))
        for i in range(n):
            v = vals[i]
            cx = pad_l + slot_w * (i + 0.5)
            bx = cx - bar_w / 2.0
            vy = y_of(v)
            by = min(zero_y, vy)
            bh = max(1.0, abs(zero_y - vy))
            fill = "#1e3a8a" if v >= 0 else "#dc2626"
            s_attr = _source_attr(source_nodes, i)
            val_text = format_metric(v, unit)
            label_y = (by - 6.0) if v >= 0 else (by + bh + 14.0)

            parts.append(f'  <g class="bar-item"{s_attr}>')
            parts.append(
                f'    <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
                f'rx="3" fill="{fill}"{s_attr}><title>{_esc(lbls[i])}: {_esc(val_text)}</title></rect>'
            )
            parts.append(
                f'    <text x="{cx:.1f}" y="{label_y:.1f}" text-anchor="middle" '
                f'font-size="11" font-weight="600" fill="#1e293b">{_esc(val_text)}</text>'
            )
            parts.append(
                f'    <text x="{cx:.1f}" y="{height - pad_b + 22}" text-anchor="middle" '
                f'font-size="12" fill="#334155">{_esc(lbls[i])}</text>'
            )
            parts.append("  </g>")

    parts.append("</svg>")
    return "\n".join(parts)


def render_line_svg(
    title: str,
    x_labels: Sequence[str],
    series: dict[str, list[float]],
    *,
    unit: str = "$",
    source_nodes: Mapping[str, Sequence[str]] | Sequence[str] = (),
) -> str:
    """Render a crisp, zero-dependency executive SVG multi-series line chart."""
    width, height = 720, 420
    pad_l, pad_r, pad_t, pad_b = 76, 32, 76, 68
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_vals = [float(v) for pts in series.values() for v in pts]
    max_v = max(all_vals) if all_vals else 1.0
    min_v = min(all_vals) if all_vals else 0.0
    if max_v == min_v:
        max_v = min_v + 1.0
    # Add 8% headroom
    margin = (max_v - min_v) * 0.08
    max_v += margin
    min_v = min(0.0, min_v) if min_v >= 0 else (min_v - margin)
    span = max_v - min_v

    def y_of(v: float) -> float:
        return pad_t + plot_h * (max_v - v) / span

    n_x = len(x_labels)

    def x_of(idx: int) -> float:
        if n_x <= 1:
            return pad_l + plot_w / 2.0
        return pad_l + plot_w * idx / (n_x - 1)

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{_esc(title)}" '
        f'style="font-family:{_FONT_STACK};background:#ffffff;">',
        f'  <rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" rx="8"/>',
        f'  <text x="{pad_l}" y="34" font-size="18" font-weight="600" fill="#0f172a">{_esc(title)}</text>',
    ]

    # Legend
    lx = pad_l
    for s_idx, name in enumerate(series.keys()):
        color = _SERIES_PALETTE[s_idx % len(_SERIES_PALETTE)]
        parts.append(f'  <rect x="{lx}" y="48" width="12" height="12" rx="2" fill="{color}"/>')
        parts.append(
            f'  <text x="{lx + 18}" y="58" font-size="12" fill="#334155">{_esc(name)}</text>'
        )
        lx += max(90, len(name) * 8 + 34)

    # Gridlines
    for step in range(5):
        tick_v = min_v + span * step / 4.0
        ty = y_of(tick_v)
        parts.append(
            f'  <line x1="{pad_l}" y1="{ty:.1f}" x2="{width - pad_r}" y2="{ty:.1f}" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'  <text x="{pad_l - 10}" y="{ty + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#64748b">{_esc(format_metric(tick_v, unit))}</text>'
        )

    # X labels
    for i, xl in enumerate(x_labels):
        px = x_of(i)
        parts.append(
            f'  <text x="{px:.1f}" y="{height - pad_b + 24}" text-anchor="middle" '
            f'font-size="12" fill="#334155">{_esc(xl)}</text>'
        )

    # Series lines and points
    for s_idx, (name, pts) in enumerate(series.items()):
        color = _SERIES_PALETTE[s_idx % len(_SERIES_PALETTE)]
        s_nodes: Sequence[str] = (
            source_nodes.get(name, ())
            if isinstance(source_nodes, Mapping)
            else source_nodes
        )
        coords = [f"{x_of(i):.1f},{y_of(float(v)):.1f}" for i, v in enumerate(pts)]
        if coords:
            parts.append(
                f'  <polyline fill="none" stroke="{color}" stroke-width="2.5" '
                f'stroke-linejoin="round" stroke-linecap="round" points="{" ".join(coords)}"/>'
            )
        for i, v in enumerate(pts):
            px, py = x_of(i), y_of(float(v))
            s_attr = _source_attr(s_nodes, i)
            val_text = format_metric(float(v), unit)
            parts.append(
                f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="#ffffff" '
                f'stroke="{color}" stroke-width="2.5"{s_attr}>'
                f'<title>{_esc(name)}: {_esc(val_text)}</title></circle>'
            )

    parts.append("</svg>")
    return "\n".join(parts)


def render_waterfall_svg(
    title: str,
    steps: Sequence[tuple[str, float]],
    *,
    unit: str = "$",
    source_nodes: Sequence[str] = (),
) -> str:
    """Render a P&L bridge waterfall SVG with positive, negative, and total bars."""
    width, height = 740, 420
    pad_l, pad_r, pad_t, pad_b = 76, 32, 64, 72
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    # Build bar geometry: (label, start, end, display_val, bar_type, source_idx)
    bars: list[tuple[str, float, float, float, str, int]] = []
    running = 0.0
    has_explicit_total = False

    for i, (raw_label, raw_val) in enumerate(steps):
        label = str(raw_label)
        val = float(raw_val)
        lower_lbl = label.strip().lower()
        is_last = i == len(steps) - 1
        is_total_name = any(tok in lower_lbl for tok in ("total", "net", "subtotal", "ebitda"))

        if i == 0:
            bars.append((label, 0.0, val, val, "total", i))
            running = val
        elif is_last and (is_total_name or abs(val - running) < 1e-6):
            bars.append((label, 0.0, val, val, "total", i))
            running = val
            has_explicit_total = True
        elif is_total_name:
            bars.append((label, 0.0, val, val, "total", i))
            running = val
            has_explicit_total = True
        else:
            start = running
            end = running + val
            btype = "positive" if val >= 0 else "negative"
            bars.append((label, start, end, val, btype, i))
            running = end

    if bars and not has_explicit_total and len(bars) > 1:
        bars.append(("Total", 0.0, running, running, "total", len(steps)))

    extremes = [0.0]
    for _, s, e, _, _, _ in bars:
        extremes.extend([s, e])
    max_v = max(extremes)
    min_v = min(extremes)
    if max_v == min_v:
        max_v = min_v + 1.0
    span = max_v - min_v

    def y_of(v: float) -> float:
        return pad_t + plot_h * (max_v - v) / span

    zero_y = y_of(0.0)
    color_map = {"positive": "#16a34a", "negative": "#dc2626", "total": "#1e3a8a"}

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{_esc(title)}" '
        f'style="font-family:{_FONT_STACK};background:#ffffff;">',
        f'  <rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" rx="8"/>',
        f'  <text x="{pad_l}" y="36" font-size="18" font-weight="600" fill="#0f172a">{_esc(title)}</text>',
    ]

    for step in range(5):
        tick_v = min_v + span * step / 4.0
        ty = y_of(tick_v)
        parts.append(
            f'  <line x1="{pad_l}" y1="{ty:.1f}" x2="{width - pad_r}" y2="{ty:.1f}" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'  <text x="{pad_l - 10}" y="{ty + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#64748b">{_esc(format_metric(tick_v, unit))}</text>'
        )

    parts.append(
        f'  <line x1="{pad_l}" y1="{zero_y:.1f}" x2="{width - pad_r}" y2="{zero_y:.1f}" '
        f'stroke="#94a3b8" stroke-width="1.5"/>'
    )

    n = len(bars)
    if n > 0:
        slot_w = plot_w / n
        bar_w = max(16.0, min(64.0, slot_w * 0.56))
        prev_end_y: float | None = None
        prev_right_x: float | None = None

        for idx, (label, start, end, disp_val, btype, s_idx) in enumerate(bars):
            cx = pad_l + slot_w * (idx + 0.5)
            bx = cx - bar_w / 2.0
            y1, y2 = y_of(start), y_of(end)
            by = min(y1, y2)
            bh = max(2.0, abs(y2 - y1))
            fill = color_map[btype]
            s_attr = _source_attr(source_nodes, s_idx)
            val_text = format_metric(disp_val, unit)
            if btype == "positive" and not val_text.startswith("+"):
                val_text = "+" + val_text

            if prev_end_y is not None and prev_right_x is not None:
                parts.append(
                    f'  <line x1="{prev_right_x:.1f}" y1="{prev_end_y:.1f}" '
                    f'x2="{bx:.1f}" y2="{prev_end_y:.1f}" '
                    f'stroke="#cbd5e1" stroke-width="1" stroke-dasharray="3,3"/>'
                )

            parts.append(f'  <g class="waterfall-item" data-bar-type="{btype}"{s_attr}>')
            parts.append(
                f'    <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
                f'rx="3" fill="{fill}" data-bar-type="{btype}"{s_attr}>'
                f'<title>{_esc(label)}: {_esc(val_text)}</title></rect>'
            )
            parts.append(
                f'    <text x="{cx:.1f}" y="{by - 6.0:.1f}" text-anchor="middle" '
                f'font-size="11" font-weight="600" fill="#1e293b">{_esc(val_text)}</text>'
            )
            parts.append(
                f'    <text x="{cx:.1f}" y="{height - pad_b + 22}" text-anchor="middle" '
                f'font-size="12" fill="#334155">{_esc(label)}</text>'
            )
            parts.append("  </g>")

            prev_end_y = y2
            prev_right_x = bx + bar_w

    parts.append("</svg>")
    return "\n".join(parts)


def _norm_key(row: Mapping[str, Any]) -> tuple[str, str]:
    ref = str(row.get("ref") or row.get("invoice_id") or row.get("id") or "").strip().lower()
    vendor = str(row.get("vendor") or row.get("counterparty") or row.get("merchant") or "").strip().lower()
    return ref, vendor


def _norm_amount(row: Mapping[str, Any]) -> Decimal:
    raw = row.get("amount", 0)
    try:
        return Decimal(str(raw)).quantize(Decimal("0.01"))
    except (InvalidOperation, ValueError):
        return Decimal("0.00")


def reconcile_ledger(
    invoices: Sequence[dict[str, Any]],
    bank_rows: Sequence[dict[str, Any]],
    graph: TurnGraph,
    *,
    for_: str = "",
    move: str = "business_report",
) -> dict[str, Any]:
    """Reconcile invoices against bank rows and commit matches/misses to TurnGraph."""
    matched: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    unmatched_invoices: list[dict[str, Any]] = []
    miss_node_ids: list[str] = []
    evidence_node_ids: list[str] = []

    # 1. Detect duplicate invoices by (ref or vendor, amount)
    seen_inv: set[tuple[str, Decimal]] = set()
    unique_invoices: list[dict[str, Any]] = []
    for inv in invoices:
        ref, vendor = _norm_key(inv)
        amt = _norm_amount(inv)
        ident = ref or vendor
        sig = (ident, amt)
        if ident and sig in seen_inv:
            duplicates.append({"source": "invoice", "record": dict(inv), "key": ident, "amount": float(amt)})
            mid = graph.add(
                "miss",
                {
                    "subtype": "ledger_duplicate",
                    "source": "invoice",
                    "key": ident,
                    "amount": float(amt),
                },
                move=move,
                for_=for_,
                reason=f"duplicate invoice detected for {ident} ({amt})",
            )
            miss_node_ids.append(mid)
        else:
            if ident:
                seen_inv.add(sig)
            unique_invoices.append(inv)

    # 2. Detect duplicate bank rows by (ref or vendor, amount)
    seen_bank: set[tuple[str, Decimal]] = set()
    available_bank: list[tuple[int, dict[str, Any], str, str, Decimal]] = []
    for idx, brow in enumerate(bank_rows):
        ref, vendor = _norm_key(brow)
        amt = _norm_amount(brow)
        ident = ref or vendor
        sig = (ident, amt)
        if ident and sig in seen_bank:
            duplicates.append({"source": "bank", "record": dict(brow), "key": ident, "amount": float(amt)})
            mid = graph.add(
                "miss",
                {
                    "subtype": "ledger_duplicate",
                    "source": "bank",
                    "key": ident,
                    "amount": float(amt),
                },
                move=move,
                for_=for_,
                reason=f"duplicate bank row detected for {ident} ({amt})",
            )
            miss_node_ids.append(mid)
        else:
            if ident:
                seen_bank.add(sig)
            available_bank.append((idx, brow, ref, vendor, amt))

    used_bank_indices: set[int] = set()

    # 3. Match invoices to bank rows
    for inv in unique_invoices:
        inv_ref, inv_vendor = _norm_key(inv)
        inv_amt = _norm_amount(inv)

        exact_match: tuple[int, dict[str, Any], str, str, Decimal] | None = None
        mismatch_candidate: tuple[int, dict[str, Any], str, str, Decimal] | None = None

        for entry in available_bank:
            b_idx, _brow, b_ref, b_vendor, b_amt = entry
            if b_idx in used_bank_indices:
                continue
            key_matches = (inv_ref and b_ref and inv_ref == b_ref) or (
                not (inv_ref and b_ref) and inv_vendor and b_vendor and inv_vendor == b_vendor
            )
            if not key_matches:
                continue
            if inv_amt == b_amt:
                exact_match = entry
                break
            if mismatch_candidate is None:
                mismatch_candidate = entry

        if exact_match is not None:
            b_idx, brow, _b_ref, _b_vendor, b_amt = exact_match
            used_bank_indices.add(b_idx)
            matched.append({"invoice": dict(inv), "bank_row": dict(brow), "amount": float(b_amt)})
        elif mismatch_candidate is not None:
            b_idx, brow, _b_ref, _b_vendor, b_amt = mismatch_candidate
            used_bank_indices.add(b_idx)
            ident = inv_ref or inv_vendor
            mismatches.append(
                {
                    "key": ident,
                    "invoice_amount": float(inv_amt),
                    "bank_amount": float(b_amt),
                    "invoice": dict(inv),
                    "bank_row": dict(brow),
                }
            )
            mid = graph.add(
                "miss",
                {
                    "subtype": "ledger_amount_mismatch",
                    "key": ident,
                    "invoice_amount": float(inv_amt),
                    "bank_amount": float(b_amt),
                },
                move=move,
                for_=for_,
                reason=f"amount mismatch for {ident}: invoice {inv_amt} vs bank {b_amt}",
            )
            miss_node_ids.append(mid)
        else:
            ident = inv_ref or inv_vendor or "unknown"
            unmatched_invoices.append(dict(inv))
            mid = graph.add(
                "miss",
                {
                    "subtype": "ledger_unmatched_invoice",
                    "key": ident,
                    "amount": float(inv_amt),
                },
                move=move,
                for_=for_,
                reason=f"unmatched invoice {ident} ({inv_amt})",
            )
            miss_node_ids.append(mid)

    unmatched_bank_rows = [
        dict(brow) for b_idx, brow, _r, _v, _a in available_bank if b_idx not in used_bank_indices
    ]

    matched_total = sum((Decimal(str(m["amount"])) for m in matched), Decimal("0.00"))

    eid = graph.add(
        "evidence",
        {
            "subtype": "ledger_reconciliation",
            "matched_count": len(matched),
            "matched_total": float(matched_total),
            "duplicate_count": len(duplicates),
            "mismatch_count": len(mismatches),
            "unmatched_invoice_count": len(unmatched_invoices),
            "unmatched_bank_count": len(unmatched_bank_rows),
        },
        move=move,
        for_=for_,
        reason=f"reconciled {len(matched)} ledger entries totaling {matched_total}",
    )
    evidence_node_ids.append(eid)

    return {
        "matched": matched,
        "duplicates": duplicates,
        "mismatches": mismatches,
        "unmatched_invoices": unmatched_invoices,
        "unmatched_bank_rows": unmatched_bank_rows,
        "matched_total": float(matched_total),
        "evidence_node_ids": evidence_node_ids,
        "miss_node_ids": miss_node_ids,
    }


def _inline_markdown(text: str) -> str:
    escaped = _esc(text)
    out: list[str] = []
    i = 0
    n = len(escaped)
    while i < n:
        if escaped[i : i + 2] == "**":
            end = escaped.find("**", i + 2)
            if end != -1:
                out.append(f"<strong>{escaped[i + 2 : end]}</strong>")
                i = end + 2
                continue
        if escaped[i] == "`":
            end = escaped.find("`", i + 1)
            if end != -1:
                out.append(f"<code>{escaped[i + 1 : end]}</code>")
                i = end + 1
                continue
        out.append(escaped[i])
        i += 1
    return "".join(out)


def _markdown_to_html(md: str) -> str:
    lines = md.splitlines()
    blocks: list[str] = []
    in_list = False

    def close_list() -> None:
        nonlocal in_list
        if in_list:
            blocks.append("</ul>")
            in_list = False

    for raw in lines:
        line = raw.strip()
        if not line:
            close_list()
            continue
        if line.startswith("### "):
            close_list()
            blocks.append(f"<h3>{_inline_markdown(line[4:])}</h3>")
        elif line.startswith("## "):
            close_list()
            blocks.append(f"<h2>{_inline_markdown(line[3:])}</h2>")
        elif line.startswith("# "):
            close_list()
            blocks.append(f"<h1>{_inline_markdown(line[2:])}</h1>")
        elif line.startswith("- ") or line.startswith("* "):
            if not in_list:
                blocks.append("<ul>")
                in_list = True
            blocks.append(f"  <li>{_inline_markdown(line[2:])}</li>")
        else:
            close_list()
            blocks.append(f"<p>{_inline_markdown(line)}</p>")

    close_list()
    return "\n".join(blocks)


def export_auditable_report(
    title: str,
    body_markdown: str,
    charts_svg: Sequence[str],
    graph: TurnGraph,
    *,
    for_: str = "",
    move: str = "business_report",
) -> tuple[bool, str, dict[str, Any]]:
    """Verify report attestation over TurnGraph before emitting an executive HTML report."""
    ok, attest_node_ids, attest_summary = verify_report_attestation(
        body_markdown,
        graph,
        for_=for_,
        move=move,
    )
    if not ok:
        info = {
            "status": "blocked",
            "attestation": attest_summary,
            "miss_node_ids": attest_node_ids,
            "evidence_node_ids": [],
        }
        return False, "", info

    live_evidence: list[tuple[str, dict[str, Any]]] = [
        (nid, node)
        for nid, node in graph.nodes(live_only=True).items()
        if node.get("kind") == "evidence"
    ]

    audit_rows: list[str] = []
    for nid, node in live_evidence:
        data_json = json.dumps(node.get("data", {}), sort_keys=True, default=str)
        reason = node.get("reason", "")
        node_move = node.get("move", "")
        audit_rows.append(
            "<tr>"
            f"<td><code>{_esc(nid)}</code></td>"
            f"<td>{_esc(node_move)}</td>"
            f"<td>{_esc(reason)}</td>"
            f"<td><code>{_esc(data_json)}</code></td>"
            "</tr>"
        )

    charts_html = "\n".join(f'<div class="chart-card">{svg}</div>' for svg in charts_svg)
    body_html = _markdown_to_html(body_markdown)

    html_report = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{_esc(title)}</title>
<style>
  body {{ font-family: {_FONT_STACK}; color: #0f172a; max-width: 960px; margin: 32px auto; padding: 0 24px; line-height: 1.6; }}
  header {{ border-bottom: 2px solid #1e3a8a; padding-bottom: 12px; margin-bottom: 24px; }}
  .badge {{ display: inline-block; background: #dcfce7; color: #166534; font-weight: 600; font-size: 12px; padding: 2px 10px; border-radius: 999px; }}
  .chart-card {{ border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; margin: 16px 0; background: #ffffff; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 12px; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 8px; text-align: left; vertical-align: top; }}
  th {{ background: #f8fafc; }}
  code {{ background: #f1f5f9; padding: 1px 4px; border-radius: 4px; font-size: 12px; }}
</style>
</head>
<body>
<header>
  <h1>{_esc(title)}</h1>
  <span class="badge">ATTESTED ({attest_summary["attested_count"]}/{attest_summary["total_figures"]} figures verified)</span>
</header>
<main class="report-body">
{body_html}
</main>
<section class="charts">
{charts_html}
</section>
<section class="audit-trail">
  <h2>Audit Trail Appendix</h2>
  <p>Attestation Status: <strong>{attest_summary["status"].upper()}</strong></p>
  <table>
    <thead>
      <tr><th>Node ID</th><th>Move</th><th>Reason</th><th>Data</th></tr>
    </thead>
    <tbody>
      {"".join(audit_rows)}
    </tbody>
  </table>
</section>
</body>
</html>"""

    info = {
        "status": "attested",
        "attestation": attest_summary,
        "attestation_node_ids": attest_node_ids,
        "evidence_node_ids": [nid for nid, _ in live_evidence],
    }
    return True, html_report, info
