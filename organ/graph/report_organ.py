# Proven in proofs/RebarWriter.lean
"""Charts and cited Markdown/HTML report organ bound to TurnGraph."""
from __future__ import annotations

import html
from typing import Any

from organ.graph.turn_graph import TurnGraph


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def svg_bar_chart(
    series: list[tuple[str, float]],
    title: str = "",
    width: int = 560,
    height: int = 240,
) -> str:
    """Render a clean inline SVG bar chart from bound (label, value) pairs."""
    if not series:
        raise ValueError("empty_series")
    pad_left, pad_right, pad_top, pad_bottom = 50, 20, 36, 40
    plot_w = max(1, width - pad_left - pad_right)
    plot_h = max(1, height - pad_top - pad_bottom)

    values = [float(v) for _, v in series]
    max_v = max(max(values), 0.0)
    min_v = min(min(values), 0.0)
    span = max(max_v - min_v, 1e-9)

    n = len(series)
    slot_w = plot_w / n
    bar_w = max(4.0, slot_w * 0.65)
    zero_y = pad_top + (max_v / span) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title or "Bar Chart")}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
    ]
    if title:
        parts.append(
            f'<text x="{width / 2:.1f}" y="20" text-anchor="middle" '
            f'font-family="sans-serif" font-size="14" font-weight="bold">{_esc(title)}</text>'
        )
    parts.append(
        f'<line x1="{pad_left}" y1="{zero_y:.1f}" x2="{width - pad_right}" '
        f'y2="{zero_y:.1f}" stroke="#888888" stroke-width="1"/>'
    )

    for idx, (label, val) in enumerate(series):
        v = float(val)
        bar_h = abs(v) / span * plot_h
        x = pad_left + idx * slot_w + (slot_w - bar_w) / 2.0
        y = zero_y - bar_h if v >= 0 else zero_y
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" '
            f'height="{max(bar_h, 1.0):.1f}" fill="#3b82f6"/>'
        )
        cx = x + bar_w / 2.0
        parts.append(
            f'<text x="{cx:.1f}" y="{height - 12}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="10">{_esc(label)}</text>'
        )
        val_y = y - 4 if v >= 0 else y + bar_h + 10
        parts.append(
            f'<text x="{cx:.1f}" y="{val_y:.1f}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="10">{v:.2f}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def svg_line_chart(
    series: list[tuple[str, float]],
    title: str = "",
    width: int = 560,
    height: int = 240,
) -> str:
    """Render a clean inline SVG line chart from bound (label, value) pairs."""
    if not series:
        raise ValueError("empty_series")
    pad_left, pad_right, pad_top, pad_bottom = 50, 20, 36, 40
    plot_w = max(1, width - pad_left - pad_right)
    plot_h = max(1, height - pad_top - pad_bottom)

    values = [float(v) for _, v in series]
    max_v = max(values)
    min_v = min(values)
    span = max(max_v - min_v, 1e-9)

    n = len(series)
    coords: list[tuple[float, float, str, float]] = []
    for idx, (label, val) in enumerate(series):
        v = float(val)
        x = pad_left + (idx / max(n - 1, 1)) * plot_w
        y = pad_top + ((max_v - v) / span) * plot_h
        coords.append((x, y, str(label), v))

    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in coords)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title or "Line Chart")}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
    ]
    if title:
        parts.append(
            f'<text x="{width / 2:.1f}" y="20" text-anchor="middle" '
            f'font-family="sans-serif" font-size="14" font-weight="bold">{_esc(title)}</text>'
        )
    parts.append(
        f'<polyline fill="none" stroke="#10b981" stroke-width="2" points="{pts}"/>'
    )
    for x, y, label, v in coords:
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="#047857"/>')
        parts.append(
            f'<text x="{x:.1f}" y="{height - 12}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="10">{_esc(label)}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def mermaid_from_graph(graph: TurnGraph) -> str:
    """Build a Mermaid flowchart TD from live TurnGraph nodes."""
    lines = ["flowchart TD"]
    nodes = graph.nodes(live_only=True)
    for nid, node in nodes.items():
        kind = node["kind"]
        label = node["data"].get("op") or node["data"].get("text") or kind
        safe_label = str(label).replace('"', "'")[:40]
        lines.append(f'    {nid}["{nid}: {kind} ({safe_label})"]')
        for parent in node.get("parents", []):
            if parent in nodes:
                lines.append(f"    {parent} --> {nid}")
        for_id = node.get("for")
        if for_id and for_id in nodes:
            lines.append(f"    {for_id} -.-> {nid}")
    return "\n".join(lines)


def extract_bound_series(
    graph: TurnGraph,
    node_id: str | None = None,
    x_key: str = "month",
    y_key: str = "balance",
) -> list[tuple[str, float]]:
    """Extract (label, value) series strictly from live TurnGraph nodes."""
    nodes = graph.nodes(live_only=True)
    candidates = [nodes[node_id]] if (node_id and node_id in nodes) else list(nodes.values())

    for node in candidates:
        data = node["data"]
        if data.get("kind") == "table" and isinstance(data.get("rows"), list):
            rows = data["rows"]
            if rows and x_key in rows[0] and y_key in rows[0]:
                return [(str(r[x_key]), float(r[y_key])) for r in rows]

    series: list[tuple[str, float]] = []
    for node in candidates:
        if node["kind"] == "value":
            num = node["data"].get("numeric")
            if isinstance(num, (int, float)):
                label = node["data"].get("op") or node["id"]
                series.append((f"{label}:{node['id']}", float(num)))
    if not series:
        raise ValueError("no_bound_numeric_data")
    return series


def _render_table_md(columns: list[str], rows: list[dict[str, Any]]) -> str:
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    body = ["| " + " | ".join(str(r.get(c, "")) for c in columns) + " |" for r in rows]
    return "\n".join([header, sep, *body])


def _render_table_html(columns: list[str], rows: list[dict[str, Any]]) -> str:
    ths = "".join(f"<th>{_esc(c)}</th>" for c in columns)
    trs = []
    for r in rows:
        tds = "".join(f"<td>{_esc(r.get(c, ''))}</td>" for c in columns)
        trs.append(f"<tr>{tds}</tr>")
    return f"<table><thead><tr>{ths}</tr></thead><tbody>{''.join(trs)}</tbody></table>"


def compose_report(
    graph: TurnGraph,
    title: str = "Analysis Report",
    fmt: str = "markdown",
) -> str:
    """Compose a cited Markdown or HTML report from TurnGraph nodes with [S#] provenance."""
    if fmt not in ("markdown", "html"):
        raise ValueError(f"unsupported_format: {fmt}")

    nodes = graph.nodes(live_only=True)
    cited_nodes = [
        n for n in nodes.values()
        if n["kind"] in ("evidence", "value") and n["data"].get("status") == "done"
    ]
    citations: dict[str, str] = {
        n["id"]: f"S{idx}" for idx, n in enumerate(cited_nodes, start=1)
    }

    summary_lines: list[str] = []
    tables: list[tuple[str, list[str], list[dict[str, Any]], str]] = []
    for n in cited_nodes:
        tag = citations[n["id"]]
        d = n["data"]
        if d.get("kind") == "table" and isinstance(d.get("rows"), list):
            tables.append((d.get("title", "Table"), d.get("columns", []), d["rows"], tag))
        text = d.get("text") or d.get("value") or ""
        if text:
            summary_lines.append(f"{text} [{tag}]")

    svg_chart = ""
    try:
        series = extract_bound_series(graph)
        svg_chart = svg_bar_chart(series, title=f"{title} — Bound Metrics")
    except ValueError:
        svg_chart = ""

    mermaid = mermaid_from_graph(graph)

    if fmt == "markdown":
        out = [f"# {title}", "", "## Summary"]
        out.extend(f"- {line}" for line in summary_lines) if summary_lines else out.append("- No findings.")
        for t_title, cols, rows, tag in tables:
            out.extend(["", f"## {t_title} [{tag}]", "", _render_table_md(cols, rows)])
        if svg_chart:
            out.extend(["", "## Chart", "", svg_chart])
        out.extend(["", "## Provenance Graph", "", "```mermaid", mermaid, "```", "", "## Sources"])
        for n in cited_nodes:
            tag = citations[n["id"]]
            desc = n["data"].get("text") or n["data"].get("value") or n["kind"]
            out.append(f"- [{tag}] `{n['id']}` ({n['kind']}): {desc}")
        return "\n".join(out)

    # HTML format
    html_parts = [
        f"<h1>{_esc(title)}</h1>",
        "<h2>Summary</h2>",
        "<ul>" + "".join(f"<li>{_esc(line)}</li>" for line in summary_lines) + "</ul>",
    ]
    for t_title, cols, rows, tag in tables:
        html_parts.append(f"<h2>{_esc(t_title)} [{_esc(tag)}]</h2>")
        html_parts.append(_render_table_html(cols, rows))
    if svg_chart:
        html_parts.append("<h2>Chart</h2>")
        html_parts.append(svg_chart)
    html_parts.append("<h2>Provenance Graph</h2>")
    html_parts.append(f'<pre class="mermaid">{_esc(mermaid)}</pre>')
    html_parts.append("<h2>Sources</h2><ul>")
    for n in cited_nodes:
        tag = citations[n["id"]]
        desc = n["data"].get("text") or n["data"].get("value") or n["kind"]
        html_parts.append(f"<li>[{_esc(tag)}] <code>{_esc(n['id'])}</code> ({_esc(n['kind'])}): {_esc(desc)}</li>")
    html_parts.append("</ul>")
    return "\n".join(html_parts)
