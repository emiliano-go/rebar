#!/usr/bin/env python3
"""Data-driven graphics evaluation: structured data in, a scored chart out.

The question this answers is not "does the tool run" but "is the picture
true": given XML sales, CSV/JSON rows or a SQLite database, does the chart
pick a readable type, aggregate correctly, carry the right labels, units and
axis, keep every series it drew, and emit Mermaid that a real Mermaid parser
accepts?

Two modes:

  engine (default)  each case hands the chart pipeline its declared
                    aggregate/chart spec. This scores the pipeline: values,
                    labels, unit, type, syntax, fallback and latency against
                    ground truth computed here, independently of the tool.

  model             --answer-cmd runs a command per case. It receives the
                    prompt JSON on stdin and returns the model's JSON
                    ({aggregate, chart} or {mermaid}). The same ground truth
                    scores the model's choices, then the spec it chose is run
                    through the pipeline and scored again. Use it to compare
                    models or prompts without touching the tool.

Ground truth is computed from the fixture rows in this file (sums, means,
counts, month buckets), never taken from the chart tool's own output.

Run:
  REBAR_MCP_HOME=<rebar-mcp checkout> python3 tool_system/chart_eval.py
  REBAR_MCP_HOME=... python3 tool_system/chart_eval.py --json /tmp/chart.json
  REBAR_MCP_HOME=... python3 tool_system/chart_eval.py --answer-cmd 'my-model'
  REBAR_MCP_HOME=... python3 tool_system/chart_eval.py \
      --mermaid-node-dir /path/to/node_modules-parent

Exit 0 iff every engine case is fully correct and every Mermaid chart is
valid; in model mode, exit is a measurement (0 unless --require-correct).
"""
import argparse
import collections
import json
import os
import random
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from xml.sax.saxutils import escape

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def _mcp_home():
    env = os.environ.get("REBAR_MCP_HOME")
    if env and os.path.isdir(env):
        return os.path.abspath(env)
    sibling = os.path.join(os.path.dirname(REPO), "rebar-mcp")
    if os.path.isdir(sibling):
        return sibling
    raise SystemExit("cannot find rebar-mcp: set REBAR_MCP_HOME "
                     "(looked in %r)" % sibling)


MCP_HOME = _mcp_home()
if MCP_HOME not in sys.path:
    sys.path.insert(0, MCP_HOME)

import importlib as _importlib  # noqa: E402
C = _importlib.import_module("tools.chart_tool")  # noqa: E402

REGIONS = ["North", "South", "East", "West"]
PRODUCTS = ["Widget", "Gadget", "Gizmo"]


# ---------------------------------------------------------------------------
# fixtures: one year of orders, with the defects real exports have
# ---------------------------------------------------------------------------

def make_orders(seed=20261218, n=240):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        month = i % 12 + 1
        day = rng.randint(1, 28)
        region = REGIONS[i % len(REGIONS)]
        product = PRODUCTS[rng.randrange(len(PRODUCTS))]
        qty = rng.randint(1, 5)
        price = round(rng.uniform(5, 50), 2)
        amount = round(qty * price, 2)
        if i % 17 == 0:          # a blank cell: unknown, not zero
            amount = None
        elif i % 29 == 0:       # a refund
            amount = -amount
        rows.append({"day": "2026-%02d-%02d" % (month, day),
                     "region": region, "product": product, "qty": qty,
                     "unit_price": price, "amount": amount})
    return rows


def orders_xml(rows):
    out = ["<orders>"]
    for r in rows:
        out.append(
            "<order><day>%s</day><region>%s</region><product>%s</product>"
            "<qty>%s</qty><unit_price>%s</unit_price><amount>%s</amount>"
            "<currency>USD</currency></order>"
            % (r["day"], r["region"], r["product"], r["qty"],
               r["unit_price"], "" if r["amount"] is None else r["amount"]))
    out.append("</orders>")
    return "".join(out)


def orders_csv(rows):
    lines = ["day,region,product,qty,unit_price,amount"]
    for r in rows:
        lines.append("%s,%s,%s,%s,%s,%s"
                     % (r["day"], r["region"], r["product"], r["qty"],
                        r["unit_price"],
                        "" if r["amount"] is None else r["amount"]))
    return "\n".join(lines) + "\n"


def month_of(day):
    return day[:7]


def truth_by(rows, key, measure="amount", fold="sum"):
    groups = collections.defaultdict(list)
    for r in rows:
        if measure and r.get(measure) is None:
            continue
        groups[key(r)].append(r[measure] if measure else 1)
    if fold == "sum":
        return {k: round(sum(v), 6) for k, v in groups.items()}
    if fold == "mean":
        return {k: round(sum(v) / len(v), 6) for k, v in groups.items()}
    if fold == "count":
        return {k: float(len(v)) for k, v in groups.items()}
    raise ValueError(fold)


# ---------------------------------------------------------------------------
# cases
# ---------------------------------------------------------------------------

def build_cases(rows, xml_text, csv_text, db_path):
    region_truth = truth_by(rows, lambda r: r["region"])
    month_truth = truth_by(rows, lambda r: month_of(r["day"]))
    product_mean = truth_by(rows, lambda r: r["product"], fold="mean")
    region_count = truth_by(rows, lambda r: r["region"], measure=None,
                            fold="count")
    return [
        {
            "id": "xml_sales_year_line",
            "request": "Sales over the year as a line chart",
            "source": {"kind": "inline", "data": xml_text, "format": "xml"},
            "aggregate": {"time": "day", "value": "amount", "agg": "sum",
                          "bucket": "month"},
            "chart": {"type": "line"},
            "expect": {"type": "line", "labels": sorted(month_truth),
                       "values": [month_truth[k] for k in sorted(month_truth)],
                       "unit": "USD", "ordered": True},
        },
        {
            "id": "xml_region_bar",
            "request": "Revenue by region",
            "source": {"kind": "inline", "data": xml_text, "format": "xml"},
            "aggregate": {"group_by": "region", "value": "amount",
                          "agg": "sum", "sort": "label"},
            "chart": {"type": "bar"},
            "expect": {"type": "bar", "labels": sorted(region_truth),
                       "values": [region_truth[k]
                                  for k in sorted(region_truth)],
                       "unit": "USD"},
        },
        {
            "id": "csv_category_bar",
            "request": "Total amount by product",
            "source": {"kind": "inline", "data": csv_text, "format": "csv"},
            "aggregate": {"group_by": "product", "value": "amount",
                          "agg": "sum", "sort": "label"},
            "chart": {"type": "bar"},
            "expect": {"type": "bar",
                       "labels": sorted(truth_by(rows,
                                                 lambda r: r["product"])),
                       "values": [truth_by(rows, lambda r: r["product"])[k]
                                  for k in sorted(truth_by(
                                      rows, lambda r: r["product"]))]},
        },
        {
            "id": "csv_share_pie",
            "request": "Share of amount by region as a pie",
            "source": {"kind": "inline", "data": csv_text, "format": "csv"},
            "aggregate": {"group_by": "region", "value": "amount",
                          "agg": "sum", "sort": "label"},
            "chart": {"type": "pie"},
            "expect": {"type": "pie", "labels": sorted(region_truth),
                       "values": [region_truth[k] for k in sorted(region_truth)]},
        },
        {
            "id": "json_mean_bar",
            "request": "Average amount per product",
            "source": {"kind": "rows", "rows": rows},
            "aggregate": {"group_by": "product", "value": "amount",
                          "agg": "mean", "sort": "label"},
            "chart": {"type": "bar"},
            "expect": {"type": "bar", "labels": sorted(product_mean),
                       "values": [product_mean[k] for k in sorted(product_mean)]},
        },
        {
            "id": "db_filtered_bar",
            "request": "Amount by region for orders over 100",
            "source": {"kind": "database", "path": db_path,
                       "sql": "select region, amount from orders "
                              "where amount > ?", "params": [100]},
            "aggregate": {"group_by": "region", "value": "amount",
                          "agg": "sum", "sort": "label"},
            "chart": {"type": "bar"},
            "expect": {"type": "bar",
                       "labels": sorted(truth_by(
                           [r for r in rows if (r["amount"] or 0) > 100],
                           lambda r: r["region"])),
                       "values": [truth_by(
                           [r for r in rows if (r["amount"] or 0) > 100],
                           lambda r: r["region"])[k]
                           for k in sorted(truth_by(
                               [r for r in rows if (r["amount"] or 0) > 100],
                               lambda r: r["region"]))]},
        },
        {
            "id": "count_by_region",
            "request": "How many orders per region",
            "source": {"kind": "inline", "data": xml_text, "format": "xml"},
            "aggregate": {"group_by": "region", "agg": "count",
                          "sort": "label"},
            "chart": {"type": "bar"},
            "expect": {"type": "bar", "labels": sorted(region_count),
                       "values": [region_count[k] for k in sorted(region_count)],
                       "unit": "count"},
        },
        {
            "id": "missing_and_negative",
            "request": "Net amount by region, blanks are unknown",
            "source": {"kind": "inline", "data": csv_text, "format": "csv"},
            "aggregate": {"group_by": "region", "value": "amount",
                          "agg": "sum", "sort": "label"},
            "chart": {"type": "bar"},
            "expect": {"type": "bar", "labels": sorted(region_truth),
                       "values": [region_truth[k] for k in sorted(region_truth)],
                       "notes_any": ["skipped"]},
        },
        {
            "id": "limit_folds_other",
            "request": "Top 2 regions, the rest folded into Other",
            "source": {"kind": "inline", "data": csv_text, "format": "csv"},
            "aggregate": {"group_by": "region", "value": "amount",
                          "agg": "sum", "limit": 2},
            "chart": {"type": "bar"},
            "expect": {"type": "bar", "other_last": True,
                       "total": round(sum(r["amount"] for r in rows
                                          if r["amount"] is not None), 6)},
        },
        {
            "id": "pie_all_zero_falls_back",
            "request": "Pie of zero values",
            "source": {"kind": "inline", "data": "k,v\na,0\nb,0\n",
                       "format": "csv"},
            "aggregate": {"group_by": "k", "value": "v", "agg": "sum"},
            "chart": {"type": "pie"},
            "expect": {"type": "table", "fallback_contains": "positive total"},
        },
        {
            "id": "negative_pie_falls_back",
            "request": "Pie with a refund",
            "source": {"kind": "inline", "data": "k,v\na,10\nb,-2\n",
                       "format": "csv"},
            "aggregate": {"group_by": "k", "value": "v", "agg": "sum"},
            "chart": {"type": "pie"},
            "expect": {"type": "bar", "fallback_contains": "negative"},
        },
        {
            "id": "multi_series_by_region",
            "request": "Monthly amount per region",
            "source": {"kind": "inline", "data": xml_text, "format": "xml"},
            "aggregate": {"time": "day", "value": "amount", "agg": "sum",
                          "bucket": "month", "series": "region"},
            "chart": {"type": "bar"},
            "expect": {"type": "bar", "type_any": ["bar", "line"],
                       "series": True, "labels": sorted(month_truth)},
        },
    ]


def fuzz_cases(n=12, seed=20261218):
    """Seeded cases whose ground truth is computed here, never by the tool.

    The fixture rows carry the shapes real exports have - blanks, negatives,
    zeros, duplicate and unicode labels, numeric strings - and each case is
    scored against an independent fold of those rows. Source format rotates
    through CSV, a JSON row list and XML so the loader is exercised too.
    """
    rng = random.Random(seed)
    regions = ["North", "South", "\u00c9st", "\u5357", "north", "", "West"]
    products = ["A", "B", "C", "A"]
    days = ["2026-%02d-%02d" % (m, d) for m in range(1, 13) for d in (3, 17)]
    fixture = [{"day": rng.choice(days), "region": rng.choice(regions),
                "product": rng.choice(products),
                "qty": rng.choice([1, 2, 3, None, 5]),
                "amount": rng.choice([10.5, None, -3.0, 0.0, 2.25, 100.0, 7.0])}
               for _ in range(80)]
    csv_text = "day,region,product,qty,amount\n" + "\n".join(
        "%s,%s,%s,%s,%s" % (r["day"], r["region"], r["product"],
                           "" if r["qty"] is None else r["qty"],
                           "" if r["amount"] is None else r["amount"])
        for r in fixture) + "\n"
    xml_text = ["<records>"]
    for r in fixture:
        xml_text.append("  <record>%s</record>" % "".join(
            "<%s>%s</%s>" % (k, escape("" if v is None else str(v)), k)
            for k, v in r.items()))
    xml_text.append("</records>")
    xml_text = "\n".join(xml_text)
    sources = [{"kind": "inline", "data": csv_text, "format": "csv"},
               {"kind": "rows", "rows": fixture},
               {"kind": "inline", "data": xml_text, "format": "xml"}]
    region_truth = truth_by(fixture, lambda r: r["region"] or "(blank)")
    product_mean = truth_by(fixture, lambda r: r["product"], fold="mean")
    region_count = truth_by(fixture, lambda r: r["region"] or "(blank)",
                            measure=None, fold="count")
    month_truth = truth_by(fixture, lambda r: month_of(r["day"]))
    shapes = [
        ("sum_region", {"group_by": "region", "value": "amount",
                        "agg": "sum", "sort": "label"}, "bar", region_truth),
        ("mean_product", {"group_by": "product", "value": "amount",
                          "agg": "mean", "sort": "label"}, "bar",
         product_mean),
        ("count_region", {"group_by": "region", "agg": "count",
                          "sort": "label"}, "bar", region_count),
        ("sum_month", {"time": "day", "value": "amount", "agg": "sum",
                       "bucket": "month"}, "line", month_truth),
    ]
    cases = []
    for i in range(int(n)):
        name, aggregate, chart_type, truth = shapes[i % len(shapes)]
        labels = sorted(truth)
        cases.append({
            "id": "fuzz_%02d_%s" % (i + 1, name),
            "request": "seeded fuzz: %s" % name,
            "source": sources[i % len(sources)],
            "aggregate": aggregate,
            "chart": {"type": chart_type},
            "expect": {"type": chart_type, "labels": labels,
                       "values": [truth[k] for k in labels]},
        })
    return cases


# ---------------------------------------------------------------------------
# real Mermaid validation (optional, node + mermaid + jsdom)
# ---------------------------------------------------------------------------

MERMAID_SCRIPT = r"""
const fs = await import('node:fs');
const {pathToFileURL} = await import('node:url');
const {JSDOM} = await import(pathToFileURL(process.env.JSDOM_ENTRY).href);
const dom = new JSDOM('<!doctype html><html><body></body></html>');
globalThis.window = dom.window;
globalThis.document = dom.window.document;
globalThis.DOMParser = dom.window.DOMParser;
Object.defineProperty(globalThis, 'navigator',
  {value: dom.window.navigator, configurable: true});
globalThis.CSSStyleSheet = dom.window.CSSStyleSheet || class { replaceSync(){} };
const {default: mermaid} = await import(pathToFileURL(process.env.MERMAID_ENTRY).href);
mermaid.initialize({startOnLoad: false});
const charts = JSON.parse(fs.readFileSync(process.env.CHARTS_FILE, 'utf8'));
const out = [];
for (const text of charts) {
  try { await mermaid.parse(text); out.push({ok: true, error: null}); }
  catch (e) { out.push({ok: false, error: String(e && e.message || e)}); }
}
console.log(JSON.stringify(out));
"""


def _node_entry(node_dir, package):
    got = subprocess.run(
        ["node", "-e", "console.log(require.resolve(%r))" % package],
        cwd=node_dir, capture_output=True, text=True)
    if got.returncode != 0:
        return None
    return got.stdout.strip().splitlines()[-1]


def mermaid_check_all(texts, node_dir):
    """[{ok, error}] from Mermaid's own parser, or None when unavailable."""
    if not node_dir or not texts:
        return None
    jsdom = _node_entry(node_dir, "jsdom")
    mermaid = _node_entry(node_dir, "mermaid")
    if not jsdom or not mermaid:
        return None
    work = tempfile.mkdtemp(prefix="mermaid_check_",
                           dir=os.environ.get("TMPDIR") or None)
    try:
        script = os.path.join(work, "check.mjs")
        charts = os.path.join(work, "charts.json")
        with open(script, "w") as fh:
            fh.write(MERMAID_SCRIPT)
        with open(charts, "w") as fh:
            json.dump(texts, fh)
        env = dict(os.environ, JSDOM_ENTRY=jsdom, MERMAID_ENTRY=mermaid,
                   CHARTS_FILE=charts)
        got = subprocess.run(["node", script], cwd=node_dir, env=env,
                             capture_output=True, text=True, timeout=120)
        if got.returncode != 0:
            return [{"ok": False, "error": "node: " + got.stderr.strip()[-300:]}
                    for _ in texts]
        return json.loads(got.stdout.strip().splitlines()[-1])
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ---------------------------------------------------------------------------
# model adapter
# ---------------------------------------------------------------------------

PROMPT = """You are choosing how to chart a dataset. Answer with JSON only.
Dataset columns: {columns}
First rows: {preview}
Request: {request}
Available aggregates: sum, count, mean, min, max, median.
Available chart types: auto, bar, line, pie, table.
Return {{"aggregate": {{"group_by"?, "time"?, "bucket"?, "series"?, "value"?, "agg"?, "sort"?: "label"|"value_desc"|"value_asc", "limit"?}}, "chart": {{"type"?: "auto"|"bar"|"line"|"pie"|"table", "title"?, "unit"?}}}}.
"""


def ask_model(cmd, case, columns, preview):
    prompt = PROMPT.format(columns=columns, preview=preview[:8],
                           request=case["request"])
    got = subprocess.run(cmd, shell=True, input=prompt, capture_output=True,
                         text=True, timeout=180)
    if got.returncode != 0:
        return None, "model exited %d: %s" % (got.returncode,
                                              got.stderr.strip()[-200:])
    text = got.stdout.strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return None, "model did not return a JSON object"
    try:
        return json.loads(text[start:end + 1]), None
    except ValueError as exc:
        return None, "model JSON did not parse: %s" % exc


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------

def _series_map(chart):
    """{series name or '': {label: value}} from a chart envelope."""
    out = {}
    for s in chart.get("series") or []:
        out[s.get("name") or ""] = {
            label: value for label, value in zip(chart.get("labels") or [],
                                                s.get("values") or [])}
    return out


def score_case(case, out, mermaid=None):
    expect = case["expect"]
    chart = out.get("chart") or {}
    score = {"case": case["id"], "ms": out.get("elapsed_ms")}
    score["ok_status"] = out.get("status") == "done"
    score["type_ok"] = chart.get("type") in (expect.get("type_any")
                                              or [expect["type"]])
    got_labels = chart.get("labels") or []
    got_values = (chart.get("series") or [{}])[0].get("values") or []
    if "labels" in expect:
        if expect.get("ordered"):
            score["labels_ok"] = got_labels == expect["labels"]
        else:
            # A ranking and an alphabetical list carry the same data; order is
            # a presentation choice unless the axis is time.
            score["labels_ok"] = (len(got_labels) == len(expect["labels"])
                                  and set(got_labels)
                                  == set(expect["labels"]))
    if "values" in expect:
        want = dict(zip(expect["labels"], expect["values"]))
        got = dict(zip(got_labels, got_values))
        score["values_ok"] = (set(want) == set(got)
                              and all(got[k] is not None
                                      and abs(float(got[k]) - v) < 1e-6
                                      for k, v in want.items()))
    if "unit" in expect:
        unit = chart.get("unit") or ""
        style = chart.get("style")
        want = expect["unit"]
        score["unit_ok"] = (
            unit == want if want not in ("number", "count")
            else (style == want or (want == "count" and unit == "count")))
    if "notes_any" in expect:
        notes = " ".join(chart.get("notes") or [])
        score["notes_ok"] = all(w in notes for w in expect["notes_any"])
    if "fallback_contains" in expect:
        score["fallback_ok"] = (
            chart.get("type") == expect["type"]
            or expect["fallback_contains"] in (chart.get("fallback") or ""))
    if "other_last" in expect:
        labels = chart.get("labels") or []
        total = sum((chart.get("series") or [{}])[0].get("values") or [])
        score["other_ok"] = (bool(labels) and labels[-1] == "Other"
                             and abs(total - expect["total"]) < 1e-6)
    if expect.get("series"):
        by_series = _series_map(chart)
        score["series_ok"] = (
            len(by_series) == len(REGIONS)
            and len(chart.get("charts") or []) == len(REGIONS)
            and all(s.get("name") in by_series
                    for s in chart.get("series") or []))
    score["syntax_ok"] = (chart.get("type") == "table"
                          or (chart.get("valid") is True
                              and not C.validate_mermaid(
                                  chart.get("mermaid") or "")))
    if mermaid is not None:
        score["mermaid_ok"] = bool(mermaid.get("ok"))
        if not mermaid.get("ok"):
            score["mermaid_error"] = mermaid.get("error")
    checks = [k for k, v in score.items()
              if k not in ("case", "ms", "mermaid_error")
              and isinstance(v, bool)]
    score["all_ok"] = all(score[k] for k in checks)
    return score


def mermaid_type(text):
    """The chart type a Mermaid text draws, for the subset the tool emits."""
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("%%"):
            continue
        if line.startswith("xychart"):
            return "line" if "\nline [" in "\n" + text else "bar"
        if line.startswith("pie"):
            return "pie"
        return line.split()[0]
    return "?"


def mermaid_data(text):
    """(labels, values) read back out of the Mermaid text itself."""
    labels, values = [], []
    if mermaid_type(text) == "pie":
        for got in re.finditer(
                r'^\s*"([^"]*)"\s*:\s*(-?\d+(?:\.\d+)?)', text,
                re.M):
            labels.append(got.group(1))
            values.append(float(got.group(2)))
        return labels, values
    got = re.search(r"x-axis\s*\[(.*?)\]", text,
                                  re.S)
    if got:
        labels = [part.strip().strip('"')
                  for part in got.group(1).split(",")]
    got = re.search(r"^\s*(?:bar|line)\s*\[(.*?)\]", text,
                                  re.M | re.S)
    if got:
        for token in got.group(1).split(","):
            token = token.strip()
            if token:
                values.append(float(token.split()[0]))
    return labels, values


def score_direct(case, text):
    """Score a model that wrote Mermaid itself instead of a spec."""
    expect = case["expect"]
    score = {"case": case["id"], "ms": 0, "direct": True}
    errors = C.validate_mermaid(text)
    score["syntax_ok"] = not errors
    got_type = mermaid_type(text)
    score["type_ok"] = got_type == expect["type"]
    labels, values = mermaid_data(text)
    if "labels" in expect and not expect.get("series"):
        score["labels_ok"] = labels == expect["labels"]
    if "values" in expect and not expect.get("series"):
        score["values_ok"] = (len(values) == len(expect["values"])
                              and all(abs(a - b) < 1e-6
                                      for a, b in zip(values,
                                                      expect["values"])))
    if not score["syntax_ok"]:
        score["syntax_error"] = errors[0]
    checks = [k for k, v in score.items()
              if k not in ("case", "ms", "syntax_error", "direct")
              and isinstance(v, bool)]
    score["all_ok"] = all(score[k] for k in checks)
    return score


def print_table(scores):
    keys = ["type_ok", "labels_ok", "values_ok", "unit_ok", "notes_ok",
            "fallback_ok", "other_ok", "series_ok", "syntax_ok",
            "mermaid_ok"]
    present = [k for k in keys if any(k in s for s in scores)]
    print("\n%-26s %-6s %s" % ("case", "ms", " ".join(
        k.replace("_ok", "")[:7].rjust(7) for k in present) + "  all"))
    for s in scores:
        cells = []
        for k in present:
            if k not in s:
                cells.append("-".rjust(7))
            else:
                cells.append(("ok" if s[k] else "FAIL").rjust(7))
        line = "%-26s %-6s %s  %s" % (
            s["case"], "%.1f" % (s["ms"] or 0), " ".join(cells),
            "ok" if s["all_ok"] else "FAIL")
        if not s["all_ok"]:
            why = (s.get("error") or s.get("model_error")
                   or s.get("mermaid_error") or "")
            if why:
                line += "  " + str(why).replace("\n", " ")[:120]
        print(line)
    print()
    for k in present:
        got = [s for s in scores if k in s]
        good = sum(1 for s in got if s[k])
        print("%-12s %d/%d" % (k, good, len(got)))
    lat = sorted(s["ms"] for s in scores if s["ms"] is not None)
    if lat:
        print("latency ms   p50 %.2f  p95 %.2f  max %.2f"
              % (statistics.median(lat),
                 lat[min(len(lat) - 1, int(round(0.95 * (len(lat) - 1))))],
                 lat[-1]))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--answer-cmd", help="model command for model mode")
    ap.add_argument("--mermaid-node-dir",
                    help="directory whose node_modules has mermaid and jsdom")
    ap.add_argument("--json", help="write the scores to this file")
    ap.add_argument("--fuzz", type=int, default=0,
                    help="add N seeded fuzz cases with independent truth")
    ap.add_argument("--require-correct", action="store_true",
                    help="in model mode, exit 1 when a case is wrong")
    args = ap.parse_args(argv)

    work = tempfile.mkdtemp(prefix="chart_eval_",
                           dir=os.environ.get("TMPDIR") or None)
    try:
        rows = make_orders()
        xml_text = orders_xml(rows)
        csv_text = orders_csv(rows)
        db_path = os.path.join(work, "orders.db")
        conn = sqlite3.connect(db_path)
        conn.execute("create table orders(day text, region text, "
                     "product text, qty integer, unit_price real, "
                     "amount real)")
        conn.executemany(
            "insert into orders values(:day,:region,:product,:qty,"
            ":unit_price,:amount)", rows)
        conn.commit()
        conn.close()
        cases = build_cases(rows, xml_text, csv_text, db_path)
        if args.fuzz:
            cases += fuzz_cases(args.fuzz)

        scores, direct = [], []
        drawn = {}                     # case id -> mermaid text
        for case in cases:
            chosen = None
            if args.answer_cmd:
                try:
                    loaded = C.load_source(case["source"], data_root=work)
                    columns = loaded["columns"]
                    preview = loaded["rows"][:3]
                except Exception:
                    columns, preview = [], []
                answer, err = ask_model(args.answer_cmd, case, columns,
                                        preview)
                if answer is None:
                    scores.append({"case": case["id"], "all_ok": False,
                                   "ms": 0, "model_error": err})
                    continue
                if answer.get("mermaid"):
                    score = score_direct(case, answer["mermaid"])
                    score["answer"] = answer
                    scores.append(score)
                    drawn[case["id"]] = answer["mermaid"]
                    direct.append(case["id"])
                    continue
                case = dict(case, aggregate=answer.get("aggregate") or {},
                            chart=answer.get("chart") or {})
                chosen = answer
            try:
                started = time.perf_counter()
                out = C.chart(case["source"], case["aggregate"],
                              case["chart"], data_root=work)
                elapsed = (time.perf_counter() - started) * 1000.0
            except Exception as exc:            # noqa: BLE001
                scores.append({"case": case["id"], "all_ok": False,
                               "ms": 0,
                               "error": "%s: %s" % (type(exc).__name__, exc)})
                continue
            score = score_case(case, out)
            score["ms"] = round(elapsed, 3)
            if args.answer_cmd:
                score["answer"] = chosen
            scores.append(score)
            mermaid = (out.get("chart") or {}).get("mermaid")
            if mermaid:
                drawn[case["id"]] = mermaid

        unique = list(dict.fromkeys(drawn.values()))
        checks = mermaid_check_all(unique, args.mermaid_node_dir)
        if checks:
            by_text = dict(zip(unique, checks))
            for score in scores:
                check = by_text.get(drawn.get(score["case"]))
                if check is None:
                    continue
                score["mermaid_ok"] = bool(check.get("ok"))
                if not check.get("ok"):
                    score["mermaid_error"] = check.get("error")
                score["all_ok"] = score["all_ok"] and score["mermaid_ok"]

        print_table(scores)
        if checks is None:
            print("mermaid parse  not run (pass --mermaid-node-dir to use "
                  "Mermaid's own parser)")
        else:
            print("mermaid parse  %d/%d" % (
                sum(1 for s in scores if s.get("mermaid_ok")),
                sum(1 for s in scores if "mermaid_ok" in s)))
        if direct:
            print("\nmodel wrote Mermaid directly for %d case(s): %s"
                  % (len(direct), ", ".join(direct)))

        if args.json:
            with open(args.json, "w") as fh:
                json.dump({"cases": scores,
                           "engine": os.environ.get("REBAR_MCP_HOME",
                                                     MCP_HOME),
                           "mode": "model" if args.answer_cmd else "engine"},
                          fh, indent=1)
        bad = [s for s in scores if not s["all_ok"]]
        print("\n%d/%d cases fully correct" % (len(scores) - len(bad),
                                               len(scores)))
        if not args.answer_cmd:
            return 1 if bad else 0
        return 1 if (args.require_correct and bad) else 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
