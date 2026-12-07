"""Turn the round's raw artifacts into something a human can read in a minute.

Inputs are whatever exists on disk: the detached run logs in research/, the
capture journal the live server writes, the round record, and the checkpoint
directory. Nothing here needs a model, a GPU, or a plotting library - the
charts are emitted as plain SVG so the report opens anywhere, including the
GUI, with no install step.

    python research/pipeline.py            # writes research/report/
    python research/pipeline.py --out DIR

Design rule: a missing or half-written input degrades to a note in the
report, never to a traceback. Runs get killed, and a report that dies with
them is worthless exactly when it is most needed.
"""
import argparse
import json
import os
import re
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RECORD = ("/home/eclipse/Documents/GitHub/research/"
          "investigate-if-this-model-is-viable/rebar/MEGAPLAN.md")
JOURNAL = "/data/ornith-byte/capture/journal.jsonl"
CKPTS = "/data/ornith-byte"

CAP_ROW = re.compile(
    r"^\s+(\w+)\s+L=\s*(\d+)\s+ce\s+([-\d.]+)\s+\|V\|\s+([-\d.]+)\s+"
    r"hit\s+(\d)")
GATE_ROW = re.compile(r"^gate\s+(\w+)\s+sites\s+(\d+)\s+gap\s+([-\d.]+)")
COUNT = re.compile(r"([A-Za-z][A-Za-z _-]{2,}?)\s+(\d+)\s*/\s*(\d+)")
RESULT = re.compile(r"RESULT\s*\|(.*)$")
# A counted line is a *result* only if it is named like one. Training logs
# print progress the same way ("damage 400/900"), and counting those as
# scores would quietly turn a chart of outcomes into a chart of clocks.
RESULT_NAMES = {"recall", "precision", "total", "pass", "passes", "fail",
                "fails", "cases", "items", "checks"}

TOPICS = {
    "decoder": ("decoder", "intent", "proposal", "copy gate", "fire-set"),
    "grammar": ("grammar", "fsm", "canonical", "bench"),
    "battery": ("battery", "recall", "precision", "leak"),
    "neurons": ("neuron", "sthiti", "gate", "key", "transport"),
    "capture": ("capture", "journal", "songe", "cycle", "online"),
    "tests": ("test", "suite", "regression", "pass", "fail"),
}
STOP = set("""a an the and or of to in on for with by is are was were be been it
this that these those from as at into than then so if not no we our you your
i my me he she they them his her its which who whom what when while after
before about over under between both each more most other some such only own
same very can will just should now""".split())


# ----------------------------------------------------------------- parsing

def read(path, tag, notes):
    if not os.path.exists(path):
        notes.append("%s: missing (%s)" % (tag, os.path.basename(path)))
        return ""
    try:
        with open(path, "r", errors="replace") as fh:
            return fh.read()
    except OSError as exc:
        notes.append("%s: unreadable (%s)" % (tag, exc))
        return ""


def parse_capacity(text):
    rows, gates = [], {}
    for line in text.splitlines():
        m = CAP_ROW.match(line)
        if m:
            rows.append({"variant": m.group(1), "bytes": int(m.group(2)),
                         "ce": float(m.group(3)), "vnorm": float(m.group(4)),
                         "hit": m.group(5) == "1"})
            continue
        g = GATE_ROW.match(line)
        if g:
            gates[g.group(1)] = {"sites": int(g.group(2)),
                                 "gap": float(g.group(3))}
    return rows, gates


def parse_counted(text):
    """Pick up result lines ('recall 154/162', 'JOIN-TEST 12/12') only."""
    out = []
    for line in text.splitlines():
        m = COUNT.match(line.strip())
        if not m:
            continue
        name = m.group(1).strip()
        num, den = int(m.group(2)), int(m.group(3))
        if den <= 0:
            continue
        if "-" not in name and name.lower() not in RESULT_NAMES:
            continue
        out.append((name, num, den))
        if len(out) >= 6:
            break
    return out


def parse_result(text):
    """The 'RESULT | ...' headline a run prints when it finishes."""
    for line in text.splitlines():
        m = RESULT.search(line)
        if m:
            return m.group(1).strip()
    return None


def parse_journal(path, notes):
    if not os.path.exists(path):
        notes.append("journal: missing (%s)" % path)
        return [], 0
    rows = []
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                notes.append("journal: skipped one malformed line")
    return rows, len(rows)


def parse_topics(text, limit=None):
    body = text if limit is None else "\n".join(text.splitlines()[-limit:])
    words = re.findall(r"[a-z][a-z'\-]+", body.lower())
    freq = {}
    for w in words:
        if w in STOP or len(w) < 4:
            continue
        freq[w] = freq.get(w, 0) + 1
    groups = {}
    for name, needles in TOPICS.items():
        groups[name] = sum(freq.get(n, 0) for n in needles)
    top = sorted(freq.items(), key=lambda kv: -kv[1])[:12]
    return groups, top


# -------------------------------------------------------------------- svg

PALETTE = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2"]


def esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;"))


def line_chart(path, series, title, xlabel, ylabel, width=660, height=380):
    """series: [(label, [(x, y), ...]), ...]"""
    pts = [(x, y) for _, s in series for x, y in s]
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, x1 = min(xs), max(xs) or 1
    y0, y1 = min(0.0, min(ys)), max(ys) or 1
    if x1 == x0:
        x1 = x0 + 1
    if y1 == y0:
        y1 = y0 + 1
    left, right, top, bottom = 62, 18, 34, 46
    pw, ph = width - left - right, height - top - bottom

    def px(x):
        return left + (x - x0) / (x1 - x0) * pw

    def py(y):
        return top + ph - (y - y0) / (y1 - y0) * ph

    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
           'viewBox="0 0 %d %d" font-family="ui-sans-serif,system-ui,'
           'sans-serif">' % (width, height, width, height),
           '<rect width="%d" height="%d" fill="#ffffff"/>' % (width, height),
           '<text x="%d" y="22" font-size="14" font-weight="600" '
           'fill="#111">%s</text>' % (left, esc(title))]
    for i in range(6):
        frac = i / 5.0
        y = top + ph - frac * ph
        val = y0 + frac * (y1 - y0)
        out.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" '
                   'stroke="#e5e7eb" stroke-width="1"/>'
                   % (left, y, left + pw, y))
        out.append('<text x="%d" y="%.1f" font-size="10" fill="#6b7280" '
                   'text-anchor="end">%.2f</text>' % (left - 8, y + 3, val))
    for i in range(6):
        frac = i / 5.0
        x = left + frac * pw
        val = x0 + frac * (x1 - x0)
        out.append('<text x="%.1f" y="%d" font-size="10" fill="#6b7280" '
                   'text-anchor="middle">%.0f</text>'
                   % (x, top + ph + 16, val))
    out.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#9ca3af" '
               'stroke-width="1"/>' % (left, top + ph, left + pw, top + ph))
    out.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#9ca3af" '
               'stroke-width="1"/>' % (left, top, left, top + ph))
    out.append('<text x="%.1f" y="%d" font-size="11" fill="#374151" '
               'text-anchor="middle">%s</text>'
               % (left + pw / 2.0, height - 8, esc(xlabel)))
    out.append('<text x="14" y="%.1f" font-size="11" fill="#374151" '
               'transform="rotate(-90 14 %.1f)" text-anchor="middle">%s</text>'
               % (top + ph / 2.0, top + ph / 2.0, esc(ylabel)))
    for i, (label, pts2) in enumerate(series):
        colour = PALETTE[i % len(PALETTE)]
        if not pts2:
            continue
        coords = " ".join("%.1f,%.1f" % (px(x), py(y)) for x, y in pts2)
        out.append('<polyline points="%s" fill="none" stroke="%s" '
                   'stroke-width="2"/>' % (coords, colour))
        for x, y in pts2:
            out.append('<circle cx="%.1f" cy="%.1f" r="3.5" fill="%s"/>'
                       % (px(x), py(y), colour))
        out.append('<text x="%.1f" y="%d" font-size="11" fill="%s">%s</text>'
                   % (left + pw - 6, top + 14 + i * 15, colour, esc(label)))
    out.append("</svg>")
    with open(path, "w") as fh:
        fh.write("\n".join(out))
    return path


def bar_chart(path, pairs, title, width=660, height=None):
    """pairs: [(label, value)] - horizontal bars, label on the left."""
    if not pairs:
        return None
    height = height or max(120, 46 + 26 * len(pairs))
    top, left, right = 34, 132, 40
    pw = width - left - right
    vmax = max(v for _, v in pairs) or 1
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
           'viewBox="0 0 %d %d" font-family="ui-sans-serif,system-ui,'
           'sans-serif">' % (width, height, width, height),
           '<rect width="%d" height="%d" fill="#ffffff"/>' % (width, height),
           '<text x="14" y="22" font-size="14" font-weight="600" '
           'fill="#111">%s</text>' % esc(title)]
    for i, (label, value) in enumerate(pairs):
        y = top + i * 26
        w = max(2.0, value / float(vmax) * pw)
        colour = PALETTE[i % len(PALETTE)]
        out.append('<rect x="%d" y="%d" width="%.1f" height="15" rx="3" '
                   'fill="%s" opacity="0.85"/>' % (left, y, w, colour))
        out.append('<text x="%d" y="%d" font-size="11" fill="#374151" '
                   'text-anchor="end">%s</text>'
                   % (left - 8, y + 12, esc(label)))
        out.append('<text x="%.1f" y="%d" font-size="11" fill="#111">%s</text>'
                   % (left + w + 6, y + 12, esc(value)))
    out.append("</svg>")
    with open(path, "w") as fh:
        fh.write("\n".join(out))
    return path


# ----------------------------------------------------------------- report

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "report"))
    ap.add_argument("--record", default=RECORD)
    ap.add_argument("--journal", default=JOURNAL)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    notes, made = [], []

    cap_text = read(os.path.join(HERE, "capacity.log"), "capacity", notes)
    rows, gates = parse_capacity(cap_text)

    bat_lines, headlines = [], []
    for name in ("battery_v3e.log", "transport_v2.log", "rzo.log",
                 "arch_race_v1.log", "suites2.log"):
        text = read(os.path.join(HERE, name), name, notes)
        bat_lines.append((name, parse_counted(text)))
        head = parse_result(text)
        if head:
            headlines.append((name, head))

    journal, n_journal = parse_journal(args.journal, notes)
    verdicts, reasons = {}, {}
    for row in journal:
        verdicts[row.get("verdict", "?")] = verdicts.get(
            row.get("verdict", "?"), 0) + 1
        rk = row.get("reason", "?")
        reasons[rk] = reasons.get(rk, 0) + 1

    record_text = read(args.record, "record", notes)
    groups, top_words = parse_topics(record_text, limit=4000)
    headings = [l.strip() for l in record_text.splitlines()[-4000:]
                if l.strip().startswith("## ")][-5:]

    ckpts = []
    if os.path.isdir(CKPTS):
        for name in sorted(os.listdir(CKPTS)):
            if name.endswith(".pt"):
                size = os.path.getsize(os.path.join(CKPTS, name))
                ckpts.append((name, round(size / 1e6, 1)))

    # charts
    if rows:
        variants = []
        for r in rows:
            if r["variant"] not in variants:
                variants.append(r["variant"])
        series = []
        for v in variants:
            pts = [(r["bytes"], r["ce"]) for r in rows if r["variant"] == v]
            series.append(("%s (%s sites)" % (
                v, gates.get(v, {}).get("sites", "?")), sorted(pts)))
        p = line_chart(os.path.join(args.out, "frontier.svg"), series,
                       "Neuron capacity: teacher-forced CE vs bytes carried",
                       "bytes the value must carry", "cross-entropy")
        if p:
            made.append(os.path.basename(p))
    if verdicts:
        p = bar_chart(os.path.join(args.out, "captures.svg"),
                      sorted(verdicts.items(), key=lambda kv: -kv[1]),
                      "Live captures by verdict (%d rows)" % n_journal)
        if p:
            made.append(os.path.basename(p))
    if reasons:
        p = bar_chart(os.path.join(args.out, "capture_reasons.svg"),
                      sorted(reasons.items(), key=lambda kv: -kv[1]),
                      "Live captures by doorman reason")
        if p:
            made.append(os.path.basename(p))
    if gates:
        p = bar_chart(os.path.join(args.out, "gates.svg"),
                      [(k, v["gap"]) for k, v in sorted(gates.items())],
                      "Gate separation (negative minus positive score)")
        if p:
            made.append(os.path.basename(p))
    if groups:
        p = bar_chart(os.path.join(args.out, "topics.svg"),
                      sorted(groups.items(), key=lambda kv: -kv[1]),
                      "Topic weight in the recent record")
        if p:
            made.append(os.path.basename(p))

    # markdown
    L = ["# Round report", "",
         "Generated %s from on-disk artifacts only." % time.strftime(
             "%d/%m/%y %H:%M"), ""]
    L.append("## Charts")
    if made:
        for name in made:
            L.append("- [%s](%s)  ![%s](%s)" % (name, name, name, name))
    else:
        L.append("- no chart inputs found")
    L.append("")
    if rows:
        L += ["## Neuron capacity", "",
              "| variant | sites | bytes | CE | value norm | exact |",
              "|---|---|---|---|---|---|"]
        for r in rows:
            L.append("| %s | %s | %d | %.3f | %.1f | %s |" % (
                r["variant"], gates.get(r["variant"], {}).get("sites", "?"),
                r["bytes"], r["ce"], r["vnorm"], "hit" if r["hit"] else "miss"))
        L.append("")
    if headlines:
        L += ["## Headline results", ""]
        for name, head in headlines:
            L.append("- `%s`: %s" % (name, head))
        L.append("")
    if bat_lines:
        L += ["## Suite and bench numbers", ""]
        for name, pairs in bat_lines:
            if pairs:
                L.append("- `%s`: %s" % (name, ", ".join(
                    "%s %d/%d" % p for p in pairs)))
            else:
                L.append("- `%s`: no countable line" % name)
        L.append("")
    if journal:
        L += ["## Capture journal", "",
              "%d rows. Verdicts: %s. Reasons: %s." % (
                  n_journal,
                  ", ".join("%s %d" % kv for kv in
                            sorted(verdicts.items(), key=lambda kv: -kv[1])),
                  ", ".join("%s %d" % kv for kv in
                            sorted(reasons.items(), key=lambda kv: -kv[1]))),
              ""]
        for row in journal[-5:]:
            L.append("- `%s` -> %s (%s)" % (
                (row.get("text") or "")[:70], row.get("verdict"),
                row.get("reason")))
        L.append("")
    if top_words:
        L += ["## Topics", "",
              "Weight by group: %s." % ", ".join(
                  "%s %d" % kv for kv in sorted(
                      groups.items(), key=lambda kv: -kv[1])),
              "",
              "Frequent terms: %s." % ", ".join(
                  "%s (%d)" % kv for kv in top_words), ""]
    if headings:
        L += ["## Most recent record entries", ""]
        L += ["- %s" % h.lstrip("# ").strip() for h in headings]
        L.append("")
    if ckpts:
        L += ["## Checkpoints", ""]
        L += ["- `%s` %.1f MB" % (n, s) for n, s in ckpts[-8:]]
        L.append("")
    if notes:
        L += ["## Gaps", ""] + ["- %s" % n for n in notes] + [""]

    path = os.path.join(args.out, "index.md")
    with open(path, "w") as fh:
        fh.write("\n".join(L))

    print("report    %s" % path)
    print("charts    %s" % (", ".join(made) if made else "none"))
    print("capacity  %d rows / %d gates" % (len(rows), len(gates)))
    print("journal   %d rows" % n_journal)
    print("record    %d lines" % len(record_text.splitlines()))
    print("gaps      %d" % len(notes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
