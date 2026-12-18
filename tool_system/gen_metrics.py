"""One machine-readable source for the documented numbers, and a gate that keeps it true.

The docs used to carry the same measurement in several pages, each typed by
hand, so a re-measurement updated one page and left the others asserting the
old number. ``docs/metrics.json`` is now the only place a documented
measurement is written. A prose page keeps its hand-written sentence and wraps
only the number in a marker::

    the Rust decoder records <!--m:decode.rust.full_tok_s-->2,033.9<!--/m--> tok/s

``--check`` re-renders every marker from the JSON and fails when the page on
disk disagrees, when a marker names an unknown metric, or when the JSON itself
is incomplete. ``--write`` updates the marked numbers in place. Prose outside
the markers is never touched.

Usage::

    python tool_system/gen_metrics.py --check   report drift, write nothing
    python tool_system/gen_metrics.py --write   update the marked numbers

The JSON schema is checked here rather than by trust: every metric carries a
value, unit, source, test, date and status, every category named in
``categories`` has at least one metric, and a metric marked ``pending`` may not
carry a made-up value.
"""

import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
METRICS = os.path.join(REPO, "docs", "metrics.json")

SCHEMA = 1

# The categories the task of record asks the source to hold. A metric belongs
# to a category by its id prefix: "decode.rust.full_tok_s" is category "decode".
CATEGORIES = (
    "model", "window", "decoder", "prefill", "decode", "cold-start",
    "retrieval", "document-context", "memory", "reasoning", "exactness",
    "bench", "showcase", "training", "auto-train",
)

REQUIRED_FIELDS = ("value", "unit", "source", "test", "date", "status")
STATUSES = ("measured", "recorded", "configured", "pending")
FORMATS = ("raw", "unit", "M", "M1", "0", "1", "2", "3")

OPEN = r"<!--m:([A-Za-z0-9_.-]+)(?:\|([A-Za-z0-9]+))?-->"
BLOCK = re.compile(OPEN + r"(.*?)<!--/m-->", re.S)
ANY_OPEN = re.compile(OPEN)
CLOSE = "<!--/m-->"

# The inventory ratchet: every numeric literal left in hand-written prose is
# recorded in a ledger, so a new or changed number fails until someone either
# migrates it to a marker or updates the ledger deliberately.
INVENTORY_REL = os.path.join("docs", "_generated", "metrics_inventory.json")
FENCE = re.compile(r"```.*?```|~~~.*?~~~", re.S)
INLINE_CODE = re.compile(r"`[^`\n]*`")
HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
URL = re.compile(r"https?://\S+")
LINK_TARGET = re.compile(r"\]\([^)\s]+\)")
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
# Things that look like numbers but are identifiers, references or dates.
NON_CLAIMS = (
    (re.compile(r"\d{1,2}/\d{1,2}/\d{2,4}"), " "),   # 17/12/2026
    (re.compile(r"\d{4}-\d{2}-\d{2}"), " "),          # 2026-12-17
    (re.compile(r"\b20\d{2}\b"), " "),                # years
    (re.compile(r"\bv\d+[0-9a-zA-Z.]*"), " "),        # v0.1.0, v3d
    (re.compile(r"\b[0-9a-f]{7,}\b"), " "),           # commit hashes
    (re.compile(r"\b\d{4}\.\d{4,5}\b"), " "),         # arXiv ids
    (re.compile(r":\d+(?:-\d+)?\b"), " "),            # :670 line references
    (re.compile(r"U\+[0-9A-Fa-f]{4}"), " "),          # code points
)
EXCLUDED_FILES = {"docs/changelog.md": "historical commit log, not a current claim"}
EXCLUDED_DIRS = {"docs/reference": "generated from the code by gen_docs.py and gated there"}
INVENTORY_REASON = ("not a migrated measurement: a count, identifier, config default or "
                    "prose figure; listed so a new number fails instead of slipping in")


class _DuplicateKeys(dict):
    """A dict that remembers the keys a JSON document repeated."""

    def __init__(self, pairs):
        super().__init__()
        self.duplicates = []
        for key, value in pairs:
            if key in self:
                self.duplicates.append(key)
            self[key] = value


def load_metrics(path=METRICS):
    """Load the source and return (data, problems). Duplicate ids are a problem."""
    with open(path) as fh:
        data = json.load(fh, object_pairs_hook=_DuplicateKeys)
    problems = ["duplicate metric id: " + k for k in getattr(data, "duplicates", [])]
    # Nested objects were also built with the hook; only the top-level ids matter.
    if not isinstance(data, dict):
        return {}, problems + ["metrics file is not a JSON object"]
    return data, problems


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate(data):
    """Every rule the source must satisfy, as a list of human-readable problems."""
    problems = []
    if data.get("schema") != SCHEMA:
        problems.append("schema: expected %r, found %r" % (SCHEMA, data.get("schema")))
    if not isinstance(data.get("updated"), str) or not data.get("updated"):
        problems.append("updated: a date string is required")
    declared = data.get("categories")
    if not isinstance(declared, list):
        problems.append("categories: a list is required")
        declared = []
    for cat in CATEGORIES:
        if cat not in declared:
            problems.append("categories: missing required category %r" % cat)
    metrics = data.get("metrics")
    if not isinstance(metrics, dict):
        return problems + ["metrics: an object of id -> metric is required"]
    prefixes = {}
    for cat in CATEGORIES:
        prefixes[cat] = cat
        prefixes[cat.replace("-", "_")] = cat
    by_category = {}
    for mid, metric in sorted(metrics.items()):
        where = "metrics.%s" % mid
        if not isinstance(metric, dict):
            problems.append(where + ": must be an object")
            continue
        prefix = mid.split(".", 1)[0]
        by_category.setdefault(prefixes.get(prefix, prefix), []).append(mid)
        if prefix not in prefixes:
            problems.append(where + ": id prefix %r is not a declared category" % prefix)
        for field in REQUIRED_FIELDS:
            if field not in metric:
                problems.append(where + ": missing required field %r" % field)
        status = metric.get("status")
        if status is not None and status not in STATUSES:
            problems.append(where + ": status %r not one of %s" % (status, ", ".join(STATUSES)))
        value = metric.get("value")
        if status == "pending":
            if value is not None:
                problems.append(where + ": pending metrics must have a null value, not %r" % (value,))
        elif value is None:
            problems.append(where + ": a non-pending metric needs a value")
        elif not (_is_number(value) or isinstance(value, str)):
            problems.append(where + ": value must be a number or a string")
        precision = metric.get("precision")
        if precision is not None and (not isinstance(precision, int) or precision < 0):
            problems.append(where + ": precision must be a non-negative integer")
        for field in ("source", "test"):
            text = metric.get(field)
            if not isinstance(text, str) or not text.strip():
                problems.append(where + ": %s must be a non-empty string" % field)
        date = metric.get("date")
        if date is not None and not (isinstance(date, str) and re.match(r"^\d{4}-\d{2}-\d{2}$", date)):
            problems.append(where + ": date must be YYYY-MM-DD or null, found %r" % (date,))
        if status != "pending" and date is None and not metric.get("basis"):
            problems.append(where + ": an undated metric needs a basis saying why")
    for cat in CATEGORIES:
        if not by_category.get(cat):
            problems.append("metrics: category %r has no metric" % cat)
    return problems


def _number(value, precision):
    return "{:,.{p}f}".format(float(value), p=precision)


def render(mid, metric, fmt=None):
    """The text a marker expands to. Raises ValueError on a bad format."""
    status = metric.get("status")
    if status == "pending":
        return "pending"
    value = metric["value"]
    unit = metric.get("unit") or ""
    if fmt is not None and fmt not in FORMATS:
        raise ValueError("unknown format %r (one of %s)" % (fmt, ", ".join(FORMATS)))
    if isinstance(value, str):
        if fmt == "unit" and unit:
            return value + " " + unit
        return value
    precision = metric.get("precision")
    if precision is None:
        precision = 0 if float(value).is_integer() else 1
    if fmt == "raw":
        return str(value)
    if fmt == "unit":
        text = _number(value, precision)
        return text + (" " + unit if unit else "")
    if fmt == "M":
        return "{:.2f}M".format(value / 1e6)
    if fmt == "M1":
        return "{:.1f}M".format(value / 1e6)
    if fmt in ("0", "1", "2", "3"):
        return _number(value, int(fmt))
    return _number(value, precision)


def _line(text, pos):
    return text.count("\n", 0, pos) + 1


def check_text(text, metrics, path="<text>"):
    """Return (problems, drift) for one document's markers."""
    problems, drift = [], []
    spans = []
    for match in BLOCK.finditer(text):
        spans.append((match.start(), match.end()))
        mid, fmt, on_disk = match.group(1), match.group(2), match.group(3)
        if mid not in metrics:
            problems.append("%s:%d: marker names unknown metric %r" % (path, _line(text, match.start()), mid))
            continue
        try:
            expected = render(mid, metrics[mid], fmt)
        except ValueError as exc:
            problems.append("%s:%d: %s: %s" % (path, _line(text, match.start()), mid, exc))
            continue
        if on_disk != expected:
            drift.append({"file": path, "line": _line(text, match.start()), "id": mid,
                          "on_disk": on_disk, "expected": expected})
    # Anything left that looks like a marker is malformed: an opening with no
    # closing, or a stray closing. Both would silently hide a number.
    covered = set()
    for start, end in spans:
        covered.update(range(start, end))
    for match in ANY_OPEN.finditer(text):
        if match.start() not in covered:
            problems.append("%s:%d: unclosed marker %r" % (path, _line(text, match.start()), match.group(1)))
    pos = text.find(CLOSE)
    while pos != -1:
        if pos not in covered:
            problems.append("%s:%d: closing marker with no opening" % (path, _line(text, pos)))
        pos = text.find(CLOSE, pos + 1)
    return problems, drift


def rewrite_text(text, metrics, path="<text>"):
    """Replace each marker's payload with the rendered value. Returns (text, problems)."""
    problems = []

    def sub(match):
        mid, fmt = match.group(1), match.group(2)
        if mid not in metrics:
            problems.append("%s:%d: marker names unknown metric %r" % (path, _line(text, match.start()), mid))
            return match.group(0)
        try:
            return "<!--m:%s%s-->%s<!--/m-->" % (
                mid, "|" + fmt if fmt else "", render(mid, metrics[mid], fmt))
        except ValueError as exc:
            problems.append("%s:%d: %s: %s" % (path, _line(text, match.start()), mid, exc))
            return match.group(0)

    return BLOCK.sub(sub, text), problems


def doc_files(root=REPO):
    """README plus every markdown page under docs/, sorted, absolute paths."""
    out = []
    readme = os.path.join(root, "README.md")
    if os.path.isfile(readme):
        out.append(readme)
    docs = os.path.join(root, "docs")
    for base, dirs, files in os.walk(docs):
        dirs.sort()
        for name in sorted(files):
            if name.endswith(".md"):
                out.append(os.path.join(base, name))
    return out


def _visible(text):
    """The prose a reader sees: no code, no markers, no links, no dates or ids."""
    text = FENCE.sub(" ", text)
    text = BLOCK.sub(" ", text)
    text = INLINE_CODE.sub(" ", text)
    text = HTML_COMMENT.sub(" ", text)
    text = URL.sub(" ", text)
    text = LINK_TARGET.sub(" ", text)
    for pattern, replacement in NON_CLAIMS:
        text = pattern.sub(replacement, text)
    return text


def numeric_claims(text):
    """Numeric literals left in the prose, as {normalized literal: count}."""
    counts = {}
    for token in NUMBER.findall(_visible(text)):
        token = token.replace(",", "").rstrip(".")
        if token:
            counts[token] = counts.get(token, 0) + 1
    return counts


def inventory(root=REPO):
    """Every un-migrated numeric literal per hand-written page."""
    files = {}
    for path in doc_files(root):
        rel = os.path.relpath(path, root)
        if rel in EXCLUDED_FILES or any(rel.startswith(d + os.sep) for d in EXCLUDED_DIRS):
            continue
        with open(path) as fh:
            files[rel] = {"counts": numeric_claims(fh.read()),
                          "reason": INVENTORY_REASON}
    return {"about": ("Numeric literals still in hand-written prose, per page, after "
                      "markers, code, links, dates and identifiers are removed. "
                      "Regenerate with gen_metrics.py --inventory after migrating a "
                      "number; --check fails when a literal appears, disappears or "
                      "changes count without this ledger changing too."),
            "excluded": dict(EXCLUDED_FILES, **EXCLUDED_DIRS),
            "files": files}


def inventory_diff(current, ledger):
    """Per-file literal count changes between the live docs and the ledger."""
    out = []
    old = (ledger or {}).get("files") or {}
    for rel in sorted(set(current["files"]) | set(old)):
        have = (current["files"].get(rel) or {}).get("counts") or {}
        want = (old.get(rel) or {}).get("counts") or {}
        for token in sorted(set(have) | set(want)):
            if have.get(token, 0) != want.get(token, 0):
                out.append({"file": rel, "literal": token,
                            "on_disk": have.get(token, 0), "ledger": want.get(token, 0)})
    return out


def run(root=REPO, metrics_path=None, write=False, update_inventory=False):
    """Check or rewrite every marked number. Returns a report dict with a code."""
    metrics_path = metrics_path or os.path.join(root, "docs", "metrics.json")
    data, problems = load_metrics(metrics_path)
    problems += validate(data)
    metrics = data.get("metrics") if isinstance(data.get("metrics"), dict) else {}
    drift, files, markers, wrote = [], 0, 0, 0
    if not problems:
        for path in doc_files(root):
            with open(path) as fh:
                text = fh.read()
            rel = os.path.relpath(path, root)
            found = len(BLOCK.findall(text))
            if found:
                files += 1
                markers += found
            bad, page_drift = check_text(text, metrics, rel)
            problems += bad
            drift += page_drift
            if write and page_drift:
                new_text, bad = rewrite_text(text, metrics, rel)
                problems += bad
                if new_text != text:
                    with open(path, "w") as fh:
                        fh.write(new_text)
                    wrote += 1
    inventory_drift, ledger_path = [], os.path.join(root, INVENTORY_REL)
    current = inventory(root)
    if update_inventory:
        os.makedirs(os.path.dirname(ledger_path), exist_ok=True)
        with open(ledger_path, "w") as fh:
            json.dump(current, fh, indent=1, sort_keys=True)
            fh.write("\n")
    else:
        try:
            with open(ledger_path) as fh:
                ledger = json.load(fh)
        except FileNotFoundError:
            problems.append("inventory ledger missing: run gen_metrics.py --inventory")
        else:
            inventory_drift = inventory_diff(current, ledger)
    report = {
        "schema": SCHEMA,
        "metrics": len(metrics),
        "files": files,
        "markers": markers,
        "drift": drift,
        "inventory_files": len(current["files"]),
        "inventory_literals": sum(sum(f["counts"].values()) for f in current["files"].values()),
        "inventory_drift": inventory_drift,
        "problems": problems,
        "wrote": wrote,
    }
    if update_inventory:
        report["code"] = 0 if not problems else 1
    else:
        report["code"] = 0 if not (problems or (drift and not write) or inventory_drift) else 1
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gen_metrics")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="report drift and write nothing (default)")
    group.add_argument("--write", action="store_true", help="update marked numbers in place")
    group.add_argument("--inventory", action="store_true",
                       help="regenerate the ledger of un-migrated numeric literals")
    ap.add_argument("--root", default=REPO, help="repository root (default: this checkout)")
    ap.add_argument("--metrics", default=None, help="path to metrics.json")
    args = ap.parse_args(argv)
    report = run(root=args.root, metrics_path=args.metrics, write=args.write,
                 update_inventory=args.inventory)
    print(json.dumps(report, indent=2))
    return report["code"]


if __name__ == "__main__":
    sys.exit(main())
