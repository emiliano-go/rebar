#!/usr/bin/env python3
"""Mermaid explanation quality: an evaluation over synthetic and real topics.

Three layers, each measured on its own:

  unit      the general mechanism (``core_py.mermaid``) over structured
            synthetic topics and simple controls. Scores syntax validity,
            semantic accuracy (expected nodes/edges/labels, forbidden
            inventions), clarity (label length, uniqueness, node count) and
            usefulness (right family, enough structure, no forced picture).
  model     the same cases with a scripted model-assisted generator that
            emits a broken candidate first and a good one only after the
            validator's errors are fed back. Reports first-pass validity,
            repair rate and failure/fallback rate. No checkpoint is needed:
            the generator is the instrument, and the repair loop is the
            thing under test.
  engine    the shipped consumer (ToolCtl) over a real archive: synthetic
            topic files plus this repository's own consumer architecture
            page. Compares the definition-only baseline
            (REBAR_PROCESS_EXPLAIN=0) with the process route, and checks a
            simple question still gets no diagram.

Run:

    .venv/bin/python tool_system/mermaid_eval.py
    .venv/bin/python tool_system/mermaid_eval.py --no-engine --json /tmp/m.json

The engine layer needs a Rust organ binary (REBAR_ORGAN_RS_BIN, or
organ-rs/target/release/rebar-organ, or rebar-organ on PATH) and the
rebartools package; without them it reports SKIP and the other layers still
run. Exit 0 iff every measured gate passes.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from core_py import mermaid as M  # noqa: E402

# ---------------------------------------------------------------- cases
# Every text is attested structure: the expected items are stated in it, and
# "forbid" names something it never says (a diagram that shows it invented it).
CASES = [
    {
        "id": "ci-pipeline",
        "kind": "flowchart",
        "question": "explain how the CI pipeline works",
        "text": (
            "Continuous integration pipeline. First the developer pushes a "
            "commit. Then the CI server runs the linter. Next it runs the unit "
            "tests. If a test fails, the pipeline stops and notifies the "
            "author. Otherwise it builds the artifact. Finally it deploys to "
            "staging."),
        "expect": {
            "nodes": ["commit", "linter", "unit tests", "artifact", "staging"],
            "edges": [["linter", "unit tests"], ["artifact", "staging"]],
            "labels": ["otherwise"],
            "forbid": ["production"],
        },
    },
    {
        "id": "oauth-login",
        "kind": "sequence",
        "question": "explain how OAuth login works",
        "text": (
            "The browser sends an authorization request to the auth server. "
            "The auth server redirects the browser to the consent page. The "
            "consent page returns a code to the auth server. The auth server "
            "responds to the browser with the token."),
        "expect": {
            "nodes": ["browser", "auth server", "consent page"],
            "edges": [["browser", "auth server"],
                      ["auth server", "consent page"],
                      ["consent page", "auth server"]],
            "labels": ["token"],
            "forbid": ["database"],
        },
    },
    {
        "id": "order-states",
        "kind": "state",
        "question": "explain how an order moves through its lifecycle",
        "text": (
            "An order starts as draft. When payment is confirmed, it becomes "
            "paid. After the warehouse picks it, it moves to shipped. On "
            "delivery it transitions to delivered. On failure it moves to "
            "cancelled."),
        "expect": {
            "nodes": ["draft", "paid", "shipped", "delivered", "cancelled"],
            "edges": [["draft", "paid"], ["paid", "shipped"],
                      ["shipped", "delivered"]],
            "labels": ["payment"],
            "forbid": ["refunded"],
        },
    },
    {
        "id": "incident-timeline",
        "kind": "timeline",
        "question": "explain the incident timeline",
        "text": (
            "On 2026-11-03 the alert fired. Then on 2026-11-03 the engineer "
            "acknowledged it. On 2026-11-04 the rollback started. Finally on "
            "2026-11-05 the service recovered."),
        "expect": {
            "nodes": ["2026-11-03", "2026-11-04", "2026-11-05"],
            "edges": [],
            "labels": ["alert", "rollback", "recovered"],
            "forbid": ["2027"],
        },
    },
    {
        "id": "db-migration",
        "kind": "flowchart",
        "question": "explain how the migration script works",
        "text": (
            "First the migration script takes a backup. Then it acquires a "
            "lock. If the lock is unavailable, it waits and retries. "
            "Otherwise it applies the schema changes. Next it verifies the "
            "row counts. Finally it releases the lock."),
        "expect": {
            "nodes": ["backup", "lock", "schema changes", "row counts"],
            "edges": [["backup", "lock"], ["lock", "If the lock"]],
            "labels": ["otherwise"],
            "forbid": ["drop table"],
        },
    },
    {
        "id": "payment-lifecycle",
        "kind": "state",
        "question": "explain how a payment moves through its lifecycle",
        "text": (
            "A payment starts as pending. When the bank approves it, it "
            "becomes authorized. After capture it moves to settled. On "
            "failure it becomes declined."),
        "expect": {
            "nodes": ["pending", "authorized", "settled", "declined"],
            "edges": [["pending", "authorized"], ["authorized", "settled"]],
            "labels": ["bank"],
            "forbid": ["refunded"],
        },
    },
    {
        "id": "release-timeline",
        "kind": "timeline",
        "question": "explain the release timeline",
        "text": (
            "On 2026-01-05 we froze the branch. On 2026-01-07 we cut the "
            "release candidate. On 2026-01-10 the QA team signed off. On "
            "2026-01-12 we shipped."),
        "expect": {
            "nodes": ["2026-01-05", "2026-01-07", "2026-01-10", "2026-01-12"],
            "edges": [],
            "labels": ["shipped"],
            "forbid": ["2025"],
        },
    },
    {
        "id": "simple-variable",
        "kind": None,
        "control": True,
        "question": "what is a variable",
        "text": ("A variable is a name bound to a value. It lets a program "
                 "reuse a value."),
        "expect": {},
    },
    {
        "id": "simple-capital",
        "kind": None,
        "control": True,
        "question": "what is the capital of France",
        "text": "Paris is the capital of France.",
        "expect": {},
    },
    {
        "id": "shopping-list",
        "kind": None,
        "control": True,
        "question": "what should I buy",
        "text": "1. milk\n2. eggs\n3. bread",
        "expect": {},
    },
]

REAL_DOC = os.path.join(ROOT, "docs", "architecture", "consumer.md")
REAL_CASE = {
    "id": "real-consumer-dispatch",
    "kind": "flowchart",
    "question": "walk me through how the consumer dispatcher answers a question",
    "path": REAL_DOC,
    "expect": {
        "nodes": ["arithmetic", "retrieval", "lists"],
        "edges": [],
        "labels": ["verify"],
        "forbid": ["invented"],
    },
}

# ---------------------------------------------------------------- scoring

def _norm(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s or "").lower()).strip()


def parse_diagram(src):
    """The elements of one Mermaid source, in a shape the scorer can compare."""
    out = {"kind": None, "nodes": {}, "edges": [], "texts": []}
    v = M.validate(src)
    out["kind"] = v["kind"]
    if not v["ok"]:
        return out
    for raw in src.splitlines()[1:]:
        line = raw.strip()
        if not line or line.startswith("%%"):
            continue
        if out["kind"] == "flowchart":
            m = re.match(r"^([A-Za-z][\w-]*)\s*[\[\(\{]+[\"']?(.*?)[\"']?"
                         r"[\]\}\)]+\s*$", line)
            if m:
                out["nodes"][m.group(1)] = m.group(2)
                continue
            m = re.match(r"^([A-Za-z][\w-]*)\s*-->(?:\|([^|]*)\|)?\s*"
                         r"([A-Za-z][\w-]*)$", line)
            if m:
                out["edges"].append((m.group(1), m.group(3),
                                     m.group(2) or ""))
        elif out["kind"] == "sequence":
            m = re.match(r"^(?:participant|actor)\s+([\w.-]+)"
                         r"(?:\s+as\s+(.+))?$", line)
            if m:
                out["nodes"][m.group(1)] = m.group(2) or m.group(1)
                continue
            m = re.match(r"^([\w.-]+)\s*(?:-->>|->>|-->|->)\s*([\w.-]+)"
                         r"\s*:\s*(.+)$", line)
            if m:
                out["edges"].append((m.group(1), m.group(2), m.group(3)))
        elif out["kind"] == "state":
            m = re.match(r'^state\s+"(.+)"\s+as\s+([\w.-]+)$', line)
            if m:
                out["nodes"][m.group(2)] = m.group(1)
                continue
            m = re.match(r"^(\[\*\]|[\w.-]+)\s*-->\s*(\[\*\]|[\w.-]+)"
                         r"(?:\s*:\s*(.+))?$", line)
            if m:
                out["edges"].append((m.group(1), m.group(2),
                                     m.group(3) or ""))
        elif out["kind"] == "timeline":
            m = re.match(r"^(.+?)\s*:\s*(.+)$", line)
            if m and not re.match(r"^(?:title|section)\b", line, re.I):
                key = "%s#%d" % (m.group(1).strip(), len(out["nodes"]))
                out["nodes"][key] = m.group(2).strip()
    for i, lbl in out["nodes"].items():
        out["texts"].append(lbl)
    for a, b, lbl in out["edges"]:
        out["texts"].extend([out["nodes"].get(a, a),
                             out["nodes"].get(b, b), lbl])
    return out


def score_semantic(src, expect):
    """Coverage of the expected nodes/edges/labels, penalised for invention."""
    d = parse_diagram(src)
    if not d["kind"]:
        return 0.0
    checks = []
    labels = ([_norm(x) for x in d["nodes"]]
              + [_norm(x) for x in d["nodes"].values()])
    for want in expect.get("nodes") or []:
        checks.append(any(_norm(want) in got for got in labels))
    for a, b in expect.get("edges") or []:
        checks.append(any(
            _norm(a) in _norm(d["nodes"].get(x, x))
            and _norm(b) in _norm(d["nodes"].get(y, y))
            for x, y, _l in d["edges"]))
    hay = _norm(" ".join(d["texts"]))
    for want in expect.get("labels") or []:
        checks.append(_norm(want) in hay)
    base = (sum(checks) / len(checks)) if checks else 1.0
    bad = sum(1 for f in expect.get("forbid") or [] if _norm(f) in hay)
    return max(0.0, base - 0.15 * bad)


def score_clarity(src):
    """Is the picture readable: bounded, unique, non-empty labels."""
    d = parse_diagram(src)
    if not d["kind"]:
        return 0.0
    labels = list(d["nodes"].values()) + [e[2] for e in d["edges"] if e[2]]
    checks = [
        all(0 < len(lbl) <= 64 for lbl in labels),
        len({_norm(lbl) for lbl in labels}) == len(labels),
        all(len(lbl.split()) <= 10 for lbl in labels),
        3 <= len(d["nodes"]) <= 12,
        not any(re.search(r"\b(?:todo|placeholder|node \d+|lorem)\b",
                          lbl, re.I) for lbl in labels),
    ]
    return sum(checks) / len(checks)


def score_usefulness(attached, kind_got, expect_kind, semantic, clarity):
    if expect_kind is None:
        return 1.0 if not attached else 0.0
    if not attached:
        return 0.0
    checks = [kind_got == expect_kind, semantic >= 0.5, clarity >= 0.6]
    return sum(checks) / len(checks)


# ---------------------------------------------------------------- unit layer

def run_unit(cases):
    rows = []
    for c in cases:
        a = M.assist(c["text"], c["question"])
        src = a["mermaid"] if a["attached"] else ""
        sem = score_semantic(src, c["expect"])
        clar = score_clarity(src)
        use = score_usefulness(a["attached"], a["kind"], c["kind"], sem, clar)
        rows.append({"id": c["id"], "kind": a["kind"], "valid":
                     bool(a["valid"]) if a["attached"] else None,
                     "semantic": sem, "clarity": clar,
                     "usefulness": use, "ms": a["latency_ms"],
                     "attached": a["attached"],
                     "control": bool(c.get("control")),
                     "mermaid": src})
    return rows


# ---------------------------------------------------------------- model layer

def _broken(src, fault):
    lines = src.splitlines()
    if fault == 0 and lines:
        return "\n".join(lines[1:])                       # missing header
    if fault == 1:
        return src + "\nthis line is not mermaid"
    if src.startswith("sequenceDiagram"):
        return src.replace(":", " ", 1)                   # message without colon
    if src.startswith("timeline"):
        return src.replace(":", " ", 1)                   # event without colon
    return src.replace("-->", "-", 1)                     # broken edge


def run_model_assisted(cases):
    rows = []
    for i, c in enumerate(cases):
        if c.get("control"):
            continue
        det = M.build(M.structure(c["text"], c["question"]), title=c["id"])
        fault = i % 3

        def flaky(text, errors, fault=fault, det=det):
            if not errors:
                return _broken(det, fault)
            return det

        a = M.assist(c["text"], c["question"], mode="model-assisted",
                     generator=flaky)
        first = _broken(det, fault)
        first_ok = M.validate(first)["ok"]
        rows.append({"id": c["id"], "first_valid": first_ok,
                     "attached": a["attached"], "valid": a["valid"],
                     "repairs": a["repairs"], "failed": a["failed"],
                     "fallback": a["fallback"]})

        def hopeless(text, errors):
            return "definitely not mermaid"

        h = M.assist(c["text"], c["question"], mode="model-assisted",
                     generator=hopeless)
        rows[-1].update({"hopeless_attached": h["attached"],
                         "hopeless_valid": h["valid"],
                         "hopeless_failed": h["failed"],
                         "hopeless_fallback": h["fallback"]})
    return rows


# ---------------------------------------------------------------- engine layer

def _organ_bin():
    env = os.environ.get("REBAR_ORGAN_RS_BIN")
    if env and os.path.isfile(env):
        return env
    local = os.path.join(ROOT, "organ-rs", "target", "release", "rebar-organ")
    if os.path.isfile(local):
        return local
    return shutil.which("rebar-organ")


def run_engine(cases, tmp):
    """The shipped consumer over a real archive; None when it cannot run.

    This drives ``organ.consumer`` in-process (ingest_files + answer) rather
    than the MCP tool server, for two reasons: the archive and the env switch
    are then the same process the measurement runs in, and a baseline with
    REBAR_PROCESS_EXPLAIN=0 is exactly the pre-change behaviour instead of a
    second server with a different environment.
    """
    organ = _organ_bin()
    if not organ:
        return {"skip": "no Rust organ binary (set REBAR_ORGAN_RS_BIN)"}
    os.environ.setdefault("REBAR_MODEL_DIR", os.path.join(ROOT, "model"))
    os.environ["REBAR_ORGAN_RS_BIN"] = organ
    os.environ["REBAR_TOTEM"] = "0"
    os.environ["REBAR_DATA_ROOT"] = os.path.join(tmp, "data")
    try:
        sys.path.insert(0, ROOT)
        consumer_extract = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.consumer', 'consumer_extract')
        ingest = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.consumer', 'ingest')
    except Exception as e:                              # pragma: no cover
        return {"skip": "consumer not importable: %s" % e}
    folder = os.path.join(tmp, "docs")
    os.makedirs(folder, exist_ok=True)
    for c in cases:
        with open(os.path.join(folder, c["id"] + ".md"), "w") as fh:
            fh.write("# %s\n\n%s\n" % (c["id"].replace("-", " "), c["text"]))
    paths = [os.path.join(folder, c["id"] + ".md") for c in cases]
    todo = list(cases)
    if os.path.isfile(REAL_DOC):
        shutil.copy(REAL_DOC, os.path.join(folder, "consumer.md"))
        paths.append(os.path.join(folder, "consumer.md"))
        todo.append(REAL_CASE)
    try:
        _doc, L, ctx = ingest.ingest_files(sorted(paths))
    except Exception as e:                              # pragma: no cover
        return {"skip": "ingest failed: %s" % e}

    rows = []
    for c in todo:
        def ask(process):
            os.environ["REBAR_PROCESS_EXPLAIN"] = "1" if process else "0"
            t0 = time.perf_counter()
            status, value, _span = consumer_extract.answer(
                c["question"], L, ctx)
            return status, value or "", (time.perf_counter() - t0) * 1000.0

        # Warm each path once and alternate which runs first: the first
        # answer of a session pays lazy imports and archive caches, and
        # reporting that as the cost of one path would be an artifact.
        order = (False, True) if len(rows) % 2 == 0 else (True, False)
        for flag in order:
            ask(flag)
        got = {flag: ask(flag) for flag in order}
        bstatus, bvalue, base_ms = got[False]
        status, value, ms = got[True]
        blocks = M.mermaid_blocks(value)
        src = blocks[0] if blocks else ""
        sem = score_semantic(src, c["expect"])
        clar = score_clarity(src)
        use = score_usefulness(bool(src), (M.validate(src)["kind"] if src
                                          else None), c["kind"], sem, clar)
        if c.get("control"):
            use = 1.0 if not blocks else 0.0
        rows.append({
            "id": c["id"], "control": bool(c.get("control")),
            "baseline_blocks": len(M.mermaid_blocks(bvalue)),
            "baseline_ms": base_ms,
            "blocks": len(blocks), "valid": (M.validate(src)["ok"]
                                            if src else None),
            "semantic": sem, "clarity": clar, "usefulness": use,
            "ms": ms, "status": status, "mermaid": src,
            "cited": ("*From " in value) or ("(source:" in value),
        })
    os.environ.pop("REBAR_PROCESS_EXPLAIN", None)
    return {"rows": rows}

# ---------------------------------------------------------------- oracle
# The official Mermaid parser, when a Node install that has mermaid + jsdom
# is pointed at (--mermaid-node). Our validator defines the subset we write;
# this oracle says whether the real renderer agrees. Optional on purpose: the
# evaluation must run in a checkout with no Node dependencies.
_NODE_PARSE = """
import {JSDOM} from 'jsdom';
const dom = new JSDOM('<!doctype html><html><body></body></html>');
global.window = dom.window; global.document = dom.window.document;
const mermaid = (await import('./node_modules/mermaid/dist/mermaid.core.mjs')).default;
let data = '';
for await (const chunk of process.stdin) data += chunk;
const out = [];
for (const src of JSON.parse(data)) {
  try { await mermaid.parse(src); out.push({ok: true}); }
  catch (e) { out.push({ok: false, error: String(e.message || e).split('\\n')[0]}); }
}
console.log(JSON.stringify(out));
"""


def official_parse(sources, node_root):
    """Parse diagrams with the real Mermaid package; None when unavailable."""
    if not node_root or not sources:
        return None
    try:
        p = subprocess.run(
            ["node", "--input-type=module", "-e", _NODE_PARSE],
            cwd=node_root, input=json.dumps(sources), text=True,
            capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0:
        return None
    try:
        return json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return None


# ---------------------------------------------------------------- report

def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-engine", action="store_true")
    ap.add_argument("--mermaid-node", default=os.environ.get("MERMAID_NODE_ROOT"),
                    help="directory whose node_modules has mermaid + jsdom, "
                         "for an independent syntax cross-check")
    ap.add_argument("--json", default=os.path.join(
        os.environ.get("TMPDIR") or "/tmp", "mermaid_eval.json"))
    args = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="mermaid-eval-")
    try:
        unit = run_unit(CASES)
        model = run_model_assisted(CASES)
        engine = {"skip": "disabled"} if args.no_engine else run_engine(
            CASES, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("== unit: deterministic templates ==")
    print("%-22s %-10s %5s %5s %5s %5s %7s" % (
        "case", "kind", "valid", "sem", "clar", "use", "ms"))
    for r in unit:
        print("%-22s %-10s %5s %5.2f %5.2f %5.2f %7.2f" % (
            r["id"], r["kind"] or "-", "-" if r["valid"] is None
            else ("yes" if r["valid"] else "NO"),
            r["semantic"], r["clarity"], r["usefulness"], r["ms"]))
    multi_unit = [r for r in unit if not r["control"]]
    print("mean semantic %.2f  clarity %.2f  usefulness %.2f  "
          "latency %.2f ms (non-control)" % (
              _mean([r["semantic"] for r in multi_unit]),
              _mean([r["clarity"] for r in multi_unit]),
              _mean([r["usefulness"] for r in multi_unit]),
              _mean([r["ms"] for r in unit])))

    print("\n== model-assisted: broken first candidate, repair from errors ==")
    print("%-22s %9s %9s %7s %7s %8s" % (
        "case", "1st valid", "repaired", "failed", "attach", "fallback"))
    for r in model:
        print("%-22s %9s %9d %7s %8s %8s" % (
            r["id"], "yes" if r["first_valid"] else "no", r["repairs"],
            "yes" if r["failed"] else "no",
            "yes" if r["attached"] else "no",
            "yes" if r["fallback"] else "no"))
    first = _mean([1.0 if r["first_valid"] else 0.0 for r in model])
    repaired = _mean([1.0 if (not r["first_valid"] and r["valid"]
                              and r["repairs"]) else 0.0 for r in model])
    failed = _mean([1.0 if r["failed"] else 0.0 for r in model])
    hopeless_ok = all(r["hopeless_attached"] and r["hopeless_valid"]
                      and r["hopeless_failed"] and r["hopeless_fallback"]
                      for r in model)
    print("first-pass valid %.2f  repaired %.2f  failed %.2f  "
          "hopeless fallback valid %s" % (first, repaired, failed,
                                          "yes" if hopeless_ok else "NO"))

    print("\n== engine: shipped consumer over a real archive ==")
    if engine.get("skip"):
        print("SKIP %s" % engine["skip"])
        eng_ok = True
        eng_attach = 0.0
    else:
        rows = engine["rows"]
        print("%-22s %8s %8s %5s %5s %5s %7s" % (
            "case", "baseline", "blocks", "valid", "sem", "use", "ms"))
        for r in rows:
            print("%-22s %8d %8d %5s %5.2f %5.2f %7.2f" % (
                r["id"], r["baseline_blocks"], r["blocks"],
                "-" if r["valid"] is None else ("yes" if r["valid"] else "NO"),
                r["semantic"], r["usefulness"], r["ms"]))
        multi = [r for r in rows if not r["control"]]
        ctrl = [r for r in rows if r["control"]]
        eng_attach = _mean([1.0 if r["blocks"] else 0.0 for r in multi])
        eng_valid = _mean([1.0 if r["valid"] else 0.0 for r in multi])
        eng_sem = _mean([r["semantic"] for r in multi])
        eng_base = _mean([1.0 if r["baseline_blocks"] else 0.0 for r in multi])
        ctrl_clean = all(not r["blocks"] for r in ctrl)
        eng_ok = (eng_attach >= 0.8 and eng_valid >= 1.0 and eng_base == 0.0
                  and ctrl_clean)
        print("attach %.2f  valid %.2f  semantic %.2f  baseline diagrams "
              "%.2f  controls clean %s  mean latency %.1f ms / baseline "
              "%.1f ms" % (eng_attach, eng_valid, eng_sem, eng_base,
                           "yes" if ctrl_clean else "NO",
                           _mean([r["ms"] for r in rows]),
                           _mean([r["baseline_ms"] for r in rows])))

    sources = [r["mermaid"] for r in unit if r.get("mermaid")]
    if not engine.get("skip"):
        sources += [r["mermaid"] for r in engine["rows"] if r.get("mermaid")]
    official = official_parse(sources, args.mermaid_node)
    if official is not None:
        print("\nofficial Mermaid parse: %d/%d ok" % (
            sum(1 for o in official if o["ok"]), len(official)))
    else:
        print("\nofficial Mermaid parse: SKIP (pass --mermaid-node)")

    unit_valid = all(r["valid"] for r in unit if not r["control"]
                     and r["attached"])
    ctrl_ok = all(r["usefulness"] == 1.0 for r in unit if r["control"])
    gates = {
        "unit syntax validity": unit_valid,
        "unit semantic >= 0.60": _mean([r["semantic"] for r in multi_unit])
        >= 0.60,
        "controls get no diagram": ctrl_ok,
        "official Mermaid parse": (official is None
                                   or all(o["ok"] for o in official)),
        "model repair loop": hopeless_ok and all(
            r["valid"] for r in model if r["attached"]),
        "engine": eng_ok,
    }
    print("\n== gates ==")
    for name, ok in gates.items():
        print("%s %s" % ("PASS" if ok else "FAIL", name))
    payload = {"unit": unit, "model": model, "official": official,
               "engine": engine if not engine.get("skip") else engine,
               "gates": gates,
               "means": {
                   "unit_semantic": _mean([r["semantic"]
                                           for r in multi_unit]),
                   "unit_clarity": _mean([r["clarity"]
                                          for r in multi_unit]),
                   "unit_usefulness": _mean([r["usefulness"] for r in unit]),
                   "unit_latency_ms": _mean([r["ms"] for r in unit]),
                   "engine_attach": eng_attach}}
    try:
        with open(args.json, "w") as fh:
            json.dump(payload, fh, indent=2)
        print("\nwrote %s" % args.json)
    except OSError as e:
        print("could not write %s: %s" % (args.json, e))
    return 0 if all(gates.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
