#!/usr/bin/env python3
"""Code search/navigation evaluation: ground truth defs, refs and callers.

Two corpora:
  synthetic  a generated tree whose definitions, references and call sites
             are known by construction (the generator records every line as
             it writes it), so the index is checked against the source of
             truth, not against another parser.
  real       local repositories (rebar by default). Ground truth is computed
             independently of the Rust index: Python from ``ast`` (defs,
             Name/Attribute occurrences, calls with their enclosing
             function), Rust from a comment/string-stripped regex scan.

For each corpus it measures definition recall/precision, reference
recall/precision, caller recall/precision, query latency (p50/p95, including
the process start), peak RSS, index size and build/incremental time. The
baselines are the tools that exist today: ``grep`` for definitions and
references, and ``rebar_code.outline`` for Python module maps.

Usage:
  python3 tool_system/codesearch_eval.py [--repo PATH]... [--organ PATH]
      [--out DIR] [--defs N] [--refs N] [--callers N] [--no-synthetic]

Exit 0 iff the index beats the grep baseline on reference precision and
reaches the recall floors below; the report is always written.
"""
import argparse
import ast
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
if HERE not in sys.path:
    sys.path.insert(0, HERE)

CODE_EXT = {".py", ".rs", ".ts", ".tsx", ".js", ".jsx"}
# Definition kinds the ground truth enumerates (functions, types, modules).
# Variables, config keys and prose headings are definitions too, but no
# independent oracle here enumerates them, so counting them would measure
# the oracle, not the index.
SCOPE_KINDS = {"function", "method", "class", "struct", "enum", "trait",
               "impl", "module", "interface", "macro", "type"}
SKIP_DIRS = {".git", ".venv", "venv", "target", "node_modules", "__pycache__",
             "dist", "build", ".mypy_cache", ".pytest_cache", "site-packages",
             ".ruff_cache", ".tox"}
RECALL_FLOOR_DEFS = 0.90
RECALL_FLOOR_REFS = 0.80
RECALL_FLOOR_CALLERS = 0.80


# ---------------------------------------------------------------- utilities

def repo_files(root, exts=None):
    exts = exts or CODE_EXT
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames
                             if d not in SKIP_DIRS and not d.startswith("."))
        for name in sorted(filenames):
            if os.path.splitext(name)[1] in exts:
                out.append(os.path.relpath(os.path.join(dirpath, name), root))
    return out


def read(root, rel):
    try:
        with open(os.path.join(root, rel), "r", encoding="utf-8",
                  errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def prf(pred, gold):
    pred, gold = set(pred), set(gold)
    tp = len(pred & gold)
    rec = tp / len(gold) if gold else 1.0
    pre = tp / len(pred) if pred else 1.0
    return rec, pre, tp, len(gold), len(pred)


class Tally:
    def __init__(self):
        self.tp = self.gold = self.pred = 0
        self.by_query = []

    def add(self, pred, gold, key=None):
        rec, pre, tp, ng, npd = prf(pred, gold)
        self.tp += tp
        self.gold += ng
        self.pred += npd
        self.by_query.append((key, rec, pre))
        return rec, pre

    def summary(self):
        rec = self.tp / self.gold if self.gold else 1.0
        pre = self.tp / self.pred if self.pred else 1.0
        f1 = 2 * rec * pre / (rec + pre) if rec + pre else 0.0
        return {"recall": round(rec, 4), "precision": round(pre, 4),
                "f1": round(f1, 4), "tp": self.tp, "gold": self.gold,
                "pred": self.pred}


# ---------------------------------------------------------------- ground truth

class GT:
    def __init__(self):
        self.defs = {}     # name -> {(path, line)}
        self.refs = {}     # name -> {(path, line)}
        self.callers = {}  # callee -> {(path, owner_line, owner_name)}

    def merge(self, other):
        for attr in ("defs", "refs", "callers"):
            dst = getattr(self, attr)
            for k, v in getattr(other, attr).items():
                dst.setdefault(k, set()).update(v)

    def counts(self):
        return {"def_names": len(self.defs), "ref_names": len(self.refs),
                "callee_names": len(self.callers),
                "defs": sum(len(v) for v in self.defs.values()),
                "refs": sum(len(v) for v in self.refs.values()),
                "call_sites": sum(len(v) for v in self.callers.values())}


def _add(bag, key, value):
    bag.setdefault(key, set()).add(value)


PY_SKIP = {"self", "cls", "super", "__name__"}


def python_gt(root, rel, gt):
    src = read(root, rel)
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return
    def visit(node, owner):
        # owner = (line, name) of the enclosing function, or None
        if isinstance(node, ast.Call):
            f = node.func
            callee = f.id if isinstance(f, ast.Name) else (
                f.attr if isinstance(f, ast.Attribute) else None)
            if callee:
                # module-level calls are call sites too: owner line 0
                _add(gt.callers, callee,
                     (rel, owner[0], owner[1]) if owner else (rel, 0, "<module>"))
        if isinstance(node, ast.Name):
            # Load only: a Store name is a binding (a definition), and the
            # index classifies it as one, so counting it as a reference
            # would compare a binding against a use.
            if node.id not in PY_SKIP and isinstance(node.ctx, ast.Load):
                _add(gt.refs, node.id, (rel, node.lineno))
        elif isinstance(node, ast.Attribute):
            if node.attr not in PY_SKIP:
                _add(gt.refs, node.attr, (rel, node.lineno))
        elif isinstance(node, ast.arg):
            _add(gt.refs, node.arg, (rel, node.lineno))
        elif isinstance(node, ast.keyword) and node.arg:
            _add(gt.refs, node.arg, (rel, node.lineno))
        elif isinstance(node, ast.alias):
            line = getattr(node, "lineno", 1)
            for part in node.name.split("."):
                _add(gt.refs, part, (rel, line))
            if node.asname:
                _add(gt.refs, node.asname, (rel, line))
        elif isinstance(node, ast.ImportFrom) and node.module:
            for part in node.module.split("."):
                _add(gt.refs, part, (rel, node.lineno))
        elif isinstance(node, ast.ExceptHandler) and node.name:
            _add(gt.refs, node.name, (rel, node.lineno))
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for name in node.names:
                _add(gt.refs, name, (rel, node.lineno))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _add(gt.defs, node.name, (rel, node.lineno))
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                new_owner = (node.lineno, node.name)
            else:
                new_owner = owner
            for child in ast.iter_child_nodes(node):
                visit(child, new_owner)
            return
        for child in ast.iter_child_nodes(node):
            visit(child, owner)
    visit(tree, None)


RUST_KEYWORDS = set("""as async await break const continue crate dyn else enum extern
false fn for if impl in let loop match mod move mut pub ref return self Self static
struct super trait true type union unsafe use where while macro_rules i8 i16 i32 i64
i128 isize u8 u16 u32 u64 u128 usize f32 f64 bool char str String Vec Option Result
Some None Ok Err Box""".split())


def strip_code(src, lang):
    """Remove comments and string/char literals, preserving newlines."""
    out = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        if c == "r" and nxt in ('"', "#") and lang == "rust":
            j = i + 1
            hashes = 0
            while j < n and src[j] == "#":
                hashes += 1
                j += 1
            if j < n and src[j] == '"':
                j += 1
                close = '"' + "#" * hashes
                k = src.find(close, j)
                k = n if k < 0 else k + len(close)
                out.append(" " + "\n" * src[i:k].count("\n"))
                i = k
                continue
        if c == '"':
            j = i + 1
            while j < n:
                if src[j] == "\\":
                    j += 2
                    continue
                if src[j] == '"':
                    j += 1
                    break
                j += 1
            out.append(" " + "\n" * src[i:j].count("\n"))
            i = j
            continue
        if c == "'" and lang == "rust":
            # lifetime ('a) or char literal ('a')
            m = re.match(r"'[A-Za-z_][A-Za-z0-9_]*", src[i:])
            if m and (i + len(m.group(0)) >= n or src[i + len(m.group(0))] != "'"):
                out.append(" ")
                i += 1
                continue
            j = i + 1
            while j < n:
                if src[j] == "\\":
                    j += 2
                    continue
                if src[j] == "'":
                    j += 1
                    break
                j += 1
            out.append(" " + "\n" * src[i:j].count("\n"))
            i = j
            continue
        out.append(c)
        i += 1
    return "".join(out)


def rust_gt(root, rel, gt):
    src = read(root, rel)
    clean = strip_code(src, "rust")
    line = lambda pos: clean.count("\n", 0, pos) + 1
    def_kw = {"fn", "struct", "enum", "trait", "mod", "const", "static", "type",
              "union", "macro_rules"}
    toks = [(m.group(0), m.start()) for m in re.finditer(r"[A-Za-z_][A-Za-z0-9_]*", clean)]
    def_positions = set()
    for i, (t, pos) in enumerate(toks):
        if t in def_kw and i + 1 < len(toks):
            name, npos = toks[i + 1]
            if name not in RUST_KEYWORDS:
                _add(gt.defs, name, (rel, line(npos)))
                def_positions.add(npos)
        if t == "impl":
            # impl Foo / impl Trait for Foo: the type after `for`, else the
            # first identifier that is not a generic parameter
            j = i + 1
            names = []
            while j < len(toks) and toks[j][0] not in ("{", ";"):
                names.append(toks[j])
                j += 1
            if names:
                chosen = names[-1]
                for k, (nm, _) in enumerate(names):
                    if nm == "for" and k + 1 < len(names):
                        chosen = names[k + 1]
                        break
                _add(gt.defs, chosen[0], (rel, line(chosen[1])))
                def_positions.add(chosen[1])
    for i, (t, pos) in enumerate(toks):
        if t in RUST_KEYWORDS or pos in def_positions:
            continue
        _add(gt.refs, t, (rel, line(pos)))


# ---------------------------------------------------------------- organ CLI

class Organ:
    def __init__(self, binary, out_dir):
        self.binary = binary
        self.out_dir = out_dir
        self.repos = {}

    def index_path(self, repo):
        import hashlib
        digest = hashlib.sha1(os.path.realpath(repo).encode()).hexdigest()[:12]
        return os.path.join(self.out_dir, digest + ".idx")

    def index(self, repo):
        path = self.index_path(repo)
        repo = os.path.realpath(repo)
        if repo not in self.repos:
            self.repos[repo] = path
        t0 = time.perf_counter()
        r = subprocess.run([self.binary, "code-index", repo, "--index", path,
                            "--json"], capture_output=True, text=True)
        ms = (time.perf_counter() - t0) * 1000
        if r.returncode != 0:
            raise RuntimeError("code-index failed: %s" % (r.stderr or r.stdout)[:500])
        return json.loads(r.stdout), ms

    def query(self, repo, *args):
        path = self.repos[os.path.realpath(repo)]
        t0 = time.perf_counter()
        r = subprocess.run([self.binary, args[0], os.path.realpath(repo),
                            *args[1:], "--index", path, "--json"],
                           capture_output=True, text=True)
        ms = (time.perf_counter() - t0) * 1000
        if r.returncode != 0:
            raise RuntimeError("%s failed: %s" % (args[0], (r.stderr or r.stdout)[:500]))
        return json.loads(r.stdout), ms


def pct(values, q):
    if not values:
        return 0.0
    v = sorted(values)
    k = max(0, min(len(v) - 1, int(round(q * (len(v) - 1)))))
    return round(v[k], 2)


# ---------------------------------------------------------------- synthetic

def make_synthetic(root):
    """Generate a tree and record its exact ground truth as it is written."""
    os.makedirs(root, exist_ok=True)
    gt = GT()
    for i in range(10):
        lines = []
        for j in range(3):
            name = "py_fn_%d_%d" % (i, j)
            callee = "py_fn_%d_%d" % ((i + 1) % 10, (j + 1) % 3)
            lines.append("def %s(x):" % name)
            gt.defs.setdefault(name, set()).add(("py/mod_%d.py" % i, len(lines)))
            lines.append("    # %s(x) in a comment is not a call" % name)
            lines.append("    return %s(x) + len(x)" % callee)
            gt.refs.setdefault(callee, set()).add(("py/mod_%d.py" % i, len(lines)))
            gt.callers.setdefault(callee, set()).add(
                ("py/mod_%d.py" % i, len(lines) - 2, name))
            lines.append("")
        lines.append("class PyClass_%d:" % i)
        gt.defs.setdefault("PyClass_%d" % i, set()).add(("py/mod_%d.py" % i, len(lines)))
        lines.append("    def method_%d(self, x):" % i)
        gt.defs.setdefault("method_%d" % i, set()).add(("py/mod_%d.py" % i, len(lines)))
        lines.append("        return py_fn_%d_0(x)" % i)
        gt.refs.setdefault("py_fn_%d_0" % i, set()).add(("py/mod_%d.py" % i, len(lines)))
        gt.callers.setdefault("py_fn_%d_0" % i, set()).add(
            ("py/mod_%d.py" % i, len(lines) - 1, "method_%d" % i))
        lines.append("")
        os.makedirs(os.path.join(root, "py"), exist_ok=True)
        with open(os.path.join(root, "py", "mod_%d.py" % i), "w") as f:
            f.write("\n".join(lines) + "\n")
    for i in range(6):
        lines = []
        lines.append("pub struct S%d { pub n: usize }" % i)
        gt.defs.setdefault("S%d" % i, set()).add(("rs/lib_%d.rs" % i, len(lines)))
        lines.append("")
        lines.append("impl S%d {" % i)
        gt.defs.setdefault("S%d" % i, set()).add(("rs/lib_%d.rs" % i, len(lines)))
        lines.append("    pub fn m%d(&mut self) -> usize {" % i)
        gt.defs.setdefault("m%d" % i, set()).add(("rs/lib_%d.rs" % i, len(lines)))
        lines.append("        helper%d() + %d" % ((i + 1) % 6, i))
        gt.refs.setdefault("helper%d" % ((i + 1) % 6), set()).add(
            ("rs/lib_%d.rs" % i, len(lines)))
        gt.callers.setdefault("helper%d" % ((i + 1) % 6), set()).add(
            ("rs/lib_%d.rs" % i, len(lines) - 1, "m%d" % i))
        lines.append("    }")
        lines.append("}")
        lines.append("")
        lines.append("pub fn helper%d() -> usize { %d }" % (i, i))
        gt.defs.setdefault("helper%d" % i, set()).add(("rs/lib_%d.rs" % i, len(lines)))
        lines.append("")
        os.makedirs(os.path.join(root, "rs"), exist_ok=True)
        with open(os.path.join(root, "rs", "lib_%d.rs" % i), "w") as f:
            f.write("\n".join(lines) + "\n")
    os.makedirs(os.path.join(root, "config"), exist_ok=True)
    cfg = {"server": {"host": "localhost", "port": 8080},
           "feature_flags": {"code_search": True, "context_pack": True}}
    with open(os.path.join(root, "config", "settings.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    return gt


# ---------------------------------------------------------------- evaluation

def sample(names, predicate, limit, seed=7):
    import random
    pool = [n for n in sorted(names) if predicate(names[n])]
    random.Random(seed).shuffle(pool)
    return pool[:limit]


def eval_corpus(organ, repo, gt, limits):
    repo = os.path.realpath(repo)
    # always measure a cold build; the incremental number comes from the
    # second call on the index this one wrote
    try:
        os.unlink(organ.index_path(repo))
    except OSError:
        pass
    idx, build_ms = organ.index(repo)
    incremental, incr_ms = organ.index(repo)
    res = {"repo": repo, "files": idx["files"], "symbols": idx["symbols"],
           "index_refs": idx["refs"], "imports": idx["imports"],
           "index_bytes": idx["index_bytes"], "source_bytes": idx["bytes"],
           "build_ms": round(build_ms, 1), "incremental_ms": round(incr_ms, 1),
           "incremental_unchanged": incremental["unchanged"],
           "peak_rss_kb": idx["peak_rss_kb"],
           "ground_truth": gt.counts(), "defs": {}, "refs": {},
           "callers": {}, "latency_ms": {}}

    # --- definitions
    def_names = sample(gt.defs, lambda v: 1 <= len(v) <= 5, limits["defs"])
    tal = Tally()
    lat = []
    for name in def_names:
        r, ms = organ.query(repo, "code-def", name)
        lat.append(ms)
        pred = {(h["path"], h["line"]) for h in r["definitions"]
                if h["kind"] in SCOPE_KINDS}
        tal.add(pred, gt.defs[name], name)
    res["defs"]["organ"] = tal.summary()
    res["latency_ms"]["code-def"] = {"p50": pct(lat, 0.5), "p95": pct(lat, 0.95)}

    # grep baseline for the same names (python/rust def shapes)
    tal_grep = Tally()
    texts = {rel: read(repo, rel) for rel in repo_files(repo)}
    for name in def_names:
        pred = set()
        for rel, text in texts.items():
            for n, line in enumerate(text.splitlines(), 1):
                if re.search(r"\b(?:def|class|fn|struct|enum|trait|mod|const|static|type)\s+%s\b"
                             % re.escape(name), line):
                    pred.add((rel, n))
        tal_grep.add(pred, gt.defs[name], name)
    res["defs"]["grep"] = tal_grep.summary()

    # rebar_code.outline baseline: top-level python defs, one file at a time
    try:
        import rebar_code
        out_tal = Tally()
        for rel in repo_files(repo, {".py"})[:25]:
            try:
                tree = ast.parse(read(repo, rel))
            except SyntaxError:
                continue
            top = {(rel, n.lineno) for n in tree.body
                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                                     ast.ClassDef))}
            r = rebar_code.outline(None, "outline %s" % os.path.join(repo, rel))
            pred = set()
            if isinstance(r, dict) and r.get("status") == "done":
                for c in r.get("classes", []):
                    pred.add((rel, c["line"]))
                for f in r.get("functions", []):
                    pred.add((rel, f["line"]))
            out_tal.add(pred, top, rel)
        res["defs"]["outline"] = out_tal.summary()
    except Exception as exc:  # outline unavailable: report, never fake
        res["defs"]["outline"] = {"error": str(exc)[:160]}

    # --- references
    ref_names = sample(gt.refs, lambda v: 2 <= len(v) <= 400, limits["refs"])
    tal = Tally()
    lat = []
    for name in ref_names:
        r, ms = organ.query(repo, "code-refs", name, "--k", "2000")
        lat.append(ms)
        pred = {(h["path"], h["line"]) for h in r["references"]}
        tal.add(pred, gt.refs[name], name)
    res["refs"]["organ"] = tal.summary()
    res["latency_ms"]["code-refs"] = {"p50": pct(lat, 0.5), "p95": pct(lat, 0.95)}

    tal_grep = Tally()
    lat = []
    for name in ref_names:
        t0 = time.perf_counter()
        r = subprocess.run(["grep", "-rnw", "--include=*.py", "--include=*.rs",
                            "--include=*.ts", "--include=*.tsx", "--include=*.js",
                            "--include=*.jsx", "-I", name, repo],
                           capture_output=True, text=True)
        lat.append((time.perf_counter() - t0) * 1000)
        pred = set()
        for line in r.stdout.splitlines():
            parts = line.split(":", 2)
            if len(parts) >= 2:
                try:
                    pred.add((os.path.relpath(parts[0], repo), int(parts[1])))
                except ValueError:
                    pass
        tal_grep.add(pred, gt.refs[name], name)
    res["refs"]["grep"] = tal_grep.summary()
    res["latency_ms"]["grep"] = {"p50": pct(lat, 0.5), "p95": pct(lat, 0.95)}

    # --- callers
    callees = sample(gt.callers, lambda v: 1 <= len(v) <= 20, limits["callers"])
    tal = Tally()
    lat = []
    for name in callees:
        r, ms = organ.query(repo, "code-callers", name)
        lat.append(ms)
        pred = {(g["path"], g["owner_line"]) for g in r["callers"]}
        gold = {(p, ln) for (p, ln, _owner) in gt.callers[name]}
        tal.add(pred, gold, name)
    res["callers"]["organ"] = tal.summary()
    res["latency_ms"]["code-callers"] = {"p50": pct(lat, 0.5), "p95": pct(lat, 0.95)}
    return res


# ---------------------------------------------------------------- report

def markdown(report):
    L = ["# Code search/navigation evaluation", ""]
    for corpus in report["corpora"]:
        r = corpus
        L += ["## %s - %s" % (r["kind"], r["repo"]), "",
              "files %d, symbols %d, refs %d, imports %d, index %d bytes "
              "(%.2fx source), build %.0f ms, incremental %.0f ms, peak RSS %d kB"
              % (r["files"], r["symbols"], r["index_refs"], r["imports"],
                 r["index_bytes"],
                 (r["index_bytes"] / r["source_bytes"]) if r["source_bytes"] else 0,
                 r["build_ms"], r["incremental_ms"], r["peak_rss_kb"]), "",
              "| task | tool | recall | precision | f1 |", "|---|---|---|---|---|"]
        for task in ("defs", "refs", "callers"):
            for tool, m in r[task].items():
                if "recall" in m:
                    L.append("| %s | %s | %.3f | %.3f | %.3f |"
                             % (task, tool, m["recall"], m["precision"], m["f1"]))
                else:
                    L.append("| %s | %s | - | - | %s |"
                             % (task, tool, json.dumps(m)[:80]))
        lat = ", ".join("%s p50 %.1f/p95 %.1f ms" % (k, v["p50"], v["p95"])
                        for k, v in r["latency_ms"].items())
        L += ["", "latency: " + lat, ""]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", action="append", default=[])
    ap.add_argument("--organ", default=os.environ.get("REBAR_ORGAN_BIN") or
                    os.path.join(ROOT, "organ-rs", "target", "release", "rebar-organ"))
    ap.add_argument("--out", default=os.path.join(
        os.environ.get("TMPDIR") or tempfile.gettempdir(), "codesearch-eval"))
    ap.add_argument("--defs", type=int, default=50)
    ap.add_argument("--refs", type=int, default=50)
    ap.add_argument("--callers", type=int, default=30)
    ap.add_argument("--no-synthetic", action="store_true")
    args = ap.parse_args(argv)

    if not os.access(args.organ, os.X_OK):
        print("no rebar-organ at %s (build organ-rs or set REBAR_ORGAN_BIN)" % args.organ,
              file=sys.stderr)
        return 2
    os.makedirs(args.out, exist_ok=True)
    organ = Organ(args.organ, args.out)
    limits = {"defs": args.defs, "refs": args.refs, "callers": args.callers}
    report = {"organ": args.organ, "limits": limits, "corpora": []}

    if not args.no_synthetic:
        syn = os.path.join(args.out, "synthetic")
        shutil.rmtree(syn, ignore_errors=True)
        gt = make_synthetic(syn)
        r = eval_corpus(organ, syn, gt, limits)
        r["kind"] = "synthetic"
        report["corpora"].append(r)
        print("== synthetic ==")
        print(json.dumps({k: r[k] for k in ("defs", "refs", "callers")}, indent=1))

    for repo in args.repo:
        gt = GT()
        for rel in repo_files(repo):
            ext = os.path.splitext(rel)[1]
            if ext == ".py":
                python_gt(repo, rel, gt)
            elif ext == ".rs":
                rust_gt(repo, rel, gt)
        r = eval_corpus(organ, repo, gt, limits)
        r["kind"] = "real"
        report["corpora"].append(r)
        print("== %s ==" % repo)
        print(json.dumps({k: r[k] for k in ("defs", "refs", "callers")}, indent=1))

    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    md = markdown(report)
    with open(os.path.join(args.out, "report.md"), "w") as f:
        f.write(md)
    print(md)

    ok = True
    for r in report["corpora"]:
        d, rf, cl = r["defs"]["organ"], r["refs"]["organ"], r["callers"]["organ"]
        if d["recall"] < RECALL_FLOOR_DEFS or rf["recall"] < RECALL_FLOOR_REFS:
            ok = False
        if r["callers"] and cl["recall"] < RECALL_FLOOR_CALLERS:
            ok = False
        if rf["precision"] <= r["refs"]["grep"]["precision"]:
            ok = False
    print("EVAL-%s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
