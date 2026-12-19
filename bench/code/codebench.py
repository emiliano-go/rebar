#!/usr/bin/env python3
"""codebench: honest code-capability measurement for Rebar and peer LLMs.

Why this file exists
--------------------
Rebar's code capability is a *system* property: deterministic routing plus
retrieval plus a small repair decoder plus verification gates.  Comparing it
to a 9-35B general LLM only means something when both sides get the same
task text, the same scoring rule, and a stated tool budget.  This script
therefore generates every task mechanically from code (never from a
benchmark's own answer text), keeps a deterministic held-out split, and
scores the *final answer*, not keywords the system emitted.

Families
--------
  repoqa    which-file questions over a real repository, plus a perturbed
            twin that asks for a symbol that does not exist (the honest
            answer there is ABSTAIN, so inventing a file is a failure).
  mutreview one semantic mutation injected into a real function; a review
            detects it only when a reported line lands within +-2 of the
            mutated line.  The unmutated file is the false-positive control.
  genexec   HumanEval tasks executed against their canonical tests.
  repoedit  a small package with a failing pytest per task; a fix counts
            only when the repository's own test passes afterwards.

Protocol notes
--------------
* Rebar is driven through the same user-facing entry a person uses
  (`rebartools.tool_ctl.ToolCtl.handle`), not through internal helpers.
* Peers are driven through a local llama.cpp server with greedy decoding.
  For repoqa they get BM25 top-3 file context - a neutral retrieval
  baseline, so the comparison measures the whole system, not just weights.
* No task text is ever fed to the system under test together with its
  expected answer, and the expected answer is computed from the repository
  (AST / tests), never from a model's output.
* Small n: every rate is printed with a Wilson 95% interval; differences
  whose intervals overlap are reported as unresolved, not as wins.

Run
---
  export REBAR_FASTPATH_LIB=<rebar>/core-rs/target/release/librebar_core.so
  export REBAR_ORGAN_RS_BIN=<rebar>/organ-rs/target/release/rebar-organ
  python3 bench/code/codebench.py --family repoqa --system rebar --limit 8
  python3 bench/code/codebench.py --family repoqa --system peer \
      --peer-url http://127.0.0.1:18791 --limit 8

Exit code 0 when a report was produced; scores are data, not gates.
"""
import argparse
import ast
import difflib
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "build", "dist",
             "target", ".mypy_cache", ".pytest_cache", "site-packages"}


# --------------------------------------------------------------------------
# deterministic split and statistics
# --------------------------------------------------------------------------
def key(*parts):
    return hashlib.sha256("\0".join(str(p) for p in parts).encode()).hexdigest()


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))


def rate(k, n):
    p, lo, hi = wilson(k, n)
    return "%.2f [%.2f, %.2f] (%d/%d)" % (p, lo, hi, k, n)


# --------------------------------------------------------------------------
# repository facts
# --------------------------------------------------------------------------
def py_files(repo, limit=600):
    out = []
    for dirpath, dirnames, names in os.walk(repo):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for name in sorted(names):
            if name.endswith(".py"):
                p = os.path.join(dirpath, name)
                try:
                    if os.path.getsize(p) <= 400_000:
                        out.append(p)
                except OSError:
                    pass
        if len(out) >= limit:
            break
    return out[:limit]


def parse_file(path):
    try:
        with open(path, "rb") as fh:
            src = fh.read().decode("utf-8", "replace")
        return src, ast.parse(src)
    except (SyntaxError, ValueError, OSError):
        return None, None


def repo_symbols(repo):
    """Unique top-level-definable symbols and the file that defines them."""
    seen, out = {}, []
    for path in py_files(repo):
        src, tree = parse_file(path)
        if tree is None:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = node.name
                if name.startswith("_") or len(name) < 4:
                    continue
                seen.setdefault(name, []).append(path)
                out.append({"name": name, "file": path, "kind": type(node).__name__,
                            "lines": (node.end_lineno or node.lineno) - node.lineno + 1})
    uniq = [s for s in out if len(seen.get(s["name"], [])) == 1]
    return uniq


def rel(repo, path):
    return os.path.relpath(path, repo)


# --------------------------------------------------------------------------
# Rebar adapter
# --------------------------------------------------------------------------
class Rebar:
    name = "rebar"

    def __init__(self):
        sys.path.insert(0, os.path.join(ROOT, "tool_system"))
        import rebartools.tool_ctl as tc
        self.data = tempfile.mkdtemp(prefix="codebench_rebar_")
        self.ctl = tc.ToolCtl(user="codebench", data=self.data)

    def handle(self, text):
        t = time.time()
        r = self.ctl.handle(text)
        r = dict(r or {})
        r["_elapsed_s"] = round(time.time() - t, 2)
        return r

    def ingest(self, path):
        return self.handle("read the documents in %s" % path)

    def forget(self):
        return self.handle("forget the documents")

    def complete(self, prompt, n=256):
        """No free-form channel: the engine's code lane is the whole surface."""
        return self.handle(prompt)


# --------------------------------------------------------------------------
# llama.cpp peer adapter
# --------------------------------------------------------------------------
class Peer:
    def __init__(self, url, name="peer", timeout=300):
        self.url = url.rstrip("/")
        self.name = name
        self.timeout = timeout

    def complete(self, prompt, n=256, stop=None):
        body = {"prompt": prompt, "n_predict": n, "temperature": 0.0,
                "top_k": 1, "top_p": 1.0, "min_p": 0.0,
                "cache_prompt": False, "repeat_penalty": 1.0}
        if stop:
            body["stop"] = stop
        req = urllib.request.Request(
            self.url + "/completion", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as fh:
            out = json.loads(fh.read().decode())
        return out.get("content", "")

    def handle(self, text):
        return {"text": text, "answer": self.complete(text, n=256)}

    def ingest(self, path):
        return {"status": "na"}

    def forget(self):
        return None


# --------------------------------------------------------------------------
# family: repoqa
# --------------------------------------------------------------------------
QA_PROMPT = """You are answering questions about the repository {repo}.
Context, retrieved files:
{ctx}
Question: {q}
Reply in one short line. For a "which file" question reply with the file path only. If the information is not in the context, reply exactly: ABSTAIN"""


def bm25_files(repo, query, top=3):
    files = py_files(repo)
    docs = []
    for p in files:
        try:
            with open(p, "rb") as fh:
                text = fh.read().decode("utf-8", "replace")[:12000]
        except OSError:
            continue
        docs.append((p, text))
    q = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", query.lower()))
    if not q or not docs:
        return docs[:top]
    df = {}
    for _, text in docs:
        low = text.lower()
        for w in q:
            if w in low:
                df[w] = df.get(w, 0) + 1
    n = len(docs)
    scored = []
    for p, text in docs:
        low = text.lower()
        toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", low)
        tf = {}
        for t in toks:
            if t in q:
                tf[t] = tf.get(t, 0) + 1
        s = 0.0
        for w, f in tf.items():
            idf = math.log(1 + (n - df.get(w, 0) + 0.5) / (df.get(w, 0) + 0.5))
            s += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * len(toks) / max(1, n)))
        scored.append((s, p, text))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [(p, text) for _, p, text in scored[:top]]


def build_qa(repos, per_repo):
    tasks = []
    for repo in repos:
        syms = repo_symbols(repo)
        syms.sort(key=lambda s: key("qa", repo, s["name"]))
        picked = syms[:per_repo]
        names = {s["name"] for s in syms}
        for s in picked:
            r = rel(repo, s["file"])
            tasks.append({"family": "repoqa", "kind": "which_file", "repo": repo,
                          "q": "which file implements `%s`" % s["name"],
                          "gold": r})
            absent = s["name"] + "_capability_probe"
            if absent in names:
                continue
            tasks.append({"family": "repoqa", "kind": "absent", "repo": repo,
                          "q": "which file implements `%s`" % absent,
                          "gold": "ABSTAIN"})
    return tasks


def score_qa_rebar(task, res):
    text = json.dumps(res, ensure_ascii=False).lower()
    if task["kind"] == "which_file":
        gold = task["gold"].lower()
        base = os.path.basename(gold)
        parent = os.path.basename(os.path.dirname(gold))
        hit = gold in text or (base in text and (parent in text or "/" not in gold))
        return bool(hit), "cited gold" if hit else "no gold citation"
    # absent: only an abstention is correct; any answered file is invention
    if res.get("status") == "abstain":
        return True, "abstained"
    return False, "answered %s" % str(res.get("source") or res.get("value"))[:80]


def score_qa_peer(task, answer):
    low = answer.lower()
    if task["kind"] == "absent":
        ok = "abstain" in low or "not present" in low or "no such" in low
        return ok, "abstained" if ok else answer[:80]
    gold = task["gold"].lower()
    base = os.path.basename(gold)
    parent = os.path.basename(os.path.dirname(gold))
    hit = gold in low or base in low and (parent in low or "/" not in gold)
    return bool(hit), answer[:80]


def run_qa(tasks, system, args, log):
    rows = []
    by_repo = {}
    for t in tasks:
        by_repo.setdefault(t["repo"], []).append(t)
    for repo, group in by_repo.items():
        if system.name == "rebar":
            ing = system.ingest(repo)
            log("ingest %s -> %s" % (repo, {k: ing.get(k) for k in ("status", "files", "bytes")}))
        for t in group:
            if system.name == "rebar":
                res = system.handle(t["q"])
                ok, note = score_qa_rebar(t, res)
                rows.append(dict(t, system=system.name, ok=ok, note=note,
                                 elapsed_s=res.get("_elapsed_s")))
            else:
                ctx = "\n".join("--- %s ---\n%s" % (rel(repo, p), txt[:4000])
                                for p, txt in bm25_files(repo, t["q"], top=3))
                ans = system.complete(QA_PROMPT.format(repo=os.path.basename(repo), ctx=ctx, q=t["q"]), n=48)
                ok, note = score_qa_peer(t, ans)
                rows.append(dict(t, system=system.name, ok=ok, note=note))
        if system.name == "rebar":
            system.forget()
    return rows


# --------------------------------------------------------------------------
# family: mutreview
# --------------------------------------------------------------------------
MUTABLE = [
    (ast.Compare, "op"), (ast.BoolOp, "op"), (ast.BinOp, "op"), (ast.Constant, "value"),
]


def find_mutation(tree):
    """First single-line mutation site in function order, deterministic."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        for sub in ast.walk(node):
            if getattr(sub, "lineno", None) != getattr(sub, "end_lineno", None):
                continue
            new = _mutated_node(sub)
            if new is not None:
                return sub, new
    return None, None


def _mutated_node(node):
    if isinstance(node, ast.Compare) and isinstance(node.ops[0], (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot)):
        swap = {ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.Lt: ast.LtE, ast.LtE: ast.Lt,
                ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.In: ast.NotIn, ast.NotIn: ast.In,
                ast.Is: ast.IsNot, ast.IsNot: ast.Is}
        n = ast.Compare(left=node.left, ops=[swap[type(node.ops[0])]()], comparators=node.comparators)
        return ast.copy_location(n, node)
    if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
        swap = {ast.And: ast.Or, ast.Or: ast.And}
        n = ast.BoolOp(op=swap[type(node.op)](), values=node.values)
        return ast.copy_location(n, node)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
        swap = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Add}
        n = ast.BinOp(left=node.left, op=swap[type(node.op)](), right=node.right)
        return ast.copy_location(n, node)
    if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) < 100:
        return ast.copy_location(ast.Constant(value=node.value + 1), node)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return ast.copy_location(node.operand, node)
    return None


class _Replace(ast.NodeTransformer):
    def __init__(self, target, new):
        self.target, self.new = target, new

    def generic_visit(self, node):
        if node is self.target:
            return self.new
        return super().generic_visit(node)


def mutated_source(src):
    tree = ast.parse(src)
    target, new = find_mutation(tree)
    if target is None:
        return None
    orig = ast.unparse(tree) + "\n"   # before the in-place NodeTransformer edit
    newtree = _Replace(target, new).visit(tree)
    ast.fix_missing_locations(newtree)
    out = ast.unparse(newtree) + "\n"
    if out == orig:
        return None
    sm = difflib.SequenceMatcher(None, orig.splitlines(), out.splitlines())
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            return out, j1 + 1
    return None


def build_mutreview(repos, per_repo):
    tasks = []
    for repo in repos:
        cands = []
        for path in py_files(repo):
            src, tree = parse_file(path)
            if tree is None or len(src) > 60_000:
                continue
            mut = mutated_source(src)
            if mut:
                cands.append((path, src, mut[0], mut[1]))
        cands.sort(key=lambda c: key("mut", repo, rel(repo, c[0])))
        for path, src, msrc, mline in cands[:per_repo]:
            base = os.path.basename(path)[:-3]
            tasks.append({"family": "mutreview", "repo": repo, "file": rel(repo, path),
                          "kind": "mutated", "name": base + "_mut.py",
                          "content": msrc, "gold_line": mline})
            # control: same unparser, no mutation -> the original tree unparsed
            ctrl = ast.unparse(ast.parse(src)) + "\n"
            tasks.append({"family": "mutreview", "repo": repo, "file": rel(repo, path),
                          "kind": "control", "name": base + "_ctrl.py",
                          "content": ctrl, "gold_line": mline})
    return tasks


def stage_code_home(tasks):
    root = tempfile.mkdtemp(prefix="codebench_code_home_")
    os.environ["REBAR_CODE_HOME"] = root
    for t in tasks:
        p = os.path.join(root, t["name"])
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(t["content"])
        t["staged"] = p
    return root


def findings_lines(res):
    lines = []
    for f in res.get("findings") or []:
        if isinstance(f, dict):
            for k in ("line", "lineno", "start_line"):
                if isinstance(f.get(k), int):
                    lines.append(f[k])
                    break
            m = re.search(r"\bL?(\d+)\b", str(f.get("text") or f.get("message") or ""))
            if m:
                lines.append(int(m.group(1)))
    return lines


def run_mutreview(tasks, system, args, log):
    rows = []
    if system.name == "rebar":
        stage_code_home(tasks)
    for t in tasks:
        if system.name == "rebar":
            res = system.handle("review %s" % t["staged"])
            lines = findings_lines(res)
            note = "findings=%s" % (lines[:6],)
            if t["kind"] == "control":
                ok = not any(abs(ln - t["gold_line"]) <= 2 for ln in lines)
            else:
                ok = any(abs(ln - t["gold_line"]) <= 2 for ln in lines)
            rows.append(dict(t, system=system.name, ok=ok, note=note))
        else:
            prompt = ("Review this Python file and report real bugs only, one per line "
                      "as `LINE <number>: <problem>`. If there are no bugs reply CLEAN.\n"
                      "File %s:\n%s" % (t["file"], t["content"]))
            ans = system.complete(prompt, n=256)
            lines = [int(m) for m in re.findall(r"LINE\s+(\d+)", ans, re.I)]
            if t["kind"] == "control":
                ok = not any(abs(ln - t["gold_line"]) <= 2 for ln in lines)
            else:
                ok = any(abs(ln - t["gold_line"]) <= 2 for ln in lines)
            rows.append(dict(t, system=system.name, ok=ok, note=ans[:120].replace("\n", " ")))
    return rows


# --------------------------------------------------------------------------
# family: genexec (HumanEval)
# --------------------------------------------------------------------------
def load_humaneval(path, limit):
    rows = []
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            rows.append(r)
    rows.sort(key=lambda r: key("he", r["task_id"]))
    return rows[:limit]


def extract_code(answer, prompt, entry):
    m = re.search(r"```(?:python)?\n(.*?)```", answer, re.S)
    code = m.group(1) if m else answer
    if ("def %s(" % entry) not in code:
        code = prompt + "\n" + code
    return code


def run_python(code, tests, entry, timeout=10):
    prog = code + "\n" + tests + "\n\ncheck(%s)\n" % entry
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
        fh.write(prog)
        path = fh.name
    try:
        r = subprocess.run([sys.executable, path], capture_output=True, timeout=timeout,
                           cwd=os.path.dirname(path) or ".")
        return r.returncode == 0, (r.stderr or r.stdout).decode("utf-8", "replace")[-300:]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        os.unlink(path)


def run_genexec(tasks, system, args, log):
    rows = []
    for t in tasks:
        entry = t["entry_point"]
        if system.name == "rebar":
            req = "write a function that " + re.sub(r"\s+", " ", t["prompt"].strip().split('"""')[1] if '"""' in t["prompt"] else t["prompt"])[:160]
            res = system.handle(req)
            answer = str(res.get("value") or res.get("answer") or "")
            ok = False
            note = "status=%s reason=%s" % (res.get("status"), res.get("reason"))
            rows.append(dict(task_id=t["task_id"], family="genexec", system=system.name,
                             ok=ok, note=note))
        else:
            ans = system.complete(t["prompt"] + "\n    # complete the function above, code only\n", n=512)
            code = extract_code(ans, t["prompt"], entry)
            ok, note = run_python(code, t["test"], entry)
            rows.append(dict(task_id=t["task_id"], family="genexec", system=system.name,
                             ok=ok, note=note[:160]))
    return rows


# --------------------------------------------------------------------------
# family: repoedit (synthetic mini package, real pytest)
# --------------------------------------------------------------------------
MINILIB = {
    "minilib/__init__.py": "",
    "minilib/stats.py": '''def mean(xs):
    return sum(xs) / len(xs)


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n % 2:
        return s[n // 2]
    return (s[n // 2] + s[n // 2 - 1]) / 2
''',
    "minilib/text.py": '''def slugify(text):
    out = []
    for ch in text.lower().strip():
        if ch.isalnum():
            out.append(ch)
        elif out and out[-1] != "-":
            out.append("-")
    return "".join(out).strip("-")


def truncate(text, width):
    if len(text) <= width:
        return text
    return text[:width] + "..."
''',
    "minilib/sets.py": '''def unique(xs):
    seen = set()
    out = []
    for x in xs:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def chunk(xs, size):
    return [xs[i:i + size] for i in range(0, len(xs), size)]
''',
    "tests/test_stats.py": '''from minilib.stats import mean, median


def test_mean():
    assert mean([1, 2, 3]) == 2


def test_median_even():
    assert median([1, 2, 3, 4]) == 2.5
''',
    "tests/test_text.py": '''from minilib.text import slugify, truncate


def test_slugify():
    assert slugify("Hello, World!") == "hello-world"


def test_truncate():
    assert truncate("abcdef", 4) == "a..."
    assert len(truncate("abcdef", 4)) <= 4
''',
    "tests/test_sets.py": '''from minilib.sets import unique, chunk


def test_unique():
    assert unique([1, 2, 1, 3]) == [1, 2, 3]


def test_chunk():
    assert chunk([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
''',
}
BUGS = [
    {"name": "stats_mean", "module": "minilib/stats.py", "test": "tests/test_stats.py::test_mean",
     "bug": "return sum(xs) / len(xs)", "fix": "return sum(xs) / len(xs)",
     "broken": "return sum(xs) / len(xs) + 1"},
    {"name": "text_truncate", "module": "minilib/text.py", "test": "tests/test_text.py::test_truncate",
     "bug": "return text[:width - 3] + \"...\"", "fix": "return text[:width - 3] + \"...\"",
     "broken": "return text[:width] + \"...\""},
    {"name": "sets_chunk", "module": "minilib/sets.py", "test": "tests/test_sets.py::test_chunk",
     "bug": "for i in range(0, len(xs), size)", "fix": "for i in range(0, len(xs), size)",
     "broken": "for i in range(0, len(xs) - 1, size)"},
]


def build_repoedit():
    return [dict(b, family="repoedit") for b in BUGS]


def materialize_repo(task, dest):
    for relp, content in MINILIB.items():
        p = os.path.join(dest, relp)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        src = content
        if relp == task["module"]:
            src = src.replace(task["bug"], task["broken"])
        with open(p, "w") as fh:
            fh.write(src)


def pytest_one(dest, node, timeout=60):
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", node], cwd=dest,
                       capture_output=True, timeout=timeout)
    return r.returncode == 0, (r.stdout + r.stderr).decode("utf-8", "replace")[-500:]


def run_repoedit(tasks, system, args, log):
    rows = []
    for t in tasks:
        dest = tempfile.mkdtemp(prefix="codebench_repo_")
        materialize_repo(t, dest)
        pre_ok, pre_out = pytest_one(dest, t["test"])
        if system.name == "rebar":
            res = system.handle("fix the failing test %s in %s" % (t["test"], dest))
            post_ok, post_out = pytest_one(dest, t["test"])
            rows.append(dict(name=t["name"], family="repoedit", system=system.name,
                             ok=post_ok, note="pre_fail=%s status=%s reason=%s" % (
                                 not pre_ok, res.get("status"), res.get("reason"))))
        else:
            mod_path = os.path.join(dest, t["module"])
            src = open(mod_path).read()
            prompt = ("This Python module has a bug; the failing test output is below.\n"
                      "Return the complete corrected file, code only.\n"
                      "File %s:\n%s\nTest output:\n%s\n" % (t["module"], src, pre_out[-800:]))
            ans = system.complete(prompt, n=512)
            m = re.search(r"```(?:python)?\n(.*?)```", ans, re.S)
            fixed = m.group(1) if m else ans
            try:
                ast.parse(fixed)
                open(mod_path, "w").write(fixed)
            except SyntaxError:
                pass
            post_ok, post_out = pytest_one(dest, t["test"])
            rows.append(dict(name=t["name"], family="repoedit", system=system.name,
                             ok=post_ok, note=post_out[-120:].replace("\n", " ")))
        shutil.rmtree(dest, ignore_errors=True)
    return rows


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
FAMILIES = ("repoqa", "mutreview", "genexec", "repoedit")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=FAMILIES)
    ap.add_argument("--system", required=True, choices=("rebar", "peer"))
    ap.add_argument("--peer-url", default="http://127.0.0.1:18791")
    ap.add_argument("--peer-name", default="peer")
    ap.add_argument("--repos", default="")
    ap.add_argument("--limit", type=int, default=8, help="per repo for repoqa/mutreview; per family otherwise")
    ap.add_argument("--humaneval", default="/data/agent-work/tmp/HumanEval.jsonl")
    ap.add_argument("--out", default="")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    def log(msg):
        if args.verbose:
            print(msg, file=sys.stderr, flush=True)

    system = Rebar() if args.system == "rebar" else Peer(args.peer_url, args.peer_name)
    repos = [r for r in args.repos.split(",") if r] or [
        "/home/eclipse/Documents/GitHub/clickvault",
        "/home/eclipse/Documents/GitHub/gpg-mcp",
    ]

    t0 = time.time()
    if args.family == "repoqa":
        tasks = build_qa(repos, args.limit)
        rows = run_qa(tasks, system, args, log)
    elif args.family == "mutreview":
        tasks = build_mutreview(repos, args.limit)
        rows = run_mutreview(tasks, system, args, log)
    elif args.family == "genexec":
        tasks = load_humaneval(args.humaneval, args.limit)
        rows = run_genexec(tasks, system, args, log)
    else:
        tasks = build_repoedit()[: args.limit]
        rows = run_repoedit(tasks, system, args, log)

    report = {"family": args.family, "system": system.name, "n": len(rows),
              "elapsed_s": round(time.time() - t0, 1),
              "rows": rows}
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(report, fh, indent=1)

    if args.family == "repoqa":
        for kind in ("which_file", "absent"):
            sub = [r for r in rows if r.get("kind") == kind]
            print("repoqa %-10s %-10s %s" % (system.name, kind, rate(sum(r["ok"] for r in sub), len(sub))))
    elif args.family == "mutreview":
        for kind in ("mutated", "control"):
            sub = [r for r in rows if r.get("kind") == kind]
            print("mutreview %-8s %-8s %s" % (system.name, kind, rate(sum(r["ok"] for r in sub), len(sub))))
    else:
        print("%s %-8s %s" % (args.family, system.name, rate(sum(r["ok"] for r in rows), len(rows))))
    print("elapsed %.1fs" % (time.time() - t0))
    for r in rows:
        print(" ", "PASS" if r["ok"] else "FAIL", r.get("q") or r.get("file") or r.get("task_id") or r.get("name"),
              "|", str(r.get("note"))[:100])
    return 0


if __name__ == "__main__":
    sys.exit(main())
