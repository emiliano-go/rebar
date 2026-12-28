"""rebar_pr: PR assistance and maintainer handlers.

Every git invocation here is READ-ONLY: diff, status, show, ls-files,
rev-parse. The handler never stages, commits, checks out, reverts or pushes;
it never writes anything into the repository. Where rebar_code inspects one
file, this handler inspects the change surface:

1. diff summary    'what changed' / 'what changed since <ref>' / 'describe
                   the pr' - files with +/- line counts plus AST-level
                   function inventory changes (added/removed/changed
                   function names) for python files: base content comes
                   from git show, current from the worktree, and the two
                   function maps are compared modulo the canonical shape
                   normalizer (a function whose body was touched is
                   'changed' even when it parses clean).
2. diff review     'review my changes' - the review engines (ruff,
                   pyflakes, structural) scoped to the lines this diff
                   actually touches: findings on unchanged lines are
                   pre-existing and are NOT reported. New files and
                   untracked files are fully in scope (every line is new).
3. triage          'what needs review' - deterministic repo risk ranking
                   over python files: engine findings plus structural
                   facts, explainable weights, top files with breakdowns.
4. todos           'todo list' - TODO/FIXME/XXX/HACK inventory with
                   file:line, over text files of the repo.

Degrade honestly: not a repository, git missing, or empty diff are all
reported as such, never guessed.
"""
from core_py.loud import fell_back as _fell_back
import ast
import hashlib
import os
import re
import shutil
import subprocess

REPO_TIMEOUT = 30
MAX_DIFF_FILES = 60
MAX_TRIAGE_FILES = 400
MAX_TODO_FILES = 800
MAX_TODO_ITEMS = 80

_SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv",
              "dist", "build", ".tox", ".mypy_cache", ".ruff_cache",
              ".pytest_cache", ".egg-info"}
_TODO_EXTS = {".py", ".js", ".mjs", ".ts", ".tsx", ".jsx", ".md", ".txt"}
_TODO_RE = re.compile(r"#*\s*(TODO|FIXME|XXX|HACK)\b:?\s*(.*)", re.I)

PR_REVIEW_RE = re.compile(
    r"\b(?:review|check)\s+(?:my\s+)?(?:changes|diff|pr)\b"
    r"|\bcode\s+review\s+of\s+my\s+changes\b", re.I)
DIFF_RE = re.compile(
    r"\b(?:what\s+changed|show\s+(?:me\s+)?the\s+diff|"
    r"summarize\s+(?:the\s+diff|my\s+changes)|diff\s+status|"
    r"describe\s+(?:the\s+)?(?:pr|pull\s+request)|"
    r"what\s+does\s+the\s+diff\s+say)\b"
    r"(?!.*\bbetween\b)", re.I)
TRIAGE_RE = re.compile(
    r"\b(?:what\s+needs\s+review|triage"
    r"(?:\s+(?:the\s+)?(?:repo|code|codebase|files))?|"
    r"what\s+should\s+i\s+review\s+first|rank\s+the\s+(?:files|repo))\b",
    re.I)
TODO_RE = re.compile(
    r"^(?:list|scan|show|inventory)\b.*\b(?:todos?|fixmes?)\b"
    r"|\b(?:todo|fixme)s?\s+(?:list|inventory|scan)\b"
    r"|\bwhat\s+todos?\b|\bany\s+todos?\b", re.I)
REF_RE = re.compile(
    r"\b(?:since|from|vs\.?|against)\s+([A-Za-z0-9_.\-/~^]+)", re.I)
PATH_RE = re.compile(
    r"\b(?:in|for|under|at)\s+(~[A-Za-z0-9_./-]+|/[A-Za-z0-9_./-]+|"
    r"\.[A-Za-z0-9_./-]+)\s*$", re.I)


def _git(repo, *args, timeout=REPO_TIMEOUT):
    """Read-only git. Returns (rc, stdout, stderr)."""
    try:
        r = subprocess.run(["git", "-C", repo] + list(args),
                           capture_output=True, text=True,
                           timeout=timeout)
        return r.returncode, r.stdout, r.stderr
    except Exception as e:
        _fell_back()
        return 127, "", str(e)[:200]


def _repo_root(start):
    """Walk up to the repository root; None when there is none."""
    if not start or not os.path.isdir(start):
        return None
    d = start
    while True:
        if os.path.exists(os.path.join(d, ".git")):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            return None
        d = parent


def _norm_path(p):
    """numstat rename forms '{old => new}' or 'old => new' -> the new path."""
    p = re.sub(r"\{[^}]*=>\s*([^}]*)\}", r"\1", p).strip()
    if " => " in p:
        p = p.split(" => ", 1)[1].strip()
    return p


def _fn_map(code):
    """name -> [raw body fingerprints] for one python file.

    None = unparseable. The fingerprint is the RAW ast dump of the
    function node - no shape normalization: a changed constant or a
    renamed local is a real change for a diff summary, while the shape
    normalizer stays reserved for clone detection."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fp = hashlib.sha1(
                ast.dump(node, annotate_fields=False).encode("utf-8")
            ).hexdigest()[:12]
            out.setdefault(node.name, []).append(fp)
    return out


def _changed_files(repo, base):
    """[{path, status A/M/D, plus, minus}] vs base, incl. untracked."""
    files = {}
    status_by_path = {}
    rc, out, _ = _git(repo, "diff", "--numstat", base, "--")
    if rc == 0:
        for line in out.splitlines():
            parts = line.split("\t", 2)
            if len(parts) < 3:
                continue
            a, d, path = parts
            path = _norm_path(path)
            plus = int(a) if a.isdigit() else 0
            minus = int(d) if d.isdigit() else 0
            files[path] = {"path": path, "plus": plus, "minus": minus}
    # One name-status call gives the real status, including renames:
    # a rename is a modification of the new path, not a brand-new file
    # whose every line would be reviewed as added.
    rc, out, _ = _git(repo, "diff", "--name-status", "-M", base, "--")
    if rc == 0:
        for line in out.splitlines():
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            letter = (parts[0] or "M")[:1]
            path = _norm_path(parts[-1])
            status_by_path[path] = {"A": "A", "D": "D"}.get(letter, "M")
    rc, out, _ = _git(repo, "ls-files", "--others", "--exclude-standard")
    if rc == 0:
        for path in out.splitlines():
            path = path.strip()
            if not path:
                continue
            full = os.path.join(repo, path)
            if os.path.isdir(full) or path in files:
                continue
            try:
                with open(full, "r", encoding="utf-8",
                          errors="replace") as fh:
                    n = len(fh.read().splitlines())
            except OSError:
                n = 0
            files[path] = {"path": path, "plus": n, "minus": 0}
    for e in files.values():
        full = os.path.join(repo, e["path"])
        if not os.path.exists(full):
            e["status"] = "D"
        elif e["path"] in status_by_path:
            e["status"] = status_by_path[e["path"]]
        else:
            rc, _, _ = _git(repo, "cat-file", "-e",
                            "%s:%s" % (base, e["path"]))
            e["status"] = "M" if rc == 0 else "A"
    return sorted(files.values(), key=lambda x: x["path"])


def _function_changes(repo, base, entry):
    """AST-level function inventory changes for one A/M python file."""
    fns = {"added": [], "removed": [], "changed": []}
    if entry["status"] == "D" or not entry["path"].endswith(".py"):
        return fns
    full = os.path.join(repo, entry["path"])
    try:
        with open(full, "r", encoding="utf-8", errors="replace") as fh:
            cur = _fn_map(fh.read())
    except OSError:
        return fns
    if cur is None:
        return fns
    if entry["status"] == "A":
        fns["added"] = sorted(cur)
        return fns
    rc, base_code, _ = _git(repo, "show", "%s:%s" % (base, entry["path"]))
    old = _fn_map(base_code if rc == 0 else "")
    if old is None:
        return fns
    fns["added"] = sorted(set(cur) - set(old))
    fns["removed"] = sorted(set(old) - set(cur))
    fns["changed"] = sorted(n for n in set(cur) & set(old)
                            if cur[n] != old[n])
    return fns


def _added_ranges(repo, base, path):
    """[(start, end)] of added line numbers in one modified file."""
    rc, out, _ = _git(repo, "diff", "-U0", base, "--", path)
    if rc != 0:
        return []
    ranges = []
    for m in re.finditer(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", out):
        start = int(m.group(1))
        count = int(m.group(2)) if m.group(2) else 1
        if count > 0:
            ranges.append((start, start + count - 1))
    return ranges


def _added_ranges_map(repo, base):
    """{path: [(start, end)]} for the whole diff in ONE git call.

    The per-file form ran `git diff` once per changed file; on a 60-file
    review that is 60 subprocesses for information the first call already
    printed.
    """
    rc, out, _ = _git(repo, "diff", "-U0", base, "--")
    if rc != 0:
        return {}
    ranges, cur = {}, None
    for line in out.splitlines():
        if line.startswith("+++ "):
            p = line[4:].strip().split("\t")[0]
            if p == "/dev/null":
                cur = None
                continue
            if len(p) >= 2 and p[0] == p[-1] == '"':
                p = p[1:-1]
            m = re.match(r"^[A-Za-z]/(.+)$", p)
            cur = _norm_path(m.group(1) if m else p)
            ranges.setdefault(cur, [])
        elif line.startswith("@@") and cur is not None:
            m = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", line)
            if m:
                start = int(m.group(1))
                count = int(m.group(2)) if m.group(2) else 1
                if count > 0:
                    ranges[cur].append((start, start + count - 1))
    return ranges


def diff_summary(repo, base):
    files = _changed_files(repo, base)[:MAX_DIFF_FILES]
    for e in files:
        e["functions"] = _function_changes(repo, base, e)
    totals = {"files": len(files),
              "plus": sum(e["plus"] for e in files),
              "minus": sum(e["minus"] for e in files),
              "added": sum(1 for e in files if e["status"] == "A"),
              "modified": sum(1 for e in files if e["status"] == "M"),
              "deleted": sum(1 for e in files if e["status"] == "D")}
    return {"status": "done", "tool": "pr", "action": "diff",
            "base": base, "repo": repo, "files": files,
            "totals": totals}


def _in_ranges(line, ranges):
    if not ranges:
        return False
    return any(a <= line <= b for a, b in ranges)


_SEVERITY_RANK = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}

# The same defect reported by two engines: one comment per fact.
_FAMILY = {"BUG002": "undefined-name", "F821": "undefined-name",
           "DEAD001": "unused-import", "F401": "unused-import",
           "DEAD003": "unused-local", "F841": "unused-local",
           "BUG001": "syntax", "parse": "syntax", "E999": "syntax"}


def _family(code):
    return _FAMILY.get(code or "", code or "")


def _severity(f):
    sev = f.get("severity")
    if sev in _SEVERITY_RANK:
        return sev
    try:
        import rebar_code
        return rebar_code._finding_severity(f)
    except Exception:
        _fell_back()
        return "medium"


def _dedupe(findings):
    seen, out = set(), []
    for f in findings:
        key = (f.get("file") or "", f.get("line") or 0,
               _family(f.get("code")))
        if key in seen:
            continue
        seen.add(key)
        out.append(f)
    return out


def review_diff(repo, base):
    """The engines scoped to what this diff touches. Pre-existing findings
    on unchanged lines are deliberately NOT reported - a reviewer asked
    about the change sees the change."""
    import rebar_code
    files = _changed_files(repo, base)
    if not files:
        return {"status": "done", "tool": "pr", "action": "review",
                "base": base, "repo": repo, "changed_files": 0,
                "deleted_files": 0, "findings": [], "counts": {},
                "severity_counts": {}, "inline": [],
                "summary_markdown": "", "engines_na": [], "clean": True,
                "detail": "no changes vs %s" % base}
    findings, na = [], []
    deleted = sum(1 for e in files if e["status"] == "D")
    changed = 0
    ranges_by_path = _added_ranges_map(repo, base)
    for e in files[:MAX_DIFF_FILES]:
        if e["status"] == "D":
            continue
        path = os.path.join(repo, e["path"])
        if not os.path.isfile(path):
            continue
        ext = os.path.splitext(path)[1].lower()
        changed += 1

        def keep(f):
            """A finding keeps its display name and gains the repo path a
            PR host needs to anchor an inline comment."""
            f["path"] = e["path"]
            findings.append(f)

        if e["status"] == "A":
            ranges = None
        else:
            ranges = ranges_by_path.get(e["path"])
            if ranges is None:
                ranges = _added_ranges(repo, base, e["path"])
        try:
            with open(path, "r", encoding="utf-8",
                      errors="replace") as fh:
                code = fh.read()
        except OSError:
            continue
        if ext != ".py":
            # The static engine's text rules (secrets, dangerous calls,
            # manifests) apply to every language, not only python.
            engine = getattr(rebar_code, "_static_findings", None)
            if engine is None:
                if "static" not in na:
                    na.append("static")
                continue
            for f in engine(code, os.path.basename(path)) or []:
                if ranges is None or _in_ranges(f["line"], ranges):
                    keep(f)
            continue
        base_fns = None
        if e["status"] == "M":
            rc, base_code, _ = _git(repo, "show",
                                    "%s:%s" % (base, e["path"]))
            old = _fn_map(base_code if rc == 0 else "")
            try:
                with open(path, "r", encoding="utf-8",
                          errors="replace") as fh:
                    cur = _fn_map(fh.read())
            except OSError:
                cur = None
            base_fns = set(cur or {}) - set(old or {}) if old is not None \
                else None
        for fn in (rebar_code._ruff_findings,
                   rebar_code._pyflakes_findings):
            r = fn(path)
            if r is None:
                if fn.__name__.strip("_") not in na:
                    na.append(fn.__name__.strip("_"))
                continue
            for f in r:
                if ranges is None or _in_ranges(f["line"], ranges):
                    keep(f)
        engine = getattr(rebar_code, "_static_findings", None)
        if engine is None:
            if "static" not in na:
                na.append("static")
        else:
            st = engine(code, os.path.basename(path))
            if st is None:
                if "static" not in na:
                    na.append("static")
            else:
                for f in st:
                    if ranges is None or _in_ranges(f["line"], ranges):
                        keep(f)
        s = rebar_code._structural_findings(code)
        if s is None:
            continue
        for f in s:
            name = f["message"].split(" ")[0]
            if e["status"] == "A":
                keep(f)
            elif base_fns is not None and name in base_fns:
                # functions that are NEW in this diff get their structure
                keep(f)
            elif ranges and _in_ranges(f["line"], ranges):
                keep(f)
    findings = _dedupe(findings)
    counts = {}
    for f in findings:
        counts[f["engine"]] = counts.get(f["engine"], 0) + 1
    severity_counts = {}
    for f in findings:
        sev = _severity(f)
        severity_counts[sev] = severity_counts.get(sev, 0) + 1
    severity_counts = dict(sorted(
        severity_counts.items(), key=lambda kv: _SEVERITY_RANK.get(kv[0], 9)))
    # Severity first: a critical security finding on line 200 must not be
    # pushed out of the capped list by a style finding on line 3.
    findings.sort(key=lambda x: (_SEVERITY_RANK.get(_severity(x), 9),
                                 x.get("file") or "",
                                 x.get("line") or 0,
                                 x.get("code") or ""))
    try:
        import code_review
        inline = code_review.inline_comments(findings[:25], "github")
        summary_md = code_review.review_markdown(findings[:25])
    except Exception:
        _fell_back()
        inline, summary_md = [], ""
    return {"status": "done", "tool": "pr", "action": "review",
            "base": base, "repo": repo,
            "changed_files": changed, "deleted_files": deleted,
            "findings": findings[:25], "total_findings": len(findings),
            "counts": counts, "severity_counts": severity_counts,
            "inline": inline, "summary_markdown": summary_md,
            "engines_na": sorted(set(na)),
            "clean": not findings}


def _repo_python_files(repo):
    """Tracked + untracked python files of the worktree, capped."""
    out = []
    seen = set()
    for extra in ([], ["--others", "--exclude-standard"]):
        rc, txt, _ = _git(repo, "ls-files", "*.py", *extra)
        if rc == 0:
            for p in txt.splitlines():
                p = p.strip()
                if p and p not in seen:
                    seen.add(p)
                    out.append(p)
                    if len(out) >= MAX_TRIAGE_FILES:
                        return out
    return out


def _walk_text_files(repo):
    """Text files for the TODO scan, skipping junk directories."""
    out = []
    for root, dirs, names in os.walk(repo):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS
                         and not d.startswith("."))
        for n in sorted(names):
            ext = os.path.splitext(n)[1].lower()
            if ext in _TODO_EXTS:
                out.append(os.path.join(root, n))
                if len(out) >= MAX_TODO_FILES:
                    return out
    return out


def _risk_weights():
    """Deterministic severity weights: undefined names are critical,
    everything else is proportional. Explainable, no learning."""
    return {"F821": 10, "F": 3, "E": 1, "W": 1,
            "long-function": 4, "deep-nesting": 3,
            "duplicate-shape": 5, "mutable-default": 2}


def triage(repo):
    import rebar_code
    pys = _repo_python_files(repo)
    if not pys:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "no python files found in %s" % repo}
    exe = shutil.which("ruff")
    ruff_by_file = {}
    ruff_na = exe is None
    if exe:
        abspys = [os.path.join(repo, p) for p in pys[:MAX_TRIAGE_FILES]]
        r = subprocess.run([exe, "check"] + abspys
                           + ["--output-format", "json", "--exit-zero"],
                           capture_output=True, timeout=120)
        try:
            import json
            rows = json.loads(r.stdout.decode("utf-8", "replace"))
        except (ValueError, TypeError):
            rows = []
        for row in rows if isinstance(rows, list) else []:
            fn = (row.get("filename") or "?")
            code = row.get("code") or ""
            w = _risk_weights().get(code,
                                    _risk_weights().get(code[:1], 1))
            ruff_by_file.setdefault(fn, []).append((code, w,
                                                    row.get("message", "")))
    files = []
    for p in pys:
        full = os.path.join(repo, p)
        try:
            with open(full, "r", encoding="utf-8", errors="replace") as fh:
                code = fh.read()
        except OSError:
            continue
        s = rebar_code._structural_findings(code)
        s = s or []
        loc = len(code.splitlines())
        ruff_f = ruff_by_file.get(os.path.abspath(full), [])
        score = sum(w for _, w, _ in ruff_f)
        ruff_n = len(ruff_f)
        st_n = len(s)
        for f in s:
            score += _risk_weights().get(f["code"], 2)
        score += loc // 500
        top = [("%s %s" % (c, m[:70])) for c, _, m in ruff_f[:2]] + \
              [f["message"][:80] for f in s[:2]]
        if score > 0:
            files.append({"path": p, "score": score,
                          "breakdown": {"ruff": ruff_n,
                                        "structure": st_n, "loc": loc},
                          "top": top})
    files.sort(key=lambda x: (-x["score"], x["path"]))
    return {"status": "done", "tool": "pr", "action": "triage",
            "repo": repo, "scanned": len(pys),
            "ruff_na": ruff_na, "files": files[:10],
            "flagged": len(files)}


def todos(repo):
    items = []
    scanned = 0
    for full in _walk_text_files(repo):
        scanned += 1
        try:
            with open(full, "r", encoding="utf-8",
                      errors="replace") as fh:
                for i, line in enumerate(fh, 1):
                    m = _TODO_RE.search(line)
                    if m:
                        items.append({
                            "file": os.path.relpath(full, repo),
                            "line": i,
                            "tag": m.group(1).upper(),
                            "text": (m.group(2) or "").strip()[:120]})
                        if len(items) >= MAX_TODO_ITEMS:
                            return {"status": "done",
                                    "tool": "pr", "action": "todos",
                                    "repo": repo, "scanned": scanned,
                                    "items": items,
                                    "total": len(items), "capped": True}
        except OSError:
            continue
    return {"status": "done", "tool": "pr", "action": "todos",
            "repo": repo, "scanned": scanned, "items": items,
            "total": len(items), "capped": False}


def handle(text, source=None):
    """Route one PR/maintainer command. Returns a response dict or None
    when the text is none of ours. Repository resolution: the loaded
    archive's source folder, or an explicit '... in <path>'."""
    is_pr = PR_REVIEW_RE.search(text)
    is_diff = DIFF_RE.search(text)
    is_tri = TRIAGE_RE.search(text)
    is_todo = TODO_RE.search(text)
    if not (is_pr or is_diff or is_tri or is_todo):
        return None
    repo = None
    m = PATH_RE.search(text)
    if m:
        cand = os.path.expanduser(m.group(1))
        if os.path.isdir(cand):
            repo = _repo_root(cand)
            if repo is None:
                return {"status": "abstain", "reason": "no_tool",
                        "detail": "%s is not a git repository" % cand}
    if repo is None and source:
        repo = _repo_root(source)
    if repo is None:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "no repository in context - load a folder with "
                          "'read the documents in <path>' or name one "
                          "(e.g. 'what changed in ~/myrepo')"}
    if not shutil.which("git"):
        return {"status": "abstain", "reason": "no_tool",
                "detail": "git is not available on PATH"}
    m = REF_RE.search(text)
    base = m.group(1) if m else "HEAD"
    rc, _, err = _git(repo, "rev-parse", "--verify",
                      "%s^{tree}" % base)
    if rc != 0:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "cannot resolve %s: %s"
                          % (base, err.strip()[:120])}
    if is_pr:
        return review_diff(repo, base)
    if is_diff:
        return diff_summary(repo, base)
    if is_tri:
        return triage(repo)
    return todos(repo)
