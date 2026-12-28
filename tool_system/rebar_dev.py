"""rebar_dev: the code handlers developer usage ranks highest.

Built from measured developer usage, Stack Overflow Developer
Survey 2026 AI chapter (https://survey.stackoverflow.co/2026/ai,
n=12,547): the ranked reasons developers use agents are familiar-area
generation 69.3%, debugging 63.8%, technical questions 59.4%, test writing
58.1%, unfamiliar-area 56.0%, documentation 51.1%, PR review 40.5%,
security 34.6% (highest expected growth, +37.9%). REBAR already covers
generation, questions, onboarding and review; this module fills the
measured gaps, in that priority order:

  'write tests for <file>'  - copy the codebase's OWN test style
                              (best sibling template by imports and
                              locality), rename the subject to the
                              target, then gate by ACTUALLY RUNNING
                              pytest on a materialized copy.
  'what broke' / 'debug'    - run the repo's tests, parse the traceback
                              frames, anchor each frame to its source
                              line, and attribute it: which commit last
                              touched that file, whether that exact
                              line sits in the uncommitted diff.
  'docstring coverage'      - AST scan: which public functions/classes
                              lack docstrings, per file, ranked.

Doctrine unchanged: copy+substitute only (the test handler never invents
assertions - the gate reports honestly what passes and what does not),
engine-emitted findings only, honest abstain and na. git stays
read-only; nothing here writes to the repository."""
from core_py.loud import fell_back as _fell_back

import ast
import os
import re
import sys
import tempfile

import rebar_code
import rebar_pr
import skeleton

TEST_RE = re.compile(
    r"\b(?:write|generate|add|create|make)\s+(?:the\s+)?(?:unit\s+)?"
    r"tests?\s+(?:for|of|against)\s+(.+?)\s*$", re.I)
DEBUG_RE = re.compile(
    r"\b(?:what\s+broke(?:\s+(?:in\s+)(?:the\s+)?(?:repo|code|tests?))?|"
    r"run\s+the\s+tests|"
    r"debug(?:\s+(?:the\s+)?(?:failing\s+)?(?:tests?|file|error|repo|code))?|"
    r"why\s+(?:does|did|is)\s+(?:the\s+)?(.+?)\s+(?:fail(?:ing)?|break(?:ing)?)\b"
    r")", re.I)
DOCINV_RE = re.compile(
    r"\bdocstrings?\s+(?:coverage|inventory|audit|report)|"
    r"which\s+(?:functions?|classes?|modules?)\s+"
    r"(?:lack|are\s+missing|need|have\s+no)\s+docstrings?", re.I)
MERGE_RE = re.compile(
    r"\b(?:assemble|merge)\s+([A-Za-z_][\w./-]*)\s+from\s+"
    r"([A-Za-z_][\w./-]*"
    r"(?:\s*,\s*|\s+\+\s*|\s+and\s+"
    r"[A-Za-z_][\w./-]*)+)"
    r"(?=\s+renaming\b|\s*$)", re.I)

MAX_TREE_FILES = 2000
MAX_TREE_BYTES = 8 * 1024 * 1024


# ---------- shared helpers ----------

def _py_path_env(root):
    """Env with PYTHONPATH covering src-layout (src/) and the root -
    the deterministic, install-free way tests in such repos import
    their own package."""
    e = dict(os.environ)
    paths = [p for p in (os.path.join(root, "src"), root)
             if os.path.isdir(p)]
    if e.get("PYTHONPATH"):
        paths.append(e["PYTHONPATH"])
    e["PYTHONPATH"] = os.pathsep.join(paths)
    return e


def _is_test(path):
    b = os.path.basename(path)
    return b.startswith("test_") or b.endswith("_test.py")


def _read(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def _imports_of(code):
    """Module-name candidates from top-level imports: both the top and
    last dotted segment (src-layout tests do 'from pkg.mod import x';
    the basename-relevant subject is the LAST segment) plus imported
    names ('from pkg import mod')."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return set()
    out = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for a in node.names:
                parts = a.name.split(".")
                out.add(parts[0])
                out.add(parts[-1])
        elif isinstance(node, ast.ImportFrom) and node.module:
            parts = node.module.split(".")
            out.add(parts[0])
            out.add(parts[-1])
            for a in node.names:
                out.add(a.name.split(".")[-1])
    return out


def _stems(files):
    """Map of module stem -> file (for local-import detection)."""
    out = {}
    for f in files:
        if f.endswith(".py"):
            out.setdefault(os.path.splitext(os.path.basename(f))[0], f)
    return out


def _materialized_copy(files, extra=None):
    """Write the archive tree (plus extra {rel: code}) to a temp dir.
    Returns the dir or None when the tree exceeds the caps."""
    rels = []
    root = None
    for f in files:
        if not f.endswith(".py"):
            continue
        rels.append(f)
    if not rels:
        return None
    root = os.path.commonpath([f if os.path.isdir(f) else os.path.dirname(f)
                               for f in rels]) if len(rels) > 1 \
        else os.path.dirname(rels[0])
    root = root or "/"
    pairs = {}
    total = 0
    for f in rels:
        code = _read(f)
        if code is None:
            continue
        total += len(code)
        if len(pairs) >= MAX_TREE_FILES or total > MAX_TREE_BYTES:
            return None
        pairs[os.path.relpath(f, root)] = code
    td = tempfile.mkdtemp(prefix="rebardev_tree_")
    for rel, code in pairs.items():
        p = os.path.join(td, rel)
        d = os.path.dirname(p)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(code)
    for rel, code in (extra or {}).items():
        p = os.path.join(td, rel)
        d = os.path.dirname(p)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(code)
    return td


# ---------- test handler (usage rank 4: 58.1%) ----------

def _public_funcs(code):
    """Ordered {name: node} of public top-level functions (sync/async),
    underscore names excluded - classes and methods are not
    smoke-derivable without an instance."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return {}
    out = {}
    for node in tree.body:
        if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and not node.name.startswith("_")):
            out[node.name] = node
    return out


def _minimal_value(ann):
    """Literal source text for a primitive-annotated parameter. None
    when the annotation is missing or names a custom type: the call
    would be a guess, so the function is skipped instead."""
    if not isinstance(ann, ast.Name):
        return None
    return {"int": "1", "float": "1.0", "str": '""', "bool": "True",
            "list": "[]", "dict": "{}", "set": "set()",
            "tuple": "()", "bytes": 'b""'}.get(ann.id)


def _smoke_args(node):
    """Call-argument source lists from a signature: required params
    need primitive annotations (defaults are omitted, *args/**kwargs
    are left empty). Returns (args, kwargs, skip_reason)."""
    pos = list(getattr(node.args, "posonlyargs", [])) + \
        list(node.args.args)
    ndef = len(node.args.defaults)
    out, kw = [], []
    for a in pos[:len(pos) - ndef] if ndef else pos:
        v = _minimal_value(a.annotation)
        if v is None:
            return None, None, ("untyped or complex param '%s'" % a.arg)
        out.append(v)
    for a, d in zip(node.args.kwonlyargs, node.args.kw_defaults):
        if d is None:
            v = _minimal_value(a.annotation)
            if v is None:
                return None, None, \
                    ("untyped or complex kw-only param '%s'" % a.arg)
            kw.append("%s=%s" % (a.arg, v))
    return out, kw, None


def _dotted(root, path):
    """Importable dotted path of a module relative to the tree root,
    src-layout aware ('src/pkg/mod.py' -> 'pkg.mod')."""
    rel = os.path.relpath(path, root)
    parts = (os.path.dirname(rel).split(os.sep) if os.sep in rel
             else []) + [os.path.splitext(os.path.basename(rel))[0]]
    if parts and parts[0] == "src":
        parts = parts[1:]
    return ".".join(p for p in parts if p and p != ".")


def _smoke_block(dotted, funcs, base=""):
    """Signature-derived smoke tests for the given [(name, node)].
    The whole assertion is 'this function can be called' - values come
    from primitive annotations, behavior is never invented. A smoke
    name already defined in the copied template is skipped honestly,
    never double-defined. Returns (code, tested_names, skipped)."""
    body, tested, skipped, need_async = [], [], [], False
    for name, node in funcs:
        args, kw, why = _smoke_args(node)
        if why:
            skipped.append({"fn": name, "reason": why})
            continue
        if "def test_%s_smoke" % name in (base or ""):
            skipped.append({"fn": name,
                            "reason": "template already defines "
                                      "test_%s_smoke" % name})
            continue
        call = "%s(%s)" % (name, ", ".join(args + kw))
        if isinstance(node, ast.AsyncFunctionDef):
            need_async = True
            body += ["def test_%s_smoke():" % name,
                     '    """Async smoke: %s can be awaited."""' % name,
                     "    asyncio.run(%s)" % call, ""]
        else:
            body += ["def test_%s_smoke():" % name,
                     '    """Smoke: %s can be called."""' % name,
                     "    %s" % call, ""]
        tested.append(name)
    if not tested:
        return None, [], skipped
    head = (["import asyncio"] if need_async else [])
    head.append("from %s import %s" % (dotted, ", ".join(tested)))
    return "\n".join(head) + "\n\n\n" + "\n".join(body), tested, skipped


def test_handler(files, text, source=None):
    """Write a test file for the target by (a) copying the codebase's
    own best-MATCHING test template and renaming its subject, then
    (b) appending signature-derived smoke tests for exactly the
    target's functions no existing test references. A smoke test's
    whole assertion is 'this function can be called' - call values
    come from primitive type annotations, behavior is never invented.
    The gate runs pytest on a materialized copy and reports honestly
    what passed and what did not."""
    m = TEST_RE.search(text)
    if not m:
        return None
    target = m.group(1).strip().strip("'\"").rstrip(".!?")
    target = re.sub(r"\s+renaming\s+.*$", "", target).strip()
    if not files:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "no document archive loaded - say 'read the "
                          "documents in <folder>' first"}
    path = skeleton.find_template(files, target)
    if path is None or not path.endswith(".py"):
        return {"status": "abstain", "reason": "no_tool",
                "detail": "cannot resolve '%s' to a python module in "
                          "the loaded archive" % target}
    if _is_test(path):
        return {"status": "abstain", "reason": "no_tool",
                "detail": "%s is already a test file" %
                          os.path.basename(path)}
    tgt_code = _read(path) or ""
    try:
        ast.parse(tgt_code)
    except (SyntaxError, ValueError):
        return {"status": "abstain", "reason": "no_tool",
                "detail": "%s does not parse - nothing to test"
                          % os.path.basename(path)}
    tgt_stem = os.path.splitext(os.path.basename(path))[0]
    pub = _public_funcs(tgt_code)
    if not pub:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "%s has no public top-level functions - "
                          "nothing to test" % os.path.basename(path)}
    py_files = [f for f in files if f.endswith(".py")]
    tree_root = (os.path.commonpath([os.path.dirname(f)
                                      for f in py_files])
                 if len(py_files) > 1 else os.path.dirname(py_files[0]))
    # functions already referenced by any existing test in the archive
    covered = set()
    for f in py_files:
        if _is_test(f):
            body = _read(f) or ""
            for n in pub:
                if re.search(r"\b%s\b" % re.escape(n), body):
                    covered.add(n)
    tpls = [f for f in py_files if _is_test(f)]
    tgt_imports = _imports_of(tgt_code)
    stems = _stems(files)
    tgt_dir = os.path.dirname(path)

    # rank sibling test templates: the near-universal test_<module>.py
    # convention first, then locality, then import overlap - all
    # deterministic
    def score(t):
        code = _read(t)
        base = os.path.basename(t)
        if code is None:
            return (0, -1, -1, "")
        name_aff = 1 if tgt_stem in base else 0
        try:
            ast.parse(code)
        except (SyntaxError, ValueError):
            return (0, -1, -1, base)
        imps = _imports_of(code)
        local = {i for i in imps if i in stems}
        overlap = len(local & (tgt_imports | {tgt_stem}))
        same_dir = 1 if os.path.dirname(t) == tgt_dir else 0
        return (name_aff, same_dir, overlap, base)

    tpl = subject = seg = None
    stats = {}
    base_code = None
    for best in sorted(tpls, key=score, reverse=True):
        # a template earns the copy only when it MEANINGFULLY matches:
        # filename affinity (test_<module>.py) or function-name overlap
        # with its subject module (the round-1 shape-similarity signal
        # - copied calls then reference functions the target really
        # has). Otherwise it is noise, and the signature smoke tests
        # carry the file alone.
        tpl_code = _read(best)
        if tpl_code is None:
            continue
        counts = {}
        for imp in _imports_of(tpl_code):
            if imp in stems:
                counts[imp] = len(re.findall(
                    r"\b%s\b" % re.escape(imp), tpl_code))
        if not counts:
            continue
        cand = max(counts, key=lambda k: (counts[k], k))
        if tgt_stem in os.path.basename(best) and tgt_stem in stems:
            cand = tgt_stem
        if cand != tgt_stem:
            sub_fns = set(_public_funcs(_read(stems[cand]) or ""))
            if not (set(pub) & sub_fns):
                continue
        s = skeleton.derive_map(tgt_stem, cand)
        if not s and "_" not in cand and "_" not in tgt_stem:
            s = {cand: tgt_stem}
        if s:
            tpl, subject, seg = best, cand, s
            break
    everywhere = bool(skeleton.EVERYWHERE_RE.search(text))
    if seg is not None:
        seg = dict(seg)
        seg.update(skeleton.parse_renames(text))
        base_code, stats = skeleton.rename_source(_read(tpl), seg,
                                                  everywhere)

    # smoke targets: public functions no existing test references and
    # the copied template does not already exercise
    gen_names = {n for n in pub if base_code and
                 re.search(r"\b%s\b" % re.escape(n), base_code)}
    uncovered = [n for n in pub
                 if n not in covered and n not in gen_names]
    smoke_code, smoke_added, smoke_skipped = _smoke_block(
        _dotted(tree_root, path), [(n, pub[n]) for n in uncovered],
        base_code or "")

    if base_code and smoke_code:
        new_code = base_code.rstrip("\n") + "\n\n\n" + smoke_code
    elif base_code:
        new_code = base_code
    elif smoke_code:
        new_code = smoke_code
    elif covered or gen_names:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "all %d public functions of %s are already "
                          "referenced by existing tests - nothing new "
                          "to write" % (len(pub), tgt_stem)}
    else:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "no matching test template and no "
                          "signature-derivable function in %s: %s" %
                          (tgt_stem, "; ".join(
                              "%s (%s)" % (s["fn"], s["reason"])
                              for s in smoke_skipped))}
    # the output name always derives from the TARGET (through the rename
    # map): a template that happens to exercise the target via another
    # module's fixtures must not keep the template's own file name
    out_name = "test_%s.py" % skeleton._rename_token(tgt_stem, seg or {})
    try:
        ast.parse(new_code)
        parses = True
    except SyntaxError:
        parses = False

    # gate: materialize the tree + generated test NEXT TO the template
    # (conftest fixtures resolve only from the template's own directory)
    gate = {"parses": parses}
    if parses:
        # next to the template (its conftest fixtures resolve from
        # there), or next to the target when no template applies
        rel_dir = os.path.dirname(os.path.relpath(
            tpl if tpl is not None else path, tree_root))
        out_rel = (rel_dir + "/" + out_name) if rel_dir else out_name
        tree_dir = _materialized_copy(files, {out_rel: new_code})
        if tree_dir:
            interp = rebar_code._pytest_interp()
            if interp:
                rebar_rc, txt = rebar_code._run(
                    [interp, "-m", "pytest", "-q", out_rel,
                     "--no-header"], cwd=tree_dir,
                    env=_py_path_env(tree_dir),
                    timeout=rebar_code.TESTS_TIMEOUT)
                gate["rc"] = rebar_rc
                gate["output"] = txt.strip()[-400:]
                mm = re.search(r"(\d+) passed", txt)
                fm = re.search(r"(\d+) failed", txt)
                cm = re.search(r"(\d+) (?:error|errors)", txt)
                gate["passed"] = int(mm.group(1)) if mm else 0
                gate["failed"] = int(fm.group(1)) if fm else 0
                gate["errors"] = int(cm.group(1)) if cm else 0
            else:
                gate["output"] = "na: no interpreter with pytest found"
        else:
            gate["output"] = ("run-gate skipped: tree exceeds %d files "
                              "or %d MB" % (MAX_TREE_FILES,
                                            MAX_TREE_BYTES // 1024 // 1024))
    else:
        out_rel = out_name
    return {"status": "done", "tool": "tests", "action": "write",
            "target": path, "target_stem": tgt_stem,
            "template": tpl, "subject": subject, "map": seg,
            "covered": sorted(covered & set(pub)),
            "smoke_added": smoke_added,
            "smoke_skipped": smoke_skipped,
            "smoke_only": base_code is None,
            "strings": everywhere, "out": out_rel,
            "tokens_renamed": sum(stats.values()),
            "code": new_code, "gate": gate}


# ---------- assemble handler: volume by union of template blocks ----------
# The threshold study measured copy+rename's ceiling as the
# union of template blocks: 'assemble' reaches it. One file from N
# sources under ONE shared rename map - top-level blocks concatenated
# byte-identically, imports merged and deduplicated, the first source's
# module docstring kept. Duplicate top-level names are refused, never
# silently shadowed. Per-line copies only: no block is invented.

def _top_name(node):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                         ast.ClassDef)):
        return node.name
    if isinstance(node, ast.Assign) and node.targets:
        t = node.targets[0]
        return t.id if isinstance(t, ast.Name) else None
    if isinstance(node, ast.AnnAssign) \
            and isinstance(node.target, ast.Name):
        return node.target.id
    return None


def _node_seg(node, lines):
    """Byte-identical source of a top-level node, decorators included."""
    start = min([node.lineno] + [d.lineno for d in
                                 getattr(node, "decorator_list", [])])
    return "".join(lines[start - 1:node.end_lineno])


def merge_handler(files, text):
    m = MERGE_RE.search(text)
    if not m:
        return None
    if not files:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "no document archive loaded - say 'read the "
                          "documents in <folder>' first"}
    new_name, frag = m.group(1), m.group(2)
    srcs = [s for s in re.split(r"\s*(?:,|\+)\s*|\s+and\s+", frag,
                                flags=re.I) if s]
    paths = []
    for s in srcs:
        p = skeleton.find_template(files, s)
        if p is None or not p.endswith(".py"):
            return {"status": "abstain", "reason": "no_tool",
                    "detail": "cannot resolve '%s' to a python module "
                              "in the loaded archive" % s}
        if p not in paths:
            paths.append(p)
    if len(paths) < 2:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "assembling needs at least two distinct "
                          "python sources"}
    if not new_name.endswith(".py"):
        new_name += ".py"
    new_stem = os.path.splitext(os.path.basename(new_name))[0]
    seg = dict(skeleton.derive_map(
        new_stem, os.path.splitext(os.path.basename(paths[0]))[0]))
    seg.update(skeleton.parse_renames(text))
    everywhere = bool(skeleton.EVERYWHERE_RE.search(text))
    blocks, imp_order, imp_map = [], [], {}
    doc, per, seen, collisions = None, [], {}, []
    dropped_docs = 0
    total_tok = 0
    for p in paths:
        code = _read(p) or ""
        try:
            new_code, stats = skeleton.rename_source(code, seg, everywhere)
            tree = ast.parse(new_code)
        except Exception:
            _fell_back()
            return {"status": "abstain", "reason": "no_tool",
                    "detail": "%s does not parse after rename" %
                              os.path.basename(p)}
        total_tok += sum(stats.values())
        lines = new_code.splitlines(keepends=True)
        per.append({"source": os.path.basename(p),
                    "tokens_renamed": sum(stats.values())})
        for node in tree.body:
            if isinstance(node, ast.Expr) \
                    and isinstance(node.value, ast.Constant) \
                    and isinstance(node.value.value, str):
                if doc is None:
                    doc = "".join(lines[node.lineno - 1:node.end_lineno])
                else:
                    dropped_docs += 1
                continue
            if isinstance(node, ast.Import):
                for a in node.names:
                    k = ("import", a.name)
                    if k not in imp_map:
                        imp_map[k] = a.asname
                        imp_order.append(k)
                    elif imp_map[k] != a.asname:
                        pass  # first-seen alias wins, deterministically
                continue
            if isinstance(node, ast.ImportFrom):
                k = ("from", node.level, node.module)
                if k not in imp_map:
                    imp_map[k] = set()
                    imp_order.append(k)
                imp_map[k].update(
                    (a.name, a.asname) for a in node.names)
                continue
            name = _top_name(node)
            if name:
                if name in seen:
                    collisions.append((name, seen[name],
                                       os.path.basename(p)))
                    continue
                seen[name] = os.path.basename(p)
            blocks.append(_node_seg(node, lines))
    if collisions:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "duplicate top-level names across sources: "
                          "%s - the shared rename map cannot split them; "
                          "rename one occurrence in its own source file "
                          "first, or pick different sources" % ", ".join(
                              sorted({c[0] for c in collisions}))}
    imp_lines = []
    for k in imp_order:
        if k[0] == "import":
            imp_lines.append("import %s%s\n" % (
                k[1], " as %s" % imp_map[k] if imp_map[k] else ""))
        else:
            names = ", ".join("%s%s" % (n, " as %s" % a if a else "")
                              for n, a in sorted(imp_map[k]))
            imp_lines.append("from %s import %s\n" % (
                "." * k[1] + (k[2] or ""), names))
    n_imp_src = sum(1 for p in paths
                    for node in ast.parse(_read(p) or "").body
                    if isinstance(node, (ast.Import, ast.ImportFrom))) \
        if paths else 0
    out_parts = ([doc] if doc else []) + imp_lines
    head = "".join(out_parts)
    body = "".join(b.rstrip("\n") + "\n\n" for b in blocks).rstrip("\n")
    out_code = (head.rstrip("\n") + "\n\n\n" if head.strip() else "") + body + "\n"
    try:
        ast.parse(out_code)
        parses = True
    except SyntaxError:
        parses = False
    gate = {"parses": parses}
    if parses:
        td = tempfile.mkdtemp(prefix="rebardev_merge_")
        tmp = os.path.join(td, new_name)
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(out_code)
        pf = rebar_code._pyflakes_findings(tmp)
        gate["pyflakes"] = ("na" if pf is None else
                            [f.get("code") or f.get("detail", "")
                             for f in pf])
        gate["clean"] = pf == [] or pf is None
    return {"status": "done", "tool": "assemble", "action": "merge",
            "out": new_name,
            "sources": [os.path.basename(p) for p in paths],
            "renames": seg, "per_source": per,
            "imports_in_sources": n_imp_src,
            "imports_emitted": len(imp_lines),
            "docstring": bool(doc),
            "dropped_docstrings": dropped_docs,
            "blocks": len(blocks),
            "lines": len(out_code.splitlines()),
            "tokens_renamed": total_tok,
            "summary": skeleton.structure_summary(out_code),
            "gate": gate, "code": out_code}


# ---------- debug handler (usage rank 2: 63.8%) ----------

_FRAME_RE = re.compile(r'File "([^"]+)", line (\d+)')
_FAILED_RE = re.compile(r"^(FAILED|ERROR)\s+(\S+?)\s+-\s+(.*)$",
                        re.MULTILINE)


def debug_handler(text, source, files=None):
    """Run the repo's tests; on failure, anchor every traceback frame to
    its source line and attribute it: last commit touching the file and
    whether that exact line is in the uncommitted diff. Grounded - no
    diagnosis is invented."""
    if not source:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "no repository in context - load a folder "
                          "first ('read the documents in <folder>')"}
    repo = rebar_pr._repo_root(source) or source
    interp = rebar_code._pytest_interp()
    if not interp:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "na: no interpreter with pytest available"}
    # pytest 9.2: --tb=long no longer emits File frames (native does),
    # and -q omits the final count line on all-green runs - run plain
    rc, txt = rebar_code._run([interp, "-m", "pytest", "--no-header",
                              "--tb=native"], cwd=repo,
                             env=_py_path_env(repo), timeout=180)
    out = txt.strip()
    # the pytest summary line, not whatever warning happened to print last
    summary = ""
    for line in reversed(out.splitlines()):
        if re.search(r"\b\d+ (?:passed|failed|error|errors|skipped)\b", line):
            summary = line.strip()
            break
    if not summary:
        summary = out.splitlines()[-1] if out else ""
    pm = re.search(r"(\d+) passed", out)
    passed = int(pm.group(1)) if pm else 0
    if rc == 0:
        return {"status": "done", "tool": "debug", "action": "run",
                "ok": True, "passed": passed, "summary": summary[:200]}
    fm = re.search(r"(\d+) failed", out)
    failed_n = int(fm.group(1)) if fm else 0
    failures = []
    for kind, test, exc in _FAILED_RE.findall(out)[:5]:
        frames = []
        for fpath, lineno in _FRAME_RE.findall(out):
            if not os.path.isfile(fpath):
                continue
            try:
                rel = os.path.relpath(fpath, repo)
            except ValueError:
                rel = fpath
            if rel.startswith(".."):
                continue
            lines = (_read(fpath) or "").splitlines()
            ln = int(lineno)
            code = lines[ln - 1].strip() if 0 < ln <= len(lines) else ""
            lc = ""
            try:
                grc, gout, _ = rebar_pr._git(
                    repo, "log", "-1", "--format=%h %ad %s",
                    "--date=short", "--", rel)
                lc = (gout or "").strip()[:120] if grc == 0 else ""
            except Exception:
                _fell_back()
                pass
            in_diff = False
            try:
                ranges = rebar_pr._added_ranges(repo, "HEAD", rel)
                in_diff = rebar_pr._in_ranges(ln, ranges)
            except Exception:
                _fell_back()
                pass
            frames.append({"file": rel, "line": ln, "code": code[:160],
                           "last_commit": lc, "in_uncommitted_diff": in_diff})
            if len(frames) >= 6:
                break
        failures.append({"test": test, "exception": exc[:200],
                         "frames": frames})
    # anchor each failing frame to its function and to what that function
    # calls: a traceback line alone says where, not why
    if files is None and source:
        # a standalone debug ask has no archive list: the repository IS the
        # list, bounded and with the generated trees left out
        files = []
        for dirpath, dirnames, names in os.walk(source):
            dirnames[:] = [d for d in dirnames if d not in (
                ".git", "__pycache__", "target", "node_modules", ".venv",
                "dist", "build")]
            for n in sorted(names):
                if n.endswith((".py", ".pyi")):
                    files.append(os.path.join(dirpath, n))
            if len(files) >= 2000:
                break
    if failures and files:
        try:
            from core_py.code_index import CodeIndex
            idx = CodeIndex([f for f in files
                             if str(f).endswith((".py", ".pyi"))], root=repo)
            for fail in failures:
                suspects = []
                for fr in fail["frames"]:
                    sym = idx.enclosing(fr["file"], fr["line"])
                    if sym is None:
                        continue
                    fr["in_function"] = sym.qualname
                    for c in sym.callees[:6]:
                        tgt = idx.symbols.get(c)
                        if tgt is None or tgt.kind not in ("function", "method"):
                            continue
                        if any(x["name"] == tgt.qualname for x in suspects):
                            continue
                        suspects.append({"name": tgt.qualname,
                                         "file": tgt.rel, "line": tgt.line,
                                         "snippet": idx.excerpt(tgt, 10)})
                if suspects:
                    fail["suspects"] = suspects
        except Exception as e:      # an anchor is an aid, never a crash
            sys.stderr.write("rebar debug anchor failed: %s\n" % e)
    return {"status": "done", "tool": "debug", "action": "run",
            "ok": False, "passed": passed, "failed": failed_n,
            "summary": summary[:200], "failures": failures,
            "output_tail": out[-600:]}


# ---------- docstring inventory (usage rank 6: 51.1%) ----------

def doc_inventory(files, text):
    """Which public functions/classes lack docstrings - pure AST scan.
    Test files are excluded (their functions document themselves by
    name); the exclusion count is reported honestly."""
    if not files:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "no document archive loaded"}
    rows, scanned, total_pub, missing, excluded = [], 0, 0, 0, 0
    for f in sorted(files):
        if not f.endswith(".py"):
            continue
        if _is_test(f):
            excluded += 1
            continue
        scanned += 1
        if scanned > 800:
            break
        code = _read(f)
        if code is None:
            continue
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError):
            continue
        miss_items = []
        f_total = 0
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef)) and not \
                    node.name.startswith("_"):
                f_total += 1
                total_pub += 1
                if ast.get_docstring(node) is None:
                    missing += 1
                    miss_items.append(node.name)
        if miss_items:
            rows.append({"path": f, "total": f_total,
                         "missing": len(miss_items),
                         "items": miss_items[:8]})
    if total_pub == 0:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "no public python definitions found in the "
                          "loaded archive"}
    rows.sort(key=lambda r: (-r["missing"], r["path"]))
    return {"status": "done", "tool": "docstrings", "action": "inventory",
            "coverage_pct": round(100.0 * (total_pub - missing)
                                  / total_pub, 1),
            "total_public": total_pub, "missing": missing,
            "scanned": scanned, "test_files_excluded": excluded,
            "files": rows[:10]}


# ---------- router ----------

def handle(text, files=None, source=None):
    """Route to the round-3 handlers. None = not mine, fall through."""
    import rebar_hunt
    if rebar_hunt.HUNT_RE.search(text):
        return rebar_hunt.hunt(files, text, source)
    if MERGE_RE.search(text):
        return merge_handler(files or [], text)
    if TEST_RE.search(text):
        return test_handler(files or [], text, source)
    if DEBUG_RE.search(text):
        if re.search(r"\b(?:why|what)\b", text, re.I) and not source:
            # 'what broke at work' / 'why does my code fail' with no
            # repository loaded: not clearly a dev ask over a repo -
            # fall through to the normal pipeline
            return None
        return debug_handler(text, source, files)
    if DOCINV_RE.search(text):
        return doc_inventory(files or [], text)
    return None
