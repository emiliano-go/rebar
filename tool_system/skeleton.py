"""Skeleton layer: deterministic copy+rename code generation.

"generate audit_cmd from check_cmd" reads the template file from the loaded
archive, renames identifier segments (check -> audit renames check,
handle_check, check_db, check_impact ... in one stroke), validates that the
result still parses, and returns the code with a provenance ledger.

Nothing is freely generated: every output byte is either copied verbatim from
the template or an explicit segment substitution. Strings and comments are
never touched (token-level replacement over NAME tokens only). The
"understanding" is structural - module docstring, imports, def/class census
via ast - not semantic: the model knows what the parts are, not what they
mean, and the response says so.
"""

import ast
import base64
import io
import json
import os
import re
import sys
import tokenize

# The command grammar lives in the system layer, shared with the gates:
# recognition must never depend on this compatibility copy.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from core_py.code_commands import GEN_RE, SCAF_RE  # noqa: E402

REN_RE = re.compile(
    r"\brenaming\s+([A-Za-z_][A-Za-z0-9_]*)\s+to\s+([A-Za-z_][A-Za-z0-9_]*)", re.I)
# the renaming clause carries MULTIPLE pairs: "renaming a to b and c to d"
REN_TAIL_RE = re.compile(r"\brenaming\s+(.+)$", re.I | re.S)
# identifier pairs go to the segment map; VALUE pairs (hex colors, numbers)
# are literal substitutions - "renaming #aa3bff to #0066ff"
REN_TOK = r"(?:#[0-9a-fA-F]{3,8}|[0-9]+(?:\.[0-9]+)?|[a-z_][a-z0-9_]*)"
REN_PAIR_RE = re.compile(r"^(%s)\s+to\s+(%s)$" % (REN_TOK, REN_TOK), re.I)
_VAL_RE = re.compile(r"^(?:#[0-9a-fA-F]{3,8}|[0-9]+(?:\.[0-9]+)?)$")
# explicit opt-in to also substitute inside string literals (paths, tags)
EVERYWHERE_RE = re.compile(r"\b(?:everywhere|including strings)\b", re.I)


def parse_renames(text):
    """Identifier segment map from a 'renaming A to B and C to D' clause."""
    m = REN_TAIL_RE.search(text)
    if not m:
        return {}
    tail = EVERYWHERE_RE.sub(" ", m.group(1))
    seg = {}
    for part in re.split(r"\s*,\s*|\s+and\s+", tail.strip().rstrip(".!?")):
        p = REN_PAIR_RE.match(part.strip())
        if p and not (_VAL_RE.match(p.group(1)) or _VAL_RE.match(p.group(2))):
            old, new = p.group(1).lower(), p.group(2).lower()
            oc = _CAMEL.findall(p.group(1))
            nc = _CAMEL.findall(p.group(2))
            if ("_" not in old and "_" not in new and len(oc) > 1
                    and len(oc) == len(nc)):
                # multi-chunk camel pair (ReadUser -> ListUsers) can never
                # match as one segment key; chunk-aligned pairs expand to
                # per-chunk segments so variants (ReadUserId) rename too
                for a, b in zip(oc, nc):
                    seg[a.lower()] = b.lower()
            else:
                seg[old] = new
    return seg


def parse_values(text):
    """Literal value substitutions (hex colors, numbers) from the same
    renaming clause: 'renaming #aa3bff to #0066ff' -> {'#aa3bff': '#0066ff'}.
    Values are exact-text replacements, never identifier segments."""
    m = REN_TAIL_RE.search(text)
    if not m:
        return {}
    tail = EVERYWHERE_RE.sub(" ", m.group(1))
    vals = {}
    for part in re.split(r"\s*,\s*|\s+and\s+", tail.strip().rstrip(".!?")):
        p = REN_PAIR_RE.match(part.strip())
        if p and (_VAL_RE.match(p.group(1)) or _VAL_RE.match(p.group(2))):
            vals[p.group(1)] = p.group(2)
    return vals


def _bare(name):
    """check_cmd.py or check_cmd -> check_cmd (drop one trailing extension)."""
    base = os.path.basename(name)
    if "." in base and not base.startswith("."):
        head, ext = base.rsplit(".", 1)
        if len(ext) <= 5 and ext.isalpha():
            return head, ext
    return base, "py"


def derive_map(new_name, tpl_name):
    """Shared-suffix derivation: check_cmd -> audit_cmd implies {check: audit};
    init_cmd -> audit_cmd implies {init: audit}. No shared suffix -> {}."""
    a, _ = _bare(tpl_name)
    b, _ = _bare(new_name)
    sa, sb = a.split("_"), b.split("_")
    if len(sa) == len(sb) and len(sa) >= 2 and sa[1:] == sb[1:]:
        return {sa[0].lower(): sb[0].lower()}
    return {}


def find_template(files, name):
    want, _ = _bare(name)
    # a path-shaped reference ("routers/users.py") matches by suffix: a repo
    # holds several files with the same basename, the path disambiguates
    if "/" in name:
        pat = name.strip("/").replace("\\", "/")
        pcomp = pat.split("/")

        def _align(fp):
            # component-aligned suffix: "middleware/tutorial001.py" must
            # not match "advanced_middleware/tutorial001.py"
            cs = fp.replace("\\", "/").split("/")
            n = len(pcomp)
            return any(cs[i:i + n] == pcomp
                       for i in range(len(cs) - n + 1))

        pool = sorted(f for f in files if _align(f))
        if not pool and "." not in os.path.basename(pat):
            pool = sorted(f for f in files
                          if f.replace("\\", "/").endswith(pat + ".py"))
        return pool[0] if pool else None
    exact, stem = [], []
    for f in files:
        base = os.path.basename(f)
        if base == want or base.rsplit(".", 1)[0] == want:
            exact.append(f)
        elif want in base:
            stem.append(f)
    pool = exact or stem
    if not pool:
        return None
    if len(pool) == 1:
        return pool[0]
    # ambiguous pool: rank by deterministic structural signals (exact stem,
    # derivation coherence, shape-family size) - measured better than
    # plain alphabetical order on the docs_src LOO bench (n=364)
    try:
        import rebar_code
        return rebar_code.rank_templates(pool, want)[0]
    except Exception:
        return sorted(pool)[0]


def _seg_replace(part, seg):
    """Case-insensitive segment lookup preserving case shape:
    {contact: supplier} renames contact_id, Contact -> Supplier and
    CONTACTS -> SUPPLIERS alike."""
    low = part.lower()
    if low in seg:
        new = seg[low]
        if part.isupper():
            return new.upper()
        if part[0].isupper():
            return new[0].upper() + new[1:]
        return new
    return part


_CAMEL = re.compile(r"[A-Z]+(?![a-z])|[A-Z][a-z0-9]*|[a-z0-9]+")


def _rename_token(tok, seg):
    """Rename segments inside one identifier token: underscore-delimited
    and CamelCase-delimited chunks both count as segments, so
    {contact: supplier} renames contact_id AND ContactRecord.
    Multi-segment pairs (read_user -> list_users, setCount ->
    updateCount) cannot match at chunk level - they apply to whole
    tokens exactly, first, whatever the case shape."""
    low = tok.lower()
    if low in seg:
        # whole-token pair: the segment pass below could never see it
        new = seg[low]
        if tok.isupper():
            return new.upper()
        if tok[:1].isupper():
            return new[:1].upper() + new[1:]
        return new
    if tok.isupper() or "_" in tok:
        parts = tok.split("_")
        return "_".join(_seg_replace(p, seg) for p in parts)
    return "".join(_seg_replace(w, seg) for w in _CAMEL.findall(tok))


def rename_source(src, seg, strings=False, vals=None):
    """Rename identifier SEGMENTS inside NAME tokens only. Returns
    (new_src, {old_token: count}). Strings, comments and formatting are
    byte-identical to the template - unless strings=True (the explicit
    "everywhere"/"including strings" request), in which case the same
    segment map also applies to identifier-like chunks inside STRING
    tokens (paths, tags, f-strings), and literal VALUE pairs (hex colors,
    numbers) substitute inside strings too; still explicit substitution
    only."""
    lines = src.splitlines(keepends=True)
    offs, total = [], 0
    for ln in lines:
        offs.append(total)
        total += len(ln)
    repl = []
    for t in tokenize.generate_tokens(io.StringIO(src).readline):
        if t.type == tokenize.NAME:
            new = _rename_token(t.string, seg)
        elif strings and (t.type == tokenize.STRING
                          or t.type == getattr(tokenize,
                                               "FSTRING_MIDDLE", -1)):
            # py>=3.12 splits f-strings into FSTRING_* tokens; the
            # MIDDLE token carries the literal text, so "everywhere"
            # must rename identifier chunks there too
            new = re.sub(r"[A-Za-z_][A-Za-z0-9_]*",
                         lambda m: _rename_token(m.group(0), seg),
                         t.string)
            for old, nv in (vals or {}).items():
                new = new.replace(old, nv)
        else:
            continue
        if new != t.string:
            s = offs[t.start[0] - 1] + t.start[1]
            e = offs[t.end[0] - 1] + t.end[1]
            repl.append((s, e, new, t.string))
    repl.sort()
    out, prev, stats = [], 0, {}
    for s, e, new, old in repl:
        out.append(src[prev:s])
        out.append(new)
        prev = e
        stats[old] = stats.get(old, 0) + 1
    out.append(src[prev:])
    return "".join(out), stats


def structure_summary(src):
    """Structural census of the generated module: docstring, imports,
    def/class names. Structure, not meaning."""
    tree = ast.parse(src)
    doc = ast.get_docstring(tree)
    doc = doc.strip().splitlines()[0] if doc else None
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for n in node.names:
                imports.add(n.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    defs = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = [a.arg for a in node.args.args]
            defs.append("def %s(%s)" % (node.name, ", ".join(args)))
        elif isinstance(node, ast.ClassDef):
            bases = [getattr(b, "id", getattr(b, "attr", "")) for b in node.bases]
            defs.append("class %s(%s)" % (node.name, ", ".join(bases)) if bases
                        else "class %s" % node.name)
    return {"docstring": doc, "imports": sorted(imports)[:12], "defs": defs}


def _diff_behavior(tpl_path, new_src, seg, vals):
    """Differential execution for shell artifacts: run the template and
    the renamed copy on the same sample input; the copy must behave like
    the template WITH the rename map applied to its output (intentional
    renames verify True; semantic breakage is caught even when the
    syntax is valid). Returns (verified: True/False/None, note)."""
    import subprocess
    import tempfile
    inp = art = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".txt",
                                         delete=False) as fh:
            fh.write("row1\nrow2\nrow3\n")
            inp = fh.name
        with tempfile.NamedTemporaryFile("w", suffix=".sh",
                                         delete=False,
                                         encoding="utf-8") as fh:
            fh.write(new_src)
            art = fh.name

        def _run(script, via_stdin=False):
            try:
                if via_stdin:
                    with open(inp) as inf:
                        return subprocess.run(["bash", script], stdin=inf,
                                              capture_output=True,
                                              text=True, timeout=6)
                return subprocess.run(["bash", script, inp],
                                      capture_output=True, text=True,
                                      timeout=6)
            except subprocess.TimeoutExpired:
                return None

        t = _run(tpl_path)
        a = _run(art)
        if t is None or a is None:
            return None, "timeout on the sample input"
        via_stdin = False
        if t.returncode == 0 and not t.stdout.strip():
            # the template wants stdin, not a file arg - redo both
            via_stdin = True
            t2 = _run(tpl_path, via_stdin=True)
            a2 = _run(art, via_stdin=True)
            if t2 is None or a2 is None:
                return None, "timeout on the sample input (stdin)"
            t, a = t2, a2
        if t.returncode != 0:
            return None, ("the template would not run on the sample input "
                          "(rc=%d) - behavior not verified" % t.returncode)

        def _verdict(t, a):
            expected, _ = rename_text(t.stdout, seg, vals)
            if expected == a.stdout and t.returncode == a.returncode:
                return True, None
            return False, (expected, a.stdout)

        got = _verdict(t, a)
        if got[0] is not False:
            return got[0], got[1] if got[0] else None
        # mismatch: some templates are nondeterministic (timers, coprocs);
        # re-run BOTH once - a persistent difference is a real refusal,
        # a vanishing one is honest non-verifiability, never a false gate
        t2, a2 = _run(tpl_path, via_stdin=via_stdin), _run(art, via_stdin=via_stdin)
        if t2 is None or a2 is None:
            return None, "timeout on the sample input (retry)"
        got2 = _verdict(t2, a2)
        if got2[0] is True:
            return None, ("template output is not deterministic "
                          "(two runs differed) - behavior not verified")
        expected, art_out = got2[1]
        return False, ("behavior differs from the template modulo renames "
                       "(rc %d/%d, out %r vs %r)"
                       % (t2.returncode, a2.returncode,
                          expected[:60], art_out[:60]))
    except OSError as e:
        return None, "differential run failed: %s" % e
    finally:
        for p in (inp, art):
            if p:
                try:
                    os.unlink(p)
                except OSError:
                    pass


def _generate_text(tpl_path, src, ext, new_name, seg, vals):
    """Single-file copy+rename for NON-python templates (shell scripts,
    js, config, ...): identifier-boundary renaming across the whole file,
    per-kind syntax check (bash -n for shell, node --check for plain js),
    honest n/a when no parser exists for the kind."""
    new_src, ntok = rename_text(src, seg, vals)
    validated, lang, behavior = None, "text", None
    first = src.splitlines()[0] if src.splitlines() else ""
    is_shell = (ext in (".sh", ".bash")
                or (src[:2] == "#!" and "sh" in first.split("/")[-1]))
    if is_shell:
        lang = "bash"
        ok, err = _bash_ok(new_src)
        if ok is False:
            return {"status": "abstain", "reason": "no_tool",
                    "detail": "copy+rename failed bash -n validation "
                              "(%s) - refused, nothing emitted" % err}
        validated = ok
        behavior = _diff_behavior(tpl_path, new_src, seg, vals)
        if behavior[0] is False:
            return {"status": "abstain", "reason": "no_tool",
                    "detail": "copy+rename changed behavior on a sample "
                              "input (%s) - refused, nothing emitted"
                              % behavior[1]}
    elif ext in (".js", ".mjs", ".cjs"):
        lang = "javascript"
        validated = _node_ok(new_src)
    tpl_lines = src.splitlines()
    new_lines = new_src.splitlines()
    changed = sum(1 for a, b in zip(tpl_lines, new_lines) if a != b)
    new_file = new_name if "." in new_name else \
        "%s%s" % (_bare(new_name)[0], ext)
    return {
        "status": "done", "tool": "skeleton", "action": "generate",
        "template": os.path.basename(tpl_path), "new_name": new_file,
        "renames": dict(sorted(seg.items())),
        "values": vals,
        "verify": None, "text_mode": True, "validated": validated,
        "lang": lang,
        "tokens_renamed": ntok, "renamed_tokens": {"chunks": ntok},
        "lines": len(new_lines), "changed_lines": changed,
        "strings": True,
        "tpl_src": src,
        "warnings": _registry_warnings(seg, {"sh"} if is_shell else set()),
        "behavior": ({"verified": behavior[0], "note": behavior[1]}
                     if behavior is not None else None),
        "code": new_src,
    }


def _registry_warnings(seg, kinds):
    """Measured rename hazards from fixtures/rename_registry.json: segments
    that execution proved dangerous for the kinds of files being renamed.
    Informational only - the machine still does exactly what is asked;
    the warning records what execution measured, nothing more."""
    try:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "fixtures", "rename_registry.json")
        with open(path, encoding="utf-8") as fh:
            reg = json.load(fh)
    except (OSError, ValueError):
        return []
    out = []
    for h in reg.get("hazards", []):
        if h.get("segment") in seg and \
                any(k in h.get("kinds", []) for k in kinds):
            out.append("rename '%s': %s" % (h["segment"], h["detail"]))
    return out


def generate(files, text):
    """Spec-aware generate: delegates to code_spec, which runs the template
    executor on the command part and then post-processes the result (import
    repair, foreign-attribute guard, signature merge, example-verified
    literal parameterization). Falls back to the template path only when
    code_spec cannot be imported."""
    try:
        import code_spec
    except ImportError:
        return _generate_template(files, text)
    return code_spec.generate(files, text)


def _generate_template(files, text):
    """Full generate pipeline over the archive's file list. Returns a
    response dict, or None if the text is not a generate command."""
    m = GEN_RE.search(text)
    if not m:
        return None
    new_name, tpl_name = m.group(1), m.group(2)
    seg = parse_renames(text)
    vals = parse_values(text)
    if not seg:
        seg = derive_map(new_name, tpl_name)
    strings = bool(EVERYWHERE_RE.search(text))
    tpl_path = find_template(files, tpl_name)
    if tpl_path is None:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "template '%s' is not in the loaded archive" % tpl_name}
    try:
        with open(tpl_path, "r", encoding="utf-8", errors="replace") as f:
            src = f.read()
    except OSError as e:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "template unreadable: %s" % e}
    real_ext = os.path.splitext(tpl_path)[1].lower()
    if real_ext != ".py":
        return _generate_text(tpl_path, src, real_ext, new_name, seg, vals)
    _, ext = _bare(tpl_path)
    try:
        ast.parse(src)
    except SyntaxError:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "template %s does not parse - nothing to copy"
                          % os.path.basename(tpl_path)}
    try:
        new_src, stats = rename_source(src, seg, strings, vals)
        tree = ast.parse(new_src)
    except (tokenize.TokenError, SyntaxError, IndentationError) as e:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "copy+rename failed validation (%s) - refused, "
                          "nothing emitted" % e}
    # a rename colliding with an existing top-level name would silently
    # shadow it (legal python, invisible bug) - refuse instead
    def _topnames(t):
        out = []
        for n in t.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
                out.append(n.name)
            elif isinstance(n, ast.Assign):
                out += [tg.id for tg in n.targets
                        if isinstance(tg, ast.Name)]
            elif isinstance(n, ast.AnnAssign) and \
                    isinstance(n.target, ast.Name):
                out.append(n.target.id)
        return out
    from collections import Counter
    dups = [n for n, c in Counter(_topnames(tree)).items() if c > 1]
    if dups:
        tpl_dups = {n for n, c in
                    Counter(_topnames(ast.parse(src))).items() if c > 1}
        fresh = sorted(n for n in dups if n not in tpl_dups)
        if fresh:
            return {"status": "abstain", "reason": "no_tool",
                    "detail": "the rename would shadow existing "
                              "top-level name(s): %s - choose another "
                              "name or rename the collision away" %
                              ", ".join(fresh)}
    tpl_lines = src.splitlines()
    new_lines = new_src.splitlines()
    changed = sum(1 for a, b in zip(tpl_lines, new_lines) if a != b)
    new_file = new_name if "." in new_name else "%s.%s" % (_bare(new_name)[0], ext)
    try:
        import codegate
        verify = codegate.verify_python(new_src)
    except Exception:
        verify = None
    return {
        "status": "done", "tool": "skeleton", "action": "generate",
        "template": os.path.basename(tpl_path), "new_name": new_file,
        "renames": dict(sorted(seg.items())),
        "values": vals,
        "verify": verify,
        "tokens_renamed": sum(stats.values()),
        "renamed_tokens": dict(sorted(stats.items())),
        "lines": len(new_lines), "changed_lines": changed,
        "strings": strings,
        "tpl_src": src,
        "warnings": _registry_warnings(seg, {"py"}),
        "summary": structure_summary(new_src), "code": new_src,
    }


# ---------- full-app scaffolding: one shared map across a template tree ----------

TEXT_EXTS = {".py", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".json",
             ".css", ".html", ".md", ".txt", ".yml", ".yaml", ".toml",
             ".env", ".xml", ".svg", ".cfg", ".ini", ".sh", ".gitignore",
             ".vue", ".svelte", ".sql", ".rst"}
TEXT_BASES = {"_gitignore", "_npmrc", ".gitignore", ".npmrc"}
BINARY_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".woff",
               ".woff2", ".ttf", ".otf", ".zip", ".gz", ".tgz", ".tar",
               ".mp3", ".mp4", ".class", ".pyc", ".so", ".dylib", ".dll",
               ".exe", ".o", ".a", ".bin", ".wasm", ".map"}
_BASE_RENAME = {"_gitignore": ".gitignore", "_npmrc": ".npmrc"}
SCAF_MAX_FILES = 400
SCAF_MAX_BYTES = 20 * 1024 * 1024
SCAF_MAX_BINARY = 512 * 1024
SCAF_MAX_BIN_TOTAL = 4 * 1024 * 1024
# chunks are identifier-like words; '$' is deliberately NOT a chunk
# character: it is a sigil in shell ($name, ${name}, $#, $*) and in js
# template literals - it must survive renaming untouched. js identifiers
# that merely START with '$' ($el) still rename via their word part.
_JS_CHUNK = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def rename_text(src, seg, vals=None):
    """Identifier-boundary rename for non-Python text (js/ts/jsx/css/html/
    json): every identifier-like chunk goes through the same segment map.
    Value pairs (hex colors, numbers) are literal text replacements.
    Returns (new_src, renamed_chunk_count)."""
    n = [0]

    def sub(m):
        new = _rename_token(m.group(0), seg)
        if new != m.group(0):
            n[0] += 1
        return new
    out = _JS_CHUNK.sub(sub, src)
    for old, new in (vals or {}).items():
        if old in out:
            n[0] += out.count(old)
            out = out.replace(old, new)
    return out, n[0]


def _rename_tail(tail, seg):
    """Rename the identifier chunks of each path component of a relative
    tail ('/app/routers/users.py' with {users: reviews} ->
    '/app/routers/reviews.py'); create-vite style '_gitignore' becomes
    '.gitignore' so the scaffold is directly usable."""
    out = []
    for comp in tail.split("/"):
        if comp in _BASE_RENAME:
            out.append(_BASE_RENAME[comp])
            continue
        dot = comp.find(".")
        stem, ext = (comp[:dot], comp[dot:]) if dot >= 0 else (comp, "")
        out.append(_JS_CHUNK.sub(lambda m: _rename_token(m.group(0), seg),
                                 stem) + ext)
    return "/".join(out)


def _node_ok(src):
    """node --check validation for plain js. None = check unavailable."""
    import subprocess
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".js",
                                     delete=False) as fh:
        fh.write(src)
        path = fh.name
    try:
        r = subprocess.run(["node", "--check", path],
                           capture_output=True, timeout=20)
        return r.returncode == 0
    except Exception:
        return None
    finally:
        os.unlink(path)


def _bash_ok(src):
    """bash -n syntax check for shell scripts. Returns (ok, message);
    ok None = check unavailable."""
    import subprocess
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False,
                                     encoding="utf-8") as fh:
        fh.write(src)
        path = fh.name
    try:
        r = subprocess.run(["bash", "-n", path],
                           capture_output=True, timeout=20)
        if r.returncode == 0:
            return True, None
        return False, (r.stderr.decode("utf-8", "replace").strip()
                       or "syntax error")
    except Exception:
        return None, None
    finally:
        os.unlink(path)


def scaffold(files, text, seg=None, vals=None, everywhere=None):
    """Full-app boilerplate: copy a template subtree from the loaded
    archive and apply ONE shared segment map to every file and every file
    name, so a whole app renames coherently. Python files use the
    token-precise renamer (strings only with the explicit 'everywhere'
    request); other text files use identifier-boundary renaming; binary
    files are skipped and reported. Copy+substitute only - nothing is
    freely generated. seg/vals/everywhere override the text-parsed maps
    (used by the CEGIS repair loop in rebar_code)."""
    m = SCAF_RE.search(text)
    if not m:
        return None
    new_root, frag = m.group(1), m.group(2)
    # one fragment or several ('scaffold app from A and B'): each aligns
    # on whole path components; with several, each tree lands under its
    # own <fragment-name>/ prefix so same-named files never collide
    frags = [f.strip().strip("/").replace("\\", "/")
             for f in re.split(r"\s*,\s*|\s+and\s+", frag.strip(),
                               flags=re.I)]
    frags = [f for f in frags if f]
    if seg is None:
        seg = parse_renames(text)
    if vals is None:
        vals = parse_values(text)
    if everywhere is None:
        everywhere = bool(EVERYWHERE_RE.search(text))
    # each fragment must align on WHOLE path components: 'template-react'
    # is the template-react tree, not also template-react-ts
    pool, frag_of = [], {}
    for fr in frags:
        fc = [c for c in fr.split("/") if c]
        nfc = len(fc)

        def _under(fp, fc=fc, nfc=nfc):
            cs = fp.split("/")
            return any(cs[i:i + nfc] == fc
                       for i in range(len(cs) - nfc + 1))
        got = sorted(x for x in files if _under(x.replace("\\", "/")))
        if not got:
            return {"status": "abstain", "reason": "no_tool",
                    "detail": "no archive files match '%s'" % fr}
        for f in got:
            if f not in frag_of:
                frag_of[f] = fr
                pool.append(f)
    frag_n = frags[0] if len(frags) == 1 else \
        " + ".join(frags)
    if not pool:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "no archive files match '%s'" % frag_n}
    if len(pool) > SCAF_MAX_FILES:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "template tree exceeds %d files" % SCAF_MAX_FILES}
    if len(pool) == 1:
        # one file is a job for the single-file model, not a tree stamp
        the = os.path.basename(pool[0])
        ext = os.path.splitext(the)[1].lower()
        if ext not in BINARY_EXTS:
            hint = ("use 'generate <new> from %s' instead "
                    "(text templates: shell/js/config; python: full gates)"
                    % the)
        else:
            hint = ("a single binary file (%s) is not a scaffoldable "
                    "tree" % the)
        return {"status": "abstain", "reason": "no_tool",
                "detail": "'%s' resolves to a single file (%s) - %s"
                          % (frag_n, the, hint)}
    out_files, skipped, total, total_lines, total_renamed = [], [], 0, 0, 0
    prov_srcs = []
    out_b64, bin_total = {}, 0
    kinds = set()
    for f in pool:
        base = os.path.basename(f)
        ext = os.path.splitext(base)[1].lower()
        fp = f.replace("\\", "/")
        fr = frag_of[f]
        out_prefix = "" if len(frags) == 1 else "/" + fr.split("/")[-1]
        tail = fp.split(fr, 1)[1] if fr in fp else "/" + base
        src = None
        if ext not in BINARY_EXTS:
            # known text, unknown extension, or none (bash examples:
            # 'center', 'bcalc'): sniff - utf-8 readable counts as text
            try:
                src = open(f, "r", encoding="utf-8").read()
            except (UnicodeDecodeError, OSError):
                src = None
        if src is None:
            # binary asset: carried along byte-identical (base64) so the
            # scaffold is a complete app - a pure copy is zero-slop
            try:
                raw = open(f, "rb").read()
            except OSError:
                skipped.append(base)
                continue
            if (len(raw) > SCAF_MAX_BINARY
                    or bin_total + len(raw) > SCAF_MAX_BIN_TOTAL):
                skipped.append(base)
                continue
            bin_total += len(raw)
            out_b64[new_root + out_prefix + _rename_tail(tail, seg)] = \
                base64.b64encode(raw).decode("ascii")
            continue
        total += len(src)
        prov_srcs.append(src)
        if total > SCAF_MAX_BYTES:
            return {"status": "abstain", "reason": "no_tool",
                    "detail": "template tree exceeds %d MB"
                              % (SCAF_MAX_BYTES // 1024 // 1024)}
        if ext == ".py":
            kinds.add("py")
            try:
                new_src, stats = rename_source(src, seg, everywhere, vals)
                ntok = sum(stats.values())
            except (tokenize.TokenError, SyntaxError, IndentationError):
                out_files.append({"out": new_root + out_prefix +
                                  _rename_tail(tail, seg),
                                  "template": f,
                                  "lines": len(src.splitlines()),
                                  "renamed": 0, "validated": False,
                                  "code": src, "note": "rename failed"})
                continue
            try:
                ast.parse(new_src)
                valid = True
            except SyntaxError:
                valid = False
        else:
            new_src, ntok = rename_text(src, seg, vals)
            first = (src.splitlines() or [""])[0]
            if ext in (".js", ".mjs", ".cjs"):
                valid = _node_ok(new_src)
            elif (ext in (".sh", ".bash")
                  or (src[:2] == "#!" and "sh" in first.split("/")[-1])):
                kinds.add("sh")
                valid = _bash_ok(new_src)[0]
            else:
                valid = None  # jsx/ts/tsx/css/html not checkable here
        out = new_root + out_prefix + _rename_tail(tail, seg)
        total_lines += len(new_src.splitlines())
        total_renamed += ntok
        out_files.append({"out": out, "template": f,
                          "lines": len(new_src.splitlines()),
                          "renamed": ntok, "validated": valid,
                          "code": new_src})
    if not out_files:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "no text files under '%s'" % frag_n}
    # two template files must never map to one output path: a silent
    # dict overwrite would drop a file - refuse instead
    from collections import Counter as _Ctr
    dup = [o for o, c in
           _Ctr([x["out"] for x in out_files] + list(out_b64)).items()
           if c > 1]
    if dup:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "output path collision (%s): the fragments "
                          "produce the same file names - scaffold them "
                          "separately or rename the shared dir"
                          % ", ".join(sorted(dup)[:3])}
    n_ok = sum(1 for x in out_files if x.get("validated") is True)
    n_bad = sum(1 for x in out_files if x.get("validated") is False)
    # the tree gate (rustc analogy): verify the unit you will actually run
    gate = None
    try:
        import codegate
        pys = {x["out"]: x["code"] for x in out_files
               if x["out"].endswith(".py")}
        entry = None
        main_py = new_root + "/app/main.py"
        if main_py in pys and "FastAPI(" in pys[main_py]:
            entry = new_root + "/app/main:app"
        gate = codegate.verify_tree(pys, entry=entry)
    except Exception as e:
        gate = {"error": str(e)[:120]}
    return {"status": "done", "tool": "skeleton", "action": "scaffold",
            "new_name": new_root, "source": frag_n,
            "renames": dict(sorted(seg.items())), "strings": everywhere,
            "values": vals,
            "gate": gate,
            "files": [{"out": x["out"], "lines": x["lines"],
                       "renamed": x["renamed"],
                       "validated": x["validated"]} for x in out_files],
            "output": {x["out"]: x["code"] for x in out_files},
            "output_b64": out_b64, "binaries": len(out_b64),
            "skipped": skipped, "total_lines": total_lines,
            "tokens_renamed": total_renamed,
            "tpl_src": "\n".join(prov_srcs),
            "warnings": _registry_warnings(seg, kinds),
            "validated_ok": n_ok, "validated_bad": n_bad}
