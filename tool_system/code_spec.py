"""code_spec: resolution-aware post-processing for the generate executor.

`generate <new> from <template> [renaming ...]` is a copy+rename, and a
copy+rename has three failure modes the template alone cannot see:

  imports     a renamed reference no longer names anything in the module it
              is imported from (`from ids import invoice_id` when ids.py
              defines `order_id`): the generated file compiles and then
              dies at import time.
  attributes  a segment rename is blind to ownership: `{get: fetch}` turns
              `self.items.get(k)` into `self.items.fetch(k)`, renaming a
              dict method because a method of the class had the same name.
  specs       the request can carry the contract the template must meet
              (`signature: price(cents, symbol="$")`, `example: price(250,
              "\u20ac") == "\u20ac2.50"`); today the trailing text poisons the
              rename clause and is otherwise ignored.

This module fixes those without touching the template path: it parses the
spec material out of the request, runs the template executor on the
command part only, then repairs imports, reverts foreign attribute
renames, merges the requested signature, and - when examples are given -
tries the bounded literal-parameterization candidates and keeps the first
one that passes every example. Everything is recorded in the reply
(`repairs`, `spec`, `examples`); nothing is silently repaired.

Deterministic and offline: examples run in a subprocess against the
archive on disk, with a timeout, and a missing archive or interpreter is
reported as `na`, never as a pass.
"""
import ast
import os
import re
import subprocess
import sys
import tempfile

TMP = os.environ.get("TMPDIR") or "/var/tmp"
EXAMPLE_TIMEOUT = int(os.environ.get("REBAR_CODEGEN_EXAMPLE_TIMEOUT", "30"))

_MARK = re.compile(
    r"\b(signature|examples?|must\s+import|requirements?)\s*:", re.I)


# ---------------------------------------------------------------- parsing
def split_spec(text):
    """(command part, spec part) - the spec markers start the tail."""
    m = _MARK.search(text or "")
    if not m:
        return (text or "").strip(), ""
    head = (text or "")[:m.start()].rstrip()
    # a marker can sit mid-sentence; keep the sentence lead-in but drop the
    # punctuation that would break the rename-clause grammar
    return head.rstrip(" .,;"), (text or "")[m.start():].strip()


def parse_spec(text):
    """Spec material carried by a request.

    Markers can share a line ("... signature: f(x) example: f(1) == 2"), so
    the tail is segmented at every marker rather than at punctuation.
    Returns {'signature': str|None, 'examples': [{'expr','expected'}],
    'requirements': [str]}.
    """
    out = {"signature": None, "examples": [], "requirements": []}
    text = text or ""
    marks = list(_MARK.finditer(text))
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        chunk = text[m.end():end].strip().rstrip(".,;")
        kind = m.group(1).lower()
        if kind == "signature":
            if out["signature"] is None:
                out["signature"] = chunk
        elif kind.startswith("example"):
            ex = _example(chunk)
            if ex:
                out["examples"].append(ex)
        else:
            out["requirements"].append(chunk)
    return out


def has_spec(text):
    spec = parse_spec(text)
    return bool(spec["signature"] or spec["examples"]
                or spec["requirements"])


def _example(text):
    text = text.strip().rstrip(".,")
    try:
        node = ast.parse(text, mode="eval").body
    except SyntaxError:
        return None
    if isinstance(node, ast.Compare) and len(node.ops) == 1 \
            and isinstance(node.ops[0], ast.Eq):
        return {"expr": ast.unparse(node.left),
                "expected": ast.unparse(node.comparators[0])}
    return None


# ---------------------------------------------------------------- archive
def archive_root(files):
    """The common directory of the archive's file paths, or None."""
    paths = [os.path.abspath(f) for f in files or [] if f]
    if not paths:
        return None
    try:
        return os.path.commonpath([os.path.dirname(p) for p in paths])
    except ValueError:
        return None


def _toplevel_names(src):
    names = set()
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return names
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    names.add(tgt.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target,
                                                            ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                names.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
    return names


class _Index:
    """Module name -> top-level names, for the archive on disk."""

    def __init__(self, root):
        self.root = root
        self.by_dotted = {}
        self.by_stem = {}
        if not root or not os.path.isdir(root):
            return
        for dirpath, _dirs, names in os.walk(root):
            for name in names:
                if not name.endswith(".py"):
                    continue
                path = os.path.join(dirpath, name)
                rel = os.path.relpath(path, root).replace("\\", "/")
                dotted = rel[:-3].replace("/", ".")
                if name == "__init__.py":
                    dotted = os.path.dirname(rel).replace("/", ".") or ""
                try:
                    with open(path, encoding="utf-8",
                              errors="replace") as fh:
                        tops = _toplevel_names(fh.read())
                except OSError:
                    continue
                self.by_dotted[dotted] = tops
                self.by_stem.setdefault(name[:-3], set()).update(tops)

    def resolve(self, mod):
        if mod in self.by_dotted:
            return self.by_dotted[mod]
        stem = mod.split(".")[-1]
        return self.by_stem.get(stem)


# ---------------------------------------------------------------- repairs
def _inverse(seg):
    return {v.lower(): k for k, v in (seg or {}).items()}


def _apply_segments(name, seg):
    """Apply a segment map to one identifier without a tokenizer."""
    import skeleton
    return skeleton._rename_token(name, seg)


def resolve_imports(code, seg, root):
    """Alias an imported name that the source module does not define.

    `from ids import invoice_id` with {order: invoice} becomes
    `from ids import order_id as invoice_id` when ids.py defines order_id.
    Only an unambiguous candidate is used (inverse rename first, then a
    unique shared suffix); otherwise the import is left alone and the
    reason recorded.
    """
    index = _Index(root)
    if not index.by_dotted and not index.by_stem:
        return code, []
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return code, []
    lines = code.splitlines()
    edits, repairs = [], []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or not node.module:
            continue
        defined = index.resolve(node.module)
        if not defined:
            continue
        for alias in node.names:
            if alias.name in defined or alias.name == "*":
                continue
            cands = []
            inv_name = _apply_segments(alias.name, _inverse(seg))
            if inv_name in defined:
                cands = [inv_name]
            else:
                tail = alias.name.split("_")[-1]
                cands = sorted(n for n in defined
                               if n.split("_")[-1] == tail)
            if len(cands) != 1:
                repairs.append({"kind": "import", "name": alias.name,
                                "module": node.module,
                                "repaired": None,
                                "reason": "no unique candidate (%d)"
                                          % len(cands)})
                continue
            names = ", ".join(
                ("%s as %s" % (cands[0], a.name) if a is alias
                 else (a.name + (" as " + a.asname if a.asname else "")))
                for a in node.names)
            new_line = "from %s import %s" % (node.module, names)
            start, end = node.lineno - 1, node.end_lineno
            edits.append((start, end, new_line))
            repairs.append({"kind": "import", "name": alias.name,
                            "module": node.module,
                            "repaired": "%s as %s" % (cands[0], alias.name),
                            "reason": "not defined by %s" % node.module})
    for start, end, new_line in sorted(edits, reverse=True):
        lines[start:end] = [new_line]
    return "\n".join(lines) + ("\n" if code.endswith("\n") else ""), repairs


def guard_external_imports(tpl_src, code, seg, root):
    """Keep an external import's original name, alias it to the rename.

    `from collections import Counter` under {counter: tally} must become
    `from collections import Counter as Tally`: the segment map renames a
    binding this file does not define, and the plain rename turns a working
    import into ImportError. The original name comes from the template's
    own import statement (positional correspondence: a rename preserves the
    statement order), never from guessing. Modules that live in the archive
    are left to resolve_imports.
    """
    if not root or not seg:
        return code, []
    index = _Index(root)
    try:
        old_tree, new_tree = ast.parse(tpl_src), ast.parse(code)
    except (SyntaxError, ValueError):
        return code, []
    old_imports = [n for n in old_tree.body
                   if isinstance(n, (ast.Import, ast.ImportFrom))]
    new_imports = [n for n in new_tree.body
                   if isinstance(n, (ast.Import, ast.ImportFrom))]
    if len(old_imports) != len(new_imports):
        return code, []
    lines = code.splitlines()
    edits, repairs = [], []
    for old, new in zip(old_imports, new_imports):
        if isinstance(new, ast.ImportFrom) and new.module:
            if index.resolve(new.module):
                continue
            names, changed = [], []
            for oa, na in zip(old.names, new.names):
                if oa.name != na.name and not oa.asname:
                    names.append("%s as %s" % (oa.name, na.name))
                    changed.append("%s as %s" % (oa.name, na.name))
                else:
                    names.append(na.name + (
                        " as " + na.asname if na.asname else ""))
            if changed:
                edits.append((new.lineno - 1, new.end_lineno,
                              "from %s import %s" % (new.module,
                                                    ", ".join(names))))
                repairs += [{"kind": "external_import",
                             "module": new.module, "repaired": c}
                            for c in changed]
        elif isinstance(new, ast.Import):
            names, changed = [], []
            for oa, na in zip(old.names, new.names):
                base = na.asname or na.name.split(".")[0]
                if oa.name != na.name and not na.asname:
                    names.append("%s as %s" % (oa.name, base))
                    changed.append("%s as %s" % (oa.name, base))
                else:
                    names.append(na.name + (
                        " as " + na.asname if na.asname else ""))
            if changed:
                edits.append((new.lineno - 1, new.end_lineno,
                              "import " + ", ".join(names)))
                repairs += [{"kind": "external_import", "module": "",
                             "repaired": c} for c in changed]
    for start, end, new_line in sorted(edits, reverse=True):
        lines[start:end] = [new_line]
    return ("\n".join(lines) + ("\n" if code.endswith("\n") else ""),
            repairs)


def _local_names(tree):
    """Top-level classes, functions and imported module aliases."""
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
    return names


def _keep_attribute(node, local):
    """True when the attribute belongs to something this file owns."""
    value = node.value
    if isinstance(value, ast.Name):
        return value.id in ("self", "cls") or value.id in local
    return False


def foreign_attr_guard(tpl_src, new_src):
    """Revert renamed attributes on objects the file does not own.

    `self.items.get(k)` with {get: fetch} must keep `get`: the attribute
    belongs to a dict, not to the class. `self.get(k)` and `mod.get(k)`
    stay renamed. Structural correspondence is positional: a rename
    preserves the AST shape, so the two walks line up node for node.
    """
    try:
        old_tree, new_tree = ast.parse(tpl_src), ast.parse(new_src)
    except (SyntaxError, ValueError):
        return new_src, []
    old_nodes, new_nodes = list(ast.walk(old_tree)), list(ast.walk(new_tree))
    if len(old_nodes) != len(new_nodes):
        return new_src, []
    local = _local_names(new_tree)
    lines = new_src.splitlines()
    reverts = []
    for old, new in zip(old_nodes, new_nodes):
        if not (isinstance(old, ast.Attribute)
                and isinstance(new, ast.Attribute)):
            continue
        if old.attr == new.attr or _keep_attribute(new, local):
            continue
        line = getattr(new, "end_lineno", None)
        col = getattr(new, "end_col_offset", None)
        if not line or col is None or line > len(lines):
            continue
        start = col - len(new.attr)
        if start < 0 or lines[line - 1][start:col] != new.attr:
            continue
        reverts.append((line - 1, start, col, new.attr, old.attr))
    for idx, start, end, was, now in sorted(set(reverts), reverse=True):
        lines[idx] = lines[idx][:start] + now + lines[idx][end:]
    if reverts:
        try:
            ast.parse("\n".join(lines))
        except SyntaxError:
            return new_src, []
    return ("\n".join(lines) + ("\n" if new_src.endswith("\n") else ""),
            [{"kind": "attribute", "from": was, "to": now,
              "reason": "attribute of an object the file does not own"}
             for _i, _s, _e, was, now in sorted(set(reverts))])


# ---------------------------------------------------------------- signature
def _signature_node(text):
    try:
        node = ast.parse("def %s: pass" % text).body[0]
    except SyntaxError:
        return None
    return node if isinstance(node, ast.FunctionDef) else None


def _defaults_by_name(fn):
    args = fn.args
    pos = args.posonlyargs + args.args
    out = {}
    for arg, default in zip(pos[len(pos) - len(args.defaults):],
                            args.defaults):
        out[arg.arg] = (arg.annotation, default)
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        out[arg.arg] = (arg.annotation, default)
    return out


def _arg_text(name, annotation, default):
    out = name
    if annotation is not None:
        out += ": " + ast.unparse(annotation)
    if default is not None:
        out += " = " + ast.unparse(default)
    return out


def merge_signature(code, sig_text, notes=None):
    """Adopt the requested signature on the generated definition.

    Existing parameters keep their position; parameters the spec adds are
    appended with the spec's annotation/default; ones the spec drops are
    kept (a caller may still pass them) unless the spec renames them.
    """
    notes = notes if notes is not None else []
    want = _signature_node(sig_text)
    if want is None:
        notes.append({"kind": "signature", "applied": False,
                      "reason": "unparseable signature %r" % sig_text})
        return code, notes
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return code, notes
    fn = next((n for n in tree.body
               if isinstance(n, ast.FunctionDef) and n.name == want.name),
              None)
    if fn is None:
        fn = next((n for n in tree.body
                   if isinstance(n, ast.FunctionDef)), None)
    if fn is None:
        notes.append({"kind": "signature", "applied": False,
                      "reason": "no top-level function to adapt"})
        return code, notes
    old = _defaults_by_name(fn)
    want_def = _defaults_by_name(want)
    order, seen = [], set()
    for arg in want.args.args:
        order.append(arg.arg)
        seen.add(arg.arg)
    order += [a for a in fn.args.args if a.arg not in seen]
    parts = []
    for name in order:
        ann, default = want_def.get(name, old.get(name, (None, None)))
        parts.append(_arg_text(name, ann, default))
    returns = want.returns if want.returns is not None else fn.returns
    head = "def %s(%s)" % (want.name, ", ".join(parts))
    if returns is not None:
        head += " -> " + ast.unparse(returns)
    head += ":"
    body_start = fn.body[0].lineno if fn.body else fn.lineno
    lines = code.splitlines()
    lines[fn.lineno - 1:body_start - 1] = [head]
    notes.append({"kind": "signature", "applied": True,
                  "from": "%s(%s)" % (fn.name,
                                     ", ".join(a.arg for a in fn.args.args)),
                  "to": "%s(%s)" % (want.name,
                                   ", ".join(a.arg for a in want.args.args))})
    return "\n".join(lines) + ("\n" if code.endswith("\n") else ""), notes


def _param_literal_candidates(code, param, default_src):
    """Text edits that replace the parameter's default literal with the
    parameter itself (one occurrence per candidate)."""
    try:
        default = ast.literal_eval(default_src)
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return []
    lines = code.splitlines()
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant):
            continue
        value = node.value
        if value == default and not isinstance(value, bool):
            repl = param
        elif isinstance(value, str) and isinstance(default, str) \
                and value.startswith(default) and value != default:
            repl = "%s + %r" % (param, value[len(default):])
        else:
            continue
        line, col = node.lineno, node.col_offset
        end_line, end_col = node.end_lineno, node.end_col_offset
        if line != end_line or line > len(lines):
            continue
        new_line = lines[line - 1][:col] + repl + lines[line - 1][end_col:]
        out.append({"label": "literal %r -> %s" % (value, param),
                    "code": "\n".join(lines[:line - 1] + [new_line]
                                      + lines[line:])
                    + ("\n" if code.endswith("\n") else "")})
    return out


# ---------------------------------------------------------------- examples
_DRIVER = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[2])
import _genmod
out = []
for expr, expected in json.loads(sys.argv[3]):
    try:
        got = eval(expr, vars(_genmod))
        want = eval(expected, vars(_genmod))
        out.append({"expr": expr, "ok": got == want,
                    "got": repr(got)[:200], "want": repr(want)[:200]})
    except Exception as exc:
        out.append({"expr": expr, "ok": False,
                    "got": "%s: %s" % (type(exc).__name__, exc),
                    "want": expected})
print("EXAMPLEJSON " + json.dumps(out))
'''


def verify_examples(code, examples, root, module="genmod"):
    """Run the examples against the code. Returns {'ran','passed','results'}
    or {'ran': 0, 'na': reason} when the sandbox or archive is missing."""
    if not examples:
        return {"ran": 0, "na": "no examples"}
    if not root or not os.path.isdir(root):
        return {"ran": 0, "na": "no archive root"}
    work = tempfile.mkdtemp(prefix="code_spec_", dir=TMP)
    try:
        with open(os.path.join(work, "_genmod.py"), "w",
                  encoding="utf-8") as fh:
            fh.write(code)
        driver = os.path.join(work, "_driver.py")
        with open(driver, "w", encoding="utf-8") as fh:
            fh.write(_DRIVER)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        pairs = [[e["expr"], e["expected"]] for e in examples]
        try:
            p = subprocess.run(
                [sys.executable, driver, root, work, _json(pairs)],
                cwd=root, env=env, capture_output=True, text=True,
                timeout=EXAMPLE_TIMEOUT)
        except subprocess.TimeoutExpired:
            return {"ran": len(examples), "passed": 0,
                    "results": [], "na": "timeout"}
        line = [ln for ln in p.stdout.splitlines()
                if ln.startswith("EXAMPLEJSON ")]
        if not line:
            return {"ran": len(examples), "passed": 0, "results": [],
                    "na": (p.stderr or p.stdout).strip()[-300:]}
        results = _json_loads(line[-1][len("EXAMPLEJSON "):])
        return {"ran": len(examples),
                "passed": sum(1 for r in results if r.get("ok")),
                "results": results}
    finally:
        import shutil
        shutil.rmtree(work, ignore_errors=True)


def _json(value):
    import json
    return json.dumps(value)


def _json_loads(text):
    import json
    return json.loads(text)


# ---------------------------------------------------------------- entry
def generate(files, text):
    """Spec-aware generate: template executor on the command part, then
    import repair, foreign-attribute guard, signature merge and
    example-verified literal parameterization. Returns the executor's
    response with the extra fields, or None when it is not a generate
    command."""
    import skeleton
    cmd, spec_text = split_spec(text)
    base = skeleton._generate_template(files, cmd)
    if not isinstance(base, dict):
        return base
    spec = parse_spec(spec_text)
    base["spec"] = {"signature": spec["signature"],
                    "examples": spec["examples"],
                    "requirements": spec["requirements"]}
    if base.get("status") != "done" or not base.get("code"):
        return base
    root = archive_root(files)
    seg = skeleton.parse_renames(cmd)
    code = base["code"]
    code, external_repairs = guard_external_imports(
        base.get("tpl_src") or code, code, seg, root)
    code, import_repairs = resolve_imports(code, seg, root)
    code, attr_reverts = foreign_attr_guard(base.get("tpl_src") or code,
                                           code)
    notes = []
    if spec["signature"]:
        code, notes = merge_signature(code, spec["signature"], notes)
    examples = spec["examples"]
    chosen, ladder = code, []
    if examples:
        candidates = [{"label": "signature-merge", "code": code}]
        sig = _signature_node(spec["signature"] or "") if \
            spec["signature"] else None
        if sig is not None:
            want_def = _defaults_by_name(sig)
            for arg in sig.args.args:
                ann, default = want_def.get(arg.arg, (None, None))
                if default is None:
                    continue
                default_src = ast.unparse(default)
                candidates += _param_literal_candidates(code, arg.arg,
                                                         default_src)
        best = None
        for cand in candidates:
            got = verify_examples(cand["code"], examples, root)
            ladder.append({"candidate": cand["label"],
                           "ran": got.get("ran", 0),
                           "passed": got.get("passed", 0),
                           "na": got.get("na")})
            if got.get("ran") and got.get("passed") == got["ran"]:
                best = cand
                break
        chosen = best["code"] if best else code
        verified = verify_examples(chosen, examples, root)
    else:
        verified = None
    base["code"] = chosen
    base["repairs"] = {"imports": import_repairs,
                       "external_imports": external_repairs,
                       "attributes": attr_reverts,
                       "signature": notes}
    base["examples"] = verified
    base["candidates"] = ladder
    try:
        import codegate
        base["verify_final"] = codegate.verify_python(chosen)
    except Exception:
        base["verify_final"] = None
    return base
