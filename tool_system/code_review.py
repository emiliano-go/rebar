"""code_review: the stdlib-only static analysis floor under the review tools.

External linters answer when they are installed (ruff, pyflakes, node);
this module answers always. It reads the same source they read and reports
only what the tree proves:

  correctness   syntax errors, undefined names, duplicate definitions,
                unreachable statements, swallowed exceptions, a bare raise
                outside an except block, format-string arity mismatches,
                shadowed exception handlers
  security      untrusted input reaching eval/exec, a shell, SQL, a file
                path, a URL or a deserializer; hardcoded secrets; disabled
                TLS; mktemp races; archive extraction; weak hashing and
                randomness
  resources     handles assigned but never closed, HTTP calls without a
                timeout
  concurrency   a lock acquired without a release, unsynchronized global
                mutation, check-then-act file races, blocking calls in
                async functions
  dead code     unused imports, unused locals, unreachable statements,
                constant-false branches
  style         argument count, cyclomatic complexity, return count,
                wildcard imports, shadowed builtins, bare except, long
                lines, missing encodings, comparison style
  tests         tests without assertions, sleeps and network calls in
                tests, skips without a reason

Every finding names the file, the 1-based line and column, a stable rule id,
a severity and the evidence itself. Line numbers come from AST nodes or
regex match offsets; nothing is guessed, and a rule that cannot prove its
claim stays quiet. A suggested fix is emitted only when it is mechanical.

The public entry points are ``analyze_source``, ``analyze_file``,
``analyze_tree`` and ``review_diff_text``. They all return a list of finding
dicts, ranked by severity, with the keys the review renderers already read
(``engine``, ``file``, ``line``, ``code``, ``message``) plus
``category``, ``severity``, ``confidence``, ``col`` and an optional
``suggestion``.
"""
import ast
import builtins
import json
import os
import re
import time

MAX_FILES = 400
MAX_FILE_BYTES = 400_000

SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}

_BUILTINS = set(dir(builtins)) | {
    "__file__", "__name__", "__doc__", "__package__", "__spec__",
    "__loader__", "__builtins__", "__annotations__", "__debug__",
    "__class__", "__dict__", "__module__", "__qualname__", "__path__",
}


# ---------------------------------------------------------------------------
# findings
# ---------------------------------------------------------------------------

def _normal(name):
    return re.sub(r"_findings?$", "", str(name or "")).replace("_", "-")


def severity_rank(finding):
    return SEVERITY_ORDER.get((finding or {}).get("severity"), 9)


def rank(findings):
    """Severity first, then file, line and rule - a stable total order."""
    return sorted(findings, key=lambda f: (
        severity_rank(f), f.get("file") or "", f.get("line") or 0,
        f.get("code") or "", f.get("message") or ""))


def _dedupe(findings):
    """One finding per (file, line, rule); the most severe copy wins."""
    best = {}
    for f in findings:
        key = (f.get("file") or "", f.get("line") or 0, f.get("code") or "")
        old = best.get(key)
        if old is None or severity_rank(f) < severity_rank(old):
            best[key] = f
    return list(best.values())


def _counts(findings, key="engine"):
    out = {}
    for f in findings:
        k = f.get(key) or "?"
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def _in_ranges(line, ranges):
    return any(a <= line <= b for a, b in ranges or [])


def _line_col(code, offset):
    """1-based (line, column) of a character offset."""
    line = code.count("\n", 0, offset) + 1
    start = code.rfind("\n", 0, offset) + 1
    return line, offset - start + 1


def _dotted(node):
    """The dotted source name of an expression, or '' when it is not one."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return base + "." + node.attr if base else node.attr
    if isinstance(node, ast.Call):
        return _dotted(node.func)
    return ""


def _literal(node):
    """True when the expression is a literal the analyzer can trust."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return all(_literal(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return (all(_literal(k) for k in node.keys if k is not None)
                and all(_literal(v) for v in node.values))
    return False


def _stringish(node):
    """True when an expression is provably text."""
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str)
    if isinstance(node, ast.JoinedStr):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
        return _stringish(node.left) or _stringish(node.right)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "format"
            and _stringish(node.func.value)):
        return True
    return False


def _constant(node):
    return node.value if isinstance(node, ast.Constant) else None


# ---------------------------------------------------------------------------
# the python analyzer
# ---------------------------------------------------------------------------

class _Scope:
    """One name-resolution scope: module, function, lambda or class."""

    __slots__ = ("kind", "node", "parent", "bound", "globals", "nonlocals",
                 "loads")

    def __init__(self, kind, node, parent):
        self.kind = kind
        self.node = node
        self.parent = parent
        self.bound = set()
        self.globals = set()
        self.nonlocals = set()
        self.loads = []          # [(name, node)]


class _PyReview:
    """AST rules for one python source.

    ``partial`` marks a fragment (one hunk of a diff, a pasted excerpt)
    rather than a whole file. Rules that need the whole file's scope -
    undefined names, unused imports and locals, duplicate definitions -
    are skipped there: a name imported above the hunk is not undefined
    just because the fragment cannot see it. Every rule that only needs
    the text in front of it still runs.
    """

    def __init__(self, code, path="", partial=False):
        self.code = code
        self.path = path
        self.partial = partial
        self.tree = None
        self.parents = {}
        self.findings = []
        self.imports = []        # [(binding, node, written)]
        self.star_import = False
        self.dynamic_names = False
        self.test_file = _is_test_path(path)

    # -- bookkeeping ---------------------------------------------------
    def _add(self, rule, category, severity, node, message,
             suggestion="", confidence="high"):
        line = getattr(node, "lineno", 0) or 0
        col = (getattr(node, "col_offset", 0) or 0) + 1
        f = {"engine": "static", "file": self.path, "line": line,
             "col": col, "code": rule, "rule": rule,
             "category": category, "severity": severity,
             "confidence": confidence, "message": message[:200]}
        if suggestion:
            f["suggestion"] = suggestion[:200]
        self.findings.append(f)

    def review(self):
        try:
            self.tree = ast.parse(self.code)
        except SyntaxError as e:
            line = e.lineno or 0
            self.findings.append({
                "engine": "static", "file": self.path, "line": line,
                "col": (e.offset or 0), "code": "BUG001", "rule": "BUG001",
                "category": "correctness", "severity": "high",
                "confidence": "high",
                "message": ("syntax error: %s" % (e.msg or "invalid syntax"))
                           [:200]})
            return self.findings
        except ValueError as e:
            self.findings.append({
                "engine": "static", "file": self.path, "line": 0, "col": 0,
                "code": "BUG001", "rule": "BUG001", "category": "correctness",
                "severity": "high", "confidence": "high",
                "message": ("cannot parse: %s" % e)[:200]})
            return self.findings
        for parent in ast.walk(self.tree):
            for child in ast.iter_child_nodes(parent):
                self.parents[child] = parent
        # One traversal, reused by every pass: walking a 4000-node tree is
        # the expensive part, and a dozen independent walks of the same tree
        # was the whole latency budget.
        self.nodes = list(ast.walk(self.tree))
        self._scope_cache = {}
        self._own_cache = {}
        self._module_facts()
        if not self.partial:
            self._undefined_names()
            self._unused_imports()
        self._dead_code()
        self._exceptions()
        self._resources()
        self._concurrency()
        self._style()
        self._performance()
        if not self.partial:
            self._duplicate_defs()
            self._unused_locals()
        self._format_strings()
        self._test_smells()
        for fn in self.nodes:
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _TaintPass(self, fn).run()
        return _dedupe(self.findings)

    def _nodes_in(self, scope):
        """Every node under one scope, cached: passes share the traversal."""
        key = id(scope)
        if key not in self._scope_cache:
            self._scope_cache[key] = list(ast.walk(scope))
        return self._scope_cache[key]

    def _own_nodes(self, fn):
        """A function's nodes excluding nested functions, cached."""
        key = id(fn)
        if key not in self._own_cache:
            self._own_cache[key] = list(_walk_own(fn))
        return self._own_cache[key]

    # -- module facts --------------------------------------------------
    def _module_facts(self):
        self.import_aliases = {}
        for node in self.nodes:
            if isinstance(node, ast.Import):
                for a in node.names:
                    self.imports.append(
                        ((a.asname or a.name).split(".")[0], node, a.name))
                    if a.asname:
                        self.import_aliases[a.asname] = a.name
            elif isinstance(node, ast.ImportFrom):
                base = (("." * node.level) + (node.module or "")).strip(".")
                for a in node.names:
                    if a.name == "*":
                        self.star_import = True
                        continue
                    self.imports.append((a.asname or a.name, node, a.name))
                    self.import_aliases[a.asname or a.name] = (
                        base + "." + a.name if base else a.name)
        if self.star_import:
            self.dynamic_names = True
        for node in self.nodes:
            if isinstance(node, ast.Call) and _dotted(node.func) == "exec":
                self.dynamic_names = True
            elif (isinstance(node, ast.Call)
                  and isinstance(node.func, ast.Attribute)
                  and node.func.attr == "update"
                  and isinstance(node.func.value, ast.Call)
                  and _dotted(node.func.value.func) in ("globals", "locals")):
                self.dynamic_names = True

    def _full_name(self, name):
        """Resolve an imported name to its dotted origin ('run' ->
        'subprocess.run', 'sp.run' -> 'subprocess.run')."""
        if not name:
            return name
        parts = name.split(".")
        base = getattr(self, "import_aliases", {}).get(parts[0])
        return ".".join([base] + parts[1:]) if base else name

    # -- scope resolution (undefined names) ----------------------------
    def _undefined_names(self):
        if self.dynamic_names:
            return
        module = _Scope("module", self.tree, None)
        scopes = [module]

        def bind_args(args, scope):
            for a in (list(args.posonlyargs) + list(args.args)
                      + list(args.kwonlyargs)
                      + [args.vararg, args.kwarg]):
                if a is not None:
                    scope.bound.add(a.arg)

        def outer_arg_parts(args):
            out = list(args.defaults)
            out += [d for d in args.kw_defaults if d is not None]
            for a in (list(args.posonlyargs) + list(args.args)
                      + list(args.kwonlyargs)
                      + [args.vararg, args.kwarg]):
                if a is not None and a.annotation is not None:
                    out.append(a.annotation)
            return out

        def visit(node, scope):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                scope.bound.add(node.name)
                for d in node.decorator_list:
                    visit(d, scope)
                for part in outer_arg_parts(node.args):
                    visit(part, scope)
                if node.returns is not None:
                    visit(node.returns, scope)
                inner = _Scope("function", node, scope)
                scopes.append(inner)
                bind_args(node.args, inner)
                for st in node.body:
                    visit(st, inner)
                return
            if isinstance(node, ast.Lambda):
                for part in outer_arg_parts(node.args):
                    visit(part, scope)
                inner = _Scope("function", node, scope)
                scopes.append(inner)
                bind_args(node.args, inner)
                visit(node.body, inner)
                return
            if isinstance(node, ast.ClassDef):
                scope.bound.add(node.name)
                for b in node.bases:
                    visit(b, scope)
                for d in node.decorator_list:
                    visit(d, scope)
                inner = _Scope("class", node, scope)
                scopes.append(inner)
                for st in node.body:
                    visit(st, inner)
                return
            if isinstance(node, ast.Name):
                if isinstance(node.ctx, ast.Load):
                    scope.loads.append((node.id, node))
                else:
                    scope.bound.add(node.id)
                    if node.id in scope.globals:
                        module.bound.add(node.id)
                return
            if isinstance(node, ast.Import):
                for a in node.names:
                    scope.bound.add((a.asname or a.name).split(".")[0])
                return
            if isinstance(node, ast.ImportFrom):
                for a in node.names:
                    if a.name != "*":
                        scope.bound.add(a.asname or a.name)
                return
            if isinstance(node, ast.ExceptHandler) and node.name:
                scope.bound.add(node.name)
            elif isinstance(node, ast.Global):
                scope.globals.update(node.names)
                scope.bound -= set(node.names)
            elif isinstance(node, ast.Nonlocal):
                scope.nonlocals.update(node.names)
                scope.bound -= set(node.names)
            elif isinstance(node, ast.MatchAs) and node.name:
                scope.bound.add(node.name)
            elif isinstance(node, ast.MatchStar) and node.name:
                scope.bound.add(node.name)
            elif isinstance(node, ast.MatchMapping) and node.rest:
                scope.bound.add(node.rest)
            for child in ast.iter_child_nodes(node):
                visit(child, scope)

        visit(self.tree, module)

        def resolve(name, scope):
            s, first = scope, True
            while s is not None:
                if s.kind == "class" and not first:
                    s = s.parent
                    continue
                if name in s.globals:
                    return name in module.bound or name in _BUILTINS
                if name in s.nonlocals:
                    s, first = s.parent, False
                    continue
                if name in s.bound:
                    return True
                s, first = s.parent, False
            return name in _BUILTINS

        seen = set()
        for scope in scopes:
            for name, node in scope.loads:
                if name.startswith("__") and name.endswith("__"):
                    continue
                if resolve(name, scope):
                    continue
                key = (name, node.lineno)
                if key in seen:
                    continue
                seen.add(key)
                self._add("BUG002", "correctness", "high", node,
                          "undefined name '%s'" % name,
                          "define or import '%s' before it is used" % name)

    # -- unused imports ------------------------------------------------
    def _unused_imports(self):
        if self.star_import:
            return
        used, strings = set(), []
        for node in self.nodes:
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                used.add(node.id)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                strings.append(node.value)
        if os.path.basename(self.path) == "__init__.py":
            return                      # re-exports are the point of __init__
        seen = set()
        for binding, node, written in self.imports:
            if binding in used or (binding, node.lineno) in seen:
                continue
            if any(re.search(r"\b%s\b" % re.escape(binding), s)
                   for s in strings):
                continue                # a string annotation or __all__ uses it
            seen.add((binding, node.lineno))
            self._add("DEAD001", "dead-code", "low", node,
                      "unused import '%s'" % written,
                      "remove the import")

    # -- dead code -----------------------------------------------------
    def _dead_code(self):
        for node in self.nodes:
            for field in ("body", "orelse", "finalbody"):
                block = getattr(node, field, None)
                if isinstance(block, list) and block and isinstance(
                        block[0], ast.stmt):
                    self._block_dead(block)
            if isinstance(node, ast.Try):
                for h in node.handlers:
                    self._block_dead(h.body)
            elif isinstance(node, ast.Match):
                for case in node.cases:
                    self._block_dead(case.body)
            if isinstance(node, ast.If) and _constant(node.test) in (0, False):
                self._add("DEAD004", "dead-code", "info", node,
                          "branch is never taken (constant false condition)")
            elif isinstance(node, ast.While) and _constant(node.test) is False:
                self._add("DEAD004", "dead-code", "info", node,
                          "loop is never entered (constant false condition)")

    def _block_dead(self, block):
        for i, st in enumerate(block):
            if isinstance(st, (ast.Return, ast.Raise, ast.Break,
                               ast.Continue)):
                if i + 1 < len(block):
                    nxt = block[i + 1]
                    self._add("DEAD002", "dead-code", "medium", nxt,
                              "unreachable code after %s"
                              % type(st).__name__.lower(),
                              "delete the unreachable statements")
                return

    # -- exceptions ----------------------------------------------------
    def _exceptions(self):
        for node in self.nodes:
            if isinstance(node, ast.ExceptHandler):
                if node.type is None:
                    self._add("STY010", "style", "low", node,
                              "bare except also catches KeyboardInterrupt "
                              "and SystemExit", "except Exception:")
                elif (_dotted(node.type) in ("Exception", "BaseException")
                      and _swallowed(node.body)):
                    self._add("BUG005", "correctness", "medium", node,
                              "exception is swallowed silently "
                              "(pass/continue)", "log it or handle the "
                              "specific error")
            elif isinstance(node, ast.Try):
                self._handler_order(node)
                for st in node.finalbody:
                    for sub in ast.walk(st):
                        if isinstance(sub, (ast.Return, ast.Break,
                                            ast.Continue)):
                            self._add("BUG006", "correctness", "medium", sub,
                                      "%s in finally discards the pending "
                                      "exception" % type(sub).__name__.lower(),
                                      "move it out of the finally block")
        for node in self.nodes:
            if isinstance(node, ast.Raise) and node.exc is None \
                    and not self.partial and not self._inside_handler(node):
                self._add("BUG004", "correctness", "medium", node,
                          "bare raise outside an except block re-raises "
                          "nothing", "raise an explicit exception")

    def _handler_order(self, node):
        handlers = [h for h in node.handlers if h.type is not None]
        for i, h in enumerate(handlers):
            hi = _dotted(h.type)
            for later in handlers[i + 1:]:
                lo = _dotted(later.type)
                if lo == hi:
                    self._add("BUG008", "correctness", "low", later,
                              "duplicate except %s handler" % hi,
                              "remove the duplicate")
                elif hi in ("Exception", "BaseException"):
                    self._add("BUG008", "correctness", "low", later,
                              "except %s before except %s makes the second "
                              "handler shadowed" % (hi, lo),
                              "put the specific handler first")

    def _inside_handler(self, node):
        """True when the node is lexically inside an except block of the
        same function (a bare raise there is legal)."""
        cur = self.parents.get(node)
        while cur is not None and not isinstance(
                cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda,
                      ast.Module)):
            if isinstance(cur, ast.ExceptHandler):
                return True
            cur = self.parents.get(cur)
        return False

    # -- resources -----------------------------------------------------
    _RESOURCE_CTORS = {
        "open", "io.open", "os.open", "socket.socket", "sqlite3.connect",
        "subprocess.Popen", "tempfile.NamedTemporaryFile",
        "tempfile.TemporaryFile", "urllib.request.urlopen",
        "http.client.HTTPConnection", "ssl.wrap_socket",
    }

    def _resources(self):
        for node in self.nodes:
            call = target = None
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                call, target = node.value, node.targets[0]
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                call, target = node.value, node.target
            elif isinstance(node, ast.NamedExpr):
                call, target = node.value, node.target
            if not isinstance(call, ast.Call) or not isinstance(
                    target, ast.Name):
                continue
            if _dotted(call.func) not in self._RESOURCE_CTORS:
                continue
            if self._in_with(node):
                continue
            scope = self._scope_node(node)
            closed, escaped = self._handle_usage(scope, target.id)
            if closed or escaped:
                continue
            self._add("RES001", "resource", "medium", node,
                      "'%s' is opened but never closed" % target.id,
                      "use `with %s(...) as %s:` so it closes on every path"
                      % (_dotted(call.func).split(".")[-1], target.id))
        for node in self.nodes:
            if not isinstance(node, ast.Call):
                continue
            name = _dotted(node.func)
            if not _is_http_call(name):
                continue
            has_timeout = any(k.arg == "timeout" for k in node.keywords) or (
                name.startswith("urllib") and len(node.args) > 1)
            if not has_timeout:
                self._add("RES002", "resource", "low", node,
                          "HTTP call without a timeout can hang forever",
                          "pass timeout=<seconds>")

    def _in_with(self, node):
        cur = node
        while cur in self.parents:
            cur = self.parents[cur]
            if isinstance(cur, ast.withitem):
                return True
        return False

    def _scope_node(self, node):
        cur = node
        while cur is not None and not isinstance(
                cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
            cur = self.parents.get(cur)
        return cur or self.tree

    def _handle_usage(self, scope, name):
        closed = escaped = False
        for node in self._nodes_in(scope):
            if not isinstance(node, ast.Name) or node.id != name:
                continue
            if isinstance(node.ctx, ast.Load):
                parent = self.parents.get(node)
                if isinstance(parent, ast.Attribute) and parent.value is node:
                    continue            # f.read() / f.close(): method use
                if isinstance(parent, ast.withitem) \
                        and parent.context_expr is node:
                    closed = True       # with f: closes it
                    continue
                if isinstance(parent, ast.Return) \
                        or isinstance(parent, ast.Yield):
                    escaped = True
                    continue
                escaped = True          # passed, stored, printed: ownership
            elif isinstance(node.ctx, ast.Del):
                escaped = True
        for node in self._nodes_in(scope):
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr in ("close", "__exit__", "wait",
                                           "communicate", "kill", "terminate",
                                           "poll")
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == name):
                closed = True
        return closed, escaped

    # -- concurrency ---------------------------------------------------
    def _concurrency(self):
        imported = set(self.import_aliases.values()) | {
            m for m, _, _ in self.imports}
        threaded = any(
            n.split(".")[0] in ("threading", "multiprocessing", "asyncio")
            for n in imported)
        for node in self.nodes:
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "acquire"
                    and isinstance(node.func.value, ast.Name)):
                name = node.func.value.id
                scope = self._scope_node(node)
                released = False
                for sub in self._nodes_in(scope):
                    if (isinstance(sub, ast.Call)
                            and isinstance(sub.func, ast.Attribute)
                            and sub.func.attr == "release"
                            and isinstance(sub.func.value, ast.Name)
                            and sub.func.value.id == name):
                        released = True
                    if isinstance(sub, ast.With):
                        for item in sub.items:
                            if (isinstance(item.context_expr, ast.Name)
                                    and item.context_expr.id == name):
                                released = True
                if not released:
                    self._add("CON001", "concurrency", "high", node,
                              "lock '%s' is acquired but never released"
                              % name,
                              "use `with %s:` (or release in finally)" % name)
            if isinstance(node, ast.Global) and threaded:
                for sub in ast.walk(
                        self.parents.get(node) or self.tree):
                    if isinstance(sub, ast.AugAssign) \
                            and isinstance(sub.target, ast.Name) \
                            and sub.target.id in node.names:
                        self._add("CON002", "concurrency", "medium", sub,
                                  "global '%s' is mutated without a lock"
                                  % sub.target.id,
                                  "guard it with a lock, or pass state "
                                  "explicitly")
            if isinstance(node, (ast.If, ast.While)):
                key = _guard_key(node.test)
                if key:
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Call) and _file_sink(sub) \
                                and key in _expr_keys(sub):
                            self._add("CON003", "concurrency", "medium", sub,
                                      "check-then-act race on '%s' "
                                      "(TOCTOU)" % key[0],
                                      "do the operation and handle its error "
                                      "instead of checking first")
                            break
        for fn in self.nodes:
            if not isinstance(fn, ast.AsyncFunctionDef):
                continue
            for node in self._own_nodes(fn):
                if not isinstance(node, ast.Call):
                    continue
                name = _dotted(node.func)
                if (name == "time.sleep" or _is_http_call(name)
                        or name.startswith("subprocess.")
                        or name in ("os.system", "open")):
                    self._add("CON004", "concurrency", "medium", node,
                              "blocking call '%s' inside an async function"
                              % name,
                              "use the async equivalent (await asyncio.sleep, "
                              "an async client)")
                if (isinstance(node.func, ast.Attribute)
                        and node.func.attr == "create_task"
                        and isinstance(self.parents.get(node), ast.Expr)):
                    self._add("CON005", "concurrency", "low", node,
                              "the created task is not kept or awaited",
                              "keep the task and await it (or add a done "
                              "callback)")

    # -- style / maintainability --------------------------------------
    _SHADOWABLE = {
        "list", "dict", "set", "str", "int", "float", "bool", "bytes",
        "tuple", "input", "open", "len", "sum", "min", "max", "range",
        "print", "hash", "next", "iter", "object", "Exception", "ValueError",
        "id", "type", "format", "filter", "map", "sorted", "all", "any",
    }

    def _style(self):
        for node in self.nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = (list(node.args.posonlyargs) + list(node.args.args)
                        + list(node.args.kwonlyargs))
                if args and args[0].arg in ("self", "cls"):
                    args = args[1:]     # the receiver is not an argument
                if len(args) > 6:
                    self._add("STY001", "maintainability", "low", node,
                              "%s takes %d arguments" % (node.name, len(args)),
                              "group related arguments into an object")
                decision, returns = 0, 0
                for sub in self._own_nodes(node):
                    if isinstance(sub, (ast.If, ast.For, ast.While,
                                        ast.ExceptHandler, ast.IfExp,
                                        ast.And, ast.Or, ast.Assert)):
                        decision += 1
                    elif isinstance(sub, ast.match_case):
                        decision += 1
                    elif isinstance(sub, ast.Return):
                        returns += 1
                if decision > 15:
                    self._add("STY002", "maintainability", "low", node,
                              "%s has cyclomatic complexity %d"
                              % (node.name, decision + 1),
                              "split it into smaller functions")
                if returns > 8:
                    self._add("STY003", "maintainability", "low", node,
                              "%s has %d return statements"
                              % (node.name, returns),
                              "return one value from one place")
            elif isinstance(node, ast.ImportFrom):
                if any(a.name == "*" for a in node.names):
                    self._add("STY004", "maintainability", "low", node,
                              "wildcard import hides where names come from",
                              "import the names explicitly")
            elif isinstance(node, ast.Name) and isinstance(node.ctx,
                                                           ast.Store):
                if node.id in self._SHADOWABLE:
                    self._add("STY005", "maintainability", "low", node,
                              "'%s' shadows a builtin" % node.id,
                              "rename it")
            elif isinstance(node, ast.Compare):
                for op, comp in zip(node.ops, node.comparators):
                    if isinstance(op, (ast.Eq, ast.NotEq)) and (
                            isinstance(comp, ast.Constant)
                            and comp.value is None):
                        self._add("STY006", "maintainability", "low", node,
                                  "comparison to None with %s"
                                  % ("==" if isinstance(op, ast.Eq)
                                     else "!="),
                                  "use 'is None' / 'is not None'")
                    elif isinstance(op, (ast.Eq, ast.NotEq)) and (
                            isinstance(comp, ast.Constant)
                            and isinstance(comp.value, bool)):
                        self._add("STY006", "maintainability", "low", node,
                                  "comparison to %r" % (comp.value,),
                                  "use the value directly, or 'is %r'"
                                  % (comp.value,))
                    elif isinstance(op, ast.Is) and isinstance(
                            comp, ast.Constant) and not isinstance(
                                comp.value, (bool, type(None))):
                        self._add("STY011", "maintainability", "low", node,
                                  "'is' compares identity with a literal",
                                  "use ==")
            elif isinstance(node, ast.Global):
                self._add("STY007", "maintainability", "low", node,
                          "global state '%s'" % ", ".join(node.names),
                          "pass the value explicitly")
            elif isinstance(node, ast.Call) and _dotted(node.func) == "open":
                mode = None
                for k in node.keywords:
                    if k.arg == "mode":
                        mode = _constant(k.value)
                if len(node.args) > 1:
                    mode = _constant(node.args[1])
                binary = isinstance(mode, str) and "b" in mode
                has_encoding = any(k.arg == "encoding" for k in node.keywords)
                if not binary and not has_encoding and (
                        mode is None or isinstance(mode, str)):
                    self._add("STY009", "maintainability", "low", node,
                              "open() without an explicit encoding",
                              "pass encoding='utf-8'")
        for i, line in enumerate(self.code.splitlines(), 1):
            if len(line) > 120:
                n = {"engine": "static", "file": self.path, "line": i,
                     "col": 121, "code": "STY008", "rule": "STY008",
                     "category": "maintainability", "severity": "info",
                     "confidence": "high",
                     "message": "line is %d characters long" % len(line)}
                self.findings.append(n)

    # -- performance ---------------------------------------------------
    def _performance(self):
        """Cheap, provable wins: quadratic string building and index loops."""
        for fn in self.nodes:
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            str_names = set()
            for sub in self._own_nodes(fn):
                if (isinstance(sub, ast.Assign) and len(sub.targets) == 1
                        and isinstance(sub.targets[0], ast.Name)
                        and _stringish(sub.value)):
                    str_names.add(sub.targets[0].id)
            for sub in self._own_nodes(fn):
                if (isinstance(sub, (ast.For, ast.AsyncFor))
                        and isinstance(sub.iter, ast.Call)
                        and _dotted(sub.iter.func) == "range"
                        and len(sub.iter.args) == 1
                        and isinstance(sub.iter.args[0], ast.Call)
                        and _dotted(sub.iter.args[0].func) == "len"):
                    # only when the index is actually read: an unused
                    # counter has nothing to gain from enumerate
                    tgt = sub.target
                    if isinstance(tgt, ast.Name) and any(
                            isinstance(n, ast.Name)
                            and isinstance(n.ctx, ast.Load)
                            and n.id == tgt.id for n in _walk_own(sub)):
                        self._add(
                            "PERF002", "performance", "low", sub,
                            "range(len(...)) indexes what enumerate yields",
                            "for i, item in enumerate(items):")
                if isinstance(sub, (ast.For, ast.While, ast.AsyncFor)):
                    for node in _walk_own(sub):
                        if (isinstance(node, ast.AugAssign)
                                and isinstance(node.op, ast.Add)
                                and isinstance(node.target, ast.Name)
                                and (node.target.id in str_names
                                     or _stringish(node.value))):
                            self._add(
                                "PERF001", "performance", "low", node,
                                "string '%s' grows by += in a loop (quadratic)"
                                % node.target.id,
                                "collect the parts and ''.join(parts)")

    # -- format strings ------------------------------------------------
    def _duplicate_defs(self):
        scopes = [self.tree] + [
            n for n in self.nodes
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                              ast.ClassDef))]
        for scope in scopes:
            seen = {}
            for st in scope.body:
                if not isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef,
                                       ast.ClassDef)):
                    continue
                decorators = {
                    _dotted(d.func if isinstance(d, ast.Call) else d)
                    .rsplit(".", 1)[-1] for d in st.decorator_list}
                if decorators & {"overload", "setter", "getter", "deleter",
                                 "singledispatch", "singledispatchmethod"}:
                    continue        # legitimate redefinition idioms
                if st.name in seen:
                    self._add("BUG003", "correctness", "medium", st,
                              "duplicate definition of '%s' (first at line "
                              "%d)" % (st.name, seen[st.name]),
                              "rename or remove one definition")
                else:
                    seen[st.name] = st.lineno

    def _unused_locals(self):
        for fn in self.nodes:
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            assigned, globalish = {}, set()
            loaded, deleted = set(), set()
            for sub in self._nodes_in(fn):
                if isinstance(sub, ast.Name):
                    if isinstance(sub.ctx, ast.Load):
                        loaded.add(sub.id)      # nested closures count too
                    elif isinstance(sub.ctx, ast.Del):
                        deleted.add(sub.id)
                elif isinstance(sub, (ast.Global, ast.Nonlocal)):
                    globalish.update(sub.names)
            for sub in self._own_nodes(fn):
                if isinstance(sub, ast.Assign):
                    targets = sub.targets
                elif isinstance(sub, ast.AnnAssign) and sub.value is not None:
                    targets = [sub.target]
                elif isinstance(sub, ast.With):
                    targets = [i.optional_vars for i in sub.items
                               if i.optional_vars is not None]
                else:
                    continue
                for target in targets:
                    if isinstance(target, ast.Name) \
                            and target.id not in assigned:
                        assigned[target.id] = target
            for name, node in assigned.items():
                if name.startswith("_") or name in loaded \
                        or name in deleted or name in globalish:
                    continue
                self._add("DEAD003", "dead-code", "low", node,
                          "local '%s' is assigned but never used" % name,
                          "remove it or use it")

    _PCT_RE = re.compile(
        r"%(?:\([^)]*\))?[#0\- +]*\d*(?:\.\d+)?[diouxXeEfFgGcrsa%]")

    def _format_strings(self):
        for node in self.nodes:
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod) \
                    and isinstance(node.left, ast.Constant) \
                    and isinstance(node.left.value, str):
                spec = self._PCT_RE.findall(node.left.value)
                if any(s.startswith("%(") for s in spec):
                    continue            # mapping form: keys are checked at run
                count = len([s for s in spec if s != "%%"])
                if isinstance(node.right, ast.Tuple):
                    got = len(node.right.elts)
                    starred = any(isinstance(e, ast.Starred)
                                  for e in node.right.elts)
                elif isinstance(node.right, (ast.Constant, ast.List,
                                             ast.Dict, ast.Set)):
                    got, starred = 1, False
                else:
                    # a name or a call may return a tuple with the right
                    # arity; its count is not knowable here, so stay quiet
                    continue
                if not starred and count != got:
                    self._add("BUG007", "correctness", "medium", node,
                              "format string has %d placeholder%s but %d "
                              "value%s" % (count, "" if count == 1 else "s",
                                           got, "" if got == 1 else "s"),
                              "fix the placeholder or the argument tuple")
            elif isinstance(node, ast.Call) \
                    and isinstance(node.func, ast.Attribute) \
                    and node.func.attr == "format" \
                    and isinstance(node.func.value, ast.Constant) \
                    and isinstance(node.func.value.value, str):
                fmt = node.func.value.value
                fields = [m for m in re.findall(r"\{([^{}]*)\}", fmt)]
                auto = [f for f in fields if f == ""]
                numbered = [f for f in fields if f.isdigit()]
                if node.keywords or any(f and not f.isdigit() for f in fields):
                    continue
                if auto and numbered:
                    continue
                want = len(auto) if auto else (
                    max((int(f) for f in numbered), default=-1) + 1)
                got = len(node.args)
                if any(isinstance(a, ast.Starred) for a in node.args):
                    continue
                if want != got:
                    self._add("BUG007", "correctness", "medium", node,
                              "format string wants %d argument%s but %d "
                              "given" % (want, "" if want == 1 else "s", got),
                              "fix the braces or the argument list")

    # -- test smells ---------------------------------------------------
    def _test_smells(self):
        if not self.test_file:
            return
        for node in self.nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                    and node.name.startswith("test"):
                asserts = any(isinstance(sub, ast.Assert)
                              for sub in self._own_nodes(node))
                expects = any(
                    isinstance(sub, ast.Call) and isinstance(
                        sub.func, (ast.Attribute, ast.Name))
                    and (getattr(sub.func, "attr", "") in (
                        "raises", "assertRaises", "fail", "assertEqual",
                        "assertTrue", "assertIn", "assertRaisesRegex")
                         or getattr(sub.func, "id", "") == "fail")
                    for sub in self._own_nodes(node))
                if not asserts and not expects:
                    self._add("TEST001", "tests", "medium", node,
                              "test '%s' has no assertion" % node.name,
                              "assert on the result or expect an exception")
                for sub in self._own_nodes(node):
                    if isinstance(sub, ast.Call):
                        name = _dotted(sub.func)
                        if name == "time.sleep":
                            self._add("TEST002", "tests", "low", sub,
                                      "sleep in a test makes it slow and "
                                      "flaky", "use a fake clock or wait on "
                                      "the condition")
                        elif _is_http_call(name) or name in (
                                "socket.create_connection",):
                            self._add("TEST003", "tests", "medium", sub,
                                      "test makes a network call",
                                      "stub the network or mark the test "
                                      "as integration")
                for d in node.decorator_list:
                    text = _dotted(d.func if isinstance(d, ast.Call) else d)
                    if text.endswith(("mark.skip", "mark.skipif")) and (
                            not isinstance(d, ast.Call)
                            or not any(k.arg == "reason"
                                       for k in d.keywords)):
                        self._add("TEST004", "tests", "low", d,
                                  "skip without a reason",
                                  "pass reason='...' so the skip is "
                                  "explainable")


# ---------------------------------------------------------------------------
# taint: untrusted input reaching a dangerous sink
# ---------------------------------------------------------------------------

_SANITIZERS = {
    "os.path.basename", "werkzeug.utils.secure_filename", "secure_filename",
    "shlex.quote", "int", "float", "uuid.UUID", "html.escape",
    "markupsafe.escape", "escape", "os.fsdecode", "bool",
}

_HTTP_VERBS = {"get", "post", "put", "delete", "head", "patch", "request"}

_PATH_SINKS = {
    "open", "io.open", "builtins.open", "pathlib.Path", "os.remove",
    "os.unlink", "os.rmdir", "os.mkdir", "os.makedirs", "os.rename",
    "os.replace", "os.chdir", "os.listdir", "os.walk", "shutil.copy",
    "shutil.copy2", "shutil.copyfile", "shutil.move", "shutil.rmtree",
    "send_file", "send_from_directory", "zipfile.ZipFile",
}


def _is_http_call(name):
    if name.startswith(("requests.", "httpx.", "aiohttp.",
                        "urllib.request.", "urllib3.")):
        return True
    head, _, tail = name.rpartition(".")
    return tail in _HTTP_VERBS and head.split(".")[-1] in (
        "session", "client", "http", "url", "requests")


def _file_sink(call):
    return _dotted(call.func) in _PATH_SINKS


def _expr_keys(node):
    """Keys a taint-guard can match: a bare name, or the dumped expression."""
    if isinstance(node, ast.Name):
        return {(node.id,)}
    return {(ast.dump(node),)}


def _guard_key(test):
    """The thing a check-then-act guard checks, or None."""
    if not isinstance(test, ast.Call):
        return None
    if _dotted(test.func) in ("os.path.exists", "os.path.isfile",
                             "os.path.isdir", "os.access"):
        if test.args:
            arg = test.args[0]
            if isinstance(arg, ast.Name):
                return (arg.id,)
            return (ast.dump(arg),)
    return None


def _walk_own(node):
    """Walk a node's subtree without entering nested functions or lambdas."""
    stack = [node]
    while stack:
        cur = stack.pop()
        yield cur
        for child in ast.iter_child_nodes(cur):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                                  ast.Lambda)) and child is not node:
                continue
            stack.append(child)


def _source_of(node, resolve=None):
    """A human description when the expression is an untrusted source."""
    def full(name):
        return resolve(name) if resolve else name

    def untrusted(name):
        # urllib.request is a module, not the web framework's request
        # object: urlopen(urllib.request.Request(url)) is not tainted.
        if name.startswith("urllib.request") or name == "urllib.request":
            return False
        return name.startswith("request.") or ".request." in name

    if isinstance(node, ast.Call):
        name = full(_dotted(node.func))
        if name == "input":
            return "input()"
        if untrusted(name):
            return "request data"
        if name in ("sys.stdin.read", "sys.stdin.readline"):
            return "stdin"
    if isinstance(node, ast.Attribute):
        name = full(_dotted(node))
        if untrusted(name):
            return "request data"
        if name.startswith("sys.stdin."):
            return "stdin"
    if isinstance(node, ast.Subscript):
        return _source_of(node.value, resolve)
    if isinstance(node, ast.Attribute) and _dotted(node.value) == "sys" \
            and node.attr == "argv":
        return "sys.argv"
    return None


class _TaintPass:
    """Intra-procedural taint for one function body.

    Sources are the untrusted APIs themselves (input, request, argv,
    stdin) and, for route-decorated handlers, the handler parameters.
    Taint follows assignment, f-strings, %, +, .format, os.path.join and
    ordinary transforms; known sanitizers (basename, secure_filename,
    shlex.quote, int, ...) cut it. Sinks report the source and its line, so
    the finding explains the flow instead of asserting a vibe.
    """

    _ROUTE_DECORATORS = ("route", "get", "post", "put", "delete", "patch",
                         "websocket")

    def __init__(self, analyzer, fn):
        self.a = analyzer
        self.fn = fn
        self.tainted = {}            # name -> (source, line)
        self.origins = {}            # name -> names its value was built from

    def run(self):
        fn = self.fn
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            params = (list(fn.args.posonlyargs) + list(fn.args.args)
                      + list(fn.args.kwonlyargs))
            if self._is_handler(fn):
                for p in params:
                    if p.arg not in ("self", "cls"):
                        self.tainted[p.arg] = ("handler parameter '%s'"
                                              % p.arg, p.lineno)
            for st in self._iter_stmts(fn.body):
                self._statement(st)

    def _is_handler(self, fn):
        for d in fn.decorator_list:
            name = _dotted(d.func if isinstance(d, ast.Call) else d)
            if name.rsplit(".", 1)[-1] in self._ROUTE_DECORATORS:
                return True
        return False

    def _iter_stmts(self, stmts):
        for st in stmts:
            yield st
            for block in self._sub_blocks(st):
                yield from self._iter_stmts(block)

    @staticmethod
    def _sub_blocks(st):
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef,
                           ast.ClassDef)):
            return []
        out = []
        for field in ("body", "orelse", "finalbody"):
            block = getattr(st, field, None)
            if isinstance(block, list) and block and isinstance(
                    block[0], ast.stmt):
                out.append(block)
        if isinstance(st, (ast.Try, ast.TryStar)):
            for h in st.handlers:
                out.append(h.body)
        if isinstance(st, ast.Match):
            for case in st.cases:
                out.append(case.body)
        return out

    # -- statements ----------------------------------------------------
    def _statement(self, st):
        if isinstance(st, ast.Assign):
            taint = self._taint(st.value)
            self._check_expr(st.value)
            for target in st.targets:
                self._bind(target, taint, st.value)
                self._random_check(target, st.value)
        elif isinstance(st, (ast.AnnAssign, ast.AugAssign)):
            if st.value is None:
                return
            taint = self._taint(st.value)
            self._check_expr(st.value)
            self._bind(st.target, taint, st.value)
        elif isinstance(st, ast.For):
            self._check_expr(st.iter)
            taint = self._taint(st.iter)
            self._bind(st.target, taint, st.iter)
        elif isinstance(st, (ast.With, ast.AsyncWith)):
            for item in st.items:
                self._check_expr(item.context_expr)
                taint = self._taint(item.context_expr)
                if item.optional_vars is not None:
                    self._bind(item.optional_vars, taint,
                               item.context_expr)
        elif isinstance(st, ast.Expr):
            self._check_expr(st.value)
        elif isinstance(st, ast.Return) and st.value is not None:
            self._check_expr(st.value)
        elif isinstance(st, ast.If):
            self._check_expr(st.test)
            if self._validates(st):
                self._validate(st.test)
        elif isinstance(st, ast.While):
            self._check_expr(st.test)
        elif isinstance(st, ast.Try) or isinstance(st, ast.TryStar):
            # handler bodies are separate blocks; the exception name is
            # not tainted (it is an exception object)
            for h in st.handlers:
                if h.name:
                    self.tainted.pop(h.name, None)
        elif isinstance(st, ast.Raise) and st.exc is not None:
            self._check_expr(st.exc)

    def _bind(self, target, taint, value=None):
        if isinstance(target, ast.Name):
            if taint:
                self.tainted[target.id] = taint
            else:
                self.tainted.pop(target.id, None)
            origins = self._origin_names(value)
            if origins:
                self.origins[target.id] = origins
            else:
                self.origins.pop(target.id, None)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._bind(elt, taint, value)

    def _origin_names(self, value):
        """The tainted names an expression's value was built from."""
        out = set()
        if value is None:
            return out
        for node in ast.walk(value):
            if isinstance(node, ast.Name) and isinstance(node.ctx,
                                                          ast.Load):
                if node.id in self.tainted:
                    out.add(node.id)
                out |= self.origins.get(node.id, set())
        return out

    _VALIDATING_FUNCS = {
        "isalnum", "isdigit", "isidentifier", "startswith", "endswith",
        "fullmatch", "match", "search",
    }

    def _validating_test(self, test):
        """A test shaped like a validation: comparison against a set or a
        value, or a predicate call."""
        for node in ast.walk(test):
            if isinstance(node, ast.Compare) and any(
                    isinstance(op, (ast.In, ast.NotIn, ast.Eq, ast.NotEq,
                                    ast.Is, ast.IsNot))
                    for op in node.ops):
                return True
            if isinstance(node, ast.Call) and _dotted(node.func).rsplit(
                    ".", 1)[-1] in self._VALIDATING_FUNCS:
                return True
        return False

    def _validates(self, st):
        """True when failing this branch leaves the name validated after it:
        the body raises, or it returns on a negative-shaped test."""
        if not self._validating_test(st.test):
            return False
        if any(isinstance(x, ast.Raise) for x in st.body):
            return True
        if not any(isinstance(x, ast.Return) for x in st.body):
            return False
        if isinstance(st.test, ast.UnaryOp) and isinstance(st.test.op,
                                                           ast.Not):
            return True
        return any(isinstance(n, ast.Compare) and any(
            isinstance(op, (ast.NotIn, ast.NotEq, ast.IsNot))
            for op in n.ops) for n in ast.walk(st.test))

    def _validate(self, test):
        """Clear the taint of everything a guard checked (and the names it
        was derived from: validating a parsed URL validates the URL)."""
        names = {n.id for n in ast.walk(test)
                 if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        for name in list(names):
            for root in {name} | set(self.origins.get(name, set())):
                self.tainted.pop(root, None)
                self.origins.pop(root, None)

    def _random_check(self, target, value):
        if not (isinstance(target, ast.Name) and isinstance(value, ast.Call)):
            return
        name = _dotted(value.func)
        if not name.startswith("random."):
            return
        if re.search(r"(?i)(token|password|secret|key|nonce|salt|session)",
                     target.id):
            self.a._add("SEC017", "security", "medium", value,
                        "random.%s generates a security value ('%s')"
                        % (name.split(".")[-1], target.id),
                        "use the secrets module")

    # -- expressions ---------------------------------------------------
    def _taint(self, node):
        if node is None:
            return None
        if isinstance(node, ast.Call) and _dotted(node.func) in _SANITIZERS:
            return None
        if isinstance(node, ast.Name) and node.id in self.tainted:
            return self.tainted[node.id]
        src = _source_of(node, self.a._full_name)
        if src:
            return (src, getattr(node, "lineno", 0))
        for child in ast.iter_child_nodes(node):
            taint = self._taint(child)
            if taint:
                return taint
        return None

    def _check_expr(self, node):
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                self._check_call(sub)

    def _check_call(self, call):
        name = self.a._full_name(_dotted(call.func))
        short = name.rsplit(".", 1)[-1]
        args = list(call.args)
        kw = {k.arg: k.value for k in call.keywords if k.arg}

        def arg(i, key=None):
            if key and key in kw:
                return kw[key]
            return args[i] if i < len(args) else None

        def flow(node):
            t = self._taint(node)
            if not t:
                return "", ""
            if t[1]:
                return " from %s (line %s)" % (t[0], t[1]), t[1]
            return " from %s" % t[0], ""

        def add(rule, severity, node, what, suggestion):
            where, line = flow(node)
            self.a._add(rule, "security", severity, node,
                        "%s%s" % (what, where), suggestion)

        # -- code execution ------------------------------------------
        if name in ("eval", "exec", "compile"):
            target = arg(0)
            if self._taint(target):
                add("SEC001", "critical", call,
                    "%s() runs untrusted input" % name,
                    "avoid %s; use ast.literal_eval for data or an explicit "
                    "dispatch table" % name)
            elif not _literal(target):
                self.a._add("SEC001", "security", "medium", call,
                            "%s() runs a dynamic expression" % name,
                            "prefer a literal or a dispatch table")
            return

        # -- shells ----------------------------------------------------
        if name in ("os.system", "os.popen", "os.execv", "os.execvp",
                    "os.spawnv"):
            target = arg(0)
            if self._taint(target):
                add("SEC002", "critical", call,
                    "%s() passes untrusted input to a shell" % name,
                    "use subprocess with an argument list and shell=False")
            else:
                self.a._add("SEC002", "security", "medium", call,
                            "%s() runs a shell command" % name,
                            "use subprocess with an argument list")
            return

        if name.startswith("subprocess.") and short in (
                "run", "call", "check_call", "check_output", "Popen"):
            shell = _constant(kw.get("shell")) is True
            cmd = arg(0, "args")
            tainted = bool(self._taint(cmd))
            if shell:
                if tainted:
                    add("SEC003", "critical", call,
                        "%s() runs untrusted input with shell=True" % name,
                        "pass an argument list and drop shell=True")
                else:
                    self.a._add("SEC003", "security", "medium", call,
                                "%s() uses shell=True" % name,
                                "pass an argument list and drop shell=True")
            elif tainted and not isinstance(cmd, (ast.List, ast.Tuple)):
                add("SEC008", "high", call,
                    "%s() builds a command string from untrusted input"
                    % name, "pass an argument list")
            elif tainted and isinstance(cmd, (ast.List, ast.Tuple)) \
                    and cmd.elts and self._taint(cmd.elts[0]):
                add("SEC008", "high", call,
                    "%s() runs an untrusted program name" % name,
                    "allowlist the executable")
            return

        # -- deserialization ------------------------------------------
        if name in ("pickle.load", "pickle.loads", "dill.load",
                    "dill.loads", "marshal.loads", "shelve.open"):
            tainted = bool(self._taint(arg(0)))
            if tainted:
                add("SEC004", "critical", call,
                    "%s() deserializes untrusted data" % name,
                    "use json for data; never unpickle untrusted bytes")
            else:
                self.a._add("SEC004", "security", "high", call,
                            "%s() can execute code while loading" % name,
                            "use json for data; never unpickle untrusted "
                            "bytes")
            return
        if name in ("yaml.load", "yaml.unsafe_load", "yaml.full_load"):
            loader = _dotted(arg(1, "Loader") or ast.Name(id=""))
            if name != "yaml.load" or not loader.endswith("SafeLoader"):
                tainted = bool(self._taint(arg(0)))
                sev = "critical" if tainted else (
                    "high" if name != "yaml.full_load" else "medium")
                msg = "%s() loads yaml with the unsafe loader" % name
                if tainted:
                    where, _ = flow(arg(0))
                    msg += where
                self.a._add("SEC005", "security", sev, call, msg,
                            "use yaml.safe_load")
            return

        # -- SQL -------------------------------------------------------
        if short in ("execute", "executemany", "executescript", "raw",
                     "text"):
            sql = arg(0)
            if sql is None or _literal(sql):
                return
            tainted = self._taint(sql)
            dynamic = _sql_dynamic(sql)
            if tainted:
                add("SEC007", "critical", call,
                    "SQL is built from untrusted input", 
                    "use a parameterized query: execute(sql, params)")
            elif dynamic:
                self.a._add("SEC007", "security", "high", call,
                            "SQL is built from a non-literal expression",
                            "use a parameterized query: execute(sql, params)")
            return

        # -- file paths ------------------------------------------------
        if name in _PATH_SINKS:
            idx = 1 if name == "send_from_directory" else 0
            target = arg(idx, "file" if name == "open" else None)
            if target is not None and self._taint(target):
                add("SEC009", "high", call,
                    "%s() receives an untrusted path" % name,
                    "resolve the path and require it under a fixed root")
            if name == "zipfile.ZipFile":
                return
            return

        # -- URL fetches ----------------------------------------------
        if _is_http_call(name):
            url = arg(0, "url")
            if url is not None and self._taint(url):
                add("SEC010", "high", call,
                    "%s() fetches an untrusted URL" % name,
                    "allowlist schemes and hosts before the request")
            if _constant(kw.get("verify")) is False:
                self.a._add("SEC012", "security", "high", call,
                            "TLS certificate verification is disabled",
                            "remove verify=False")
            return

        # -- misc ------------------------------------------------------
        if name in ("tempfile.mktemp",):
            self.a._add("SEC011", "security", "high", call,
                        "tempfile.mktemp() races with other processes",
                        "use tempfile.mkstemp() or NamedTemporaryFile()")
        elif name == "ssl._create_unverified_context":
            self.a._add("SEC012", "security", "high", call,
                        "TLS certificate verification is disabled",
                        "use ssl.create_default_context()")
        elif name == "os.chmod" and len(args) > 1 and _constant(args[1]) == 0o777:
            self.a._add("SEC015", "security", "medium", call,
                        "chmod 0o777 makes the file world-writable",
                        "use the narrowest mode that works")
        elif short in ("run", "serve") \
                and _constant(kw.get("debug")) is True:
            self.a._add("SEC016", "security", "medium", call,
                        "%s(debug=True) exposes the debugger" % name,
                        "turn debug off outside development")
        elif name in ("importlib.import_module", "__import__") \
                and self._taint(arg(0)):
            add("SEC018", "high", call,
                "%s() imports an untrusted module name" % name,
                "allowlist the importable modules")
        elif name in ("re.compile", "re.match", "re.search") \
                and self._taint(arg(0)):
            add("SEC019", "medium", call,
                "regular expression built from untrusted input",
                "escape it with re.escape or validate the pattern")
        elif name in ("jinja2.Template", "render_template_string",
                      "mark_safe") and self._taint(arg(0)):
            add("SEC020", "medium", call,
                "%s() renders untrusted input as a template/markup" % name,
                "render a fixed template with escaped data")
        elif name in ("lxml.etree.parse", "lxml.etree.fromstring",
                      "etree.parse", "etree.fromstring") \
                and self._taint(arg(0)):
            add("SEC021", "medium", call,
                "%s() parses untrusted XML" % name,
                "use defusedxml, or disable entity resolution")
        if name in ("hashlib.md5", "hashlib.sha1"):
            argtxt = ast.dump(arg(0)) if arg(0) is not None else ""
            if self._taint(arg(0)) or re.search(
                    r"(?i)password|secret|token", argtxt):
                self.a._add("SEC014", "security", "medium", call,
                            "%s() is too weak for passwords" % name,
                            "use hashlib.scrypt, bcrypt or argon2")
        if short == "extractall":
            self.a._add("SEC013", "security", "medium", call,
                        "extractall() can write outside the destination "
                        "(Zip Slip)", "validate every member path before "
                        "extracting")
        elif short == "extract" and self._taint(arg(0)):
            add("SEC013", "high", call,
                "extract() takes an untrusted member name",
                "validate the member path")


def _swallowed(body):
    if not body:
        return False
    for st in body:
        if isinstance(st, ast.Pass):
            continue
        if isinstance(st, ast.Continue):
            continue
        if isinstance(st, ast.Expr) and isinstance(st.value,
                                                  ast.Constant) \
                and st.value.value is Ellipsis:
            continue
        return False
    return True


def _sql_dynamic(node):
    if isinstance(node, ast.JoinedStr):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op,
                                                 (ast.Add, ast.Mod)):
        return not (_literal(node.left) and _literal(node.right))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
            and node.func.attr == "format":
        return True
    return False


def _is_test_path(path):
    base = os.path.basename(path or "")
    parts = (path or "").replace("\\", "/").split("/")
    return (base.startswith("test_") or base.endswith("_test.py")
            or "tests" in parts or "test" in parts)


# ---------------------------------------------------------------------------
# text rules (any language): secrets, and language-specific danger
# ---------------------------------------------------------------------------

_SECRET_PATTERNS = [
    ("SEC006", "critical",
     re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
     "embedded private key"),
    ("SEC006", "high", re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
     "AWS access key id"),
    ("SEC006", "high", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
     "GitHub token"),
    ("SEC006", "high", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
     "Slack token"),
    ("SEC006", "high", re.compile(r"\bglpat-[A-Za-z0-9_-]{20}\b"),
     "GitLab personal access token"),
    ("SEC006", "high", re.compile(r"\bnpm_[A-Za-z0-9]{36}\b"),
     "npm access token"),
    ("SEC006", "high", re.compile(r"\b(?:sk|rk)_live_[A-Za-z0-9]{20,}\b"),
     "Stripe live key"),
    ("SEC006", "medium", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
     "Google API key"),
    ("SEC006", "high", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
     "API secret key"),
]

_GENERIC_SECRET = re.compile(
    r"(?i)(?<![A-Za-z0-9])(password|passwd|pwd|secret|token|api_key|apikey|"
    r"access_key|auth_key|private_key)(?![A-Za-z0-9])\s*[:=]\s*"
    r"(['\"])([^'\"]{6,})\2")

_PLACEHOLDER = re.compile(
    r"(?i)(change|example|placeholder|your[_-]?|dummy|fake|redacted|"
    r"todo|sample|xxx|\{|\}|\$|<|>)")


def _placeholder(value):
    s = value.strip()
    if len(s) < 8 or " " in s:
        return True
    if re.fullmatch(r"(.)\1*", s):
        return True
    if _PLACEHOLDER.search(s):
        return True
    if s.isupper() and s.replace("_", "").isalpha():
        return True                      # an env var name, not a value
    return False


_ALPHABET_WALK = "abcdefghijklmnopqrstuvwxyz0123456789"
_EXAMPLE_TOKEN = re.compile(
    r"(?i)(example|sample|dummy|fake|placeholder|redacted|changeme|xxxx)")


def _synthetic_secret(token):
    """A fixture value, not a credential.

    The canonical example keys (AKIA...EXAMPLE), filler (aaaa, abab), an
    alphabet walk (AbCdEf...) and alternating letter/digit patterns are
    what test suites and docs carry. A real random token almost never has
    a six-character ordered run, so suppressing these costs no recall
    while removing the loudest false positive of a secret scanner.
    """
    if _EXAMPLE_TOKEN.search(token):
        return True
    body = re.sub(r"[^A-Za-z0-9]", "", token)
    if len(body) >= 6 and len(set(body)) <= 4:
        return True
    # Judge the payload after any vendor prefix (glpat-, sk_live_, npm_):
    # the WHOLE payload must be structured filler, not just a six-character
    # window of it - a real key may contain a short run by chance.
    payload = re.sub(r"^(?:[A-Za-z]+[_-])+", "", token)
    payload = re.sub(r"[^A-Za-z0-9]", "", payload).lower()
    if len(payload) >= 8 and (payload in _ALPHABET_WALK
                             or payload[::-1] in _ALPHABET_WALK):
        return True
    return bool(re.fullmatch(r"(?:[a-z]\d){4,}[a-z]?", payload))


def _secret_findings(code, path):
    out = []
    for rule, severity, pattern, what in _SECRET_PATTERNS:
        for m in pattern.finditer(code):
            if _synthetic_secret(m.group(0)):
                continue
            line, col = _line_col(code, m.start())
            out.append(_text_finding(rule, "security", severity, path, line,
                                     col, "%s: %s" % (what, m.group(0)[:60]),
                                     "move it to an environment variable or "
                                     "a secret manager"))
    for m in _GENERIC_SECRET.finditer(code):
        value = m.group(3)
        if _placeholder(value):
            continue
        line, col = _line_col(code, m.start())
        out.append(_text_finding(
            "SEC006", "security", "medium", path, line, col,
            "hardcoded %s value" % m.group(1).lower(),
            "read it from the environment or a secret manager",
            confidence="medium"))
    return out


def _text_finding(rule, category, severity, path, line, col, message,
                  suggestion="", confidence="high"):
    f = {"engine": "static", "file": path, "line": line, "col": col,
         "code": rule, "rule": rule, "category": category,
         "severity": severity, "confidence": confidence,
         "message": message[:200]}
    if suggestion:
        f["suggestion"] = suggestion[:200]
    return f


_JS_DANGER = [
    ("SEC001", "high", re.compile(r"\beval\s*\("), "eval() executes a string"),
    ("SEC001", "high", re.compile(r"\bnew\s+Function\s*\("),
     "new Function() executes a string"),
    ("SEC002", "high", re.compile(r"\b(?:child_process\.)?exec(?:Sync)?\s*\("),
     "exec() runs a shell command"),
    ("SEC020", "medium", re.compile(r"\.innerHTML\s*="),
     "innerHTML assigns markup (XSS)", ),
    ("SEC020", "medium", re.compile(r"dangerouslySetInnerHTML"),
     "raw HTML injection (XSS)"),
    ("SEC020", "low", re.compile(r"\bdocument\.write\s*\("),
     "document.write() injects markup"),
]

_GENERIC_DANGER = [
    ("SEC012", "high", re.compile(r"\bverify\s*=\s*False\b"),
     "TLS certificate verification is disabled"),
    ("SEC015", "medium", re.compile(r"\bchmod\s+(?:0?777|a\+rwx)\b"),
     "world-writable permissions"),
]


def _other_language_findings(code, path):
    ext = os.path.splitext(path or "")[1].lower()
    if ext == ".py":
        return []
    rules = []
    if ext in (".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx"):
        rules += _JS_DANGER
    rules += _GENERIC_DANGER
    out = []
    for rule, severity, pattern, what in rules:
        for m in pattern.finditer(code):
            line, col = _line_col(code, m.start())
            out.append(_text_finding(rule, "security", severity, path, line,
                                     col, what))
    return out


# ---------------------------------------------------------------------------
# devops text: shell, Dockerfile, YAML, Terraform, Make, SQL
# ---------------------------------------------------------------------------
#
# A DevOps file is read, never executed: every rule below is a lexical fact
# (a flag, a key/value pair, an unquoted expansion) anchored to the line that
# carries it, so each finding can be checked by opening the file. Danger is
# `security`; hygiene (an unpinned image, a missing USER) is
# `maintainability`, so a security-only review keeps its meaning.

_SHELL_EXT = (".sh", ".bash", ".zsh", ".ksh")
_CRED_NAME = re.compile(r"pass(?:word|wd)?|secret|token|api[_-]?key|"
                        r"credential|private[_-]?key", re.I)
# ports whose exposure to the whole internet is a known incident shape, not a
# style preference: remote shells, databases, container and cluster APIs
_WORLD_PORTS = {0, 22, 2375, 2376, 3306, 3389, 5432, 6379, 6443, 9200,
                10250, 27017}


def _devops_finding(out, rule, category, severity, path, code, at, message,
                    suggestion="", confidence="medium"):
    """One text finding at character offset ``at`` of ``code``."""
    line, col = _line_col(code, at)
    out.append(_text_finding(rule, category, severity, path, line, col,
                             message, suggestion, confidence))


def _unquoted_expansions(line):
    """[(offset, token)] for parameter expansions outside quotes.

    A state machine over one line: single quotes, double quotes, ANSI-C
    quoting, backslash escapes and comments are tracked, so only a genuinely
    unquoted ``$name`` is returned. ``$((...))`` is skipped because
    arithmetic expansion does not word split.
    """
    out = []
    i, n = 0, len(line)
    state = ""
    while i < n:
        c = line[i]
        if state == "'":
            if c == "'":
                state = ""
            i += 1
            continue
        if state == '"':
            if c == "\\":
                i += 2
                continue
            if c == '"':
                state = ""
            i += 1
            continue
        if c == "\\":
            i += 2
            continue
        if c == "'":
            state = "'"
            i += 1
            continue
        if c == '"':
            state = '"'
            i += 1
            continue
        if c == "#" and (i == 0 or line[i - 1].isspace()):
            break
        if c == "$" and line.startswith("$'", i):
            j = i + 2
            while j < n:
                if line[j] == "\\":
                    j += 2
                    continue
                if line[j] == "'":
                    j += 1
                    break
                j += 1
            i = j
            continue
        if c == "$":
            if line.startswith("$((", i):
                depth, j = 0, i + 1
                while j < n:
                    if line.startswith("((", j):
                        depth, j = depth + 1, j + 2
                    elif line.startswith("))", j):
                        depth, j = depth - 1, j + 2
                        if depth == 0:
                            break
                    else:
                        j += 1
                i = j
                continue
            if line.startswith("$(", i):
                # command substitution: its output is word split exactly like
                # a parameter expansion, so it is one token for the caller
                depth, j = 0, i + 1
                while j < n:
                    if line[j] == "(":
                        depth += 1
                    elif line[j] == ")":
                        depth -= 1
                        if depth == 0:
                            j += 1
                            break
                    j += 1
                out.append((i, line[i:j]))
                i = j
                continue
            m = re.match(r"\$\{[^}]*\}|\$[A-Za-z_][A-Za-z0-9_]*|\$[0-9@*#?$!-]",
                         line[i:])
            if m:
                out.append((i, m.group(0)))
                i += len(m.group(0))
                continue
        i += 1
    return out


_ASSIGN_VALUE = re.compile(
    r"(?:'[^']*'|\"[^\"]*\"|\$\((?:[^()]|\([^)]*\))*\)|\$\{[^}]*\}|\S+)")


def _assignment_only(line):
    """True when the line is nothing but variable assignments.

    The right side of an assignment is not word split (X=$Y is safe), while
    the same expansion in a command's arguments is (X=$Y cmd is not). Parsing
    the assignment values instead of a single regex keeps ``X=$(cmd -d)``
    recognised as safe and ``X=$Y cmd`` as not.
    """
    rest = re.sub(
        r"^\s*(?:(?:local|export|readonly|declare|typeset)\s+)?", "", line)
    while True:
        m = re.match(r"[A-Za-z_][A-Za-z0-9_]*(?:\[[^]]*\])?=", rest)
        if not m:
            return not rest.strip()
        rest = rest[m.end():]
        v = _ASSIGN_VALUE.match(rest)
        if not v:
            return not rest.strip()
        rest = rest[v.end():]


def _shell_line_findings(code, path, line, base):
    """Findings for one shell line, at offset ``base`` in the file."""
    out = []
    if not line.strip() or line.lstrip().startswith("#"):
        return out
    low = line.lower()
    # a case pattern and a [[ test do not word split; a pure assignment's
    # right side is not split either (X=$Y is safe, X=$Y cmd is not)
    if re.match(r"\s*(?:case\b|\[\[)", low):
        return out
    if _assignment_only(line):
        return out
    exp = _unquoted_expansions(line)

    # rm -rf on an unquoted expansion, or on the filesystem root: the classic
    # "variable was empty" data loss
    mrm = re.search(r"\brm\s+((?:-[A-Za-z-]+\s+)+)(.*)$", line)
    if mrm:
        flags, rest = mrm.group(1), mrm.group(2)
        recursive = bool(re.search(r"-{1,2}[A-Za-z]*r",
                                   flags) or "--recursive" in flags)
        force = bool(re.search(r"-{1,2}[A-Za-z]*f",
                               flags) or "--force" in flags)
        if recursive and force and (_unquoted_expansions(rest)
                                    or re.match(r"\s*/(?:\s|$|\*)", rest)):
            _devops_finding(
                out, "SEC002", "security", "high", path, code,
                base + mrm.start(), "rm -rf on an unquoted expansion or /",
                "quote the path, and refuse to delete when it is empty",
                confidence="high")

    # a download executed before anyone reads it
    if re.search(r"\b(?:curl|wget)\b[^\n|]*\|\s*(?:sudo\s+)?"
                 r"(?:ba|z|k|da)?sh\b", low) or re.search(
                     r"\b(?:curl|wget)\b[^\n|]*\|\s*"
                     r"(?:python[0-9.]*|node|perl|ruby)\b", low):
        _devops_finding(out, "SEC002", "security", "high", path, code, base,
                        "piping a download into an interpreter",
                        "download, verify and inspect before running",
                        confidence="high")
    if re.search(r"(?:^|[;&|]\s*|\bsudo\s+|\bxargs\s+)eval\s", low):
        _devops_finding(out, "SEC002", "security", "high", path, code, base,
                        "eval executes its argument as shell code",
                        "use an array or a case dispatch instead",
                        confidence="high")
    if re.search(r"stricthostkeychecking\s*=\s*(?:no|off|false)", low) or \
            re.search(r"userknownhostsfile\s*=\s*/dev/null", low):
        _devops_finding(out, "SEC022", "security", "high", path, code, base,
                        "SSH host key verification is disabled",
                        "seed known_hosts instead of trusting every host",
                        confidence="high")

    # a container started with the host's power: the same facts the
    # Dockerfile/YAML rules check, in the command people actually type
    mdr = re.search(r"\bdocker\s+(?:container\s+)?run\b[^\n]*", low)
    if mdr:
        cmd = mdr.group(0)
        at = base + mdr.start()
        if re.search(r"(?:^|\s)--privileged(?:[=\s]|$)", cmd):
            _devops_finding(
                out, "SEC025", "security", "high", path, code, at,
                "docker run --privileged: the container is host root",
                "drop --privileged and add only the capability needed",
                confidence="high")
        if re.search(r"(?:^|\s)--(?:net|network)[=\s]host\b", cmd):
            _devops_finding(
                out, "SEC026", "security", "high", path, code, at,
                "docker run shares the host network namespace",
                "publish only the ports needed", confidence="high")
        if re.search(r"(?:^|\s)--(?:pid|ipc)[=\s]host\b", cmd):
            _devops_finding(
                out, "SEC026", "security", "high", path, code, at,
                "docker run shares a host namespace (pid/ipc)",
                "run in the container's own namespace", confidence="high")
        if re.search(r"(?:-v|--volume|--mount)[=\s][^\s]*docker\.sock",
                     cmd):
            _devops_finding(
                out, "SEC026", "security", "high", path, code, at,
                "the Docker socket is mounted into the container",
                "this is host root: do not mount it", confidence="high")

    # iteration over command output re-splits names on whitespace
    if re.search(r"\bfor\s+\w+\s+in\s+(?:\$\(|`)", line):
        _devops_finding(out, "BUG011", "correctness", "medium", path, code,
                        base, "for loop over command output: names with "
                        "spaces split into several items",
                        "use a glob, or while IFS= read -r")

    # read without -r eats backslashes
    mr = re.search(r"(?:^|[;|&]\s*|\b(?:while|until)\s+)read\s+([^;|&\n]*)",
                   line)
    if mr and not re.search(r"(?:^|\s)-[A-Za-z]*r", mr.group(1)):
        _devops_finding(out, "BUG012", "correctness", "low", path, code,
                        base + mr.start(), "read without -r mangles "
                        "backslashes", "use read -r")

    # an unquoted operand in a [ ] test changes the test's arity
    mt = re.search(r"(?<!\[)\[\s+([^\]]*?)\s+\]", line)
    if mt:
        for at, tok in _unquoted_expansions(mt.group(1)):
            _devops_finding(out, "BUG010", "correctness", "medium", path,
                            code, base + mt.start(1) + at,
                            "unquoted %s in a [ ] test" % tok,
                            'quote it ("%s")' % tok)
    elif exp:
        for at, tok in exp:
            if tok in ("$@", "$*"):
                _devops_finding(out, "BUG009", "correctness", "medium",
                                path, code, base + at,
                                "unquoted %s: every argument is re-split"
                                % tok, 'use "%s"' % tok)
            else:
                _devops_finding(out, "BUG009", "correctness", "low", path,
                                code, base + at,
                                "unquoted %s is subject to word splitting "
                                "and globbing" % tok,
                                'quote it ("%s") unless splitting is '
                                "intended" % tok)
    return out


def _shell_findings(code, path):
    out = []
    for m in re.finditer(r"(?m)^.*$", code):
        out += _shell_line_findings(code, path, m.group(0), m.start())
    # a temp path made without a trap survives every error exit
    mt = re.search(r"\bmktemp\b", code)
    if mt and not re.search(r"\btrap\b", code):
        _devops_finding(out, "RES003", "resource", "medium", path, code,
                        mt.start(), "mktemp without a trap: the temp path "
                        "survives an error exit",
                        "trap 'rm -rf \"$tmp\"' EXIT after creating it")
    return out


def _dockerfile_findings(code, path):
    out = []
    has_user = False
    for m in re.finditer(r"(?m)^.*$", code):
        line, at = m.group(0), m.start()
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        w = re.match(r"([A-Za-z]+)\s*(.*)", s)
        instr, rest = (w.group(1).lower(), w.group(2)) if w else ("", "")
        low = rest.lower()
        if instr == "from":
            image = (rest.split() or [""])[0]
            if image and image.lower() != "scratch":
                name = image.rsplit("/", 1)[-1]
                if "@" not in image and (":" not in name
                                        or name.endswith(":latest")):
                    _devops_finding(
                        out, "OPS001", "maintainability", "low", path, code,
                        at, "base image %s is not pinned" % image,
                        "pin a version or a digest")
        elif instr == "add":
            if re.match(r"\S*(?:https?|ftp)://", rest):
                _devops_finding(
                    out, "SEC023", "security", "medium", path, code, at,
                    "ADD fetches a remote URL into the image",
                    "use COPY for local files; fetch and verify in RUN")
        elif instr == "run":
            if re.search(r"\b(?:curl|wget)\b[^\n|]*\|\s*(?:sudo\s+)?"
                         r"(?:ba|z)?sh\b", low):
                _devops_finding(
                    out, "SEC023", "security", "high", path, code, at,
                    "RUN pipes a download into a shell",
                    "download, verify and inspect before running",
                    confidence="high")
            if "apt-get install" in low and "rm -rf /var/lib/apt/lists" not in code:
                _devops_finding(
                    out, "OPS003", "maintainability", "low", path, code, at,
                    "apt lists are left in the layer",
                    "add `&& rm -rf /var/lib/apt/lists/*`")
            if "apt-get install" in low and "--no-install-recommends" not in low:
                _devops_finding(
                    out, "OPS003", "maintainability", "low", path, code, at,
                    "apt-get install pulls recommends",
                    "pass --no-install-recommends")
        elif instr in ("env", "arg"):
            mm = re.match(r"([A-Za-z_]\w*)[= ](.*)", rest)
            if mm and _CRED_NAME.search(mm.group(1)):
                value = mm.group(2).strip().strip("'\"")
                if value and not value.startswith("$"):
                    # even a placeholder teaches the habit; a real-looking
                    # value is the severe case
                    severe = not _placeholder_value(value)
                    _devops_finding(
                        out, "SEC024", "security",
                        "high" if severe else "medium", path, code, at,
                        "credential %s is baked into the image"
                        % mm.group(1),
                        "pass it at run time, never in ENV/ARG",
                        confidence="high")
        elif instr == "user":
            has_user = True
            if re.match(r"(?:root|0)(?:\s|:|$)", rest.strip().lower()):
                _devops_finding(
                    out, "OPS002", "security", "medium", path, code, at,
                    "USER root: the container keeps root",
                    "create an unprivileged user and switch to it")
    if not has_user:
        _devops_finding(out, "OPS002", "security", "low", path, code, 0,
                        "no USER instruction: the container runs as root",
                        "create an unprivileged user and switch to it")
    return out


def _placeholder_value(value):
    return bool(re.match(r"(?:x+|\*+|\.\.\.|changeme|example|placeholder|"
                         r"your[-_].*|hunter2|<.*>|\$\{?[A-Za-z_])$",
                         value.strip(), re.I))


def _yaml_findings(code, path):
    out = []
    offset = 0
    run_indent = None
    cap_indent = None
    hp_indent = None
    for raw in code.splitlines(True):
        at, offset = offset, offset + len(raw)
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip())
        # inside a `run: |` block every line is script text, not YAML
        if run_indent is not None:
            if indent > run_indent:
                if re.search(r"\$\{\{[^}]*\b(?:github\.event|github\.head_ref|"
                             r"github\.ref_name)\b", raw):
                    _devops_finding(
                        out, "SEC029", "security", "high", path, code, at,
                        "untrusted event data is interpolated into a run: "
                        "script", "pass it through env: and quote \"$VAR\"",
                        confidence="high")
                continue
            run_indent = None
        m = re.match(r"\s*([\w.-]+)\s*:\s*(.*)$", raw)
        item = re.match(r"\s*-\s*(.*)$", raw)
        if item:
            val = item.group(1).strip().strip("'\"")
            if cap_indent is not None and indent > cap_indent and \
                    re.match(r"(?:ALL|SYS_ADMIN|\*)$", val):
                _devops_finding(
                    out, "SEC028", "security", "high", path, code, at,
                    "container capability %s is added" % val,
                    "drop all capabilities and add only what is needed",
                    confidence="high")
            if re.match(r"/var/run/docker\.sock(?::|$)", val):
                _devops_finding(
                    out, "SEC026", "security", "high", path, code, at,
                    "the Docker socket is mounted into the container",
                    "this is host root: do not mount it", confidence="high")
            elif re.match(r"/(?::/|$)", val):
                _devops_finding(
                    out, "SEC026", "security", "high", path, code, at,
                    "the host root filesystem is mounted",
                    "mount the one directory the container needs",
                    confidence="high")
            # "- run: ..." is a mapping entry in a list, not a bare value
            m = re.match(r"([\w.-]+)\s*:\s*(.*)$", val)
            if not m:
                continue
            raw = " " * indent + m.group(0)
        if not m:
            continue
        key, value = m.group(1).lower(), m.group(2).strip()
        value = re.split(r"\s+#", value)[0].strip().strip("'\"")
        low = value.lower()
        if key == "run":
            if re.match(r"[|>]", value):
                run_indent = indent
            elif re.search(r"\$\{\{[^}]*\b(?:github\.event|github\.head_ref|"
                           r"github\.ref_name)\b", value):
                _devops_finding(
                    out, "SEC029", "security", "high", path, code, at,
                    "untrusted event data is interpolated into a run: "
                    "script", "pass it through env: and quote \"$VAR\"",
                    confidence="high")
        elif key in ("privileged",) and low == "true":
            _devops_finding(out, "SEC025", "security", "high", path, code,
                            at, "privileged container: host devices and all "
                            "capabilities", "drop privileged", "high")
        elif key in ("hostnetwork", "hostpid", "hostipc") and low == "true":
            _devops_finding(out, "SEC026", "security", "high", path, code,
                            at, "%s shares the host namespace" % key,
                            "run in the pod's own namespace", "high")
        elif key in ("pid", "ipc") and low == "host":
            _devops_finding(out, "SEC026", "security", "high", path, code,
                            at, "%s shares the host namespace" % key,
                            "run in the pod's own namespace", "high")
        elif key == "network_mode" and low == "host":
            _devops_finding(out, "SEC026", "security", "high", path, code,
                            at, "host networking is enabled",
                            "publish only the ports needed", "high")
        elif key == "allowprivilegeescalation" and low == "true":
            _devops_finding(out, "SEC027", "security", "medium", path, code,
                            at, "allowPrivilegeEscalation lets setuid "
                            "binaries gain privileges",
                            "set it to false", "high")
        elif key == "runasuser" and low == "0":
            _devops_finding(out, "SEC027", "security", "high", path, code,
                            at, "the container runs as root (runAsUser 0)",
                            "set a non-zero uid", "high")
        elif key == "runasnonroot" and low == "false":
            _devops_finding(out, "SEC027", "security", "medium", path, code,
                            at, "runAsNonRoot is disabled",
                            "set runAsNonRoot: true", "high")
        elif key == "image":
            if "${{" not in value and value:
                name = value.rsplit("/", 1)[-1]
                if "@" not in value and (":" not in name
                                         or name.endswith(":latest")):
                    _devops_finding(out, "OPS001", "maintainability", "low",
                                    path, code, at,
                                    "image %s is not pinned" % value,
                                    "pin a version or a digest")
        elif key == "permissions" and low in ("write-all",):
            _devops_finding(out, "SEC030", "security", "medium", path, code,
                            at, "the workflow grants write-all permissions",
                            "grant the one scope the job needs")
        elif key in ("add", "capabilities"):
            cap_indent = indent
            if re.search(r"\b(?:ALL|SYS_ADMIN|\*)\b", value):
                _devops_finding(
                    out, "SEC028", "security", "high", path, code, at,
                    "container capability %s is added" % value,
                    "drop all capabilities and add only what is needed",
                    confidence="high")
        elif key == "hostpath":
            hp_indent = indent
        elif key == "path" and hp_indent is not None and indent > hp_indent:
            if low in ("/", "/var/run/docker.sock") or \
                    low.startswith("/var/run/docker"):
                _devops_finding(
                    out, "SEC026", "security", "high", path, code, at,
                    "hostPath mounts %s" % value,
                    "mount the narrowest directory needed", "high")
        elif key == "mountpath" and "docker.sock" in low:
            _devops_finding(
                out, "SEC026", "security", "high", path, code, at,
                "the Docker socket is mounted into the container",
                "this is host root: do not mount it", "high")
        elif key == "uses" and re.search(r"@(?:main|master)$", value):
            _devops_finding(
                out, "SEC036", "security", "medium", path, code, at,
                "action %s tracks a moving branch" % value,
                "pin a released tag or a commit SHA", "high")
    if "!!python/object" in code or "!!python/name" in code:
        m = re.search(r"!!python/(?:object|name)", code)
        _devops_finding(out, "SEC031", "security", "high", path, code,
                        m.start(), "an unsafe YAML tag constructs arbitrary "
                        "objects", "use safe_load and plain data", "high")
    m = re.search(r"\b(?:seccomp|apparmor)\s*:\s*unconfined\b", code)
    if m:
        _devops_finding(
            out, "SEC028", "security", "high", path, code, m.start(),
            "%s is unconfined: the default profile is disabled"
            % m.group(0).split(":")[0].strip(),
            "keep the default profile and drop capabilities instead",
            "high")
    if "pull_request_target" in code and \
            re.search(r"github\.event\.pull_request\.head", code):
        m = re.search(r"pull_request_target", code)
        _devops_finding(
            out, "SEC032", "security", "high", path, code, m.start(),
            "pull_request_target checks out untrusted PR code with the "
            "base repo's secrets", "do not check out the head; use "
            "pull_request", "high")
    return out


def _terraform_findings(code, path):
    out = []
    lines = code.splitlines()
    starts = []
    pos = 0
    for line in lines:
        starts.append(pos)
        pos += len(line) + 1
    for i, line in enumerate(lines):
        m = re.search(r"\b(access_key|secret_key|password|token|api_key)\s*"
                      r"=\s*\"([^\"\n]+)\"", line, re.I)
        if m and not _placeholder_value(m.group(2)) and not \
                m.group(2).startswith("${"):
            _devops_finding(
                out, "SEC034", "security", "high", path, code,
                starts[i] + m.start(),
                "hardcoded %s in Terraform" % m.group(1),
                "use a variable from the environment or a secret manager",
                "high")
        m = re.search(r"\bacl\s*=\s*\"(public-read|public-read-write|"
                      r"authenticated-read)\"", line)
        if m:
            _devops_finding(
                out, "SEC033", "security", "high", path, code,
                starts[i] + m.start(),
                "storage ACL %s exposes objects" % m.group(1),
                "keep the bucket private and grant per-object", "high")
        m = re.search(r"\bpublicly_accessible\s*=\s*true", line)
        if m:
            _devops_finding(
                out, "SEC033", "security", "high", path, code,
                starts[i] + m.start(), "database is publicly accessible",
                "keep it in a private subnet", "high")
        m = re.search(r"\b(?:storage_)?encrypted\s*=\s*false", line)
        if m:
            _devops_finding(
                out, "SEC033", "security", "medium", path, code,
                starts[i] + m.start(), "storage encryption is disabled",
                "enable encryption at rest")
        m = re.search(r"cidr_blocks\s*=\s*\[\s*\"0\.0\.0\.0/0\"", line)
        if m:
            window = "\n".join(lines[max(0, i - 8):i + 9])
            ports = [int(p) for p in re.findall(r"from_port\s*=\s*(\d+)",
                                               window)]
            port = ports[-1] if ports else 0
            if port in _WORLD_PORTS:
                _devops_finding(
                    out, "SEC035", "security", "high", path, code,
                    starts[i] + m.start(),
                    "world-open ingress on port %d" % port,
                    "restrict cidr_blocks to the networks that need it",
                    "high")
            else:
                _devops_finding(
                    out, "SEC035", "security", "medium", path, code,
                    starts[i] + m.start(),
                    "ingress is open to 0.0.0.0/0",
                    "restrict cidr_blocks to the networks that need it")
    return out


def _makefile_findings(code, path):
    """Make recipes are shell: run the shell rules on tab-indented lines."""
    out = []
    for m in re.finditer(r"(?m)^\t.*$", code):
        out += _shell_line_findings(code, path, m.group(0)[1:], m.start() + 1)
    return out


def _sql_findings(code, path):
    out = []
    for m in re.finditer(r"(?i)\bidentified\s+by\s+'([^']*)'", code):
        if m.group(1):
            _devops_finding(
                out, "SEC024", "security",
                "medium" if _placeholder_value(m.group(1)) else "high",
                path, code, m.start(),
                "a database password is written in the SQL text",
                "create the user through a secret manager", "high")
    return out


def _devops_findings(code, path):
    """Rules for the file kinds a developer or operator edits by hand."""
    base = os.path.basename(path or "")
    ext = os.path.splitext(base)[1].lower()
    out = []
    if ext in _SHELL_EXT:
        out += _shell_findings(code, path)
    elif (base == "Dockerfile" or base.startswith("Dockerfile.")
          or base.endswith(".dockerfile")):
        out += _dockerfile_findings(code, path)
    elif ext in (".yaml", ".yml"):
        out += _yaml_findings(code, path)
    elif ext in (".tf", ".hcl"):
        out += _terraform_findings(code, path)
    elif base in ("Makefile", "makefile", "GNUmakefile") or ext == ".mk":
        out += _makefile_findings(code, path)
    if ext == ".sql":
        out += _sql_findings(code, path)
    return out

# ---------------------------------------------------------------------------
# dependency manifests: pinning, insecure indexes, install hooks
# ---------------------------------------------------------------------------

def _is_dependency_manifest(path):
    base = os.path.basename(path or "").lower()
    return ((base.startswith("requirements") or base.startswith("constraints"))
            and base.endswith((".txt", ".in"))) or base == "package.json"


def _line_of(code, needle, start=0):
    """1-based line of the first occurrence of needle, or 0."""
    idx = code.find(needle, max(0, start))
    if idx < 0:
        return 0
    return code.count("\n", 0, idx) + 1


def _requirement_findings(code, path):
    """One line, one requirement: the pinning and index rules."""
    out = []
    for i, raw in enumerate(code.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith(("--index-url", "-i ", "-i=")) and "http://" in low:
            out.append(_text_finding(
                "DEP003", "security", "high", path, i, 1,
                "package index is fetched over plain HTTP",
                "use an https index URL"))
        elif low.startswith("--trusted-host"):
            out.append(_text_finding(
                "DEP003", "security", "medium", path, i, 1,
                "TLS verification is disabled for a package host",
                "drop --trusted-host and fix the certificate instead",
                confidence="medium"))
        elif low.startswith("--extra-index-url"):
            out.append(_text_finding(
                "DEP005", "security", "medium", path, i, 1,
                "an extra index allows dependency confusion",
                "pin by hash, or remove the extra index"))
        elif "http://" in low:
            out.append(_text_finding(
                "DEP004", "security", "high", path, i, 1,
                "dependency is fetched over plain HTTP",
                "use https, or a pinned local wheel"))
        elif low.startswith(("--", "-r", "-c", "-e", "-f")):
            continue
        elif "==" not in line and "@" not in line:
            out.append(_text_finding(
                "DEP001", "dependency", "low", path, i, 1,
                "dependency '%s' is not pinned" % line.split()[0][:60],
                "pin it: package==version", confidence="medium"))
        elif re.search(r"==\s*[\w.\-]*\*", line):
            out.append(_text_finding(
                "DEP002", "dependency", "low", path, i, 1,
                "dependency uses a wildcard version pin",
                "pin an exact version", confidence="medium"))
    return out


def _npm_dependency_findings(code, path, name, spec):
    """One package.json dependency entry, checked like a requirement."""
    line = _line_of(code, '"%s"' % name) or 1
    if spec in ("", "*", "latest") or spec.startswith(">="):
        return [_text_finding(
            "DEP002", "dependency", "medium", path, line, 1,
            "dependency '%s' floats (%s)" % (name, spec or "empty"),
            "pin a version or a lockfile range", confidence="medium")]
    if spec.startswith(("http://", "git+http://")):
        return [_text_finding(
            "DEP004", "security", "high", path, line, 1,
            "dependency '%s' is fetched over plain HTTP" % name,
            "use https, or a pinned registry version")]
    if spec.startswith(("file:", "link:")):
        return [_text_finding(
            "DEP006", "dependency", "low", path, line, 1,
            "dependency '%s' points at a local path" % name,
            "publish it, or make the path explicit for CI",
            confidence="medium")]
    return []


def _npm_script_findings(code, path, scripts):
    """Install hooks that pipe a download straight into a shell."""
    out = []
    for name, cmd in scripts.items():
        if not isinstance(cmd, str):
            continue
        if re.search(r"\b(?:curl|wget)\b[^|]*\|\s*(?:ba|z)?sh\b", cmd):
            line = _line_of(code, '"%s"' % name) or 1
            out.append(_text_finding(
                "DEP007", "security", "high", path, line, 1,
                "install script '%s' pipes a download into a shell" % name,
                "fetch, verify a checksum, then run"))
    return out


def _package_json_findings(code, path):
    """The same rules for package.json, plus install-hook scripts."""
    try:
        data = json.loads(code)
    except (ValueError, TypeError):
        return []
    if not isinstance(data, dict):
        return []
    out = []
    for section in ("dependencies", "devDependencies", "optionalDependencies",
                    "peerDependencies"):
        deps = data.get(section)
        if not isinstance(deps, dict):
            continue
        for name, spec in deps.items():
            if not isinstance(spec, str):
                continue
            out += _npm_dependency_findings(code, path, name, spec)
    scripts = data.get("scripts")
    if isinstance(scripts, dict):
        out += _npm_script_findings(code, path, scripts)
    return out


def _dependency_findings(code, path):
    if not _is_dependency_manifest(path):
        return []
    if os.path.basename(path or "").lower() == "package.json":
        return _package_json_findings(code, path)
    return _requirement_findings(code, path)


# ---------------------------------------------------------------------------
# diffs
# ---------------------------------------------------------------------------

_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def _unquote_diff_path(path):
    """Git C-quotes a path with spaces, tabs or non-ASCII bytes."""
    if len(path) >= 2 and path[0] == path[-1] == '"':
        try:
            return ast.literal_eval(path)
        except (ValueError, SyntaxError):
            return path[1:-1]
    return path


def _strip_diff_prefix(path):
    """Drop git's source/destination prefix (a/, b/, or a configured c//w/)."""
    m = re.match(r"^[A-Za-z]/(.+)$", path)
    return m.group(1) if m else path


def _diff_path(raw):
    """The file path from a '---'/'+++' header line."""
    path = (raw or "").strip().split("\t")[0]
    return _strip_diff_prefix(_unquote_diff_path(path))


def parse_diff(text):
    """{path: {added: [(start, end)], new: bool, deleted: bool,
    hunks: [{header, new_start, lines}]}}.

    Ranges are the exact added lines, not the hunk's whole new-file span:
    a finding on an unchanged context line inside a hunk is pre-existing
    and must not be reported as part of the change.

    Each hunk keeps its new-side lines as ``(kind, text, new_line)`` where
    kind is '+', ' ' or '-' and new_line is the 1-based line in the new
    file (None for a removed line). That is what lets a fragment be
    reviewed with its surrounding context instead of as isolated lines.
    """
    out = {}
    cur = None
    hunk = None
    old_null = False
    new_line = 0
    for line in (text or "").splitlines():
        if line.startswith("--- "):
            old_null = line[4:].strip() == "/dev/null"
        elif line.startswith("+++ "):
            path = _diff_path(line[4:])
            hunk = None
            if path == "/dev/null":
                if cur is not None:
                    cur["deleted"] = True
                cur = None
                continue
            cur = out.setdefault(
                path, {"added": [], "new": old_null, "deleted": False,
                       "hunks": []})
        elif line.startswith("@@") and cur is not None:
            m = _HUNK.match(line)
            if m:
                new_line = int(m.group(1))
                hunk = {"header": line.strip(), "new_start": new_line,
                        "lines": []}
                cur["hunks"].append(hunk)
        elif cur is not None and hunk is not None:
            if line.startswith("+"):
                ranges = cur["added"]
                if ranges and ranges[-1][1] == new_line - 1:
                    ranges[-1] = (ranges[-1][0], new_line)
                else:
                    ranges.append((new_line, new_line))
                hunk["lines"].append(("+", line[1:], new_line))
                new_line += 1
            elif line.startswith(" "):
                hunk["lines"].append((" ", line[1:], new_line))
                new_line += 1
            elif line.startswith("-"):
                hunk["lines"].append(("-", line[1:], None))
    return out


def _added_lines(text, path):
    """[(target_line, text)] for the added lines of one file in a diff."""
    out = []
    cur = None
    new_line = 0
    for line in (text or "").splitlines():
        if line.startswith("+++ "):
            p = line[4:].strip().split("\t")[0]
            cur = _strip_diff_prefix(p)
            continue
        if line.startswith("@@") and cur == path:
            m = _HUNK.match(line)
            if m:
                new_line = int(m.group(1))
            continue
        if cur != path:
            continue
        if line.startswith("+"):
            out.append((new_line, line[1:]))
            new_line += 1
        elif line.startswith(" "):
            new_line += 1
        elif line.startswith("-"):
            continue
    return out


def _hunk_snippet(hunk):
    """(text, {fragment line: new-file line}, added new-file lines).

    The fragment is the hunk's new side - context and added lines - so an
    added line inside an existing block keeps the indentation that makes it
    parse. Removed lines are left out: they are not in the new file.
    """
    lines, mapping, added = [], {}, set()
    for kind, text, target in hunk.get("lines") or []:
        if kind == "-":
            continue
        lines.append(text)
        mapping[len(lines)] = target
        if kind == "+" and target is not None:
            added.add(target)
    return "\n".join(lines), mapping, added


def _hunk_for(info, line):
    """The hunk header whose new-side span contains a finding line."""
    for h in info.get("hunks") or []:
        nums = [n for _, _, n in h.get("lines") or [] if n is not None]
        if nums and min(nums) <= line <= max(nums):
            return h.get("header") or ""
    return ""


def _review_fragments(path, info, security_only):
    """Review a file that is not on disk, one hunk at a time.

    The fragment is analyzed in partial mode, so a name imported above the
    hunk is not reported as undefined, and only findings whose line is an
    added line of that hunk are kept. A fragment's own syntax error is not
    the patch's: half a function is not a syntax error in the file.
    """
    out = []
    for hunk in info.get("hunks") or []:
        snippet, mapping, added = _hunk_snippet(hunk)
        if not snippet.strip() or not added:
            continue
        for f in analyze_source(snippet, path=path,
                                security_only=security_only, partial=True):
            line = mapping.get(f.get("line") or 0)
            if line is None or line not in added:
                continue
            if f.get("code") == "BUG001":
                continue
            f = dict(f)
            f["line"] = line
            f["hunk"] = hunk.get("header") or ""
            # The taint message names the source line in fragment
            # coordinates; report the new-file line instead.
            msg = f.get("message") or ""
            m = re.search(r"\(line (\d+)\)", msg)
            if m:
                src = mapping.get(int(m.group(1)))
                if src is not None:
                    f["message"] = (msg[:m.start()] + "(line %d)" % src
                                    + msg[m.end():])
            out.append(f)
    return out


def review_diff_report(diff_text, root="", security_only=False, limit=None,
                       budget=None):
    """Review a unified diff within a file cap and an optional time budget.

    Returns ``{"findings", "files", "scanned", "skipped", "elapsed"}`` so a
    bounded call can say how much of a large diff it actually reviewed.
    """
    parsed = parse_diff(diff_text)
    todo = [(p, i) for p, i in parsed.items() if not i["deleted"]]
    started = time.monotonic()
    findings, scanned = [], 0
    for path, info in todo:
        if limit is not None and scanned >= limit:
            break
        if budget is not None and time.monotonic() - started > budget:
            break
        scanned += 1
        full = os.path.join(root, path) if root else path
        if os.path.isfile(full):
            got = analyze_file(full, security_only=security_only)
            scoped = got if info["new"] else [
                f for f in got if _in_ranges(f["line"], info["added"])]
            for f in scoped:
                f["hunk"] = _hunk_for(info, f.get("line") or 0)
            findings += scoped
            continue
        findings += _review_fragments(path, info, security_only)
    return {"findings": rank(_dedupe(findings)), "files": len(todo),
            "scanned": scanned, "skipped": len(todo) - scanned,
            "elapsed": round(time.monotonic() - started, 3)}


def review_diff_text(diff_text, root="", security_only=False, limit=None,
                     budget=None):
    """Review a unified diff, reporting only findings on added lines."""
    return review_diff_report(diff_text, root=root,
                              security_only=security_only,
                              limit=limit, budget=budget)["findings"]


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def _looks_like_python(code):
    try:
        ast.parse(code)
        return True
    except (SyntaxError, ValueError):
        return False


def analyze_source(code, path="", security_only=False, partial=False):
    """Every finding for one source text. ``path`` names it and picks the
    language (python rules only for a .py path, or for a snippet that parses
    as python). ``partial`` marks a fragment: rules that need whole-file
    scope are skipped rather than guessed from the fragment."""
    code = code or ""
    ext = os.path.splitext(path or "")[1].lower()
    findings = []
    if ext == ".py" or (not ext and _looks_like_python(code)):
        findings += _PyReview(code, path, partial=partial).review()
    findings += _dependency_findings(code, path)
    findings += _secret_findings(code, path)
    findings += _other_language_findings(code, path)
    findings += _devops_findings(code, path)
    if security_only:
        findings = [f for f in findings if f["category"] == "security"]
    lines = code.splitlines()
    findings = [f for f in findings
                if not _line_suppressed(lines, f.get("line"))]
    return rank(_dedupe(findings))


_SUPPRESS = re.compile(r"#\s*(?:noqa|nosec)\b", re.I)


def _line_suppressed(lines, line):
    """A line marked `# noqa` or `# nosec` is an explicit, local decision:
    honour it instead of reporting a finding the author already reviewed."""
    if not isinstance(line, int) or not 1 <= line <= len(lines):
        return False
    return bool(_SUPPRESS.search(lines[line - 1]))


def analyze_file(path, security_only=False):
    """Every finding for one file on disk; [] when it cannot be read."""
    try:
        if os.path.getsize(path) > MAX_FILE_BYTES:
            return []
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            code = fh.read(MAX_FILE_BYTES)
    except OSError:
        return []
    return analyze_source(code, path=path, security_only=security_only)


def analyze_tree_report(paths, security_only=False, limit=MAX_FILES,
                        budget=None):
    """Analyze many files within a file cap and an optional time budget.

    Returns ``{"findings", "scanned", "skipped", "elapsed"}``: a bounded tool
    call must say how much of the tree it actually read instead of silently
    dropping the rest."""
    todo = list(paths)[:limit]
    started = time.monotonic()
    findings, scanned = [], 0
    for path in todo:
        if budget is not None and time.monotonic() - started > budget:
            break
        findings += analyze_file(path, security_only=security_only)
        scanned += 1
    return {"findings": rank(_dedupe(findings)), "scanned": scanned,
            "skipped": len(todo) - scanned,
            "elapsed": round(time.monotonic() - started, 3)}


def analyze_tree(paths, security_only=False, limit=MAX_FILES, budget=None):
    """Findings for many files, capped; each finding keeps its full path."""
    return analyze_tree_report(paths, security_only=security_only,
                               limit=limit, budget=budget)["findings"]


def summarize(findings):
    """The counts a review response reports: by engine, severity, category."""
    return {"by_engine": _counts(findings, "engine"),
            "by_severity": _counts(findings, "severity"),
            "by_category": _counts(findings, "category"),
            "by_confidence": _counts(findings, "confidence")}


# ---------------------------------------------------------------------------
# review output: inline comments for a PR host, and the summary body
# ---------------------------------------------------------------------------

def _comment_body(finding):
    """One markdown comment: severity and rule, the message, the fix."""
    sev = (finding.get("severity") or "info").upper()
    rule = finding.get("code") or finding.get("rule") or "finding"
    parts = ["**%s · %s** %s" % (sev, rule, finding.get("message") or "")]
    if finding.get("suggestion"):
        parts.append("Suggested fix: %s" % finding["suggestion"])
    meta = [x for x in (finding.get("engine"),
                        ("confidence " + finding["confidence"])
                        if finding.get("confidence") else "") if x]
    if meta:
        parts.append("<sub>%s</sub>" % " · ".join(meta))
    return "\n\n".join(parts)


def inline_comments(findings, fmt="github"):
    """Findings as inline PR comments anchored to their added line.

    github: [{path, line, side: RIGHT, body}] - ready for the review
            comments API (the commit id belongs to the review request).
    gitlab: [{body, position: {position_type: text, new_path, new_line}}] -
            the caller adds base_sha/head_sha/start_sha for a discussion.

    A finding without a file or a line cannot be anchored and is skipped;
    the summary carries it instead.
    """
    if fmt not in ("github", "gitlab"):
        raise ValueError("unsupported review format: %r" % (fmt,))
    out = []
    for f in findings or []:
        path = (f.get("path") or f.get("file") or "").replace("\\", "/")
        line = f.get("line") or 0
        if not path or not line:
            continue
        body = _comment_body(f)
        if fmt == "gitlab":
            out.append({"body": body,
                        "position": {"position_type": "text",
                                     "new_path": path, "new_line": line}})
        else:
            out.append({"path": path, "line": line, "side": "RIGHT",
                        "body": body})
    return out


def review_markdown(findings, limit=25, title=None):
    """A PR-summary body: findings worst-first with their location."""
    rows = list(findings or [])[:limit]
    head = title or "Code review: %d finding%s" % (
        len(findings or []), "" if len(findings or []) == 1 else "s")
    lines = [head, ""]
    for f in rows:
        lines.append("- **%s** `%s` %s (%s:%s)" % (
            (f.get("severity") or "info"), f.get("code") or "finding",
            f.get("message") or "", f.get("path") or f.get("file") or "?",
            f.get("line") or "?"))
        if f.get("suggestion"):
            lines.append("  - fix: %s" % f["suggestion"])
    if len(findings or []) > len(rows):
        lines.append("")
        lines.append("_%d more not shown._" % (len(findings) - len(rows)))
    return "\n".join(lines)
