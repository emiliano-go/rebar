"""Shared card model, copy gate and retrieval helpers for organ.explain.

A card is a list of sections, each holding rows whose text is a slice of the
evidence recorded alongside it. ``Card.finalize`` is the copy gate: a row that
is not a substring of the evidence (whitespace-normalised) is dropped, so no
sentence reaches the reader without a source that contains it.

The retrieval helpers here are deliberately plain: ripgrep when it is
installed and a python walk otherwise, git for the last commit, and the
product's own ``web_fetch`` module for the web (see ``_web_fetch`` for why an
already-imported copy wins).
"""
from __future__ import annotations

from core_py import attest
from core_py.voice_lines import say
from core_py.loud import fell_back as _fell_back

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field


# ------------------------------------------------------------------ constants

#: Files larger than this are not read into an explanation: a card quotes a
#: few lines, and a 100 MB file is a request to summarise, not to explain.
MAX_READ = 400 * 1024

#: Extensions the code recipe recognises when a path is named in the prompt.
CODE_EXT = frozenset("""
py pyi rs js jsx ts tsx go json jsonl md rst txt toml yaml yml sh bash zsh c h
cc cpp cxx hpp java kt rb php pl lua sql ini cfg
""".split())

#: Programs whose ``--help`` is safe to run: read-only by contract, and only
#: ever invoked with a help flag, never with the user's arguments.
HELP_SAFE = frozenset("""
git tar python python3 pip pip3 rg grep find ls cat sed awk jq curl wget ssh
man cargo rustc node npm npx docker ffmpeg make cmake pytest go java javac
kubectl systemctl journalctl sqlite3 psql redis-cli
""".split())

_VS = re.compile(r"\s+(?:vs\.?|versus)\s+", re.I)

_ERR_CUES = re.compile(
    r"traceback \(most recent call last\)|segmentation fault|panicked at|"
    r"^\s*#\d+\s+0x[0-9a-f]+\s+in\b|\b[A-Z]\w*(?:Error|Exception)\b:|"
    r":\d+(?::\d+)?:\s+(?:fatal )?error:", re.I | re.M)

_SYMBOL_STOP = frozenset("""
this that these those it its the a an error code file crash thing here what
how why where when who which function method class explain describe tell show
""".split())


# ------------------------------------------------------------------ data model

@dataclass(frozen=True)
class Source:
    """Where one quote came from: a page, a file line, a command's output."""

    label: str
    url: str = ""
    path: str = ""
    line: int | None = None
    kind: str = "web"          # web | file | command | git

    def ref(self, number=None):
        """The inline citation: a numbered web marker or a locator."""
        if self.kind == "web":
            if number is not None:
                return "[%d]" % number
            return "[%s](%s)" % (self.label, self.url) if self.url else self.label
        loc = self.path or self.label
        if self.line:
            loc = "%s:%d" % (loc, self.line)
        return "`%s`" % loc

    def listing(self, number=None):
        """The entry in the card's source list."""
        if self.kind == "web":
            return "[%s](%s)" % (self.label, self.url) if self.url else self.label
        loc = self.path or self.label
        if self.line:
            loc = "%s:%d" % (loc, self.line)
        if self.kind == "command":
            return "`%s` (%s)" % (loc, say(None, "explain.command_output"))
        if self.kind == "git":
            return "`%s` (%s)" % (loc, say(None, "explain.git"))
        return "`%s`" % loc


@dataclass
class Row:
    """One quoted line: the text is always a slice of the evidence."""

    text: str
    source: Source | None = None
    block: bool = False
    lang: str = ""


@dataclass
class Section:
    title: str
    rows: list = field(default_factory=list)
    prose: str = ""


@dataclass
class Card:
    """A rendered explanation, plus the evidence every quote came from."""

    title: str
    kind: str
    sections: list = field(default_factory=list)
    sources: list = field(default_factory=list)
    evidence: list = field(default_factory=list)
    abstained: bool = False
    reason: str = ""
    trace: dict = field(default_factory=dict)

    # -- building
    def add(self, title, rows=None, prose=""):
        section = Section(title, list(rows or []), prose)
        if section.rows or section.prose:
            self.sections.append(section)
        return section

    def remember(self, *texts):
        """Record evidence a later quote may be a slice of."""
        for text in texts:
            if text:
                self.evidence.append(str(text))

    def source(self, src):
        for i, seen in enumerate(self.sources, 1):
            if (seen.kind, seen.label, seen.url, seen.path, seen.line) == (
                    src.kind, src.label, src.url, src.path, src.line):
                return i
        self.sources.append(src)
        return len(self.sources)

    def cite(self, src):
        """Inline citation for a source, registering web sources by number."""
        if src.kind == "web":
            return src.ref(self.source(src))
        return src.ref()

    # -- gate
    def _supported(self, text):
        hay = _norm("\n".join(self.evidence))
        return bool(text) and _norm(text) in hay

    def finalize(self):
        """Drop every row that is not a slice of the recorded evidence."""
        dropped = []
        kept = []
        for section in self.sections:
            rows = []
            for row in section.rows:
                if self._supported(row.text):
                    rows.append(row)
                    attest.read("document", [row.text, *row.text.splitlines(), row.lang])    # a slice of what was read
                    if row.source:
                        attest.read("document", [row.source.label, row.source.url, row.source.path,
                                                 str(row.source.line or "")])
                else:
                    dropped.append(row.text[:80])
            section.rows = rows
            if section.rows or section.prose:
                kept.append(section)
        self.sections = kept
        if dropped:
            self.trace["dropped"] = dropped[:10]
        if not any(s.rows for s in self.sections) and not self.prose:
            self.abstained = True
            self.reason = self.reason or say(None, "explain.no_verbatim_evidence_survived_the_copy_gate")
        return self

    @property
    def prose(self):
        return "\n".join(s.prose for s in self.sections if s.prose)

    # -- output
    def render(self):
        out = ["## %s" % self.title, ""]
        if self.abstained:
            out.append(say(None, "explain.no_evidence_found_for_this_request_so"))
            if self.reason:
                out.append("")
                out.append("_%s_" % self.reason)
            if self.trace.get("tried"):
                out.append("")
                out.append(say(None, "explain.what_was_tried", what="; ".join(self.trace["tried"])))
            return "\n".join(out).rstrip() + "\n"
        for section in self.sections:
            out.append("**%s**" % section.title)
            out.append("")
            if section.prose:
                out.append(section.prose)
                out.append("")
            for row in section.rows:
                if row.block:
                    out.append("```%s" % row.lang)
                    out.append(row.text.rstrip("\n"))
                    out.append("```")
                    if row.source:
                        out.append("_%s_" % self.cite(row.source))
                else:
                    cite = (" " + self.cite(row.source)) if row.source else ""
                    out.append("- %s%s" % (row.text, cite))
            out.append("")
        if self.sources:
            out.append("**%s**" % say(None, "explain.sources"))
            out.append("")
            for i, src in enumerate(self.sources, 1):
                out.append("%d. %s" % (i, src.listing(i)))
            out.append("")
        return "\n".join(out).rstrip() + "\n"

    def plain(self):
        """The card as one line of prose, for a caller that wants a value."""
        bits = []
        for section in self.sections:
            bits.append(section.title + ":")
            bits.extend(row.text for row in section.rows)
        return " ".join(bits).strip()


# ------------------------------------------------------------------ text helpers

def _norm(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _sentences(text):
    """Split into finished sentences; a fragment stays one sentence."""
    parts = re.split(r"(?<=[.!?])\s+", _norm(text))
    return [p.strip() for p in parts if p.strip()]


def _read_text(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read(MAX_READ)
    except OSError:
        return ""


def _lines(text):
    return str(text or "").splitlines()


def _block(lines, start, end):
    """Lines[start:end] (0-based, end exclusive) joined verbatim."""
    return "\n".join(lines[start:end])


def _display(path, root):
    """A path as the reader knows it: relative to the workspace when inside."""
    if not path:
        return ""
    try:
        if root:
            rel = os.path.relpath(path, root)
            if not rel.startswith(".."):
                return rel
        return os.path.basename(path)
    except ValueError:
        return path


def _resolve_path(token, root):
    """An existing file for a path-like token, or None."""
    token = token.strip("`'\"()[],:;")
    if not token:
        return None
    candidates = []
    if os.path.isabs(token):
        candidates.append(token)
    else:
        if root:
            candidates.append(os.path.join(root, token))
        candidates.append(os.path.join(os.getcwd(), token))
        candidates.append(token)
    for cand in candidates:
        cand = os.path.abspath(os.path.expanduser(cand))
        if not os.path.isfile(cand):
            continue
        # a relative token may not escape the tree it was resolved against:
        # a diff header's retry.py is not a request to open one from $HOME
        if root and not os.path.isabs(token):
            try:
                if os.path.commonpath([cand, os.path.abspath(root)]) != \
                        os.path.abspath(root):
                    continue
            except ValueError:
                continue
        return cand
    # the prompt often names only the basename: find it in the workspace
    base = os.path.basename(token)
    if root and os.path.abspath(root) != os.sep and base and "." in base:
        for dirpath, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d not in (".git", "__pycache__",
                                                   "node_modules", "target")]
            if base in files:
                return os.path.abspath(os.path.join(dirpath, base))
    return None


_PATH_TOKEN = re.compile(
    r"[`'\"]?((?:~|\.{1,2})?/[\w./-]+|[\w./-]+)\.([A-Za-z0-9]+)[`'\"]?")


def _file_token(text, root):
    """(token, resolved path) for the first code-file path in the prompt."""
    for match in _PATH_TOKEN.finditer(str(text or "")):
        ext = match.group(2).lower()
        if ext not in CODE_EXT:
            continue
        token = match.group(0).strip("`'\"")
        path = _resolve_path(token, root)
        if path:
            return token, path
    return "", None


_EXT_LANG = {"py": "python", "pyi": "python", "rs": "rust", "js": "javascript",
             "ts": "typescript", "go": "go", "c": "c", "h": "c", "cpp": "cpp",
             "java": "java", "rb": "ruby", "sh": "bash", "json": "json",
             "md": "markdown", "txt": ""}


def _lang(path):
    return _EXT_LANG.get(os.path.splitext(path)[1].lstrip(".").lower(), "")


# ------------------------------------------------------------------ integrations

def _sibling(name):
    """Import a module beside this one, packaged or flat."""
    try:
        if __package__:
            return __import__("%s.%s" % (__package__, name), fromlist=[name])
        return __import__(name)
    except Exception:
        _fell_back()
        return None


def _web_fetch():
    """The product's web layer, when this process has it on its path.

    An already-imported module wins: the product (and a replayed benchmark)
    patches the module it loaded, and importing the same file under a second
    name would hand this recipe an unpatched copy that goes to the network.
    """
    for name in ("web_fetch", "tool_system.web_fetch"):
        module = sys.modules.get(name)
        if module is not None:
            return module
    try:
        import web_fetch  # flat layout (tool_system/ on sys.path)
        return web_fetch
    except Exception:
        _fell_back()
        pass
    try:
        from tool_system import web_fetch  # package layout
        return web_fetch
    except Exception:
        _fell_back()
        return None


def _web_rows(query, limit=3):
    """Retrieve web evidence as verbatim rows: (rows, reason).

    ``web_fetch.condense`` is the product's own ranking/refusal path, so a
    replayed fixture and the live proxy behave the same. When it refuses,
    the rows it refused are still evidence for a targeted explanation (an
    error signature is not a definition), so the raw ranked rows are used,
    never a rewritten sentence.
    """
    wf = _web_fetch()
    if wf is None:
        return [], "web layer unavailable"
    condense = getattr(wf, "condense", None)
    if condense is not None:
        try:
            status, _value, _prov, hits = condense(query)
        except Exception as exc:  # network/proxy failure is a reason, not a crash
            _fell_back()
            return [], "web unreachable: %s" % (str(exc) or type(exc).__name__)
        if status == "answer" and hits:
            return [{"title": h.get("title") or "",
                     "snippet": h.get("snippet") or "",
                     "url": h.get("url") or ""} for h in hits], ""
    fetch, rows_of = getattr(wf, "_fetch", None), getattr(wf, "_rows", None)
    if fetch is None or rows_of is None:
        return [], "web layer has no raw search rows"
    try:
        data = fetch(query)
    except Exception as exc:
        _fell_back()
        return [], "web unreachable: %s" % (str(exc) or type(exc).__name__)
    rows = []
    for row in rows_of(data):
        if row.get("snippet") and row.get("url"):
            rows.append({"title": row.get("title") or "",
                         "snippet": row.get("snippet") or "",
                         "url": row.get("url") or ""})
    return rows[:limit], ("" if rows else "no web results")


def _plan_check(query, lead, span_text):
    """Run answer_plan's policy on the card's lead sentence, when it exists."""
    plan_mod = _sibling("answer_plan")
    if plan_mod is None or not lead:
        return None
    try:
        plan = plan_mod.compose(query, lead, span_text=span_text)
    except Exception:
        _fell_back()
        return None
    return {"status": plan.status, "checks": list(plan.checks),
            "value": plan.value}


def _choose_span(source, pool, score):
    """Pick one candidate window with spanselect, or the pool's first.

    The selector guarantees a returned span is a slice of the source; the
    score is the caller's (this module has no model). Without spanselect
    the first candidate is used, so the recipe still returns a verbatim
    window rather than nothing.
    """
    if not pool:
        return None
    sel = _sibling("spanselect")
    if sel is None:
        return pool[0]
    try:
        slot = sel.declare(1, max(1, len(source)), kind="any")
        choice = sel.choose(source, slot, own=score, spans=pool)
        return choice.span or pool[0]
    except Exception:
        _fell_back()
        return pool[0]



def _walk_files(root, limit=400):
    """Files under a workspace, skipping vendored and build trees."""
    skip = {".git", "__pycache__", "node_modules", "target", ".venv", "venv",
            "dist", "build", ".mypy_cache", ".pytest_cache"}
    count = 0
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in skip]
        for name in sorted(files):
            yield os.path.join(dirpath, name)
            count += 1
            if count >= limit:
                return


def _rg(pattern, root, fixed=True, word=True, limit=40):
    """[(path, line, text)] from ripgrep, or [] when it is absent."""
    rg = shutil.which("rg")
    if not rg or not root or not os.path.isdir(root):
        return []
    argv = [rg, "-n", "--no-heading", "--color", "never", "-m", str(limit)]
    if fixed:
        argv.append("-F")
    if word:
        argv.append("-w")
    argv.extend([pattern, root])
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return []
    rows = []
    for line in out.stdout.splitlines():
        bits = line.split(":", 2)
        if len(bits) == 3 and bits[1].isdigit():
            rows.append((bits[0], int(bits[1]), bits[2]))
    return rows


def _py_grep(pattern, root, limit=40):
    """The ripgrep fallback: a regex over text files, same row shape."""
    try:
        rx = re.compile(pattern)
    except re.error:
        return []
    rows = []
    for path in _walk_files(root):
        if os.path.splitext(path)[1].lstrip(".").lower() not in CODE_EXT:
            continue
        for i, line in enumerate(_lines(_read_text(path)), 1):
            if rx.search(line):
                rows.append((path, i, line))
                if len(rows) >= limit:
                    return rows
    return rows


def search(pattern, root, fixed=False, word=False, limit=40):
    """Grep rows for a pattern: python for a small tree, ripgrep for a big one.

    One rg process costs more than reading a handful of files, and the rows
    are the same either way; a large repository is where rg pays.
    """
    small = sum(1 for _ in _walk_files(root, limit=200)) < 200
    rows = [] if small else _rg(pattern, root, fixed=fixed, word=word,
                               limit=limit)
    if not rows:
        rows = _py_grep(pattern, root, limit=limit)
    return rows


def _callers(symbol, root, exclude=None, limit=5):
    """Top callers of a symbol, as (path, line, text) rows."""
    pattern = r"\b%s\b" % re.escape(symbol)
    rows = search(pattern, root, fixed=True, word=True)
    out = []
    for path, line, text in rows:
        if exclude and os.path.abspath(path) == os.path.abspath(exclude[0]) \
                and line in exclude[1]:
            continue
        if not text.strip():
            continue
        out.append((path, line, text.rstrip()))
        if len(out) >= limit:
            break
    return out


def _git_summary(path, root):
    """One-line last commit for a file, or "" outside a repository."""
    where = root if root and os.path.isdir(root) else os.path.dirname(path)
    probe = os.path.abspath(where)
    while True:
        if os.path.exists(os.path.join(probe, ".git")):
            break
        parent = os.path.dirname(probe)
        if parent == probe:
            return ""          # no repository above: skip both subprocesses
        probe = parent
    try:
        inside = subprocess.run(["git", "-C", where, "rev-parse",
                                 "--is-inside-work-tree"],
                                capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return ""
    if inside.returncode != 0 or inside.stdout.strip() != "true":
        return ""
    rel = os.path.relpath(path, where)
    try:
        out = subprocess.run(["git", "-C", where, "log", "-1",
                              "--format=%h %s (%ad)", "--date=short",
                              "--", rel],
                             capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip() if out.returncode == 0 else ""

