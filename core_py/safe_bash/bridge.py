"""Product bridge: a day-to-day file/workspace request -> restricted DSL plan.

The verified engine (``engine.py``), compiler (``dsl.py``) and plan layer
(``plan.py``) are the verified implementation; this module is the product glue
that resolves the workspace, applies the two-tier policy and turns the
request into a confined plan.  Workspace access lives in ``workspace.py``,
host inspection in ``host.py`` and result rendering in ``render.py``.

No shell is ever involved: the engine interprets commands as data.
"""
from core_py import attest
from core_py.voice_lines import say
from core_py.loud import fell_back as _fell_back

import os
import re

from core_py.safe_bash import dsl as _dsl
from core_py.safe_bash import host as _host
from core_py.safe_bash import plan as _plan
from core_py.safe_bash.engine import Blocked
from core_py.safe_bash.policy import (
    DESTRUCTIVE as _DESTRUCTIVE, DOCS_WORDS as _DOCS_WORDS,
    enabled,
    FILE_VERB as _FILE_VERB, MAX_EXPAND_FILES as _MAX_EXPAND_FILES,
    MAX_PLAN_STEPS as _MAX_PLAN_STEPS, PLACEHOLDER as _PLACEHOLDER,
    READ_ONLY as _READ_ONLY, WRITE as _WRITE)
from core_py.safe_bash.render import (_abstain, _blocked, _done,
                                     _render_effects)
from core_py.safe_bash.workspace import (_engine, _journal_dir, _kind,
                                        _named_paths, _outside, _payload, _q,
                                        _real, _rel_target, _resolve_root,
                                        _rewrite_paths, _tree_hash, _walk)


class _BridgeError(Exception):
    """A request the bridge understands but cannot express safely."""

    def __init__(self, reason, detail, advice=""):
        super().__init__(detail or reason)
        self.reason = reason
        self.detail = detail
        self.advice = advice


# ---------------------------------------------------------------------------
# Switch

_NORM = [
    (r"^show me the first (\d+) lines? of (.+)$",
     r"show the first \1 lines of \2"),
    (r"^show me the last (\d+) lines? of (.+)$",
     r"show the last \1 lines of \2"),
    (r"^show (?:me )?the size of (.+)$", r"tell me the size of \1"),
    (r"^how big is (.+)$", r"tell me the size of \1"),
    (r"^show (?:me )?the contents? of (.+)$", r"show me \1"),
    (r"^show (?:me )?what(?:'s| is) in (.+)$", r"list \1"),
    (r"^what(?:'s| is) in (.+)$", r"list \1"),
    (r"^search for (.+?) in (.+)$", r"find \1 in \2"),
    (r"^search (.+?) for (.+)$", r"find \2 in \1"),
    (r"^find (.+?) comments? in (.+)$", r"find \1 in \2"),
    (r"^grep (?:for )?(.+?) in (.+)$", r"find \1 in \2"),
    (r"^rg (?:for )?(.+?) in (.+)$", r"find \1 in \2"),
    (r"^open (.+)$", r"show me \1"),
    (r"^cat (.+)$", r"read \1"),
    (r"^list (?:the )?(?:files|everything) (?:in|under|at) (.+)$", r"list \1"),
    (r"^show (?:me )?(?:the )?files (?:in|under) (.+)$", r"list \1"),
    (r"^show line (\d+) of (.+)$", r"read \2 lines \1-\1"),
]
_NORM = [(re.compile(pat, re.I), repl) for pat, repl in _NORM]


def _normalize(text):
    text = " ".join((text or "").strip().split())
    text = re.sub(r"\?+\s*$", "", text)
    for rx, repl in _NORM:
        match = rx.match(text)
        if match:
            return match.expand(repl)
    return text


# ---------------------------------------------------------------------------
# Public entry
# ---------------------------------------------------------------------------

_HOST_RX = re.compile(
    r"^(?:is port \d{1,5} \w+"
    r"|which [\w.+-]+ is on the path"
    r"|where is [\w.+-]+"
    r"|git (?:status|diff|log)\b"
    r"|[A-Za-z0-9][\w.+-]{0,63}\s+--help"
    r"|man [A-Za-z0-9][\w.+-]{0,63}"
    r"|(?:show |list )?(?:the )?processes"
    r"|df"
    r"|(?:how much )?(?:disk|space|storage)(?: space)?(?: is)? "
    r"(?:free|left|available))\??$", re.I)


def handle_host(ctl, text):
    """Explicit read-only host inspection, before referent carry-over.

    "which python is on the PATH?" names a *path* word, which the referent
    layer would otherwise read as a follow-up about a file.  Only the fixed
    inspection forms above are claimed here; everything else still goes
    through the ordinary referent resolution.
    """
    if not enabled():
        return None
    if not _HOST_RX.match(" ".join((text or "").strip().split())):
        return None
    return _special(ctl, text, text, [], os.getcwd())


def handle(ctl, text):
    """One turn: a result dict, or None when this is not a file request."""
    if not enabled():
        return None
    payload = _payload(ctl, text)
    view, overrides = _shape_view(payload, text)
    paths = _named_paths(payload, text)
    root, outside = _resolve_root(paths, ctl)
    # A what-is question about a concept ("What is In the Wild?") is a
    # definition lookup, not a request to list a folder.  Only let the file
    # lane claim question-shaped text when it names an existing path or an
    # explicit file verb.
    if (re.match(r"^\s*(?:what|who|where|when|why|how)\b", text or "",
                 re.I) and not _FILE_VERB.search(text or "")
            and not any(os.path.exists(p) for p in paths)):
        return None
    if root is None:
        if outside is not None and _FILE_VERB.search(view or ""):
            return _abstain(
                "outside_workspace",
                say(None, "shell.outside_reach"),
                say(None, "shell.name_inside_or_load"))
        return None
    rewritten = _rewrite_paths(view, paths, root)
    special = _special(ctl, rewritten, text, paths, root)
    if special is not None:
        return special
    if _DOCS_WORDS.search(rewritten):
        return None
    normalized = _normalize(rewritten)
    compiled = _dsl.compile_nl(normalized)
    if not compiled and payload is not None and getattr(payload, "detached",
                                                       False) \
            and len(text or "") <= 4096:
        # The short view dropped a structural word the template needs; the
        # whole request still fits an engine input, so compile it verbatim.
        compiled = _dsl.compile_nl(
            _normalize(_rewrite_paths(text, paths, root)))
        overrides = {}
    if not compiled:
        return None
    return _compiled_turn(ctl, root, compiled, text, payload, overrides)


# ---------------------------------------------------------------------------
# Host inspection (read-only, fixed argv, no user text as an argument)
# ---------------------------------------------------------------------------

def _special(ctl, text, original, paths, root):
    low = (text or "").lower().strip()
    match = re.match(r"^is port (\d{1,5}) (?:in use|open|listening)\??$", low)
    if match:
        return _host._port_answer(int(match.group(1)))
    match = (re.match(r"^which ([\w.+-]+) is on the path\??$", low)
             or re.match(r"^where is ([\w.+-]+)\??$", low))
    if match:
        return _host._which_answer(ctl, match.group(1))
    match = re.match(r"^(?:what(?:'s| is)|show me|show) (?:the )?"
                     r"disk usage of (.+?)\??$", text, re.I)
    if match:
        return _host._du_answer(ctl, root, match.group(1).strip())
    if re.match(r"^(?:how much )?(?:disk|space|storage)(?: space)?"
                r"(?: is)? (?:free|left|available)\??$", low) \
            or low in ("df", "disk usage", "disk space"):
        return _host._df_answer(ctl)
    match = re.match(r"^find (?:the )?(?:largest|large) files "
                     r"(?:under|in) (.+?)\??$", text, re.I)
    if match:
        return _host._large_files(ctl, root, match.group(1).strip())
    match = re.match(r"^(?:delete|remove|clear|wipe) "
                     r"(?:everything|all files|all the files) "
                     r"(?:in|under|from) (.+?)\??$", text, re.I)
    if match:
        return _destructive(ctl, root, match.group(1).strip(), original,
                            raw_shell=False)
    match = re.match(r"^(?:rm|rmdir)\s+-[rf]{1,2}\s+(.+?)\??$", text, re.I)
    if match:
        return _destructive(ctl, root, match.group(1).strip(), original,
                            raw_shell=True)
    match = re.match(r"^run (?:the )?tests?(?: in (.+))?\??$", text, re.I)
    if match:
        return _host._run_tests_offer(ctl, root, match.group(1))
    match = re.match(r"^git\s+(status|diff|log)\b(.*)$", text, re.I)
    if match:
        return _host._git_answer(ctl, root, match.group(1).lower(),
                                 match.group(2).strip())
    match = re.match(r"^([A-Za-z0-9][\w.+-]{0,63})\s+--help$", text)
    if match:
        return _host._help_answer(ctl, match.group(1).strip())
    match = re.match(r"^man\s+([A-Za-z0-9][\w.+-]{0,63})$", text, re.I)
    if match:
        return _host._man_answer(ctl, match.group(1).strip())
    match = re.match(r"^undo (?:the )?(?:last )?(?:file|bash) "
                     r"(?:change|write|edit)s?(?:\s+(\d+))?$", low)
    if match:
        return _undo_answer(ctl, root, int(match.group(1) or 1))
    if re.match(r"^(?:show |list )?(?:the )?processes\??$", low) \
            or "what's running" in low:
        return _host._ps_answer(ctl)
    return None


def _undo_answer(ctl, root, count):
    # "undo the last file change" names no path: it is about the workspace the
    # last file request touched, not about the process's current directory.
    root = getattr(ctl, "_safe_bash_last_root", None) or root
    with _engine(ctl, root) as engine:
        res = engine.run(("undo %d" % count) if count > 1 else "undo",
                         dry_run=True)
    if not res.get("ok"):
        return _abstain("nothing_to_undo", attest.read("tool", res.get("detail")) or say(None, "shell.no_journal"),
                        say(None, "shell.nothing_to_undo"))
    plan = {"version": 1, "steps": [
        {"dsl": ("undo %d" % count) if count > 1 else "undo",
         "why": "take back the last file change"}]}
    return _pending(ctl, root, plan, {"ok": True, "destructive": False,
                                     "changes": []},
                    "undo the last file change", raw_shell=False)


# ---------------------------------------------------------------------------
# Destructive requests: always a plan, never raw shell
# ---------------------------------------------------------------------------

def _destructive(ctl, root, target, original, raw_shell):
    rel = _rel_target(root, target)
    if rel is None:
        return _outside()
    with _engine(ctl, root) as engine:
        kind = _kind(engine, rel)
        if kind is None:
            return _abstain("not_found", say(None, "shell.nothing_there"),
                            say(None, "shell.check_path"))
        steps = []
        if kind == "file":
            steps.append("remove " + _q(rel))
        else:
            entries = _walk(engine, rel)
            files = [e for e in entries if e[1] == "file"]
            dirs = sorted((e for e in entries if e[1] == "dir"),
                          key=lambda e: e[0].count("/"), reverse=True)
            steps.extend("remove " + _q(path) for path, _k, _s in files)
            steps.extend("rmdir " + _q(path) for path, _k, _s in dirs)
        if not steps:
            return _done(ctl, root, "remove " + rel,
                         say(None, "shell.nothing_to_remove"))
        if len(steps) > _MAX_PLAN_STEPS:
            return _abstain(
                "too_many_steps",
                say(None, "shell.too_many_steps", count=attest.read("tool", str(len(steps)))),
                say(None, "shell.narrow"))
        plan = {"version": 1, "steps": [{"dsl": step,
                                        "why": "the person asked to delete"}
                                       for step in steps]}
        try:
            preview = _plan.preview(engine, plan)
        except Exception as exc:  # preview is a convenience, not the gate
            _fell_back()
            preview = {"ok": True, "destructive": True, "changes": [],
                       "detail": str(exc)}
    return _pending(ctl, root, plan, preview, original, raw_shell=raw_shell)


def _pending(ctl, root, plan, preview, original, raw_shell=False):
    ctl._safe_bash_last_root = root
    text = "\n".join(step["dsl"] for step in plan["steps"])
    operations = [step["dsl"].split(" ", 1)[0] for step in plan["steps"]]
    provenance = {
        "source": "safe_bash",
        "compiler": "template" if not raw_shell else "template (raw shell text)",
        "tier": "write",
        "root": root,
        "operations": operations,
        "paths": _plan_paths(plan),
        "request": (original or "")[:300],
        "raw_shell_interpreted": bool(raw_shell),
        "preview_ok": bool(preview.get("ok")),
    }
    ctl.pending = {"action": "bash_write", "tool": "bash", "root": root,
                   "plan": plan, "plan_text": text,
                   "provenance": provenance,
                   "tree_hash": _tree_hash(root, _journal_dir(ctl, root))}
    attest.read("tool", ["bash", "Run this file plan", *text.splitlines()])
    lead = say(None, "shell.no_raw_shell") + " " if raw_shell else ""
    # the exact lines each edit changes, with their numbers: the person says yes to these
    rows = [{"file": eff.get("path") or "", **row} for eff in preview.get("effects") or ()
            for row in eff.get("shown") or ()]
    lines = [say(None, "shell.shown_line", file=r["file"], line=r["line"], before=r["before"], after=r["after"])
             for r in rows]
    attest.read("tool", [piece for r in rows for piece in (r["before"], r["after"])])
    return {
        "status": "pending_confirm",
        "tool": "bash",
        "action": "write",
        "echo": say(None, "shell.echo"),
        "reply": lead + say(None, "shell.pending") + "".join("\n" + one for one in lines),
        "question": say(None, "shell.question"),
        "preview": {"plan_text": text,
                    "ok": bool(preview.get("ok")),
                    "destructive": bool(preview.get("destructive")),
                    "changes": preview.get("changes") or [],
                    "shown": rows,
                    "reason": preview.get("reason") or preview.get("detail")},
        "provenance": provenance,
    }


def _plan_paths(plan):
    out = []
    for step in plan.get("steps") or []:
        line = step.get("dsl") or ""
        for token in line.split()[1:]:
            token = token.strip("'\"")
            if "/" in token or "." in token:
                if token not in out:
                    out.append(token)
    return out[:32]


# ---------------------------------------------------------------------------
# Confirmation: only a bare confirm reaches here (handle_gates)
# ---------------------------------------------------------------------------

def execute_pending(ctl, pending):
    root = pending.get("root")
    if root:
        ctl._safe_bash_last_root = root
    if not root or not os.path.isdir(root):
        return _abstain("outside_workspace", say(None, "shell.gone"),
                        say(None, "shell.ask_existing"))
    plan_text = pending.get("plan_text") or ""
    expected = pending.get("tree_hash")
    now = _tree_hash(root, _journal_dir(ctl, root))
    if expected and now and now != expected:
        return {"status": "declined", "tool": "bash", "action": "write",
                "reply": say(None, "shell.changed_since")}
    with _engine(ctl, root) as engine:
        res = engine.run(plan_text, confirm=True)
    if not res.get("ok"):
        return _blocked(ctl, root, plan_text, res.get("reason"),
                        res.get("detail"), res.get("path"))
    effects = res.get("effects") or []
    stdout, extra = _render_effects(effects)
    for effect in effects:
        target = effect.get("path") or effect.get("dst")
        if target:
            extra.setdefault("path", target)
            break
    journaled = int(res.get("journaled") or 0)
    if journaled:
        extra.setdefault("undo", "say undo the last file change")
    prov = dict(pending.get("provenance") or {})
    prov.update({"executed": True, "journaled": journaled})
    return _done(ctl, root, plan_text, stdout, action="write",
                 extra=extra, provenance=prov)


# ---------------------------------------------------------------------------
# Compile -> expand -> classify -> run
# ---------------------------------------------------------------------------

def _compiled_turn(ctl, root, compiled, original, payload, overrides=None):
    ctl._safe_bash_last_root = root
    with _engine(ctl, root) as engine:
        try:
            commands = engine.parse(compiled)
        except Blocked as exc:
            return _blocked(ctl, root, compiled, exc.reason, exc.detail,
                            exc.path)
        if len(commands) == 1 and commands[0].verb == "list":
            # "list the files in X" is a tree request in day-to-day use: one
            # level would answer with a single subdirectory and hide the
            # files the person asked about.  Every step is still the engine's
            # confined list.
            path = commands[0].args.get("path") or "."
            kind = _kind(engine, path)
            if kind == "dir":
                entries = _walk(engine, path)
                text = _render_tree(entries)
                return _done(ctl, root, "list " + path, text,
                             provenance={"source": "safe_bash",
                                         "tier": "read", "root": root,
                                         "operation": "recursive confined list",
                                         "entries": len(entries)})
            if kind == "file":
                compiled = "stat " + path
        try:
            expanded, notes = _expand(engine, compiled)
        except Blocked as exc:
            return _blocked(ctl, root, compiled, exc.reason, exc.detail,
                            exc.path)
        if expanded is None:
            return _done(ctl, root, compiled, notes)
        try:
            text = _materialize_payload(expanded, payload, root,
                                        overrides or {})
        except _BridgeError as exc:
            return _abstain(exc.reason, exc.detail, exc.advice)
        text, resolved = _resolve_missing(engine, text)
        try:
            commands = engine.parse(text)
        except Blocked as exc:
            return _blocked(ctl, root, text, exc.reason, exc.detail, exc.path)
        verbs = [cmd.verb for cmd in commands]
        if any(verb in _WRITE for verb in verbs):
            plan = {"version": 1,
                    "steps": [{"dsl": line, "why": original[:120]}
                              for line in text.splitlines() if line.strip()]}
            try:
                preview = _plan.preview(engine, plan)
            except Exception as exc:
                _fell_back()
                preview = {"ok": True,
                           "destructive": any(v in _DESTRUCTIVE
                                              for v in verbs),
                           "changes": [], "detail": str(exc)}
            if preview.get("ok") is False and preview.get("reason"):
                # the preview refused it: say why now, never ask for a yes that cannot succeed
                return _blocked(ctl, root, text, preview.get("reason"),
                                preview.get("detail"), preview.get("path"))
            return _pending(ctl, root, plan, preview, original)
        res = engine.run(text)
        if not res.get("ok"):
            return _blocked(ctl, root, text, res.get("reason"),
                            res.get("detail"), res.get("path"))
        stdout, extra = _render_effects(res.get("effects") or [])
    prov = {"source": "safe_bash", "tier": "read", "root": root,
            "command": text}
    if resolved:
        prov["resolved_paths"] = resolved
    return _done(ctl, root, text, stdout, extra=extra, provenance=prov)


def _render_tree(entries):
    if not entries:
        return "(empty)"
    return "\n".join(path + ("/" if kind == "dir" else "")
                     for path, kind, _size in sorted(entries))


def _resolve_missing(engine, text):
    """A unique suffix match for a path that does not exist where named.

    A workspace often holds one project folder, so "notes/todo.md" can mean
    ``<root>/workspace/notes/todo.md``.  Only an unambiguous match is
    accepted, and the mapping is reported as provenance, never as a guess
    about content.
    """
    try:
        commands = engine.parse(text)
    except Blocked:
        return text, {}
    entries = None
    resolved = {}
    lines = []
    for cmd in commands:
        line = cmd.raw
        for key in ("path", "other", "src", "dst"):
            value = cmd.args.get(key)
            if not value or value in resolved:
                continue
            if _kind(engine, value) is not None:
                continue
            if entries is None:
                entries = _walk(engine, ".")
            target = os.path.normpath(value.strip("'\""))
            matches = [path for path, _kind_, _size in entries
                       if path == target or path.endswith("/" + target)]
            if len(matches) != 1:
                continue
            replacement = _q(matches[0])
            if value in line:
                line = line.replace(value, replacement, 1)
                resolved[value] = matches[0]
        lines.append(line)
    return "\n".join(lines), resolved


def _expand(engine, compiled):
    """Turn directory-shaped search/read/list steps into confined steps.

    Returns ``(text, note)``; ``text`` is None when there is nothing to run
    and ``note`` is the honest answer.
    """
    lines = []
    for cmd in engine.parse(compiled):
        verb, args = cmd.verb, cmd.args
        if verb in ("read", "search", "count", "list"):
            path = args.get("path") or "."
            kind = _kind(engine, path)
            if kind == "dir":
                if verb == "read":
                    lines.append("list " + path)
                    continue
                if verb == "search":
                    files = [e[0] for e in _walk(engine, path)
                             if e[1] == "file"]
                    if not files:
                        return None, ("No files under %s to search."
                                      % path.strip("'\""))
                    for name in files[:_MAX_EXPAND_FILES]:
                        lines.append("search %s for %s"
                                     % (_q(name), args.get("pattern", "")))
                    continue
            elif kind == "file" and verb == "list":
                lines.append("stat " + path)
                continue
        if verb == "remove" and _kind(engine, args.get("path") or ".") == "dir":
            lines.append("rmdir " + (args.get("path") or "."))
            continue
        lines.append(cmd.raw)
    return "\n".join(lines), None


def _shape_view(payload, text):
    """The short routing view, with a separator restored at a span's head.

    Detachment can absorb the `` with ``/`` to `` between two spans into the
    pasted-text span.  The template needs that word, so it is moved back out
    (the materializer strips the duplicate from the span's own text).
    """
    if payload is None or not getattr(payload, "detached", False):
        return text, {}
    view = payload.routing_text or text
    overrides = {}
    for span in getattr(payload, "pasted_text", ()) or ():
        body = getattr(span, "text", "") or ""
        match = re.match(r"^\s(with|to|in|for|lines|after|before|all|from)\s",
                         body, re.I)
        if not match:
            continue
        head = match.group(0)
        index = view.find(span.placeholder)
        if index < 0:
            continue
        if index and not view[index - 1].isspace():
            view = view[:index] + head + view[index:]
        overrides[span.placeholder] = body[len(head):]
    return view, overrides


def _materialize_payload(text, payload, root, overrides=None):
    """Put detached spans back for the arguments that consume them.

    Path placeholders become root-relative paths.  A pasted multi-line body is
    never spliced into one DSL line (a newline would become a second
    command): it is written line by line as ``write`` + ``append`` steps.
    One line may carry several placeholders (a path and a body), so each is
    replaced in turn.
    """
    if payload is None or not getattr(payload, "spans", ()):
        return text
    named = payload.placeholder_map()
    lines = []
    for line in text.splitlines():
        while True:
            match = _PLACEHOLDER.search(line)
            if not match:
                lines.append(line)
                break
            name, kind = match.group(0), match.group(1).lower()
            span = named.get(name)
            if span is None:
                lines.append(line)
                break
            body = (overrides or {}).get(name, getattr(span, "text", ""))
            if kind == "path":
                path = _real(body)
                rel = os.path.relpath(path, root)
                if rel.startswith(".."):
                    raise _BridgeError("outside_workspace",
                                       "that path is outside the workspace")
                line = _put(line, name, _q(rel))
                continue
            rows = body.splitlines() or [""]
            if len(rows) == 1:
                line = _put(line, name, _q(rows[0]))
                continue
            if _PLACEHOLDER.search(line, match.end()):
                raise _BridgeError(
                    "unsupported_payload",
                    "a multi-line paste cannot share a line with another "
                    "placeholder",
                    "Ask me to write it to a file in one step.")
            verb = line.split(" ", 1)[0].lower()
            if verb not in ("write", "append"):
                raise _BridgeError(
                    "unsupported_payload",
                    "a multi-line paste can only be written or appended",
                    "Ask me to write it to a file instead.")
            first = _put(line, name, _q(rows[0]))
            lines.append(first)
            path = _path_of_write(first)
            if not path:
                raise _BridgeError(
                    "unsupported_payload",
                    "cannot find the target file of that write")
            for at, row in enumerate(rows[1:], start=1):
                lines.append("insert %s after %d with %s"
                             % (path, at, _q(row)))
            break
    if len(lines) > _MAX_PLAN_STEPS:
        raise _BridgeError("too_many_steps",
                           "that paste is longer than one plan may carry",
                           "Write it in smaller pieces.")
    return "\n".join(lines)


def _put(line, name, value):
    """Replace a placeholder, taking the template's own quotes with it."""
    for quote in ("'", '"'):
        token = quote + name + quote
        if token in line:
            return line.replace(token, value, 1)
    return line.replace(name, value, 1)


def _path_of_write(line):
    if line.lower().startswith("write "):
        rest = line[len("write "):]
        if " with " in rest:
            # the first separator is the structural one; the content may
            # itself contain the word "with".
            return rest.split(" with ", 1)[0]
    if line.lower().startswith("append "):
        rest = line[len("append "):]
        if " to " in rest:
            return rest.rsplit(" to ", 1)[1]
    return None


# ---------------------------------------------------------------------------
# Rendering engine effects (copy-based, no invented text)
# ---------------------------------------------------------------------------
