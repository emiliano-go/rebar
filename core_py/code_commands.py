"""The code-mode command grammar - one source for every caller.

Code mode executes in the external rebar-code MCP server, so recognising a
code command must never depend on rebar's local compatibility copy of the
handlers (`tool_system/rebar_code.py`). The grammar lives here, in the
system layer: the gates, the fallback and the compatibility copy itself all
read these patterns, and deleting any one of them cannot silence detection.

Commands, all switched off together by `REBAR_CODE=0`:

  outline <target>            module map of a file (docstring, imports,
                              classes, functions with spans)
  explain <target>            the same map, or an inline snippet explained
  review <target>             review a file, a tree or a snippet
  lint <target>               the same review verb
  scaffold <name> from <tpl>   a whole app copied from a template tree
  generate <name> from <tpl>   one file copied from a template
"""
import os
import re

from core_py import code_ground as cg

# -- outline / explain -----------------------------------------------------
OUTLINE_RE = re.compile(
    r"\b(?:outline|explain)\s+(?:the\s+)?(?:code\s+(?:at|in)\s+)?"
    r"(?:file\s+)?(?:at\s+)?(.+?)\s*$", re.I | re.S)

# -- review / lint ---------------------------------------------------------
REVIEW_RE = re.compile(
    r"\b(?:review|lint)\s+(?:the\s+)?(?:code\s+(?:at|in)\s+)?"
    r"(?:file\s+)?(?:at\s+)?(.+?)\s*$", re.I | re.S)
REVIEW_WHOLE = ("my code", "the code", "code", "the app", "app",
                "this app", "the tree", "tree", "the scaffold",
                "scaffold")
SECURITY_RE = re.compile(r"\b(?:secur\w*|vulnerab\w*|unsafe|\bcve\b)", re.I)
# "review a.py for security" names a mode, not part of the target.
_REVIEW_QUALIFIER_RE = re.compile(
    r"\s+for\s+(?:a\s+)?(?:security|vulnerabilit(?:y|ies)|vulns?|"
    r"unsafe(?:\s+code)?|cves?)\s*$", re.I)

# -- generate / scaffold ---------------------------------------------------
GEN_RE = re.compile(
    r"\bgenerate\s+([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9]+)?)\s+"
    r"from\s+([A-Za-z_][A-Za-z0-9_./-]*)", re.I)
SCAF_RE = re.compile(
    r"\bscaffold\s+([A-Za-z_][A-Za-z0-9_-]*)\s+from\s+"
    r"([A-Za-z_][A-Za-z0-9_./-]*"
    r"(?:\s*(?:,|and)\s*[A-Za-z_][A-Za-z0-9_./-]*)*)", re.I)

# "explain this python code: <snippet>" -> the snippet itself, so the
# external code_explain tool receives code rather than the whole phrase.
CODE_PAYLOAD_RE = re.compile(
    r"^(?:this\s+|the\s+)?(?:[a-z+#]+\s+)?(?:code|snippet)\s*:\s*(.+)$",
    re.I | re.S)


def code_mode_enabled():
    """False when REBAR_CODE=0 switches the whole code lane off."""
    return os.environ.get("REBAR_CODE", "1") != "0"


def code_payload(target):
    """The snippet inside 'this code: <snippet>', else the target itself."""
    m = CODE_PAYLOAD_RE.match((target or "").strip())
    return (m.group(1).strip() if m else (target or "").strip())


def _repair_target(target, vocab):
    """Repair every path-shaped token in a target against the repo vocab."""
    if not vocab or not target or CODE_PAYLOAD_RE.match(target.strip()):
        # a target that is really a snippet is the user's code: never repair
        # identifiers inside it, even when they look like paths.
        return target
    return " ".join(
        cg.repair_word(w, vocab)
        if cg.PATHLIKE.fullmatch(w.strip(".,;:'\"()[]{}")) else w
        for w in target.split())


def _strict_kind(text):
    """The command kind the strict grammar reads in text, or None.

    Same priority as the gates and the fallback: the first complete command
    wins, so a sentence that names two commands keeps today's meaning.
    """
    if GEN_RE.search(text or ""):
        return "generate"
    if SCAF_RE.search(text or ""):
        return "scaffold"
    m = OUTLINE_RE.search(text or "")
    if m is not None:
        target = m.group(1)
        fileish = ("." in target or "/" in target)
        return ("explain" if (not fileish
                              and (text or "").lstrip().lower()
                              .startswith("explain"))
                else "outline")
    if REVIEW_RE.search(text or ""):
        return "review"
    return None


def _canonical_code(text, vocab=None, repair_names=False):
    """(kind, command) after typo repair, or (None, None).

    Three attempts, cheapest and most faithful first:

    1. the strict grammar on the sentence as written;
    2. the same grammar on the sentence with command typos repaired
       (``frrom`` -> ``from``, glued keywords split, path/name resolved
       against ``vocab``) - the payload after ``code:`` is never touched;
    3. the user's own words naming the command (``check`` = review,
       ``bootstrap`` = scaffold): re-render the canonical command from the
       values they wrote, then require the strict grammar to accept it.

    A sentence that names no code command, or whose code-shaped words carry
    no target, still returns (None, None): tolerance never invents a command.
    """
    kind = _strict_kind(text)
    if kind:
        return kind, text
    fixed = cg.normalise_command(text, vocab=vocab,
                                 repair_names=repair_names)
    if fixed != text:
        kind = _strict_kind(fixed)
        if kind:
            return kind, fixed
    kind = cg.source_kind(text)
    if kind:
        rendered = cg.ground_proposal("", text, kind=kind, vocab=vocab)
        got = _strict_kind(rendered)
        # outline and explain are one tool for a file target: the strict
        # parser calls "explain <file>" an outline, and that is the same
        # command the user asked for.
        if got == kind or (kind in ("outline", "explain")
                           and got in ("outline", "explain")):
            return kind, rendered
    return None, None


def outline_command(text, vocab=None, fuzzy=True):
    """Parse an outline/explain command, or None.

    Returns kind ('outline' or 'explain'), the target as written, whether
    the target looks like a file, the path to hand an executor, and the
    snippet payload for an explain.
    """
    used = text or ""
    m = OUTLINE_RE.search(used)
    if m is None and fuzzy:
        kind, cmd = _canonical_code(text, vocab)
        if kind in ("outline", "explain") and cmd:
            used = cmd
            m = OUTLINE_RE.search(used)
    if m is None:
        return None
    target = m.group(1)
    fileish = ("." in target or "/" in target)
    target = _repair_target(target, vocab)
    fileish = fileish or ("." in target or "/" in target)
    kind = ("explain" if (not fileish
                          and used.lstrip().lower()
                          .startswith("explain"))
            else "outline")
    command = ("%s %s" % (kind, target) if fileish
               else used.strip())
    return {"kind": kind, "target": target, "fileish": fileish,
            "path": target if fileish else None,
            "payload": code_payload(target) if kind == "explain" else None,
            "command": command}


def review_command(text, vocab=None, fuzzy=True):
    """Parse a review/lint command, or None.

    `fileish` is true for a path-shaped target or a whole-tree phrase
    ('review the app'); `payload` is the snippet when the target carries
    code rather than a path; `security` selects security review mode.
    """
    used = text or ""
    m = REVIEW_RE.search(used)
    if m is None and fuzzy:
        kind, cmd = _canonical_code(text, vocab)
        if kind == "review" and cmd:
            used = cmd
            m = REVIEW_RE.search(used)
    if m is None:
        return None
    target = _REVIEW_QUALIFIER_RE.sub("", m.group(1)).strip() or m.group(1)
    target = _repair_target(target, vocab)
    whole = target.strip().lower() in REVIEW_WHOLE
    fileish = ("." in target or "/" in target or whole)
    payload = None if fileish else code_payload(target)
    if not fileish and not re.search(
            r"(?m)(?:^\s*(?:import|from|def|class|function|const|let|var|"
            r"#include|SELECT|return|if|for|while)\b|[{}();=<>])",
            payload or ""):
        return None
    security = bool(SECURITY_RE.search(text or ""))
    path = target if ("." in target or "/" in target) else None
    command = ("review %s" % path if path else used.strip())
    if security and "for secur" not in command.lower():
        command += " for security"
    return {"target": target, "fileish": fileish,
            "path": path,
            "payload": payload,
            "security": security, "command": command}


def generate_command(text, vocab=None, fuzzy=True):
    """Parse a 'generate <name> from <template>' command, or None."""
    used = text or ""
    m = GEN_RE.search(used)
    if m is None and fuzzy:
        kind, cmd = _canonical_code(text, vocab, repair_names=True)
        if kind == "generate" and cmd:
            used = cmd
            m = GEN_RE.search(used)
    if m is None:
        return None
    name = cg.repair(m.group(1), vocab)
    template = cg.repair(m.group(2), vocab)
    command = "generate %s from %s" % (name, template)
    command += cg.rename_tail(used, vocab)
    if re.search(r"\b(?:everywhere|including strings)\b", used, re.I):
        command += " everywhere"
    return {"new_name": name, "template": template, "command": command}


def scaffold_command(text, vocab=None, fuzzy=True):
    """Parse a 'scaffold <name> from <templates>' command, or None."""
    used = text or ""
    m = SCAF_RE.search(used)
    if m is None and fuzzy:
        kind, cmd = _canonical_code(text, vocab, repair_names=True)
        if kind == "scaffold" and cmd:
            used = cmd
            m = SCAF_RE.search(used)
    if m is None:
        return None
    name = cg.repair(m.group(1), vocab)
    named = cg.source_slots(used, vocab)["templates"]
    if not named:
        named = [t for t in re.split(r"\s*(?:,|and)\s*", m.group(2)) if t]
    templates = ", ".join(cg.repair(t, vocab) for t in named)
    command = "scaffold %s from %s" % (name, templates)
    command += cg.rename_tail(used, vocab)
    return {"name": name, "templates": templates, "command": command}
