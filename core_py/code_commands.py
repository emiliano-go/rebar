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


def outline_command(text):
    """Parse an outline/explain command, or None.

    Returns kind ('outline' or 'explain'), the target as written, whether
    the target looks like a file, the path to hand an executor, and the
    snippet payload for an explain.
    """
    m = OUTLINE_RE.search(text or "")
    if m is None:
        return None
    target = m.group(1)
    fileish = ("." in target or "/" in target)
    kind = ("explain" if (not fileish
                          and (text or "").lstrip().lower()
                          .startswith("explain"))
            else "outline")
    return {"kind": kind, "target": target, "fileish": fileish,
            "path": target if fileish else None,
            "payload": code_payload(target) if kind == "explain" else None}


def review_command(text):
    """Parse a review/lint command, or None.

    `fileish` is true for a path-shaped target or a whole-tree phrase
    ('review the app'); `payload` is the snippet when the target carries
    code rather than a path; `security` selects security review mode.
    """
    m = REVIEW_RE.search(text or "")
    if m is None:
        return None
    target = _REVIEW_QUALIFIER_RE.sub("", m.group(1)).strip() or m.group(1)
    whole = target.strip().lower() in REVIEW_WHOLE
    fileish = ("." in target or "/" in target or whole)
    payload = None if fileish else code_payload(target)
    if not fileish and not re.search(
            r"(?m)(?:^\s*(?:import|from|def|class|function|const|let|var|"
            r"#include|SELECT|return|if|for|while)\b|[{}();=<>])",
            payload or ""):
        return None
    return {"target": target, "fileish": fileish,
            "path": target if ("." in target or "/" in target) else None,
            "payload": payload,
            "security": bool(SECURITY_RE.search(text or ""))}


def generate_command(text):
    """Parse a 'generate <name> from <template>' command, or None."""
    m = GEN_RE.search(text or "")
    if m is None:
        return None
    return {"new_name": m.group(1), "template": m.group(2)}


def scaffold_command(text):
    """Parse a 'scaffold <name> from <templates>' command, or None."""
    m = SCAF_RE.search(text or "")
    if m is None:
        return None
    return {"name": m.group(1), "templates": m.group(2)}
