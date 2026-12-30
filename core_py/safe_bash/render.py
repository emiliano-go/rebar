"""Result shapes and copy-based rendering of engine effects."""

import os
import tempfile

from core_py import attest
from core_py.safe_bash.policy import (FULL_OUTPUT_CAP as _FULL_OUTPUT_CAP,
                                     SUMMARY_AT as _SUMMARY_AT,
                                     WRITE as _WRITE)


def _preserve(ctl, text, command):
    """Keep an oversized raw output on disk; the referent keeps the head."""
    if not text or len(text) <= _FULL_OUTPUT_CAP:
        return None
    folder = os.path.join(getattr(ctl, "data", "") or tempfile.gettempdir(),
                          "safe_bash")
    try:
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "last_output.txt")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return path
    except OSError:
        return None


def _condense(text):
    """A condensed view of a long output: copied lines, never new numbers."""
    lines = text.splitlines()
    if len(lines) <= _SUMMARY_AT:
        return None
    head, tail = lines[:10], lines[-10:]
    return "\n".join(head + ["…"] + tail)


def _done(ctl, root, command, stdout, action="inspect", extra=None,
          provenance=None):
    text = stdout or ""
    condensed = _condense(text)
    attest.read("tool", [text, *text.splitlines()])      # what the command printed
    out = {
        "status": "done",
        "tool": "bash",
        "action": action,
        "command": command,
        "stdout": text,
        "stderr": "",
        "exit_code": 0,
        "reply": condensed or text or "done.",
        "provenance": provenance or {
            "source": "safe_bash", "root": root, "command": command,
            "tier": "read" if action == "inspect" else "write"},
    }
    if condensed:
        out["summary"] = condensed
    if extra:
        out.update(extra)
    saved = _preserve(ctl, text, command)
    if saved:
        out["output_path"] = saved
    return out


def _abstain(reason, detail="", advice="", action=None, ctl=None, command=None,
             stderr="", exit_code=None):
    out = {"status": "abstain", "reason": reason, "tool": "bash",
           "detail": detail or None, "advice": advice or None}
    if action:
        out["action"] = action
    if command:
        out["command"] = command
        out["stdout"] = ""
    if stderr:
        out["stderr"] = stderr
    if exit_code is not None:
        out["exit_code"] = exit_code
    return out


def _blocked(ctl, root, command, reason, detail, path=None):
    """A command the engine refused: a refusal with a recovery, not a crash."""
    advice = ("I can only touch files inside this workspace, and I never run "
              "raw shell.")
    if reason in ("not_found", "missing"):
        advice = "Check the path, or ask me to list the workspace first."
    elif reason in ("limit", "input_too_long", "too_many_ops"):
        advice = "Ask for a narrower range or fewer files."
    elif reason in ("syntax", "empty"):
        advice = "Try naming the file and the operation in one sentence."
    return _abstain("safe_bash_blocked", detail or reason, advice,
                    action="inspect", command=command, stderr=detail or reason,
                    exit_code=1)


# ---------------------------------------------------------------------------
# Paths and confinement
# ---------------------------------------------------------------------------

def _render_effects(effects):
    lines, extra = [], {}
    files, hits, counts = [], [], []
    for eff in effects:
        op = eff.get("op")
        if op in ("read", "head", "tail"):
            lines.extend(eff.get("rows") or [])
            if eff.get("truncated"):
                lines.append("…")
        elif op == "list":
            for row in eff.get("rows") or []:
                name = row.get("name") or ""
                lines.append(name + ("/" if row.get("kind") == "dir" else ""))
            if eff.get("truncated"):
                lines.append("…")
        elif op == "stat":
            lines.append("%s: %s, %d bytes"
                         % (eff.get("path"), eff.get("kind"),
                            int(eff.get("size") or 0)))
            files.append({"path": eff.get("path"), "kind": eff.get("kind"),
                          "size": int(eff.get("size") or 0)})
        elif op == "search":
            path = eff.get("path") or ""
            rows = eff.get("rows") or []
            if not rows:
                lines.append("%s: no matches for %r"
                             % (path, eff.get("pattern")))
            for row in rows:
                lines.append("%s:%d: %s" % (path, row.get("line"),
                                            row.get("text")))
                if not _has_known_ext(path):
                    hits.append({"path": path, "line": row.get("line"),
                                 "text": row.get("text")})
            if eff.get("truncated"):
                lines.append("…")
        elif op == "count":
            row = {"path": eff.get("path"), "lines": eff.get("lines")}
            if "matches" in eff:
                row["matches"] = eff.get("matches")
                lines.append("%s: %d lines, %d matching %r"
                             % (eff.get("path"), eff.get("lines"),
                                eff.get("matches"), eff.get("pattern")))
            else:
                lines.append("%s: %d lines"
                             % (eff.get("path"), eff.get("lines")))
            counts.append(row)
        elif op == "diff":
            lines.append("%s -> %s" % (eff.get("path"), eff.get("other")))
            for row in eff.get("rows") or []:
                if row.startswith(("+++", "---", "@@")):
                    continue
                lines.append(row)
        elif op in _WRITE:
            target = (eff.get("path") or eff.get("dst") or eff.get("src")
                      or "")
            detail = {"write": "wrote", "append": "appended to",
                      "edit": "edited", "replace": "replaced in",
                      "insert": "inserted into", "delete": "deleted lines from",
                      "copy": "copied to", "move": "moved to",
                      "remove": "removed", "rmdir": "removed directory",
                      "mkdir": "made directory", "mkdirs": "made directories",
                      "undo": "undid"}.get(op, op)
            lines.append("%s %s" % (detail, target))
        else:
            lines.append(str(op))
    if files:
        extra["files"] = files
    if hits:
        extra["hits"] = hits
    if counts:
        extra["result"] = {"counts": counts}
    return "\n".join(lines), extra


_KNOWN_EXT = frozenset((
    "py", "rs", "js", "jsx", "ts", "tsx", "go", "java", "kt", "c", "h", "cc",
    "cpp", "hpp", "rb", "php", "sh", "bash", "zsh", "sql", "md", "json",
    "jsonl", "toml", "yaml", "yml", "txt", "pdf", "patch", "diff", "csv"))


def _has_known_ext(path):
    tail = str(path or "").rsplit("/", 1)[-1]
    return "." in tail and tail.rsplit(".", 1)[-1].lower() in _KNOWN_EXT
