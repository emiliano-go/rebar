"""The explanation lane: organ.explain wired into the turn pipeline.

Two entry points, both returning a tool-shaped result or None:

* ``error_turn`` runs early, before referent offers can claim a pasted trace.
  Only a real trace is accepted (a traceback header, a crash frame, or a
  named file whose content is one), and only an ``error`` card is returned.
* ``rescue`` runs last, after routing and the decoder fallback have abstained.
  It accepts an abstention only, only for text that asks for an explanation
  (a file path, a command, a comparison, an explain/outline verb, a trace),
  and never for a question about the person's own records.

The card is the answer: it is rendered by ``organ.explain`` with every line
quoted from its evidence, and the sources ride along as structured fields so
a renderer (or the grounding check) can see the same provenance the text
cites. An abstained card is not an answer: the caller keeps its own refusal.
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

import os
import re

_ABS_PATH = re.compile(
    r"(?:/[\w.@+-]+)+\.(?:py|pyi|rs|txt|log|md|json|jsonl|toml|ya?ml|sh|bash|"
    r"js|jsx|ts|tsx|go|c|h|cc|cpp|hpp|java|kt|rb|php|lua|sql|ini|cfg)\b")

_ERR_STRICT = re.compile(
    r"traceback \(most recent call last\)|program received signal|"
    r"panicked at|^\s*#\d+\s+0x[0-9a-f]+\s+in\b", re.I | re.M)
_FRAME = re.compile(r'File "[^"]+", line \d+')
_EXC = re.compile(r"\b[A-Z]\w*(?:Error|Exception)\b\s*:|"
                  r"\b(?:Segmentation fault|SIGSEGV|SIGABRT|SIGBUS)\b")
_BACKTICK = re.compile(r"`[^`]+`")
_VS = re.compile(r"\bvs\.?\b|\bversus\b|difference between", re.I)
_EXPLAIN_START = re.compile(
    r"^\s*(?:explain|outline|compare|what does .+ do\b|"
    r"where (?:is|does) .+ (?:defined|live|come from))", re.I)

#: An abstention this lane may answer over: routing found nothing, a noun did
#: not resolve, a value did not parse, or the fallback gave up. A refusal with
#: a policy reason (access_denied, hostile, ...) is never overridden.
_RESCUE_REASONS = frozenset((
    "no_tool", "no_action", "no_subject", "no_value", "action_not_allowed",
    "ambiguous", "unsupported_field", "nonexistent"))


try:
    # imported once at engine startup, not on the first explanation turn:
    # the import cost belongs to loading the engine, not to one request.
    _EXPLAIN = __import__("organ_portal", fromlist=["resolve"]).resolve("organ", 'explain')
except Exception:  # a checkout without the organ keeps its old behaviour
    _fell_back()
    _EXPLAIN = None


def _organ():
    """organ.explain, or None when this checkout does not have it."""
    return _EXPLAIN


def _read(path, limit=20000):
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read(limit)
    except OSError:
        return ""


def workspace_root(text, archive_root=None):
    """The tree a local explanation searches: the named file's common parent.

    A prompt that names /work/code/demo.py is about /work/code, not the
    archive's data root; without any named path the archive root (or the
    process directory) is the best available answer.
    """
    dirs = []
    for match in _ABS_PATH.finditer(text or ""):
        parent = os.path.dirname(match.group(0))
        if os.path.isdir(parent):
            dirs.append(parent)
    if dirs:
        try:
            return os.path.commonpath(dirs)
        except ValueError:
            return dirs[0]
    return archive_root or os.getcwd()


def missing_named_path(text):
    """The first absolute file the request names that does not exist, or ""."""
    for match in _ABS_PATH.finditer(str(text or "")):
        if not os.path.exists(match.group(0)):
            return match.group(0)
    return ""


def _not_found_result(path):
    """An honest answer for a named file that is not there: nothing is quoted."""
    return {"status": "done", "tool": "explain", "action": "not_found",
            "value": "File not found: %s. I can't read it, so check the path "
                     "and try again." % path,
            "note": "no file at the named path"}


def looks_like_error(text):
    """Whether the text carries (or names a file carrying) a real trace."""
    text = str(text or "")
    if _ERR_STRICT.search(text):
        return True
    if _FRAME.search(text) and _EXC.search(text):
        return True
    for path in _ABS_PATH.findall(text):
        if not os.path.isfile(path):
            continue
        body = _read(path)
        if _ERR_STRICT.search(body) or (_FRAME.search(body) and _EXC.search(body)):
            return True
    return False


_SUMMARY = re.compile(
    r"\b(?:summari[sz]e|summary|tldr|tl;dr|digest|condense|shorten)\b", re.I)


def looks_explainable(text):
    """Whether the request is an explanation at all, for the last-resort lane."""
    text = str(text or "")
    if _SUMMARY.search(text) and not looks_like_error(text):
        return False        # a summary request is another lane's even on abstain
    if looks_like_error(text):
        return True
    if _ABS_PATH.search(text) or _BACKTICK.search(text) or _VS.search(text):
        return True
    return bool(_EXPLAIN_START.search(text))


def _render_card(card):
    """Final prose for an explain Card; central composer owns the path."""
    raw = os.environ.get("REBAR_ANSWER_HEAD", "1").strip().lower()
    if raw not in ("0", "false", "off", "no", ""):
        try:
            compose_explain_card = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.answer_head', 'compose_explain_card')
            out = compose_explain_card(card)
            if out.prose:
                return out.prose
        except Exception:
            _fell_back()
            pass
    return card.render()


def _web_consented(ctl):
    """Whether this turn may send the question to a web search.

    Same rule as the other lanes: the web surface must be external and the
    user's auto-web setting must be on. Without it the explain lane stays
    local and abstains instead of searching silently.
    """
    try:
        level = (ctl._surface("web") or {}).get("level")
    except Exception:
        _fell_back()
        return False
    return level == "external" and bool(getattr(ctl, "_auto_web", False))


def _card_result(text, ctl, kinds=None):
    """A tool-shaped answer from organ.explain, or None to keep the refusal."""
    explain = _organ()
    if explain is None:
        return None
    # With a populated archive, a concept explanation is a documentary
    # answer, not a web lookup.  Ask the docs organ first so "explain the
    # architecture" is grounded in the ingested manual; only fall through to
    # organ.explain/web when the archive has no answer for the concept.
    docs_fn = getattr(ctl, "_docs_answer", None)
    # a request that names a file is about that file, never about whatever
    # else the archive happens to hold: only a plain concept may use the docs
    if callable(docs_fn) and not _ERR_STRICT.search(str(text or "")) \
            and not _ABS_PATH.search(str(text or "")):
        concept = re.sub(r"^\s*(?:explain|outline|describe|what is|what are)\s+",
                         "", str(text or ""), flags=re.I).strip()
        concept = re.sub(r"[?.!]+\s*$", "", concept).strip()
        if concept:
            try:
                got = docs_fn(concept)
            except Exception:
                _fell_back()
                got = None
            if (isinstance(got, dict) and got.get("status") == "done"
                    and str(got.get("value") or "").strip()
                    and got.get("tool") in ("docs", "documents")):
                value = str(got["value"])
                raw_head = os.environ.get("REBAR_ANSWER_HEAD", "1").strip().lower()
                if raw_head not in ("0", "false", "off", "no", ""):
                    try:
                        compose_result = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.answer_head', 'compose_result')
                        composed = compose_result("explain", got, style="explain")
                        if composed.prose:
                            value = composed.prose
                    except Exception:
                        _fell_back()
                        pass
                out = {
                    "status": "done", "tool": "explain", "action": "concept",
                    "value": value,
                    "note": "documentary explanation: quoted from the archive",
                }
                if got.get("source"):
                    out["source"] = got["source"]
                if got.get("evidence"):
                    out["evidence"] = got["evidence"]
                return out
    root = workspace_root(text, ctl._archive_root())
    card = explain.answer(text, workspace_root=root,
                          web=_web_consented(ctl))
    if card.abstained:
        return None
    if kinds is not None and card.kind not in kinds:
        return None
    out = {"status": "done", "tool": "explain", "action": card.kind,
           "value": _render_card(card),
           "note": "copy-based explanation: every line is quoted with its "
                   "source"}
    if card.sources:
        out["sources"] = [src.listing() for src in card.sources]
    return out


def code_turn(ctl, text):
    """A local-code explanation answered before the general pipeline.

    Only a request that names an existing code file is accepted, and only a
    ``code`` card is returned: anything the code recipe cannot read falls
    through to the lanes that could (outline, docs, web). A summary request is
    another lane's even when it mentions a file (a diff names the files it
    changes), so it is never claimed here.
    """
    explain = _organ()
    if explain is None:
        return None
    if _SUMMARY.search(str(text or "")) and not looks_like_error(text):
        return None
    archive = ctl._archive_root()
    root = workspace_root(text, archive)
    target = explain.code_target(text, root)
    if not target:
        return None
    # a relative target is only trusted inside the archive it was resolved
    # against; an absolute one is the request itself
    if not os.path.isabs(target):
        if not archive:
            return None
        try:
            if os.path.commonpath([os.path.abspath(target),
                                   os.path.abspath(archive)]) != \
                    os.path.abspath(archive):
                return None
        except ValueError:
            return None
    return _card_result(text, ctl, kinds=("code",))


def error_turn(ctl, text):
    """A pasted trace answered before any other lane can claim it."""
    if not looks_like_error(text):
        return None
    return _card_result(text, ctl, kinds=("error",))


def early_turn(ctl, text):
    """The explanation lanes that must run before ordinary routing."""
    return error_turn(ctl, text) or code_turn(ctl, text)


def rescue(ctl, text, r):
    """Replace a dead-end abstention with a grounded explanation, or keep it."""
    if not isinstance(r, dict) or r.get("status") != "abstain":
        return r
    if r.get("reason") not in _RESCUE_REASONS:
        return r
    if not looks_explainable(text):
        return r
    personal = getattr(ctl, "_personal_ask", None)
    if callable(personal) and personal(text):
        return r
    missing = missing_named_path(text)
    if missing:
        return _not_found_result(missing)
    out = _card_result(text, ctl)
    return out if out is not None else r
