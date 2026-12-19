"""Slot-aware copy grounding for code-intent proposals.

``copy_ground`` (copy_ground.py) repairs one token at a time and has no idea
which tokens are values: a wrong path can be "repaired" into the word
``renaming`` and a filler verb into a template name. This module knows the
five code commands' shapes, reads the values out of the user's own text
(fuzzy keyword match: ``frrom``/``rom`` still mean from), and re-renders the
canonical command from the grounded values. The model contributes the
command kind (and any slot the source does not carry); everything else is
copied, which is the code lane's actual contract.

Torch-free: offline rescoring of saved eval rows, and the training eval.
"""
import re

KINDS = ("review", "outline", "explain", "generate", "scaffold")
PATHLIKE = re.compile(r"[A-Za-z0-9_./-]*[/.][A-Za-z0-9_./-]+")
FILLER = frozenset(
    "please hey can you i need to quickly the a my and up set bootstrap "
    "scaffold generate create make stamp review outline explain describe "
    "check inspect audit look over go through map out summarize structure "
    "of give me walk what does do renaming from for security".split())
VERBS = frozenset(
    "scaffold bootstrap generate create make stamp review outline explain "
    "describe check inspect audit".split())


def words(text):
    return [w for w in (text or "").split() if w]


_GLUE = ("renaming", "from")      # split on either side
_GLUE_TAIL = ("to",)              # only as a suffix: "handler to" -> "handlerto"


def unglue(ws):
    """Re-split a dropped space: ``ledgerfrom`` -> ``ledger from``.

    Messy input glues a keyword to its neighbour (``frompkg/reader.rs``,
    ``src/roles.pyrenaming``, ``handlerto``). Splitting against the keywords
    the code grammar owns is safe because they are literals in every template.
    """
    out = []
    for w in ws:
        changed = True
        while changed and w:
            changed = False
            low = w.lower()
            for kw in _GLUE:
                if low.endswith(kw) and len(w) > len(kw):
                    head = w[:-len(kw)]
                    if len(head) > 1:      # "ffrom" -> "from", not "f from"
                        out.append(head)
                    w = w[-len(kw):]
                    changed = True
                    break
                if low.startswith(kw) and len(w) > len(kw):
                    out.append(w[:len(kw)])
                    tail = w[len(kw):]
                    w = tail if len(tail) > 1 else ""
                    changed = True
                    break
            if changed:
                continue
            for kw in _GLUE_TAIL:
                if low.endswith(kw) and len(w) > len(kw):
                    head = w[:-len(kw)]
                    if len(head) > 1:      # "renamingg" -> "renaming"
                        out.append(head)
                    w = w[-len(kw):]
                    changed = True
                    break
        out.append(w)
    return [x for x in out if x]


def norm(word):
    return word.strip(".,;:'\"()[]{}").lower()


def _find(ws, target, start=0):
    """Index of the first word that is ``target`` up to the shared typo
    tolerance, or None."""
    try:
        from organ import grounding
    except ImportError:  # flat checkout
        import grounding
    for i in range(start, len(ws)):
        n = norm(ws[i])
        if n == target or (n and grounding.close_within(n, target)):
            return i
    return None


def _path_in(ws):
    for i, w in enumerate(ws):
        if PATHLIKE.fullmatch(w) and any(ch in w for ch in "/.") \
                and not w.endswith("."):
            return w
    return None


def _name_before(ws, idx):
    for i in range(idx - 1, -1, -1):
        n = norm(ws[i])
        if n in FILLER or n in VERBS or PATHLIKE.fullmatch(ws[i]):
            continue
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", ws[i]):
            return ws[i]
    return None


def source_slots(source):
    """Values the user actually wrote: name, path, rename_from, rename_to."""
    ws = unglue(words(source))
    slots = {"name": None, "path": _path_in(ws),
             "rename_from": None, "rename_to": None}
    fi = _find(ws, "from")
    if fi is not None:
        if slots["path"] is None:
            for w in ws[fi + 1:]:
                if PATHLIKE.fullmatch(w) or re.search(r"\.[A-Za-z0-9]+$", w):
                    slots["path"] = w
                    break
        slots["name"] = _name_before(ws, fi)
    ri = _find(ws, "renaming")
    if ri is not None:
        if ri + 1 < len(ws):
            slots["rename_from"] = ws[ri + 1]
        ti = _find(ws, "to", ri + 1)
        if ti is not None and ti + 1 < len(ws):
            slots["rename_to"] = ws[ti + 1]
    return slots


def proposal_kind(got):
    ws = words(got)
    if ws and norm(ws[0]) in KINDS:
        return norm(ws[0])
    return None


def model_path(got):
    return _path_in(words(got))


def repair(token, vocab):
    """Nearest vocabulary entry for a mis-copied token, or the token itself.

    The vocabulary is the repository's own identifiers (its file list and
    symbol names) at inference time: a dropped or doubled byte in the user's
    path is a typo against a name that really exists, so resolving it is a
    lookup, not generation. The distance bound keeps a genuinely different
    name from being rewritten.
    """
    if not token or not vocab or token in vocab:
        return token
    try:
        from organ import grounding
    except ImportError:
        import grounding
    best = min(vocab, key=lambda v: (grounding.edit_distance(token, v), len(v)))
    limit = max(1, len(token) // 4)
    return best if grounding.edit_distance(token, best) <= limit else token


def ground_proposal(got, source, kind=None, vocab=None):
    """Re-render the command from the source's values.

    ``kind`` overrides the model's first token (used to measure the value
    ceiling separately from kind selection). Missing source slots fall back
    to the model's own proposal, never invented.
    """
    kind = kind or proposal_kind(got) or "outline"
    slots = source_slots(source)
    path = repair(slots["path"], vocab) if slots["path"] else model_path(got)
    if kind in ("review", "outline", "explain"):
        out = kind if kind != "review" else "review"
        if path:
            out += " " + path
        if kind == "review" and re.search(r"\bsecur", source, re.I):
            out += " for security"
        return out
    name = repair(slots["name"], vocab)
    out = kind
    if name:
        out += " " + name
    if path:
        out += " from " + path
    if slots["rename_from"] and slots["rename_to"]:
        out += " renaming %s to %s" % (repair(slots["rename_from"], vocab),
                                      repair(slots["rename_to"], vocab))
    return out


# Source phrases, longest first so "set up" wins over "up" and
# "look over" over "over". The code lane's router already reads these.
_KIND_PHRASES = (
    ("scaffold", ("scaffold", "bootstrap", "set up", "boilerplate")),
    ("generate", ("generate", "create", "make", "stamp", "new file")),
    ("explain", ("explain", "describe", "walk me through", "walk through",
                 "what does", "how does")),
    ("outline", ("outline", "map out", "structure of", "summarize the structure",
                 "give me the outline")),
    ("review", ("review", "lint", "inspect", "audit", "look over",
                "go through", "check")),
)


def source_kind(source):
    """The command the user's own words name, or None.

    This is the deterministic lane's decision, not the arm's: it exists here
    so an evaluation can separate 'the arm picked the right command' from
    'the values were copied'. Longest phrase wins within a kind.
    """
    low = " " + " ".join(norm(w) for w in words(source)) + " "
    best = None
    for kind, phrases in _KIND_PHRASES:
        for ph in phrases:
            if " %s " % ph in low:
                rank = (len(ph.split()), -low.index(" %s " % ph))
                if best is None or rank > best[0]:
                    best = (rank, kind)
    return best[1] if best else None
