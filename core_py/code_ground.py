"""Slot-aware copy grounding for code commands.

``copy_ground`` (copy_ground.py) repairs one token at a time and has no idea
which tokens are values: a wrong path can be "repaired" into the word
``renaming`` and a filler verb into a template name. This module knows the
five code commands' shapes, reads the values out of the user's own text
(fuzzy keyword match: ``frrom``/``rom`` still mean from), and re-renders the
canonical command from the grounded values. The model contributes the
command kind (and any slot the source does not carry); everything else is
copied, which is the code lane's actual contract.

It lives in ``core_py`` because the gates, the fallback and the external
rebar-code client all read the same grammar: recognition must never depend
on a training-time import. ``training/code_ground.py`` is a compatibility
shim for the eval that first measured the gate.

Torch-free: the production parsers, offline rescoring of saved eval rows and
the training eval all use it.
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


def _grounding():
    """The shared typo/edit-distance predicates (organ.grounding)."""
    try:
        grounding = __import__("organ_portal", fromlist=["resolve"]).resolve("organ", 'grounding')
    except ImportError:  # flat checkout
        import grounding
    return grounding


_GLUE = ("renaming", "from")      # split on either side
_GLUE_TAIL = ("to",)              # only as a suffix: "handler to" -> "handlerto"


def unglue(ws, vocab=None):
    """Re-split a dropped space: ``ledgerfrom`` -> ``ledger from``.

    Messy input glues a keyword to its neighbour (``frompkg/reader.rs``,
    ``src/roles.pyrenaming``, ``handlerto``). Splitting against the keywords
    the code grammar owns is safe because they are literals in every template.
    A token that is itself in ``vocab`` (a real file called ``from_utils.py``)
    is never split: the repository already says it is one name.
    """
    out = []
    for w in ws:
        changed = True
        while changed and w:
            changed = False
            low = w.lower()
            if vocab and (w in vocab
                          or w.strip(".,;:'\"()[]{}") in vocab):
                break
            # Every prefix split first, then every suffix split:
            # "frominternal/ddl.gorenaming" is a glued "from" AND a glued
            # "renaming", and the prefix split leaves the suffix for the next
            # pass. Checking one keyword's suffix before another's prefix
            # would leave the whole token unsplit.
            for kw in _GLUE:
                if low.startswith(kw) and len(w) > len(kw):
                    out.append(w[:len(kw)])
                    tail = w[len(kw):]
                    w = tail if len(tail) > 1 else ""
                    changed = True
                    break
            if changed:
                continue
            for kw in _GLUE:
                if low.endswith(kw) and len(w) > len(kw):
                    head = w[:-len(kw)]
                    if len(head) > 1:      # "ffrom" -> "from", not "f from"
                        out.append(head)
                    w = w[-len(kw):]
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
    grounding = _grounding()
    for i in range(start, len(ws)):
        n = norm(ws[i])
        if n == target or (n and grounding.close_within(n, target)):
            return i
    return None


def _path_in(ws):
    for i, w in enumerate(ws):
        core = w.strip(".,;:'\"()[]{}")
        if PATHLIKE.fullmatch(core) and any(ch in core for ch in "/.") \
                and not core.endswith("."):
            return core
    return None


def _name_before(ws, idx):
    for i in range(idx - 1, -1, -1):
        n = norm(ws[i])
        if n in FILLER or n in VERBS or PATHLIKE.fullmatch(ws[i]):
            continue
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", ws[i]):
            return ws[i]
    return None


def source_slots(source, vocab=None):
    """Values the user actually wrote: name, path(s), rename pairs.

    ``templates`` is every path-shaped value after ``from`` (a scaffold can
    name several), ``rename_pairs`` every ``renaming A to B`` pair. The
    single-value keys stay for the callers that predate the lists.
    """
    ws = unglue(words(source), vocab)
    slots = {"name": None, "path": _path_in(ws),
             "rename_from": None, "rename_to": None,
             "templates": [], "rename_pairs": []}
    fi = _find(ws, "from")
    if fi is not None:
        for w in ws[fi + 1:]:
            if norm(w) == "renaming":
                break
            core = w.strip(".,;:'\"()[]{}")
            if PATHLIKE.fullmatch(core) or re.search(r"\.[A-Za-z0-9]+$", core):
                slots["templates"].append(core)
        if slots["path"] is None and slots["templates"]:
            slots["path"] = slots["templates"][0]
        slots["name"] = _name_before(ws, fi)
    ri = _find(ws, "renaming")
    if ri is not None:
        j = ri + 1
        while j < len(ws):
            ti = _find(ws, "to", j)
            if ti is None or ti == j or ti + 1 >= len(ws):
                break
            slots["rename_pairs"].append((ws[ti - 1], ws[ti + 1]))
            j = ti + 2
        if slots["rename_pairs"]:
            slots["rename_from"], slots["rename_to"] = slots["rename_pairs"][0]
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
    grounding = _grounding()
    # The same bound the shared predicates use: 1 edit for short words, 2 for
    # long ones. A wider radius only makes a genuinely different name look
    # like a typo of a nearby one.
    limit = min(2, max(1, len(token) // 4))
    if isinstance(vocab, Vocab) and vocab.cache is not None:
        cached = vocab.cache.get(token)
        if cached is not None:
            return cached

    def nearest(candidates):
        best, best_key, ambiguous = None, None, False
        for v in candidates:
            if abs(len(v) - len(token)) > limit:
                continue
            # edit_within is the cheap lower bound: it exits at the first
            # row whose minimum already exceeds the limit, so the full
            # matrix is only computed for the few real candidates.
            if not grounding.edit_within(token, v, limit):
                continue
            d = grounding.edit_distance(token, v)
            key = (d, len(v))
            if best_key is None or d < best_key[0]:
                best, best_key, ambiguous = v, key, False
            elif d == best_key[0]:
                # Two equally near names: the vocabulary does not say which
                # one was meant, so keep the user's token rather than guess.
                ambiguous = True
                if len(v) < best_key[1]:
                    best, best_key = v, key
        return None if ambiguous else best

    best = None
    if isinstance(vocab, Vocab):
        # Length and a long common prefix are the two cheap necessary
        # conditions: a mis-copied path keeps its directory, so the prefix
        # bucket usually holds the answer without scanning the vocabulary.
        by_len, by_prefix = vocab.indexes()
        window = range(max(1, len(token) - limit), len(token) + limit + 1)
        best = nearest(by_prefix.get(token[:8], ()))
        if best is None:
            best = nearest(v for n in window for v in by_len.get(n, ()))
    else:
        best = nearest(vocab)
    out = best or token
    if isinstance(vocab, Vocab):
        if vocab.cache is None:
            vocab.indexes()
        vocab.cache[token] = out
    return out


def _ident_pieces(name):
    """Identifier pieces of a file stem: snake, kebab, dot and camelCase."""
    out = set()
    for part in re.split(r"[_\-.]+", name or ""):
        if not part:
            continue
        out.add(part)
        out.update(x.lower() for x in
                   re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|[0-9]+", part))
    return {x for x in out if len(x) > 1}


def repair_word(word, vocab):
    """Repair the token inside surrounding punctuation, keeping the rest.

    "src/roles.py," is a path with a comma, not a different path: the
    sentence's punctuation must not make the value unrecognisable.
    """
    word = word or ""
    edge = ".,;:!?"
    lead = len(word) - len(word.lstrip(edge))
    trail = len(word) - len(word.rstrip(edge))
    core = word[lead:len(word) - trail] if trail else word[lead:]
    if not core:
        return word
    return word[:lead] + repair(core, vocab) + word[len(word) - trail:]


class Vocab(set):
    """A repository vocabulary with a lazily built length index.

    Length buckets are all ``repair`` needs to turn an O(vocabulary) edit
    distance scan into an O(candidates) one; edit distance is at least the
    length difference, so a bucket outside the token's length window cannot
    hold a match.
    """

    _by_len = None
    _by_prefix = None
    cache = None

    def indexes(self):
        if self._by_len is None:
            by_len, by_prefix = {}, {}
            for word in self:
                by_len.setdefault(len(word), []).append(word)
                by_prefix.setdefault(word[:8], []).append(word)
            self._by_len, self._by_prefix = by_len, by_prefix
            self.cache = {}
        return self._by_len, self._by_prefix


def vocab_from_files(files, root=None):
    """Repository identifier vocabulary for typo repair.

    The loaded archive's own file list is the vocabulary inference can trust:
    every path that exists, each of its suffixes, directory components, the
    basename and the stem's identifier pieces. A token one edit away from one
    of these is a mis-copied name, not a new one. ``root`` strips an absolute
    archive prefix so a relative target in the sentence still aligns.
    """
    return _memo_vocab(tuple(str(f) for f in files or ()),
                       str(root) if root else None)


_VOCAB_MEMO = {}


def _memo_vocab(files, root):
    key = (root, files)
    if key not in _VOCAB_MEMO:
        if len(_VOCAB_MEMO) >= 8:
            _VOCAB_MEMO.pop(next(iter(_VOCAB_MEMO)))
        _VOCAB_MEMO[key] = _build_vocab(files, root)
    return _VOCAB_MEMO[key]


def _build_vocab(files, root=None):
    out = set()
    prefix = str(root).replace("\\", "/").rstrip("/") + "/" if root else ""
    for raw in files or ():
        f = str(raw).replace("\\", "/").strip()
        if prefix and f.startswith(prefix):
            f = f[len(prefix):]
        f = f.strip("/")
        if not f:
            continue
        parts = f.split("/")
        for i in range(len(parts)):
            out.add("/".join(parts[i:]))
        base = parts[-1]
        out.add(base)
        stem = base.rsplit(".", 1)[0] if "." in base else base
        out.add(stem)
        out.update(_ident_pieces(stem))
    return Vocab(x for x in out if len(x) > 1)


_COMMAND_KEYWORDS = ("from", "renaming", "to")
_CANONICAL_VERBS = ("review", "lint", "outline", "explain", "generate",
                    "scaffold")
_LEAD = frozenset("please hey can you i need to quickly".split())
_PAYLOAD_SPLIT = re.compile(r"\b(?:code|snippet)\s*:\s*", re.I)


def _close(a, b):
    """Typo tolerance with a first-letter guard for keyword repair.

    ``frrom``/``tto``/``scafold`` share their first letter with the keyword
    they meant; ``go`` must not become ``to`` and ``form`` must not become
    ``from`` just because it is one edit away.
    """
    if not a or not b or a[0] != b[0]:
        return False
    return _grounding().close_within(a, b)


def normalise_command(text, vocab=None, repair_names=False):
    """The sentence with code-command typos repaired, payload untouched.

    A dropped/doubled byte or a lost space is repaired only in the command
    part: everything after ``code:``/``snippet:`` is the user's code and is
    copied verbatim. ``vocab`` (see :func:`vocab_from_files`) resolves a
    mis-copied path or name; it never invents one, because :func:`repair`
    keeps a token that is too far from every entry.
    """
    text = text or ""
    m = _PAYLOAD_SPLIT.search(text)
    head, tail = (text[:m.end()], text[m.end():]) if m else (text, "")
    ws = unglue(words(head), vocab)
    present = {norm(w) for w in ws}
    out = []
    lead = True                      # still before the command's first word
    in_renames = False               # rename values are copied, never repaired
    for w in ws:
        n = norm(w)
        if not PATHLIKE.fullmatch(w):
            for kw in _COMMAND_KEYWORDS:
                if kw in present or n == kw:
                    continue
                if len(n) >= 3 and _close(n, kw):
                    w, n = kw, kw
                    present.add(kw)
                    break
            else:
                # A verb is only repaired in command position. "renaming
                # users to reviews" carries a value that is one edit from
                # "review", and rewriting it would corrupt the copied slot.
                if lead:
                    for kw in _CANONICAL_VERBS:
                        if n == kw or len(n) < 4:
                            continue
                        if _close(n, kw):
                            w, n = kw, kw
                            break
        if n == "renaming":
            in_renames = True
        if vocab and not in_renames and (PATHLIKE.fullmatch(w)
                      or (repair_names
                          and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", w))):
            w = repair_word(w, vocab)
        out.append(w)
        if lead and n not in _LEAD:
            lead = False
    return " ".join(out) + ((" " + tail) if tail else "")


def rename_tail(text, vocab=None):
    """The canonical ``renaming A to B [and C to D]`` clause, or ''.

    The execution engines read renames out of the command text, so a
    re-rendered command must carry every pair the user wrote.
    """
    pairs = source_slots(text, vocab)["rename_pairs"]
    if not pairs:
        return ""
    return " renaming " + " and ".join(
        # The values are the user's literal substitution keys: a typo in one
        # is ambiguous, and rewriting it would rename a different identifier.
        "%s to %s" % (a, b)
        for a, b in pairs)


def ground_proposal(got, source, kind=None, vocab=None):
    """Re-render the command from the source's values.

    ``kind`` overrides the model's first token (used to measure the value
    ceiling separately from kind selection). Missing source slots fall back
    to the model's own proposal, never invented.
    """
    kind = kind or proposal_kind(got) or "outline"
    slots = source_slots(source, vocab)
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
    templates = slots.get("templates") or ([path] if path else [])
    if kind == "scaffold" and templates:
        out += " from " + ", ".join(repair(t, vocab) for t in templates)
    elif path:
        out += " from " + path
    if slots.get("rename_pairs"):
        out += " renaming " + " and ".join(
            "%s to %s" % (a, b)
            for a, b in slots["rename_pairs"])
    elif slots["rename_from"] and slots["rename_to"]:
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
    ws = [norm(w) for w in words(source)]
    best = None
    for kind, phrases in _KIND_PHRASES:
        for ph in phrases:
            pw = ph.split()
            at = None
            for i in range(len(ws) - len(pw) + 1):
                # Short keywords ("to", "lint") stay exact: "shopping list"
                # must never read as "lint", and "go" must not become "to".
                # A word inside a longer phrase may be one edit off at four
                # letters ("wat does" -> "what does").
                need = 4 if len(pw) > 1 else 5
                if all(ws[i + j] == pw[j]
                       or (len(pw[j]) >= need and len(ws[i + j]) >= 3
                           and _close(ws[i + j], pw[j]))
                       for j in range(len(pw))):
                    at = i
                    break
            if at is not None:
                rank = (len(pw), -at)
                if best is None or rank > best[0]:
                    best = (rank, kind)
    return best[1] if best else None
