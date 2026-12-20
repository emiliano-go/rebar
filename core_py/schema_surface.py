"""The schema surface: compile a spec to compact text, give it readable aliases.

Two deterministic, model-free levers from the schema-surface finding:

* **compile** - a JSON schema rendered as one compact line
  (``name [arg:type arg:type*]``) with no JSON punctuation.  Every byte saved
  is a decoding step for a byte-level model, and the required marker keeps the
  information that matters.
* **alias** - the ways a person might pronounce a tool's name (singular or
  plural, hyphen/underscore/space, verb first).  Aliases are presentation
  only: the canonical name stays the registry key, and an alias that two
  tools would share is dropped rather than guessed.

No tool names are special-cased; everything is derived from the spec.
"""
from __future__ import annotations

import re

from core_py.shared import CREATE_VERBS, DELETE_VERBS, EDIT_VERBS, QUERY_VERBS

_VERBS = frozenset(str(v).lower() for v in
                   set(CREATE_VERBS) | set(DELETE_VERBS) | set(EDIT_VERBS)
                   | set(QUERY_VERBS))

_SEP = re.compile(r"[^a-z0-9]+")


def name_tokens(name):
    return [t for t in _SEP.split(str(name or "").lower()) if t]


def compile_schema(spec, description_chars=0):
    """One compact line for a tool spec or an OpenAI ``{"function": ...}``.

    ``spec`` may be a registry spec (``fields``/``description``) or a function
    document (``parameters``).  ``description_chars`` keeps that many
    characters of the description (0 drops it: the name and arguments are the
    callable part).
    """
    fn = (spec or {}).get("function") or spec or {}
    name = str(fn.get("name") or "tool")
    params = fn.get("parameters") or {}
    props = params.get("properties") or {}
    required = [str(x) for x in (params.get("required") or [])]
    parts = []
    for arg, meta in props.items():
        meta = meta or {}
        typ = meta.get("type") or "any"
        if typ == "array":
            item = (meta.get("items") or {}).get("type")
            typ = "array<%s>" % item if item else "array"
        mark = "*" if arg in required else ""
        enum = meta.get("enum")
        if enum:
            typ += "{%s}" % "|".join(str(x) for x in enum[:6])
        parts.append("%s:%s%s" % (arg, typ, mark))
    if not parts:
        # registry-spec shape: field name -> "type@anchor"
        for arg, decl in (fn.get("fields") or {}).items():
            if str(arg).startswith("_"):
                continue
            typ = str(decl).split("@", 1)[0]
            parts.append("%s:%s" % (arg, typ))
    desc = str(fn.get("description") or "") if description_chars else ""
    if desc:
        desc = desc[:description_chars].strip()
    line = "%s [%s]" % (name, " ".join(parts))
    return line + (" " + desc if desc else "")


def describe_registry(specs, limit=0):
    """The registry as compact lines, bounded to ``limit`` tools (0 = all)."""
    items = list(specs or [])
    if limit:
        items = items[:limit]
    return "\n".join(compile_schema(s) for s in items)


def _plural_forms(word):
    if not word:
        return []
    if word.endswith("s"):
        return [word[:-1]]
    return [word + "s"]


def alias_candidates(name):
    """Pronounceable presentation forms of one tool name.

    Deterministic and ordered: the canonical name first, then separator
    variants, then the last token singularised/pluralised, then a verb-first
    order when the name ends in a known CRUD verb.  Duplicates are removed.
    """
    tokens = name_tokens(name)
    if not tokens:
        return []
    forms = [str(name).strip().lower(), "_".join(tokens), "-".join(tokens),
             " ".join(tokens), "".join(tokens)]
    last = tokens[-1]
    for alt in _plural_forms(last):
        forms.append("_".join(tokens[:-1] + [alt]))
        forms.append(" ".join(tokens[:-1] + [alt]))
    if last in _VERBS and len(tokens) > 1:
        forms.append("_".join([last] + tokens[:-1]))
        forms.append(" ".join([last] + tokens[:-1]))
    out = []
    for form in forms:
        if form and form not in out:
            out.append(form)
    return out


def alias_map(specs):
    """``alias -> canonical name`` for a registry, collisions dropped.

    ``specs`` is any iterable of specs or function documents.  A form shared
    by two tools is ambiguous and is removed entirely, so resolution never
    has to break a tie.
    """
    owners = {}
    for spec in specs or []:
        fn = (spec or {}).get("function") or spec or {}
        name = str(fn.get("name") or "")
        if not name:
            continue
        for alias in alias_candidates(name):
            owners.setdefault(alias, set()).add(name)
    return {alias: next(iter(names)) for alias, names in owners.items()
            if len(names) == 1}


def resolve(name, aliases):
    """The canonical tool a spoken name means, or the name itself."""
    low = str(name or "").strip().lower()
    return (aliases or {}).get(low, name)


def _evidence_tokens(spec):
    """Distinctive words for one tool: name, alias forms and description."""
    fn = (spec or {}).get("function") or spec or {}
    name = str(fn.get("name") or "")
    words = set()
    for alias in alias_candidates(name):
        words |= set(name_tokens(alias))
    return words, set(name_tokens(fn.get("description")))


def bounded_shortlist(text, specs, k=8, expand_to=20, floor=0.5):
    """A deterministic, registry-bounded candidate set for one request.

    Ranks tools by how much of their distinctive name/alias vocabulary the
    request uses (a description word counts less), keeps the top ``k``, and
    expands once to ``expand_to`` when the best candidate is below
    ``floor`` - the adaptive-depth rule: a weak top match means the first
    depth was too shallow, not that nothing fits.

    Returns ``{"candidates", "depth", "decision", "reason", "scores"}`` where
    ``decision`` is ``ok``, ``ambiguous`` (tied top) or ``no_tool_fits``
    (no shared evidence).  It never returns the whole registry: the bound is
    the point.
    """
    items = []
    for spec in specs or []:
        fn = (spec or {}).get("function") or spec or {}
        name = str(fn.get("name") or "")
        if name:
            items.append((name, spec))
    if not items:
        return {"candidates": [], "depth": 0, "decision": "no_tool_fits",
                "reason": "empty_registry", "scores": {}}
    tok_counts = {}
    per_tool = {}
    for name, spec in items:
        name_words, desc_words = _evidence_tokens(spec)
        per_tool[name] = (name_words, desc_words)
        for word in name_words:
            tok_counts[word] = tok_counts.get(word, 0) + 1
    limit = max(2, len(items) // 2)
    asked = set(name_tokens(text))
    scores = {}
    for name, (name_words, desc_words) in per_tool.items():
        distinctive = {w for w in name_words
                       if len(w) >= 3 and tok_counts.get(w, 0) <= limit}
        scores[name] = (len(asked & distinctive)
                        + 0.25 * len(asked & desc_words))
    ranked = sorted(((score, name) for name, score in scores.items()
                     if score > 0), key=lambda r: (-r[0], r[1]))
    if not ranked:
        return {"candidates": [], "depth": 0, "decision": "no_tool_fits",
                "reason": "no_shared_evidence", "scores": scores}
    top = ranked[0][0]
    depth = k
    if top < floor and expand_to > k:
        depth = min(expand_to, len(ranked))
    chosen = [name for _score, name in ranked[:depth]]
    tied = [name for score, name in ranked if score == top]
    decision = "ambiguous" if len(tied) > 1 else "ok"
    return {"candidates": chosen, "depth": len(chosen), "decision": decision,
            "reason": ("tied_top_%d" % len(tied)) if decision == "ambiguous"
            else "ranked", "scores": scores}
