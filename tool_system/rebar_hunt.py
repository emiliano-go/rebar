"""Bug hunting by corpus shape statistics - zero-slop edition.

Hunting is NOT understanding: the dependency sources (a corpus dir, or
the loaded repo archive) are mined for how identifiers are actually
used - with/try/finally/except guards and identifier co-occurrence
inside functions. The target is flagged only where its usage shape
contradicts the corpus evidence, and every flag cites the counts plus a
verbatim corpus example with provenance. Unflagged means 'no
contradicting evidence', never 'verified correct'. Nothing is generated.
"""

import ast
import os
import re
from collections import Counter, defaultdict

HUNT_RE = re.compile(
    r"\b(?:hunt\s+(?:bugs?|anti[-\s]?patterns?|for\s+bugs?)|"
    r"find\s+anti[-\s]?patterns?)\s+in\s+"
    r"(?:the\s+|my\s+|an?\s+)?"
    r"([A-Za-z_/][\w./-]*)"
    r"(?:\s+against\s+"
    r"(?:the\s+)?"
    r"([A-Za-z_/][\w./-]*))?"
    r"(?=\s+renaming\b|\s+|$)", re.I)

GUARD_FEATS = ("with", "try", "finally", "except")
MIN_CORPUS_HITS = 15      # an identifier needs this many corpus uses
GUARD_DOMINANCE = 0.75    # ...and this guard dominance to be evidence
PAIR_RATE = 0.80          # co-occurrence rate that makes a pair rule
                          # (pairs are weaker evidence than guards - the
                          # live venv run showed a 75% pair to be a
                          # false positive on a legitimate one-shot call)
MIN_PAIR_FUNCS = 10       # ...and this many corpus functions
MAX_CORPUS_FILES = 6000   # walked (sorted, deterministic)
MAX_PARSED = 400          # parsed after the text prefilter
STOP = {
    "self", "cls", "return", "None", "True", "False", "str", "len",
    "print", "int", "float", "list", "dict", "set", "tuple", "isinstance",
    "super", "os", "sys", "type", "range", "enumerate", "Exception",
    "ValueError", "TypeError", "KeyError", "IndexError", "__init__",
    "value", "name", "result", "data", "path", "key", "args", "kwargs",
}


def _feat(anc):
    """Innermost guard feature of an occurrence, by ancestor chain."""
    for kind, tag in reversed(anc):
        if kind == "with":
            return "with"
        if kind == "except":
            return "except"
        if kind == "try" and tag == "finally":
            return "finally"
        if kind == "try":
            return "try"
    return "bare"


def _occurrences(tree):
    """(ident, feat, lineno, func) for every call-name / attribute-load
    occurrence. Bare local Names are excluded (they are not usage
    shapes worth corpus evidence)."""
    out = []

    def rec(n, anc, fn):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn = n.name
        a = anc
        if isinstance(n, ast.With):
            a = anc + [("with", None)]
        if isinstance(n, ast.Call):
            f = n.func
            name = None
            if isinstance(f, ast.Name):
                name = f.id
            elif isinstance(f, ast.Attribute):
                name = f.attr
            if name:
                out.append((name, _feat(anc), n.lineno, fn))
        if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Load):
            out.append((n.attr, _feat(anc), n.lineno, fn))
        if isinstance(n, ast.Try):
            for ch in n.body:
                rec(ch, a + [("try", "body")], fn)
            for h in n.handlers:
                rec(h, a + [("except", None)], fn)
            for ch in n.orelse:
                rec(ch, a + [("try", "body")], fn)
            for ch in n.finalbody:
                rec(ch, a + [("try", "finally")], fn)
            return
        for ch in ast.iter_child_nodes(n):
            rec(ch, a, fn)

    rec(tree, [], "<module>")
    return out


def _func_sets(tree):
    """Per-function sets of call/attr identifiers (for pair mining)."""
    out = []

    def rec(n):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            ids = set()
            for ch in ast.walk(n):
                if isinstance(ch, ast.Call):
                    f = ch.func
                    if isinstance(f, ast.Name):
                        ids.add(f.id)
                    elif isinstance(f, ast.Attribute):
                        ids.add(f.attr)
                elif isinstance(ch, ast.Attribute):
                    ids.add(ch.attr)
            out.append(ids)
        for ch in ast.iter_child_nodes(n):
            rec(ch)

    rec(tree)
    return out


def _walk_pys(path):
    """Sorted .py file list under a disk dir (capped, count reported)."""
    allf = []
    for r, _, fs in os.walk(path):
        for f in fs:
            if f.endswith(".py"):
                allf.append(os.path.join(r, f))
    allf.sort()
    return allf[:MAX_CORPUS_FILES], len(allf)


def _scan(corpus, targets):
    """Mine guard features and function pairs for `targets` idents."""
    stats = defaultdict(Counter)
    totals = Counter()
    ex = defaultdict(dict)
    funcs = []
    scanned = parsed = 0
    tl = sorted(targets)
    for f in corpus:
        try:
            txt = open(f, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        if len(txt) > 1024 * 1024:
            continue
        if not any(t in txt for t in tl):
            continue
        scanned += 1
        if parsed >= MAX_PARSED:
            continue
        try:
            tree = ast.parse(txt)
        except SyntaxError:
            continue
        parsed += 1
        lines = txt.splitlines()
        for (ident, ft, ln, fn) in _occurrences(tree):
            if ident in targets:
                totals[ident] += 1
                stats[ident][ft] += 1
                if ft not in ex[ident]:
                    ex[ident][ft] = (f, ln,
                                     lines[ln - 1].strip()
                                     if ln - 1 < len(lines) else "")
        for s in _func_sets(tree):
            if s & targets:
                funcs.append(s)
    return stats, totals, ex, funcs, scanned, parsed


def _pairs(funcs, targets):
    """(I, J, rate, n) for corpus-mined co-occurrence pairs."""
    out = []
    for I_ in sorted(targets):
        fns = [s for s in funcs if I_ in s]
        if len(fns) < MIN_PAIR_FUNCS:
            continue
        jc = Counter()
        for s in fns:
            for j in s:
                if j != I_ and j not in STOP:
                    jc[j] += 1
        for j, c in jc.most_common(5):
            if c / len(fns) >= PAIR_RATE:
                out.append((I_, j, c / len(fns), len(fns)))
    return out


def _resolve_target(files, frag):
    """Archive fragment match first (like the other parts), then disk."""
    if files:
        hit = [f for f in files if frag in f.replace("\\", "/")]
        if len(hit) == 1:
            return hit[0]
        hit = [f for f in hit if f.endswith(frag)]
        if hit:
            return sorted(hit)[0]
    if os.path.isfile(frag):
        return frag
    return None


def hunt(files, text, source=None):
    """Model entry: 'hunt bugs in <file> [against <corpus dir>]'.
    Corpus = the named dir, else the loaded archive's python files."""
    m = HUNT_RE.search(text)
    if not m:
        return None
    frag, against = m.group(1), m.group(2)
    tgt = _resolve_target(files or [], frag)
    if tgt is None:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "no archive file or disk path matches '%s'"
                          % frag}
    try:
        ttxt = open(tgt, encoding="utf-8", errors="replace").read()
        ttree = ast.parse(ttxt)
    except OSError:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "cannot read '%s'" % tgt}
    except (SyntaxError, ValueError):
        return {"status": "abstain", "reason": "no_tool",
                "detail": "'%s' does not parse - nothing to hunt" % tgt}
    # corpus
    if against:
        if not os.path.isdir(against):
            return {"status": "abstain", "reason": "no_tool",
                    "detail": "corpus '%s' is not a directory" % against}
        corpus, total = _walk_pys(against)
        corpus_desc = against
    else:
        corpus = sorted(f for f in (files or []) if f.endswith(".py")
                        and os.path.abspath(f) != os.path.abspath(tgt))
        total = len(corpus)
        corpus_desc = "the loaded archive"
        if total < 20:
            return {"status": "abstain", "reason": "no_tool",
                    "detail": "the archive has only %d python files - "
                              "load a repo or name a corpus with "
                              "'against <dir>'" % total}
    if not corpus:
        return {"status": "abstain", "reason": "no_tool",
                "detail": "no python files under '%s'" % corpus_desc}
    walked = len(corpus)
    # target idents (call names + attribute loads)
    tocc = _occurrences(ttree)
    tlines = ttxt.splitlines()
    idents = set(i for (i, ft, ln, fn) in tocc)
    idents = set(i for i in idents if len(i) > 2 and i not in STOP)
    if not idents:
        return {"status": "done", "tool": "hunt", "action": "hunt",
                "target": tgt, "corpus": corpus_desc,
                "flags": [], "confirmed": {},
                "idents": [], "corpus_files": total,
                "scanned": 0, "parsed": 0,
                "note": "the target uses no corpus-checkable "
                        "identifiers - nothing to compare"}
    stats, totals, ex, funcs, scanned, parsed = _scan(corpus, idents)
    pairs = _pairs(funcs, idents)
    # guard flags: target occurrence contradicting corpus dominance
    flags = []
    seen_lines = set()
    for (ident, ft, ln, fn) in tocc:
        tot = totals.get(ident, 0)
        if tot < MIN_CORPUS_HITS or (ident, ln) in seen_lines:
            continue
        dom, cnt = stats[ident].most_common(1)[0]
        pct = cnt / tot
        if dom in GUARD_FEATS and pct >= GUARD_DOMINANCE and ft != dom:
            seen_lines.add((ident, ln))
            ev = ex[ident].get(dom)
            flags.append({
                "kind": "guard", "ident": ident, "line": ln, "func": fn,
                "shape": ft, "code": tlines[ln - 1].strip()
                             if ln - 1 < len(tlines) else "",
                "corpus_total": tot, "dominant": dom, "pct": pct,
                "example": {"file": ev[0], "line": ev[1], "code": ev[2]}
                             if ev else None})
    # pair flags: corpus pairs (I, J) where a target function has I, no J
    tfn = defaultdict(set)
    for (ident, ft, ln, fn) in tocc:
        tfn[fn].add(ident)
    pair_seen = set()
    for (I_, J, rate, n) in pairs:
        for fn, ids in tfn.items():
            if I_ in ids and J not in ids and (fn, I_, J) not in pair_seen:
                pair_seen.add((fn, I_, J))
                flags.append({
                    "kind": "pair", "ident": I_, "pair": J, "func": fn,
                    "rate": rate, "pair_funcs": n,
                    "note": "corpus functions with %s also contain %s "
                            "in %.0f%% of %d cases; '%s' has %s but no %s"
                            % (I_, J, rate * 100, n, fn, I_, J)})
    flags.sort(key=lambda f: (f.get("line", 0), f.get("ident", "")))
    # confirmed patterns: target occurrences matching corpus dominance
    confirmed = {}
    for (ident, ft, ln, fn) in tocc:
        tot = totals.get(ident, 0)
        if tot < MIN_CORPUS_HITS:
            continue
        dom, cnt = stats[ident].most_common(1)[0]
        if dom in GUARD_FEATS and (cnt / tot) >= GUARD_DOMINANCE \
                and ft == dom:
            confirmed[ident] = confirmed.get(ident, 0) + 1
    ev_idents = sorted(i for i in idents if totals.get(i, 0) >=
                       MIN_CORPUS_HITS)
    note = ("shape statistics, not understanding - each flag cites "
            "corpus evidence; unflagged means no contradicting "
            "evidence, never 'verified correct'")
    if not ev_idents and not flags:
        note = ("no corpus evidence for any of the target's "
                "identifiers - nothing to flag (evidence needs at "
                "least %d corpus uses of an identifier)"
                % MIN_CORPUS_HITS)
    return {"status": "done", "tool": "hunt", "action": "hunt",
            "target": tgt, "corpus": corpus_desc,
            "corpus_files": total, "corpus_walked": walked,
            "scanned": scanned, "parsed": parsed,
            "idents": sorted(idents), "evidence_idents": ev_idents,
            "flags": flags, "confirmed": confirmed,
            "note": note}
