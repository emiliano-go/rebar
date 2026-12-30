#!/usr/bin/env python3
"""Probe v9 = final candidate: blockquote-aware unwrapping, backtick->backtick
edges (one per verb), plus a prose pass (component-shaped subject + NP object)
for corpora that never use backticks. Prints all edges per repo.

usage: archprobe9.py <repo-root> [max-files]
"""
# rebar layout: the network lives in model/
from core_py.loud import fell_back as _fell_back
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "model"))
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ingest

VERBS = ("watches|monitors|observes|sees|feeds|fed to|calls|invokes|uses|"
         "triggers|primes|correlates|owns|manages|drives|produces|emits|sends|"
         "reads|writes|tracks|indexes|scores|filters|routes|stores|serves|"
         "exposes|queries|remembers|recogni[sz]es|detects|scans|collects|"
         "aggregates|normalizes|parses|decodes|validates|reports|logs|pins|"
         "replaces|wraps|wired to|built on|builds on|depends on|"
         "maps to|talks to|reports to|delegates to|extends|launches|"
         "streams|cuts|carries|handles|mediates|bridges|implements")
VERB_RE = re.compile(r"\b(" + VERBS + r")\b", re.I)
CODEISH = re.compile(r"^[A-Za-z_][A-Za-z0-9_.:-]{0,39}$")
MD_STRUCT = re.compile(r"^(?:#{1,6}\s|[-*>|]\s|\d+[.)]\s|```|\||!\[)")
PRONOUN = re.compile(r"\b(?:it|they|he|she|we|you|this|that|these|those)\s*$", re.I)
BREAKER = re.compile(r"[.!?;:]")
NOT_COMP = {"none", "true", "false", "int", "str", "bool", "self", "cls",
            "list", "dict", "float", "null", "yes", "no"}
CLAUSE = ("that|which|who|whom|when|because|while|so|if|but|and|or|how|what|"
          "why|whether|before|after|during|across|against|between|with|"
          "without|from|into|onto|to|for|as|by|on|at|in|over|under|than|"
          "then|once|where")
W = r"(?!%s)[a-z][a-z0-9_-]*" % CLAUSE
NP = r"(?:(?:the|a|an|its)\s+)?(?:%s(?:\s+(?:of\s+)?%s){0,3})" % (W, W)
PROSE_SUBJ = (r"(?:[A-Z][a-z0-9]+(?:[ _-][A-Za-z0-9]+)*|[A-Z]{2,}[0-9]*|"
              r"[A-Z]0*\d{1,4}|[A-Z](?=[\s,.:]))")
PROSE_REL = re.compile(
    r"(?:^|[.!?]\s+|\n)"
    r"(?P<a>" + PROSE_SUBJ + r")\s+"
    r"(?P<v>" + VERBS + r")\s+"
    r"(?P<b>" + NP + r")")
PROSE_COMPONENT = re.compile(
    r"(?:[A-Z]0*\d{1,4}|[A-Z]{2,}[0-9]*|[A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]+)+|"
    r"[A-Z]-series|[A-Z])")
ART = re.compile(r"^(?:the|a|an|its)\s+", re.I)


def sentences(txt):
    paras, buf = [], ""
    for ln in txt.split("\n"):
        st = re.sub(r"^>\s?", "", ln.strip())   # blockquote content is prose
        if not st or MD_STRUCT.match(st):
            if buf:
                paras.append(buf)
            buf = ""
            continue
        buf = (buf + " " + st).strip() if buf else st
    if buf:
        paras.append(buf)
    out = []
    for p in paras:
        for s in re.split(r"(?<=[.!?;])\s+", p):
            s = s.strip()
            if s:
                out.append(s)
    return out


def mentions_in(s):
    out = []
    for m in re.finditer(r"`([^`\n]{1,40})`", s):
        name = m.group(1).strip()
        if "/" in name or not CODEISH.fullmatch(name) \
                or name.lower() in NOT_COMP:
            continue
        out.append((m.start(1), m.end(1), name))
    return out


def _clean_gap(g):
    """The gap between two mentions, with other code spans removed: our own
    closing tick opens the gap, the object's opening tick closes it, and file
    paths inside the gap must not look like sentence breakers."""
    if g.startswith("`"):
        g = g[1:]
    if g.endswith("`"):
        g = g[:-1]
    return re.sub(r"`[^`]*`", " ", g)


def backtick_edges(s):
    """backtick->backtick: one edge per verb, nearest mentions around it."""
    out = []
    ms = mentions_in(s)
    if len(ms) < 2:
        return out
    for v in VERB_RE.finditer(s):
        subj = None
        for p0, p1, name in reversed(ms):
            if p1 <= v.start():
                gap = _clean_gap(s[p1:v.start()])
                if len(gap) <= 50 and not BREAKER.search(gap) \
                        and not PRONOUN.search(gap):
                    subj = name
                break
        if subj is None:
            continue
        obj = None
        for p0, p1, name in ms:
            if p0 >= v.end():
                gap = _clean_gap(s[v.end():p0])
                if len(gap) <= 40 and not BREAKER.search(gap) \
                        and not re.search(r"\b(?:that|which|who)\b", gap):
                    obj = name
                break
        if obj is None or obj.lower() == subj.lower():
            continue
        out.append((subj, v.group(1).lower(), obj))
    return out


def prose_edges(s):
    """Component-shaped subject + NP object (the trustsight style)."""
    out = []
    for m in PROSE_REL.finditer(s):
        a = ART.sub("", m.group("a").strip())
        b = re.sub(r"\s+", " ", ART.sub("", m.group("b").strip()))
        if not a or not b or len(b) < 3 or b.lower() == a.lower():
            continue
        if len(b.split()) > 5:
            continue
        if not PROSE_COMPONENT.fullmatch(a):
            continue
        out.append((a, m.group("v").lower(), b))
    return out


def extract_edges(txt):
    edges = []
    txt = re.sub(r"```.*?```", "", txt, flags=re.S)
    for s in sentences(txt):
        if len(s) > 700:
            continue
        for e in backtick_edges(s):
            edges.append(e + (s,))
        for e in prose_edges(s):
            edges.append(e + (s,))
    return edges


def main():
    root = sys.argv[1]
    maxf = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    files = []
    for r, dirs, fs in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in
                   ("node_modules", "target", "dist", "build", "venv", "worktrees",
                    "packaging", "vendor")]
        for f in sorted(fs):
            if not f.startswith(".") and f.endswith((".md", ".txt", ".mdx")):
                files.append(os.path.join(r, f))
    files = sorted(files)[:maxf]
    if not files:
        print("no text files under", root)
        return
    n = 0
    seen = set()
    for path in files:
        try:
            blob, _ = ingest.read_file(path)
        except Exception:
            _fell_back()
            continue
        fn = os.path.relpath(path, root)
        for a, v, b, s in extract_edges(blob.decode("latin-1")):
            k = (a.lower(), v, b.lower())
            if k in seen:
                continue
            seen.add(k)
            n += 1
            print("  %-28s --%-10s--> %-28s [%s]" % (a, v, b, fn))
            print("      ... %s" % s[:140])
    print("root:", os.path.basename(root), "| files:", len(files),
          "| edges:", n)


if __name__ == "__main__":
    main()
