"""Structural threshold analyzer for the copy+rename machine.

Question: given example code and a target codebase, when can a pure
copy+rename machine adapt the example into the target?

Mechanism-level answer, made measurable: a target line is reachable by
copy+rename iff some template line is IDENTICAL after normalization
(identifiers -> ID, string literals -> S, numbers -> N, keywords kept).
Lines that only differ by names/values are "renamable-only" (reachable);
lines with no normalized match anywhere in the pool are "structural"
(the closed residual - no volume of examples converts them).

Usage: python3 adapt_threshold.py
"""
import os
import re
from collections import Counter

PY_KW = set(
    "def return import from as class if elif else for while try except with "
    "in not and or is None True False async await pass raise lambda global "
    "nonlocal yield assert break continue del finally".split())
JS_KW = set(
    "const let var function return import from export default if else for "
    "while do switch case break continue new class extends async await try "
    "catch finally throw typeof instanceof in of delete void yield this "
    "super static get set".split())
KW = PY_KW | JS_KW

STR = re.compile(r"(['\"`])(?:\\.|(?!\1).)*\1")
NUM = re.compile(r"\b\d+(\.\d+)?\b")
IDCHUNK = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*")


def canon(line):
    s = line.strip()
    s = STR.sub("S", s)
    s = NUM.sub("N", s)
    s = IDCHUNK.sub(
        lambda m: m.group(0) if m.group(0) in KW else "ID", s)
    return re.sub(r"\s+", " ", s)


def lines_of(path):
    """(raw, canon) per line, skipping blank and comment-only lines."""
    out = []
    for ln in open(path, encoding="utf-8", errors="replace"):
        c = canon(ln)
        if c and not c.startswith(("#", "//")):
            out.append((ln.strip(), c))
    return out


def pair_metrics(tpl, tgt):
    """Decompose the target lines against one template:
    raw recall (byte-identical lines), canon recall (structure-identical),
    renamable-only (structure matches, names differ - reachable by rename),
    structural residual (no structural match - closed to copy+rename)."""
    T, G = lines_of(tpl), lines_of(tgt)
    traw = Counter(l for l, _ in T)
    tc = Counter(c for _, c in T)
    graw = Counter(l for l, _ in G)
    gc = Counter(c for _, c in G)
    raw = sum((traw & graw).values())
    cn = sum((tc & gc).values())
    n = max(1, len(G))
    return {
        "target_lines": len(G),
        "raw_recall": raw / n,
        "canon_recall": cn / n,
        "renamable_only": (cn - raw) / n,
        "structural_residual": 1 - cn / n,
    }


def pool_ceiling(targets, pool):
    """With EVERY template line available (maximal context), the fraction
    of target lines that are structurally present somewhere - the hard
    ceiling for any copy+rename machine, however good its dispatch."""
    pc = Counter()
    for p in pool:
        pc.update(c for _, c in lines_of(p))
    for t in targets:
        G = lines_of(t)
        gc = Counter(c for _, c in G)
        hit = sum((pc & gc).values())
        yield t, hit / max(1, len(G)), len(G)


def main():
    fastapi = "/tmp/fastapi"
    vite = "/tmp/vite/packages/create-vite"
    flask = "/tmp/flask"

    pairs = [
        ("cross-framework backend",
         os.path.join(fastapi, "docs_src/bigger_applications/app/routers/users.py"),
         os.path.join(flask, "examples/tutorial/flaskr/blog.py")),
        ("same idiom (react vs react-ts)",
         os.path.join(vite, "template-react/src/App.jsx"),
         os.path.join(vite, "template-react-ts/src/App.tsx")),
        ("cross-idiom frontend (vue -> react)",
         os.path.join(vite, "template-vue/src/App.vue"),
         os.path.join(vite, "template-react/src/App.jsx")),
        ("cross-idiom frontend (svelte -> react)",
         os.path.join(vite, "template-svelte/src/App.svelte"),
         os.path.join(vite, "template-react/src/App.jsx")),
        ("fastapi clone family (users -> items)",
         os.path.join(fastapi, "docs_src/bigger_applications/app/routers/users.py"),
         os.path.join(fastapi, "docs_src/bigger_applications/app/routers/items.py")),
    ]
    print("%-38s %6s %8s %8s %10s %10s" % (
        "pair", "lines", "raw", "canon", "renamable", "structural"))
    for name, tpl, tgt in pairs:
        m = pair_metrics(tpl, tgt)
        print("%-38s %6d %7.1f%% %7.1f%% %9.1f%% %9.1f%%" % (
            name, m["target_lines"], 100 * m["raw_recall"],
            100 * m["canon_recall"], 100 * m["renamable_only"],
            100 * m["structural_residual"]))

    # context ceiling: every framework idiom available as examples
    apps = {
        "react": os.path.join(vite, "template-react/src/App.jsx"),
        "vue": os.path.join(vite, "template-vue/src/App.vue"),
        "svelte": os.path.join(vite, "template-svelte/src/App.svelte"),
        "solid": os.path.join(vite, "template-solid/src/App.jsx"),
        "preact": os.path.join(vite, "template-preact/src/App.jsx"),
        "qwik": os.path.join(vite, "template-qwik/src/app.jsx"),
        "lit": os.path.join(vite, "template-lit/src/my-element.js"),
        "vanilla": os.path.join(vite, "template-vanilla/src/counter.js"),
        "preact": os.path.join(vite, "template-preact/src/app.jsx"),
        "react-ts": os.path.join(vite, "template-react-ts/src/App.tsx"),
    }
    pool = list(apps.values())
    print("\ncontext ceiling - target App vs ALL other idioms in the pool:")
    for name, path in apps.items():
        others = [p for p in pool if p != path]
        for _t, ceiling, n in pool_ceiling([path], others):
            print("  %-8s %4d lines  ceiling %5.1f%%  closed %5.1f%%" % (
                name, n, 100 * ceiling, 100 * (1 - ceiling)))

    # idiom isolation: does VOLUME of wrong-idiom examples substitute for
    # ONE idiom-matching example? react's ceiling with react-ts in the pool
    # vs without (pool = 7 wrong-idiom templates).
    twin = {"react": "react-ts", "react-ts": "react"}
    print("\nidiom isolation - react target, pool variants:")
    for label, poolvar in (
            ("with react-ts twin", pool),
            ("7 wrong-idiom templates only",
             [p for n_, p in apps.items()
              if n_ not in ("react", "react-ts")])):
        for _t, ceiling, n in pool_ceiling(
                [apps["react"]], [p for p in poolvar
                                  if p != apps["react"]]):
            print("  %-28s %4d lines  ceiling %5.1f%%  closed %5.1f%%" % (
                label, n, 100 * ceiling, 100 * (1 - ceiling)))

    # backend context ceiling: flaskr routes vs the whole fastapi docs_src
    docs = []
    for root, _d, fs in os.walk(os.path.join(fastapi, "docs_src")):
        for f in fs:
            if f.endswith(".py"):
                docs.append(os.path.join(root, f))
    flaskr = [
        os.path.join(flask, "examples/tutorial/flaskr/blog.py"),
        os.path.join(flask, "examples/tutorial/flaskr/auth.py"),
    ]
    print("\nbackend ceiling - flaskr routes vs ALL fastapi docs_src files:")
    for t, ceiling, n in pool_ceiling(flaskr, docs):
        print("  %-24s %4d lines  ceiling %5.1f%%  closed %5.1f%%" % (
            os.path.basename(t), n, 100 * ceiling, 100 * (1 - ceiling)))


if __name__ == "__main__":
    main()
