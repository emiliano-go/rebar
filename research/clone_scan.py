"""Scan for true clone families: directories whose files are near-duplicates."""
import os
import difflib


def read(p):
    with open(p, encoding="utf-8", errors="replace") as f:
        return f.read()


def top_clone_dirs(root, cap=8):
    dirs_with = []
    for r, ds, fs in os.walk(root):
        ds[:] = [d for d in ds if d not in (".git", "__pycache__",
                                            ".venv", "node_modules")]
        pys = sorted(f for f in fs
                     if f.endswith(".py") and f != "__init__.py")
        if 2 <= len(pys) <= 8:
            dirs_with.append((r, pys))
    scored = []
    for r, pys in dirs_with:
        sims = []
        for i in range(len(pys)):
            for j in range(i + 1, len(pys)):
                a = read(os.path.join(r, pys[i]))
                b = read(os.path.join(r, pys[j]))
                sims.append(difflib.SequenceMatcher(None, a, b).ratio())
        if sims:
            scored.append((max(sims), sum(sims) / len(sims),
                           r, len(pys), pys))
    scored.sort(reverse=True)
    for mx, mn, r, n, pys in scored[:cap]:
        print("%.3f max  %.3f mean  %2d files  %s" % (
            mx, mn, n, r.replace(root, "")))
        print("      %s" % ", ".join(pys))


for root in ["/home/eclipse/Documents/GitHub/dbwarden-org/dbwarden",
             "/home/eclipse/Documents/GitHub/trustsight/trustsight"]:
    print("###", root.split("/")[-1])
    top_clone_dirs(root)
