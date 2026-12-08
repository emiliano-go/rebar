"""Leave-one-out benchmark for the skeleton graft (deterministic copy+rename).

Protocol: for every ordered pair (template, target) inside a pattern family,
rename the template with the map implied by the two file names (pairwise
segment alignment) and compare the generation against the file a human
actually wrote. The residual - the share of the real file the machine cannot
reproduce - is the honest boundary of copy+replace.

Metrics per pair: parse validity, exact line recall (multiset), byte
similarity (difflib), top-level def recall, dangling references (imported
names that appear nowhere in the repo), latency.

Also runs the novel-name scenario the user would actually invoke
(audit_cmd from check_cmd, suppliers from contacts) and reports what is
missing for the result to be runnable.

Run: python3 skeleton_bench.py
"""
import ast
import difflib
import io
import os
import re
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "tool_system"))
import skeleton  # noqa: E402

D = "/home/eclipse/Documents/GitHub/dbwarden-org/dbwarden"
T = "/home/eclipse/Documents/GitHub/trustsight/trustsight"

FAMILIES = [
    ("db cli/commands (6)", D + "/dbwarden/cli/commands",
     ["check_cmd.py", "generation_cmd.py", "init_cmd.py",
      "migration_cmd.py", "seed_cmd.py", "utils_cmd.py"]),
    ("db commands/ (8)", D + "/dbwarden/commands",
     ["backup.py", "check.py", "extra.py", "history.py",
      "init.py", "merge.py", "perf.py", "plugin_cmd.py"]),
    ("ts pipeline/_ (8)", T + "/src/trustsight/analysis/pipeline",
     ["_analyze.py", "_analyze_helpers.py", "_common.py", "_core.py",
      "_evidence.py", "_resolved.py", "_scan.py", "_tree.py"]),
    ("ts api (4)", T + "/src/trustsight/api",
     ["_models.py", "_reports.py", "client.py", "_validation.py"]),
    ("ts services (5)", T + "/src/trustsight",
     ["buckets.py", "categories.py", "channels.py", "contacts.py",
      "credentials.py"]),
]

REPOS = {"db": D, "ts": T}


def name_map(tpl_name, new_name):
    """Pairwise segment alignment: check_cmd->seed_cmd => {check: seed};
    _analyze->_reports => {analyze: reports}; client->_models => {}."""
    a = tpl_name.rsplit(".", 1)[0].split("_")
    b = new_name.rsplit(".", 1)[0].split("_")
    if len(a) != len(b):
        return {}
    m = {}
    for x, y in zip(a, b):
        if x and y and x != y:
            m[x] = y
    return m


def read(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def toplevel_names(src):
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return set()
    out = set()
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
    return out


def imported_symbols(src):
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for al in n.names:
                out.append(al.name.split(".")[0])
        elif isinstance(n, ast.ImportFrom):
            if n.module:
                out.extend(al.name for al in n.names if al.name != "*")
    return out


def repo_tokens(root):
    toks = set()
    pat = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
    for r, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs
                   if d not in (".git", "__pycache__", ".venv", "node_modules")]
        for f in files:
            if f.endswith(".py"):
                toks.update(pat.findall(read(os.path.join(r, f))))
    return toks


def line_recall(gen, target):
    gc = Counter(gen.splitlines())
    hit = 0
    for ln in target.splitlines():
        if gc.get(ln, 0) > 0:
            gc[ln] -= 1
            hit += 1
    tl = len(target.splitlines())
    return hit / tl if tl else 0.0


def pair_run(tpl_src, tpl_name, tgt_src, tgt_name, tokens):
    m = name_map(tpl_name, tgt_name)
    t0 = time.perf_counter()
    gen, stats = skeleton.rename_source(tpl_src, m)
    ms = (time.perf_counter() - t0) * 1000
    parse_ok = True
    try:
        ast.parse(gen)
    except SyntaxError:
        parse_ok = False
    gn, tn = toplevel_names(gen), toplevel_names(tgt_src)
    def_recall = (len(gn & tn) / len(tn)) if tn else 1.0
    dang = [s for s in imported_symbols(gen)
            if s not in tokens and s not in tn]
    return {
        "map": m, "ms": ms, "parse": parse_ok,
        "lines": line_recall(gen, tgt_src),
        "sim": difflib.SequenceMatcher(None, gen, tgt_src).ratio(),
        "defs": def_recall, "dangling": dang,
        "renamed": sum(stats.values()),
    }


def bench_family(label, folder, names, tokens):
    srcs = {n: read(os.path.join(folder, n)) for n in names}
    rows = []
    for t in names:
        for g in names:
            if t == g:
                continue
            r = pair_run(srcs[t], t, srcs[g], g, tokens)
            r["pair"] = "%s->%s" % (t.replace(".py", ""),
                                    g.replace(".py", ""))
            rows.append(r)
    def mean(k):
        return sum(r[k] for r in rows) / len(rows)
    # best-template-per-target: what a user picking the closest
    # sibling gets, averaged over targets
    targets = {}
    for r in rows:
        tgt = r["pair"].split("->")[1]
        targets.setdefault(tgt, []).append(r["lines"])
    bt = sum(max(v) for v in targets.values()) / len(targets)
    bt_def = {}
    for r in rows:
        tgt = r["pair"].split("->")[1]
        bt_def.setdefault(tgt, []).append(r["defs"])
    btd = sum(max(v) for v in bt_def.values()) / len(bt_def)
    best = max(rows, key=lambda r: r["lines"])
    worst = min(rows, key=lambda r: r["lines"])
    print("\n== %s : %d ordered pairs ==" % (label, len(rows)))
    print("  parse: %d/%d   line recall: %.1f%%   byte sim: %.3f   "
          "def recall: %.1f%%" % (
              sum(r["parse"] for r in rows), len(rows),
              mean("lines") * 100, mean("sim"), mean("defs") * 100))
    print("  BEST-TEMPLATE per target: line recall %.1f%%   def recall %.1f%%"
          % (bt * 100, btd * 100))
    print("  mean latency: %.1f ms   mean dangling refs: %.1f" % (
        mean("ms"), sum(len(r["dangling"]) for r in rows) / len(rows)))
    print("  best : %-34s lines %.1f%%  defs %.0f%%" % (
        best["pair"], best["lines"] * 100, best["defs"] * 100))
    print("  worst: %-34s lines %.1f%%  defs %.0f%%" % (
        worst["pair"], worst["lines"] * 100, worst["defs"] * 100))
    return rows


def novel_run(label, repo_key, tpl_path, text, tokens):
    src = read(tpl_path)
    m = {a.lower(): b.lower() for a, b in skeleton.REN_RE.findall(text)}
    if not m:
        mm = skeleton.GEN_RE.search(text)
        new, tpl = mm.group(1), mm.group(2)
        m = skeleton.derive_map(new, tpl) or name_map(tpl, new)
    gen, stats = skeleton.rename_source(src, m)
    parse_ok = True
    try:
        ast.parse(gen)
    except SyntaxError:
        parse_ok = False
    dang = [s for s in imported_symbols(gen) if s not in tokens]
    print("\n== novel: %s ==" % label)
    print("  map: %s" % m)
    print("  lines: %d   renamed tokens: %d   parse: %s" % (
        len(gen.splitlines()), sum(stats.values()), parse_ok))
    print("  dangling refs (%d): %s" % (len(dang), ", ".join(dang[:12])))


def main():
    toks = {k: repo_tokens(root) for k, root in REPOS.items()}
    for k, root in REPOS.items():
        print("repo token index %s: %d identifiers" % (k, len(toks[k])))
    all_rows = []
    for label, folder, names in FAMILIES:
        key = "db" if "/dbwarden/" in folder else "ts"
        all_rows.extend(bench_family(label, folder, names, toks[key]))
    n = len(all_rows)
    print("\n== OVERALL: %d pairs ==" % n)
    print("  parse: %d/%d (%.0f%%)" % (
        sum(r["parse"] for r in all_rows), n,
        100 * sum(r["parse"] for r in all_rows) / n))
    print("  line recall: %.1f%%   byte sim: %.3f   def recall: %.1f%%" % (
        100 * sum(r["lines"] for r in all_rows) / n,
        sum(r["sim"] for r in all_rows) / n,
        100 * sum(r["defs"] for r in all_rows) / n))
    print("  residual (human-only share, 1 - line recall): %.1f%%" % (
        100 - 100 * sum(r["lines"] for r in all_rows) / n))
    novel_run("audit_cmd from check_cmd", "db",
              D + "/dbwarden/cli/commands/check_cmd.py",
              "generate audit_cmd from check_cmd", toks["db"])
    novel_run("suppliers from contacts", "ts",
              T + "/src/trustsight/contacts.py",
              "generate suppliers from contacts renaming contact to supplier",
              toks["ts"])
    print("\nSKELETON-BENCH-DONE")


if __name__ == "__main__":
    main()
