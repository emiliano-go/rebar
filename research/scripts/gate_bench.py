"""gate_bench: does a deterministic catch-all (rustc-style gate) make
copy+rename codegen better?

Three measurements over the fastapi clone-family corpus:
  M1 sensitivity   - of the outputs that parse clean, how many fail the
                     deeper layers (undefined names via pyflakes)?
  M2 selection     - does gate-cleanliness correlate with line recall?
                     If yes, the gate improves codegen by template
                     SELECTION (pick the candidate whose gated output is
                     cleanest), not by rewriting anything.
  M3 ceiling       - the gate cannot add lines: recall is identical with
                     or without it (it is a detector, not a generator).

Run: REBAR_VERIFY_PYTHON=/tmp/rebarboot/bin/python python3 gate_bench.py
"""
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "tool_system"))
import codegate   # noqa: E402
import skeleton   # noqa: E402

DOCS = "/tmp/fastapi/docs_src"


def name_map(tpl, tgt):
    a = tpl.rsplit(".", 1)[0].split("_")
    b = tgt.rsplit(".", 1)[0].split("_")
    if len(a) != len(b) or a == b:
        return {}
    return {x: y for x, y in zip(a, b) if x != y}


def families():
    out = []
    for root, dirs, files in os.walk(DOCS):
        pys = sorted(f for f in files if f.endswith(".py")
                     and f != "__init__.py")
        if 3 <= len(pys) <= 8:
            out.append((os.path.relpath(root, DOCS), root, pys))
    return out


def recall(gen, tgt):
    g = Counter(gen.splitlines())
    t = Counter(tgt.splitlines())
    inter = sum((g & t).values())
    tot = sum(t.values())
    return inter / tot if tot else 0.0


def main():
    os.environ.setdefault("REBAR_VERIFY_PYTHON",
                          "/tmp/rebarboot/bin/python")
    codegate._CACHE.pop("pf", None)
    fams = families()
    rows = []
    for label, root, pys in fams:
        srcs = {}
        for f in pys:
            try:
                srcs[f] = open(os.path.join(root, f), encoding="utf-8").read()
            except OSError:
                pass
        for tpl in pys:
            for tgt in pys:
                if tpl == tgt:
                    continue
                m = name_map(tpl, tgt)
                if not m:
                    continue
                try:
                    gen, _ = skeleton.rename_source(srcs[tpl], m, False, {})
                except Exception:
                    continue
                v = codegate.verify_python(gen)
                rec = recall(gen, srcs[tgt])
                rows.append((label, tpl, tgt, v["parse"],
                             v["undefined"], rec))
    n = len(rows)
    print("pairs measured: %d across %d families" % (n, len(fams)))
    parse_ok = sum(1 for r in rows if r[3] is True)
    undef_ok = sum(1 for r in rows if r[4] is True)
    undef_na = sum(1 for r in rows if r[4] == "na")
    undef_bad = sum(1 for r in rows if r[4] is False)
    print("M1 parse clean:          %d/%d (%.1f%%)"
          % (parse_ok, n, 100 * parse_ok / n))
    print("M1 undefined clean:      %d  flagged: %d  na: %d"
          % (undef_ok, undef_bad, undef_na))

    clean = [r[5] for r in rows if r[4] is True]
    flagged = [r[5] for r in rows if r[4] is False]
    if clean and flagged:
        mc = sum(clean) / len(clean)
        mf = sum(flagged) / len(flagged)
        print("M2 mean recall | gate clean:   %.1f%% (n=%d)"
              % (100 * mc, len(clean)))
        print("M2 mean recall | gate flagged: %.1f%% (n=%d)"
              % (100 * mf, len(flagged)))

    # per-target selection: would picking the gate-cleanest template beat
    # picking the first/random one?
    by_target = defaultdict(list)
    for label, tpl, tgt, p, u, rec in rows:
        by_target[(label, tgt)].append((u, rec))
    first_rec, best_rec, gate_rec = [], [], []
    for key, cands in by_target.items():
        if len(cands) < 2:
            continue
        first_rec.append(cands[0][1])
        best_rec.append(max(c[1] for c in cands))
        clean_c = [c for c in cands if c[0] is True]
        gate_rec.append(max((c[1] for c in clean_c), default=0.0)
                        if clean_c else 0.0)
    if first_rec:
        print("M2 selection: first template %.1f%% | gate-clean choice %.1f%%"
              "| best template %.1f%%"
              % (100 * sum(first_rec) / len(first_rec),
                 100 * sum(gate_rec) / len(gate_rec),
                 100 * sum(best_rec) / len(best_rec)))
    print("GATE-BENCH-DONE")


main()
