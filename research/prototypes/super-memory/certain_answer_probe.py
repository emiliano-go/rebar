#!/usr/bin/env python3
"""Certain-answer memory probe (CAM).

Treats the saved imprint as a set of possibly conflicting facts. Computes
preferred maximal consistent subsets (repairs) under authority/confidence, then
the certain answers (intersection over preferred repairs) and possible answers
(union). Gold is used only for scoring.

If gold is often in the certain set, a consistency-based answer former could
raise precision without a hard authority gate. If gold is only in the possible
set, the answer must be qualified.

CPU only, stdlib. Writes certain-answer-probe.json.
"""
import itertools
import json
import re
from collections import defaultdict
from pathlib import Path

MAIN = Path("/home/eclipse/Documents/GitHub/rebar")
ROWS = MAIN / "research/lme_llm_judge/qa_bench_main_full_local.json"
IMP = Path("/data/agent-work/tmp/lme_qa_llm_judge_full")
OUT = Path("/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/certain-answer-probe.json")

STOP = set("""a an the i me my we our you your it its this that these those is are was were be been
to of in on at for from with and or but do does did have has had how many number much what which who
when where why can could should would will just about into over under more most some any all""".split())


def stem(w):
    w = w.lower()
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > 4 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def content(q):
    return {stem(w) for w in re.findall(r"[a-z]+", q.lower()) if w not in STOP and len(w) > 2}


def normv(v):
    v = str(v).lower().strip()
    v = re.sub(r"[^a-z0-9 ]+", " ", v)
    return re.sub(r"\s+", " ", v).strip()


def values_match(gold, value):
    g, v = normv(gold), normv(value)
    if not g or not v:
        return False
    if g == v or g in v or v in g:
        return True
    gn, vn = re.findall(r"\d+(?:\.\d+)?", g), re.findall(r"\d+(?:\.\d+)?", v)
    return bool(gn and vn and set(gn) & set(vn))


def max_weight_independent(adj, weight):
    """Exact for small components, greedy beyond 14 nodes."""
    nodes = list(adj)
    if len(nodes) > 14:
        chosen, blocked = [], set()
        for n in sorted(nodes, key=lambda x: -weight[x]):
            if n not in blocked:
                chosen.append(n)
                blocked |= adj[n] | {n}
        return chosen
    best, best_w = [], -1.0
    for r in range(len(nodes), 0, -1):
        for comb in itertools.combinations(nodes, r):
            s = set(comb)
            if any(adj[a] & s for a in s):
                continue
            w = sum(weight[a] for a in s)
            if w > best_w:
                best, best_w = list(comb), w
        if best and best_w >= 0:
            break
    return best


def main():
    rows = json.loads(ROWS.read_text())["rows"]
    out = []
    for r in rows:
        p = IMP / f"qa_{r['index']:04d}" / "data/users/default/imprint.json"
        if not p.exists():
            continue
        imp = json.loads(p.read_text())
        words = content(r["question"])
        sel = []
        for e in imp.get("entries", []):
            blob = f"{e.get('key','')} {e.get('value','')} {e.get('text','')}".lower()
            if content(blob) & words:
                sel.append(e)
        if not sel:
            out.append({"qid": r["qid"], "type": r["type"], "gold": r["gold"], "pred": r["pred"],
                        "em": r["em"], "n": 0, "certain": [], "possible": [],
                        "gold_certain": False, "gold_possible": False})
            continue
        # conflict graph: same key different value, or explicit conflict_with
        idx = {e.get("id"): i for i, e in enumerate(sel)}
        adj = {i: set() for i in range(len(sel))}
        bykey = defaultdict(list)
        for i, e in enumerate(sel):
            bykey[e.get("key")].append(i)
            for other in e.get("conflict_with", []) or []:
                if other in idx:
                    adj[i].add(idx[other]); adj[idx[other]].add(i)
        for _, group in bykey.items():
            for a, b in itertools.combinations(group, 2):
                if normv(sel[a].get("value")) != normv(sel[b].get("value")):
                    adj[a].add(b); adj[b].add(a)
        # components
        seen, comps = set(), []
        for i in adj:
            if i in seen:
                continue
            stack, comp = [i], set()
            while stack:
                x = stack.pop()
                if x in comp:
                    continue
                comp.add(x); seen.add(x); stack.extend(adj[x] - comp)
            comps.append(comp)
        weight = {i: float(sel[i].get("confidence") or .5) + .1 * float(sel[i].get("importance") or .5)
                  for i in adj}
        # preferred repair per component = max-weight independent set
        certain, possible = set(), set()
        for comp in comps:
            sub = {i: adj[i] & comp for i in comp}
            chosen = set(max_weight_independent(sub, weight))
            vals = {normv(sel[i].get("value")) for i in comp}
            possible |= vals
            if len(chosen) == len(comp) or len({normv(sel[i].get("value")) for i in chosen}) == 1:
                certain |= {normv(sel[i].get("value")) for i in chosen}
        gold = r["gold"]
        out.append({"qid": r["qid"], "type": r["type"], "gold": gold, "pred": r["pred"],
                    "em": r["em"], "n": len(sel), "certain": sorted(certain)[:20],
                    "possible": sorted(possible)[:20],
                    "gold_certain": any(values_match(gold, v) for v in certain),
                    "gold_possible": any(values_match(gold, v) for v in possible)})
    n = len(out)
    print("rows", n)
    print("gold in certain", round(sum(x["gold_certain"] for x in out) / n, 4))
    print("gold in possible", round(sum(x["gold_possible"] for x in out) / n, 4))
    print("gold possible not certain", round(sum(x["gold_possible"] and not x["gold_certain"] for x in out) / n, 4))
    print("baseline EM", round(sum(x["em"] for x in out) / n, 4))
    for typ in sorted({x["type"] for x in out}):
        xs = [x for x in out if x["type"] == typ]
        print(f"{typ:28s} n={len(xs):3d} certain={sum(x['gold_certain'] for x in xs)/len(xs):.3f} "
              f"possible={sum(x['gold_possible'] for x in xs)/len(xs):.3f} EM={sum(x['em'] for x in xs)/len(xs):.3f}")
    OUT.write_text(json.dumps({"rows": out}, indent=1))
    print("->", OUT)


if __name__ == "__main__":
    main()
