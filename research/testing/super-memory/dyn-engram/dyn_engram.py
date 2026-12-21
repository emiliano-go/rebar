#!/usr/bin/env python3
"""Dynamic Engram port (recall + count memory + pointer copy) on saved LME rows.

No weight changes: the store is text, the count memory is built per question,
and the pointer copies a span out of the store.  See PRE-REGISTRATION.md.
"""
import collections
import json
import math
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tool_system"))

import longmemeval_run as L  # noqa: E402
import lme_judge as J  # noqa: E402

DATA = "/data/agent-work/lme-semantic-results/sem-final.json"
DOCS = "/data/agent-work/tmp/sem-final-work"
OUT = os.path.join(HERE, "results.json")

TOK = re.compile(r"[A-Za-z0-9]+")
STOP = set("""a an the and or but if then else of to in on at for with by from as is are was were be been being
it its this that these those i me my we our you your he she they them his her their do does did done have has had
not no yes so just very can could would should will may might must about into over under again more most less least
what which who whom whose when where why how many much long old new first last next other same such own only also
there here than too s t""".split())
NUMWORD = set("zero one two three four five six seven eight nine ten eleven twelve "
              "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty "
              "thirty forty fifty sixty seventy eighty ninety hundred thousand million".split())


def read_store(index):
    path = os.path.join(DOCS, "qa_%04d" % index, "docs")
    parts = []
    for fn in sorted(os.listdir(path)):
        with open(os.path.join(path, fn), errors="ignore") as fh:
            parts.append(fh.read())
    return "\n".join(parts)


def tokenize(text):
    return [(m.group(0).lower(), m.start(), m.end()) for m in TOK.finditer(text)]


def span_text(text, toks, lo, hi):
    """Original text of token range [lo, hi)."""
    if lo >= hi:
        return ""
    return text[toks[lo][1]:toks[hi - 1][2]].strip()


# ---------------------------------------------------------------- V1 exact
def v1_copy(text, toks, q):
    """Longest contiguous question n-gram in the store, count-memory continuation."""
    words = [t[0] for t in toks]
    pos = {}
    for i, w in enumerate(words):
        pos.setdefault(w, []).append(i)
    q = [w for w in q]
    best = None
    for n in range(min(6, len(q)), 1, -1):
        occ = []
        for s in range(len(q) - n + 1):
            gram = tuple(q[s:s + n])
            for i in pos.get(gram[0], ()):
                if tuple(words[i:i + n]) == gram:
                    occ.append(i)
        if occ:
            best = (n, occ)
            break
    if not best:
        return "", 0
    n, occ = best
    counts = {}
    for k in range(1, 5):
        c = collections.Counter()
        for i in occ:
            cont = tuple(words[i + n:i + n + k])
            if len(cont) == k:
                c[cont] += 1
        counts[k] = c
    top = counts[1].most_common(1)
    if not top or top[0][1] < 2:
        return "", 0
    support = top[0][1]
    length = 1
    for k in range(2, 5):
        cand = counts[k].most_common(1)
        if cand and cand[0][1] >= 2 and cand[0][0][:1] == top[0][0]:
            length = k
        else:
            break
    i = occ[0]
    return span_text(text, toks, i + n, i + n + length), support


# ---------------------------------------------------------------- V2 window
def answer_shape(question):
    q = question.lower()
    if re.search(r"\bhow (many|much|long|old)\b|\bnumber of\b|\bdays?\b|\bweeks?\b|\bmonths?\b|\byears?\b", q):
        return "num"
    if re.search(r"\bwhen\b|\bwhat date\b|\bhow long ago\b|\bwhat day\b", q):
        return "time"
    return "ent"


def v2_window(text, toks, q, question):
    """Best question-content window, then an answer-shaped span near it."""
    words = [t[0] for t in toks]
    freq = collections.Counter(words)
    content = []
    for w in q:
        if w not in STOP and len(w) > 1 and w not in content:
            content.append(w)
    if not content:
        return "", 0
    weight = {w: math.log(1.0 + len(words) / (1.0 + freq[w])) for w in content}
    qset = set(content)
    W = 20
    best = (-1.0, 0)
    for s in range(0, max(1, len(words) - W + 1), 5):
        present = qset.intersection(words[s:s + W])
        score = sum(weight[w] for w in present)
        if score > best[0]:
            best = (score, s)
    score, s = best
    if score <= 0:
        return "", 0
    lo, hi = max(0, s - 60), min(len(words), s + W + 80)
    shape = answer_shape(question)
    if shape in ("num", "time"):
        cands = []
        for i in range(lo, hi):
            w = words[i]
            if w.isdigit() or w in NUMWORD:
                j = i + 1
                while j < hi and (words[j] in NUMWORD or words[j] in
                                  ("days", "day", "weeks", "week", "months", "month",
                                   "years", "year", "hours", "hour", "minutes", "minute",
                                   "ago", "old")):
                    j += 1
                cands.append((abs(i - s), -(j - i), i, j))
        if not cands:
            return "", 0
        cands.sort()
        _, _, i, j = cands[0]
        return span_text(text, toks, i, j), int(score)
    # entity: capitalised runs in the original text inside the neighbourhood
    seg_lo, seg_hi = toks[lo][1], toks[hi - 1][2]
    seg = text[seg_lo:seg_hi]
    runs = []
    for m in re.finditer(r"(?:[A-Z][A-Za-z0-9'&.-]*(?:\s+(?:of|the|and|[A-Z][A-Za-z0-9'&.-]*)){0,4})", seg):
        s0 = m.group(0).strip()
        if not s0 or s0.lower() in STOP:
            continue
        if s0.lower().split()[0] in qset:
            continue
        runs.append((abs(seg_lo + m.start() - toks[s][1]), -len(s0), s0))
    if not runs:
        return "", 0
    runs.sort()
    return runs[0][2], int(score)


def main():
    with open(DATA) as fh:
        rows = json.load(fh)["rows"]
    rows = [r for r in rows if not r["abst"]]
    backend = J.make_backend("local")
    harness = J.JudgeHarness(backend)
    out = []
    t_read = t_match = 0.0
    for n, r in enumerate(rows):
        t0 = time.time()
        text = read_store(r["index"])
        t1 = time.time()
        toks = tokenize(text)
        q = [m.group(0).lower() for m in TOK.finditer(str(r["question"]))]
        a1, s1 = v1_copy(text, toks, q)
        a2, s2 = v2_window(text, toks, q, str(r["question"]))
        t2 = time.time()
        t_read += t1 - t0
        t_match += t2 - t1
        rec = dict(r)
        rec["v1"], rec["v1_support"] = a1, s1
        rec["v2"], rec["v2_score"] = a2, s2
        out.append(rec)
        if (n + 1) % 100 == 0:
            print("row %d/%d read %.1fs match %.1fs" % (n + 1, len(rows), t_read, t_match),
                  flush=True)
    variants = {
        "base": lambda r: r["pred"],
        "v1": lambda r: r["v1"],
        "v2": lambda r: r["v2"],
        "base->v1": lambda r: r["v1"] or r["pred"],
        "base->v2": lambda r: r["v2"] or r["pred"],
    }
    summary = {}
    for name, fn in variants.items():
        judged_rows = []
        for r in out:
            rr = dict(r)
            rr["pred"] = fn(r)
            em, f1 = L.em_f1(rr["pred"], [rr["gold"]])
            em_alt, f1_alt = L.em_f1(rr["pred"], L.gold_refs(rr["gold"]))
            rr["em"], rr["f1"] = em, f1
            rr["em_alt"], rr["f1_alt"] = em_alt, f1_alt
            judged_rows.append(rr)
        judged, jsum = J.judge_rows(judged_rows, harness)
        over = [r for r in judged if fn(r) != r["pred"]]
        summary[name] = {
            "n": len(judged),
            "em": sum(r["em"] for r in judged) / len(judged),
            "f1": sum(r["f1"] for r in judged) / len(judged),
            "em_alt": sum(r["em_alt"] for r in judged) / len(judged),
            "f1_alt": sum(r["f1_alt"] for r in judged) / len(judged),
            "judge": jsum["answerable"]["accuracy"],
            "judge_correct": jsum["answerable"]["correct"],
            "answered": sum(1 for r in judged if str(r["pred"]).strip()),
            "nonempty": sum(1 for r in judged if str(fn(r)).strip()),
        }
    summary["timing"] = {
        "rows": len(out),
        "read_s_per_row": t_read / len(out),
        "match_ms_per_row": 1000.0 * t_match / len(out),
    }
    with open(OUT, "w") as fh:
        json.dump({"summary": summary, "rows": [
            {k: r.get(k) for k in ("index", "qid", "type", "question", "gold", "pred",
                                   "v1", "v1_support", "v2", "v2_score", "em", "f1",
                                   "em_alt", "f1_alt")} for r in out]}, fh, indent=1)
    print(json.dumps(summary, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
