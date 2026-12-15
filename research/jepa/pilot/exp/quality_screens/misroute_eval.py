#!/usr/bin/env python3
"""Offline evaluation: can a conservative override recover keyword misroutes?

For every query, capture the keyword router's internal hits (via a _route_finish
subclass), classify the winning evidence as weak/strong, and compare with the
semantic route(). No production code is changed by this script.
"""
import json, os, shutil, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
sys.path.insert(0, ROOT)
WORK = tempfile.mkdtemp(prefix="misroute_")
os.makedirs(os.path.join(WORK, "users"), exist_ok=True)
os.environ["REBAR_REGISTRY_FILE"] = os.path.join(WORK, "registry.json")
os.environ["REBAR_DATA_ROOT"] = WORK
os.environ["REBAR_TOTEM"] = "0"
os.environ["REBAR_DECODER"] = "0"
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
import rebartools.tool_ctl as tc  # noqa
shutil.copy(tc.BUNDLED, os.environ["REBAR_REGISTRY_FILE"])
sys.path.insert(0, ROOT)
from core_py.shared_words import _kw_rx  # noqa
from core_py.route_rs import _name_forms_cached  # noqa
import organ.semantic_route as sr  # noqa


class EvalCtl(tc.ToolCtl):
    _last_ev = None

    def _route_finish(self, toks, hits, low):
        res = super()._route_finish(toks, hits, low)
        self._last_ev = {"hits": dict(hits), "toks": list(toks), "low": low,
                         "res": res}
        return res


def kw_with_evidence(ctl, text):
    ctl._last_ev = None
    r = ctl.route(text)
    ev = ctl._last_ev or {"hits": {}, "toks": [], "low": text.lower(), "res": r}
    return r, ev


def evidence_features(ctl, text, ev, tool):
    low = ev.get("low", text.lower())
    t = ctl.tools.get(tool) or {}
    hits = ev.get("hits") or {}
    exact_strong = any(_kw_rx(k).search(low)
                       for k in (t.get("strong_keywords") or ()))
    exact_kw = [k for k in (t.get("keywords") or ()) if _kw_rx(k).search(low)]
    uniq = ctl._distinctive_kws()
    exact_uniq = [k for k in exact_kw if k in uniq]
    name_hit = any(_kw_rx(f).search(low) for f in _name_forms_cached(tool))
    nouns = ((t.get("nouns") or {}).get("specific") or [])
    noun_hit = any(_kw_rx(n).search(low) for n in nouns)
    score = hits.get(tool, 0.0)
    other_scores = {k: v for k, v in hits.items() if k != tool}
    return {"exact_strong": bool(exact_strong), "exact_kw": exact_kw,
            "exact_uniq": exact_uniq, "name_hit": bool(name_hit),
            "noun_hit": bool(noun_hit), "score": score,
            "other_max": max(other_scores.values()) if other_scores else 0.0,
            "hits_n": len(hits)}


def main():
    q = json.load(open(os.path.join(ROOT, "research/jepa/pilot/exp/matrix/t3_queries.json")))
    t3pos = q["positives"]; t3neg = q["negatives"]
    val = [json.loads(l) for l in open(os.path.join(ROOT, "research/jepa/data/val.jsonl")) if l.strip()]
    ctl = EvalCtl(user="u", data=WORK)
    tools = set(ctl.tools)
    texts = [r["text"] for r in t3pos] + [r["text"] for r in t3neg] + [r["text"] for r in val]
    kw, evs = [], []
    for t in texts:
        r, ev = kw_with_evidence(ctl, t)
        kw.append(r); evs.append(ev)
    print("keyword route computed", len(texts), flush=True)
    # route_many > CACHE_SIZE distinct norms reads results back from the
    # bounded _CACHE after eviction, so call it in cache-safe chunks here
    sem = []
    for start in range(0, len(texts), 256):
        sem.extend(sr.route_many(texts[start:start + 256], tools=tools, batch_size=8))
    print("semantic route computed", len(texts), flush=True)

    n1 = len(t3pos); n2 = n1 + len(t3neg)
    sets = {
        "t3_pos": list(range(0, n1)),
        "t3_neg": list(range(n1, n2)),
        "val_pos": list(range(n2, n2 + len(val))),
        "val_neg": [],
    }
    off = n2
    # val rows may be positive or negative by intent
    vpos_idx = [off + i for i, r in enumerate(val) if r.get("intent") != "none"]
    vneg_idx = [off + i for i, r in enumerate(val) if r.get("intent") == "none"]
    sets["val_pos"] = vpos_idx; sets["val_neg"] = vneg_idx

    choices = {
        "A_no_strong_or_name": lambda F: not (F["exact_strong"] or F["name_hit"]),
        "B_not_exact_strong_name_uniq": lambda F: not (
            F["exact_strong"] or F["name_hit"] or F["exact_uniq"]),
        "C_no_exact_at_all": lambda F: not (
            F["exact_strong"] or F["name_hit"] or F["exact_kw"]),
        "D_no_strong_or_name_and_single_hit": lambda F: (
            not (F["exact_strong"] or F["name_hit"]) and F["hits_n"] <= 1),
    }

    # baseline stats per set
    def kw_tool(x):
        return x if isinstance(x, str) else None

    report = {"sets": {}, "override_grid": {}}
    for sname, idx in sets.items():
        rows = [r for i, r in zip(range(len(texts)), texts) if False]
        n = len(idx)
        kw_routed = 0; kw_correct = 0; sem_routed = 0
        weak_counts = {k: 0 for k in choices}
        weak_on_routed = {k: 0 for k in choices}
        gold_map = []
        for pos_i, i in enumerate(idx):
            if sname.startswith("t3"):
                r = t3pos[i] if sname == "t3_pos" else t3neg[i - n1]
                gold = r["tool"] if sname == "t3_pos" else None
                text_i = i
            else:
                r = val[i - n2]
                gold = r["tool"] if r.get("intent") != "none" else None
                text_i = i
            kt = kw_tool(kw[text_i])
            if kt is not None:
                kw_routed += 1
                if gold is not None and kt == gold:
                    kw_correct += 1
                F = evidence_features(ctl, texts[text_i], evs[text_i], kt)
                for cname, fn in choices.items():
                    if fn(F):
                        weak_counts[cname] += 1
            gold_map.append((gold, kt))
            if isinstance(sem[text_i], dict):
                sem_routed += 1
        report["sets"][sname] = {"n": n, "kw_routed": kw_routed,
                                 "kw_correct": kw_correct,
                                 "sem_routed": sem_routed,
                                 "weak_on_kw_routed": weak_counts}

    # evaluate override grid
    base_lookup = {}
    for sname, idx in sets.items():
        for i in idx:
            if sname.startswith("t3"):
                r = t3pos[i] if sname == "t3_pos" else t3neg[i - n1]
                gold = r["tool"] if sname == "t3_pos" else None
            else:
                r = val[i - n2]
                gold = r["tool"] if r.get("intent") != "none" else None
            base_lookup[i] = (sname, gold)

    for cname, fn in choices.items():
        for conf_t in (0.6, 0.75, 0.85, 0.95):
            for marg_t in (0.2, 0.4, 0.6, 0.8):
                key = f"{cname}|c{conf_t}|m{marg_t}"
                stats = {s: {"rec": 0, "lost": 0, "override": 0, "fr_new": 0} for s in sets}
                for i in range(len(texts)):
                    kt = kw_tool(kw[i])
                    if kt is None:
                        continue
                    sname, gold = base_lookup[i]
                    if sname not in sets:
                        continue
                    st = stats[sname]
                    F = evidence_features(ctl, texts[i], evs[i], kt)
                    if not fn(F):
                        continue
                    sres = sem[i]
                    if not isinstance(sres, dict):
                        continue
                    st_tool = sres.get("tool")
                    if st_tool == kt:
                        continue
                    conf = float(sres.get("confidence", 0.0) or 0.0)
                    marg = float(sres.get("margin", 0.0) or 0.0)
                    if conf < conf_t or marg < marg_t:
                        continue
                    st["override"] += 1
                    if gold is None:
                        st["fr_new"] += 1  # still routed, was already false-route if kw routed
                    else:
                        base_ok = (kt == gold)
                        new_ok = (st_tool == gold)
                        if new_ok and not base_ok:
                            st["rec"] += 1
                        if base_ok and not new_ok:
                            st["lost"] += 1
                report["override_grid"][key] = stats
    # summarize best grid rows by recovery on t3_pos and losses on val_pos
    rows = []
    for key, st in report["override_grid"].items():
        rows.append({"key": key,
                     "t3_rec": st["t3_pos"]["rec"],
                     "t3_ov": st["t3_pos"]["override"],
                     "val_ov": st["val_pos"]["override"],
                     "val_lost": st["val_pos"]["lost"],
                     "val_rec": st["val_pos"]["rec"],
                     "t3neg_fr": st["t3_neg"]["fr_new"],
                     "valneg_fr": st["val_neg"]["fr_new"]})
    rows.sort(key=lambda x: (-x["t3_rec"] - x["val_rec"], x["val_lost"]))
    report["top_rows"] = rows[:20]
    out = os.path.join(HERE, "misroute_eval.json")
    json.dump(report, open(out, "w"), indent=1)
    print(json.dumps({"sets": report["sets"], "top_rows": rows[:12]}, indent=1))


if __name__ == "__main__":
    main()
