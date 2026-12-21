#!/usr/bin/env python3
"""Laya checkpoint vs Rebar paraphrase battery: tool-family selection with typed choice.

PRE-REGISTERED (written 2026-12-21 before any battery run):

Task A -- tool selection. State: one battery text. One choice question over
  (a) C6: the six tools the battery exercises (shopping, expenses, meetings,
      meds, books, facts);
  (b) C7: C6 + `none` (the refusal option);
  (c) C34: all 33 registered Rebar tools + `none`.
  Option text: "name: <registry description>. Handles: <first 8 keywords>.
  Fields: <field names>."  Fixed render, not tuned on results.

GO / KILL
  C7  : GO if recall top-1 >= 0.90 AND precision-none >= 0.90.
        KILL if recall <= 0.70 OR precision-none <= 0.70. Otherwise GREY.
  C6  : GO if recall top-1 >= 0.90; KILL if <= 0.70.
  C34 : GO if recall >= 0.85 AND precision-none >= 0.90;
        KILL if recall <= 0.60 OR precision-none <= 0.70.
  Latency (organ budget, CPU, single request): GO <= 0.25 s, KILL > 1.0 s.
  (Rebar's warm answer is ~5 ms; Laya is a candidate extra organ, not the loop.)

Reference: Rebar deterministic routing on the same battery is 169/170 recall
and 18/18 precision (tool_system/paraphrase_results.json).
"""
import json, os, statistics, sys, time
from collections import Counter

import laya

ROOT = "/data/agent-work/wt-laya-research"
BATTERY = "/home/eclipse/Documents/GitHub/rebar/tool_system/paraphrase_battery.json"
REGISTRY = "/home/eclipse/Documents/GitHub/rebar-mcp/tools_registry.json"
OUT = os.path.join(ROOT, "exp", "tool_choice_results.json")

NONE_DESC = ("none: no tool applies. Chit-chat, a poem, translation, a question about the "
             "world, or any request outside every tool's scope.")


def load_registry():
    return {t["name"]: t for t in json.load(open(REGISTRY))["tools"]}


def describe(t):
    fields = ", ".join(t.get("fields", {}))
    kws = ", ".join(t.get("keywords", [])[:8])
    desc = t.get("description", "").strip()
    return ("%s: %s. Handles: %s. Fields: %s." % (t["name"], desc, kws, fields))


def options(names, reg, with_none):
    crit = {n: describe(reg[n]) for n in names}
    if with_none:
        crit["none"] = NONE_DESC
    return {"tool": {"type": "choice",
                     "instructions": ("Which tool should handle this request? "
                                      "Choose none when no tool applies."),
                     "criteria": crit}}


def run(agent, items, q, max_len, head_max_len, batch_size):
    states = [i["text"] for i in items]
    res = agent.predict_batch(states, q, batch_size=batch_size,
                              max_len=max_len, head_max_len=head_max_len)
    return [r["answers"]["tool"] for r in res]


def metrics(items, answers, with_none):
    rec = [i for i, a in zip(items, answers) if i["kind"] == "recall"]
    pre = [i for i, a in zip(items, answers) if i["kind"] != "recall"]
    correct = sum(1 for i, a in zip(rec, [a for i, a in zip(items, answers) if i["kind"] == "recall"])
                  if a["choice"] == i["gold"]["tool"])
    prec_none = sum(1 for i, a in zip(pre, [a for i, a in zip(items, answers) if i["kind"] != "recall"])
                    if a["choice"] == "none") if with_none else None
    top3 = sum(1 for i, a in zip(rec, [a for i, a in zip(items, answers) if i["kind"] == "recall"])
               if i["gold"]["tool"] in sorted(a["probabilities"], key=lambda k: -a["probabilities"][k])[:3])
    conf = [a["confidence"] for a in answers]
    return {"n_recall": len(rec), "recall_top1": round(correct / max(1, len(rec)), 4),
            "recall_top3": round(top3 / max(1, len(rec)), 4),
            "n_precision": len(pre),
            "precision_none": None if prec_none is None else round(prec_none / max(1, len(pre)), 4),
            "mean_confidence": round(statistics.mean(conf), 4),
            "confusion_top": Counter(a["choice"] for a in answers).most_common(8)}


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    reg = load_registry()
    data = json.load(open(BATTERY))["items"]
    # Stable order; a limit takes a prefix for a pilot, the reported run uses all.
    items = data[:limit] if limit else data
    six = ["shopping", "expenses", "meetings", "meds", "books", "facts"]
    configs = [
        ("C6_6tools", six, False, 512, 192),
        ("C7_6tools_none", six, True, 512, 192),
        ("C34_alltools_none", list(reg), True, 1024, 512),
    ]
    print("loadavg before", open("/proc/loadavg").read().strip(), flush=True)
    t0 = time.time()
    agent = laya.load("convaiinnovations/laya", device="cpu")
    load_s = time.time() - t0
    print("load_s", round(load_s, 2), "threads", __import__("torch").get_num_threads(), flush=True)
    results = {"meta": {"laya_version": laya.__version__ if hasattr(laya, "__version__") else "0.6.0",
                        "checkpoint": "convaiinnovations/laya@ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5",
                        "commit": "laya 9b405a99f7b0de710d5bb27ff2621a7f86ef7db6",
                        "python": sys.version.split()[0], "torch": __import__("torch").__version__,
                        "transformers": __import__("transformers").__version__,
                        "load_s": round(load_s, 2), "loadavg": open("/proc/loadavg").read().strip(),
                        "n_items": len(items)},
               "runs": {}}
    for name, names, with_none, max_len, hml in configs:
        q = options(names, reg, with_none)
        print("run", name, "options", len(q["tool"]["criteria"]), flush=True)
        t = time.time()
        ans = run(agent, items, q, max_len, hml, batch_size=8)
        dt = time.time() - t
        m = metrics(items, ans, with_none)
        m.update({"wall_s": round(dt, 2), "s_per_item": round(dt / len(items), 3),
                  "max_len": max_len, "head_max_len": hml})
        print(name, json.dumps(m, default=str), flush=True)
        results["runs"][name] = {"metrics": m,
                                "answers": [{"id": i["id"], "kind": i["kind"],
                                             "gold_tool": i["gold"].get("tool") if i["kind"] == "recall" else None,
                                             "choice": a["choice"], "confidence": a["confidence"],
                                             "p_gold": a["probabilities"].get(i["gold"].get("tool")) if i["kind"] == "recall" else None}
                                            for i, a in zip(items, ans)]}
    # Single-request latency, 12 items, C7, no batching.
    q7 = options(six, reg, True)
    lat = []
    for it in items[:12]:
        t = time.time(); agent.predict(it["text"], q7); lat.append(time.time() - t)
    results["latency_c7_single_s"] = {"median": round(statistics.median(lat), 3),
                                      "p90": round(sorted(lat)[int(0.9 * (len(lat) - 1))], 3),
                                      "min": round(min(lat), 3), "max": round(max(lat), 3),
                                      "loadavg_end": open("/proc/loadavg").read().strip()}
    print("latency C7 single", results["latency_c7_single_s"], flush=True)
    json.dump(results, open(OUT, "w"), indent=1, default=str)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
