"""A/B targeted schema descriptions on fixed BFCL dev turns (retrieval metric)."""
import copy, json, random, re
from collections import Counter

from mt_oracle_ablations import load_entries, dev_rows, _multi_turn_functions, user_text, DATA
from mt_default_agent import MTDefaultAgent
from organ.mt_plan import specs_from_catalogue
from organ.mt_retrieval import retrieve_specs


def _words(name):
    return " ".join(re.findall(r"[A-Za-z0-9]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", str(name))))


def targeted(spec):
    sp = copy.deepcopy(spec)
    props = (sp.get("parameters") or {}).get("properties") or {}
    req = set((sp.get("parameters") or {}).get("required") or [])
    desc = str(sp.get("description") or "")
    lines = [desc, "Use when: " + _words(sp.get("name")) + " " + desc]
    for k, v in props.items():
        if not isinstance(v, dict):
            continue
        role = "required" if k in req else "optional"
        bits = [str(k), role, str(v.get("type") or "")]
        if v.get("description"):
            bits.append(str(v["description"]))
        if v.get("enum"):
            bits.append("allowed: " + ", ".join(map(str, v["enum"])))
        lines.append("Argument " + " ".join(bits))
    if req:
        lines.append("Precondition: supply every required argument from the request or live state.")
    sp["description"] = " ".join(lines)
    return sp


def evaluate(mode, seed=7):
    entries, paths = load_entries(); rows = dev_rows(entries, paths)
    hits = [0, 0, 0]; n = 0
    for cat, entry, poss in rows:
        funcs, holdout = _multi_turn_functions(entry, DATA)
        a = MTDefaultAgent(entry, cat, funcs, holdout)
        specs = specs_from_catalogue(a.catalogue)
        for ti, qs in enumerate(entry["question"]):
            if ti >= len(poss) or not poss[ti]:
                continue
            targets = [m.group(1) for c in poss[ti]
                       if (m := re.match(r"([A-Za-z0-9_]+)\(", str(c)))]
            if not targets:
                continue
            q = user_text({"question": [qs]})
            items = list(specs.items()); random.Random(seed + ti).shuffle(items)
            if mode == "targeted":
                items = [(k, targeted(v)) for k, v in items]
            got = list(retrieve_specs(q, dict(items), top_k=10).keys())
            n += 1
            for j, k in enumerate([1, 3, 10]):
                hits[j] += int(targets[0] in got[:k])
    return {"n": n, "top1": round(hits[0]/n, 3),
            "top3": round(hits[1]/n, 3), "top10": round(hits[2]/n, 3)}


if __name__ == "__main__":
    print(json.dumps({"baseline": evaluate("baseline"),
                      "targeted": evaluate("targeted")}, sort_keys=True))
