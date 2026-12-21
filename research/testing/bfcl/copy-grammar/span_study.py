#!/usr/bin/env python3
"""C2 representability: can a copy-span + schema-template alphabet cover the
official BFCL gold arguments?

For every gold alternative of every argument in the six categories that ship
official possible-answer files, the best representation is recorded:

  span      the value is a substring of the turn under the checker's own
            string standardization (bfcl_eval.ast_checker.standardize_string)
  template  the value is a schema-derived literal (enum, default, boolean)
  join      the value is a concatenation of span/template parts whose parts
            appear in order in the turn
  canon     a verified canonicalizer (transforms.py) maps a turn span to the
            value
  canon_weak  the city gazetteer (world knowledge, no witness)
  free      none of the above: needs free bytes

No gold is read by the grammar: alternatives are only compared afterwards.
Run with the BFCL venv:
  /data/agent-work/bfcl-venv/bin/python span_study.py
"""
import json
import os
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import transforms as X  # noqa: E402

DEFAULT_DATA = ("/data/agent-work/bfcl-venv/lib/python3.14/"
                "site-packages/bfcl_eval/data")
DATA = os.environ.get("BFCL_OFFICIAL_DATA", DEFAULT_DATA)
CATS = ["simple", "multiple", "parallel", "parallel_multiple", "java",
        "javascript"]
LEVELS = ["span", "template", "join", "canon", "canon_weak", "free"]
RANK = {k: i for i, k in enumerate(LEVELS)}

try:  # the checker's own equivalence, imported rather than re-implemented
    import types
    _stub = types.ModuleType("bfcl_eval.constants.model_config")
    _stub.MODEL_CONFIG_MAPPING = {}
    sys.modules.setdefault("bfcl_eval.constants.model_config", _stub)
    from bfcl_eval.eval_checker.ast_eval.ast_checker import standardize_string
except Exception:  # pragma: no cover - fallback keeps the script standalone
    def standardize_string(s):
        return re.sub(r"[ \,\.\/\-\_\*\^]", "", str(s)).lower().replace("'", '"')


def load(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def norm(s):
    return standardize_string(str(s))


def turn_text(inst):
    msgs = inst["question"][0]
    users = [m.get("content", "") for m in msgs if m.get("role") == "user"]
    return users[-1] if users else ""


def prop_of(spec, arg):
    params = spec.get("parameters") or {}
    return (params.get("properties") or {}).get(arg) or {}


def declared(prop):
    return str(prop.get("type") or "string").lower()


def alts(v, prop):
    """Accepted alternatives for one argument, in the checker's shape."""
    if isinstance(v, list):
        if declared(prop) in ("array", "list", "tuple", "arraylist"):
            return v or [[]]
        return [x for sub in v for x in (sub if isinstance(sub, list) else [sub])]
    return [v]


class Turn:
    """One user turn with the span and number indexes the grammar needs."""

    def __init__(self, text):
        self.text = text
        self.norm = norm(text)
        self.words = text.split()
        self.spans = []
        for i in range(len(self.words)):
            for n in range(1, 7):
                if i + n > len(self.words):
                    break
                self.spans.append(" ".join(self.words[i:i + n]))
        self.nums = []
        for m in re.finditer(r"-?\d+(?:\.\d+)?", text):
            raw = m.group()
            self.nums.append((raw, float(raw) if "." in raw else int(raw)))


def template_values(prop):
    out = set()
    for key in ("enum", "default", "const"):
        val = prop.get(key)
        if isinstance(val, list):
            out.update(str(x) for x in val)
        elif val is not None:
            out.add(str(val))
    if declared(prop) == "boolean":
        out.update({"true", "false", "True", "False"})
    items = prop.get("items")
    if isinstance(items, dict) and items is not prop:
        out.update(template_values(items))
    return out


def split_join(v):
    """Parts of a string that a join template could concatenate."""
    parts = [p for p in re.split(r"\s*[,;/|]\s*|\s+-\s+|\s*:\s*", str(v)) if p]
    return parts if len(parts) >= 2 else []


def represent(v, prop, turn, stats):
    """(level, detail) for one gold alternative."""
    t = declared(prop)
    if isinstance(v, dict):
        levels = [represent(x, prop, turn, stats)[0]
                  for x in v.values()] or ["span"]
        return (max(levels, key=RANK.get), "dict")
    if isinstance(v, list):
        inner = prop.get("items") or {}
        levels = [represent(x, inner, turn, stats)[0] for x in v] or ["span"]
        return (max(levels, key=RANK.get), "list")
    if isinstance(v, bool):
        return ("template", "boolean")
    if isinstance(v, (int, float)):
        for raw, val in turn.nums:
            if isinstance(v, int) and not isinstance(v, bool):
                if isinstance(val, int) and val == v:
                    return ("span", raw)
            elif isinstance(val, (int, float)) and float(val) == float(v):
                return ("span", raw)
        for s in turn.spans:
            for kind, out in X.apply_verified(s, prop):
                if isinstance(out, (int, float)) and float(out) == float(v):
                    stats["canon_attempt:" + kind] += 1
                    stats["canon_good:" + kind] += 1
                    return ("canon", kind)
        return ("free", "number")
    s = str(v)
    if norm(s) and norm(s) in turn.norm:
        return ("span", s)
    if s in template_values(prop):
        return ("template", s)
    parts = split_join(s)
    if parts and all(norm(p) and norm(p) in turn.norm for p in parts):
        # order check: the parts appear in the turn in the same order
        pos, ok = -1, True
        for p in parts:
            j = turn.norm.find(norm(p), pos + 1)
            if j < 0:
                ok = False
                break
            pos = j
        if ok:
            return ("join", parts)
    for sp in turn.spans:
        for kind, out in X.apply_verified(sp, prop):
            stats["canon_attempt:" + kind] += 1
            if str(out) == s or (isinstance(out, (int, float))
                                and str(out) == s):
                stats["canon_good:" + kind] += 1
                return ("canon", kind)
            stats["canon_bad:" + kind] += 1
    for sp in turn.spans:
        for kind, out in X.apply_weak(sp, prop):
            stats["weak_attempt:" + kind] += 1
            if str(out) == s:
                stats["weak_good:" + kind] += 1
                return ("canon_weak", kind)
            stats["weak_bad:" + kind] += 1
    return ("free", "string")


def main():
    stats = Counter()
    per_cat = {}
    arg_rows = []
    for cat in CATS:
        qpath = os.path.join(DATA, "BFCL_v3_%s.json" % cat)
        apath = os.path.join(DATA, "possible_answer", "BFCL_v3_%s.json" % cat)
        if not (os.path.exists(qpath) and os.path.exists(apath)):
            print("SKIP %s: official rows or possible answers missing" % cat)
            continue
        insts = load(qpath)
        answers = {d["id"]: d["ground_truth"] for d in load(apath)}
        c = Counter()
        for inst in insts:
            gold = answers.get(inst["id"])
            if not gold:
                continue
            specs = {f["name"]: f for f in inst["function"]}
            turn = Turn(turn_text(inst))
            for g in gold:
                (fn, args), = g.items()
                spec = specs.get(fn) or {}
                for arg, raw in args.items():
                    prop = prop_of(spec, arg)
                    av = alts(raw, prop)
                    best, first = "free", None
                    for k, a in enumerate(av):
                        lvl, det = represent(a, prop, turn, stats)
                        if RANK[lvl] < RANK[best]:
                            best = lvl
                        if k == 0:
                            first = lvl
                    c["args"] += 1
                    c["alts"] += len(av)
                    c["best:" + best] += 1
                    c["first:" + first] += 1
                    c["covered"] += 1 if best != "free" else 0
                    arg_rows.append({"category": cat, "id": inst["id"],
                                     "fn": fn, "arg": arg, "type": declared(prop),
                                     "n_alts": len(av), "best": best,
                                     "first": first})
        per_cat[cat] = dict(c)
        print("%-18s args=%4d covered=%5.1f%%  span=%3d template=%3d join=%3d "
              "canon=%3d weak=%3d free=%3d"
              % (cat, c["args"], 100.0 * c["covered"] / max(1, c["args"]),
                 c["best:span"], c["best:template"], c["best:join"],
                 c["best:canon"], c["best:canon_weak"], c["best:free"]))
        for k in list(c):
            stats["cat:%s:%s" % (cat, k)] = c[k]

    total = Counter()
    for c in per_cat.values():
        total.update({k: v for k, v in c.items()})
    print("\nTOTAL args=%d alts=%d covered=%.2f%%"
          % (total["args"], total["alts"],
             100.0 * total["covered"] / max(1, total["args"])))
    for lvl in LEVELS:
        print("  best=%-10s %4d  (%5.2f%%)" % (
            lvl, total["best:" + lvl],
            100.0 * total["best:" + lvl] / max(1, total["args"])))
    print("\ncanonicalizers on official gold (attempts from turn spans):")
    for kind in sorted({k.split(":", 1)[1] for k in stats
                        if k.startswith("canon_attempt:")}):
        a = stats["canon_attempt:" + kind]
        g = stats["canon_good:" + kind]
        b = stats["canon_bad:" + kind]
        print("  %-14s attempts=%4d good=%3d bad=%3d precision=%.3f"
              % (kind, a, g, b, g / max(1, g + b)))
    for kind in sorted({k.split(":", 1)[1] for k in stats
                        if k.startswith("weak_attempt:")}):
        a = stats["weak_attempt:" + kind]
        g = stats["weak_good:" + kind]
        b = stats["weak_bad:" + kind]
        print("  %-14s attempts=%4d good=%3d bad=%3d precision=%.3f (WEAK)"
              % (kind, a, g, b, g / max(1, g + b)))

    out = os.path.join(HERE, "results", "span-study.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump({"categories": per_cat,
                   "total": dict(total),
                   "stats": dict(stats),
                   "args": arg_rows}, fh, indent=1)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
