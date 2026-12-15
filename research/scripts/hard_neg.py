"""Hard-negative row generator for the single-clause vs compound boundary.

Families (2,400 train rows by default; 50% short, 50% wrapped long):
  S1..S7  singles whose slot value legally contains " and "
  C1..C6  compounds joined by comma/then/semicolon/period (no " and " text)
  N1..N2  no-intent / abstain negatives
Held-out eval slice output separately (seed VAL_SEED) with family/separator
metadata for hard_neg_eval.py.

Every row is validated on a fresh seeded ToolCtl:
  singles: route(tail) is a command, signature(handle(text)) == signature(
           handle(tail)), one record/confirm, echo + trace-echo pass, length ok
  compounds: both canonical halves route, handle(tail) serves both intended
           tools, signature(text) != signature(tail), echo + trace-echo pass
  negatives: route/doorman abstains

Outputs in OUT: train.jsonl, eval.jsonl, rejected.jsonl, stats.json
Usage: python research/scripts/hard_neg.py [OUT]
Env: HN_SEED=20261215 HN_VAL_SEED=20261216 HN_SHORT_MAX=120
"""
import json
import os
import random
import re
import shutil
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "training"))
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
sys.path.insert(0, HERE)
import torch  # noqa: E402,F401  before intent_data puts model/ on path
import intent_data as ID  # noqa: E402
import long_data as LD  # noqa: E402
import paraphrase_battery as PB  # noqa: E402
from rebartools.tool_ctl import ToolCtl  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/reason_hardneg"
SEED = int(os.environ.get("HN_SEED", "20261215"))
VAL_SEED = int(os.environ.get("HN_VAL_SEED", "20261216"))
SHORT_MAX = int(os.environ.get("HN_SHORT_MAX", "120"))

CANONS = {c: b for c, b in ID.CANONICALS}
BASES = dict(ID.CANONICALS)
TEMPLATES = [c for c, _ in ID.CANONICALS]
ROOTDIR = "/tmp/rebar_hardneg_verify"
SEED_SHOPPING = [r["item"] for r in PB.SEED.get("shopping.json", [])]

S_FAMILIES = {
    "S1": 400, "S3": 240, "S4": 80, "S5": 120,
    "S6": 120, "S7": 240,
}
C_FAMILIES = {
    "C1": 300, "C2": 250, "C3": 150, "C4": 100, "C5": 120, "C6": 80,
}
N_FAMILIES = {"N1": 120, "N2": 80}
SEPARATORS = {
    "C1": ", ", "C2": " then ", "C3": "; ", "C4": ". ",
    "C5": ", ", "C6": ",, ",
}
C1_C2_PAIRS = {
    "C1": ["add {a} to my shopping list", "mark {a} as bought"],
    "C2": ["log my {m} dose at {t}", "add {bk} to my reading list"],
    "C3": ["add {a} to my shopping list",
           "schedule a meeting with {p} on {d} at {t}"],
    "C4": ["add {a} to my shopping list", "mark {a} as bought"],
    "C5": ["add {a} to my shopping list",
           "what is on my shopping list"],
    "C6": ["add {a} to my shopping list",
           "schedule a meeting with {p} on {d} at {t}"],
}


def seeded_ctl(tag=""):
    root = ROOTDIR + tag
    shutil.rmtree(root, ignore_errors=True)
    user = os.path.join(root, "users", "default")
    os.makedirs(user, exist_ok=True)
    for fn, recs in PB.SEED.items():
        with open(os.path.join(user, fn), "w") as fh:
            json.dump(recs, fh)
    for _attempt in range(20):
        try:
            return ToolCtl(user="default", data=root)
        except ValueError as exc:
            missing = re.findall(r"archive file '([^']+)'", str(exc))
            if not missing:
                raise
            for fn in missing:
                p = os.path.join(user, fn)
                if not os.path.exists(p):
                    with open(p, "w") as fh:
                        json.dump([], fh)
    raise RuntimeError("hard_neg: registry still invalid")


def _pair(rng, pool):
    a, b = rng.sample(pool, 2)
    return "%s and %s" % (a, b)


def _kw(S, rng):
    if S == "S1":
        return {"a": _pair(rng, ID.SHOPPING_ITEMS)}
    if S == "S3":
        return {"n": rng.randrange(5, 200),
                "b": _pair(rng, ID.EXPENSE_ITEMS)}
    if S == "S4":
        return {"p": _pair(rng, ID.PEOPLE), "d": rng.choice(ID.DAYS),
                "t": rng.choice(ID.TIMES)}
    if S == "S5":
        return {"m": _pair(rng, ID.MEDS), "t": rng.choice(ID.TIMES)}
    if S == "S6":
        return {"bk": _pair(rng, ID.BOOKS)}
    if S == "S7":
        vals = list(dict.fromkeys(v for _c, v in ID.FACTS))
        return {"c": rng.choice(ID.FACTS)[0],
                "v": _pair(rng, vals) if len(set(vals)) >= 2
                else "Ana and Leo"}
    return {}


def _sample_kw(rng, canon):
    kw = {}
    if "{a}" in canon:
        kw["a"] = rng.choice(ID.SHOPPING_ITEMS)
    if "{n}" in canon:
        kw["n"] = rng.randrange(3, 250)
    if "{b}" in canon:
        kw["b"] = rng.choice(ID.EXPENSE_ITEMS)
    if "{p}" in canon:
        kw["p"] = rng.choice(ID.PEOPLE)
    if "{d}" in canon:
        kw["d"] = rng.choice(ID.DAYS)
    if "{t}" in canon:
        kw["t"] = rng.choice(ID.TIMES)
    if "{m}" in canon:
        kw["m"] = rng.choice(ID.MEDS)
    if "{bk}" in canon:
        kw["bk"] = rng.choice(ID.BOOKS)
    if "{c}" in canon:
        c, v = rng.choice(ID.FACTS)
        kw["c"], kw["v"] = c, v
    return kw


def make_candidate(family, rng):
    if family in S_FAMILIES:
        canon = {
            "S1": "add {a} to my shopping list",
            "S3": "i spent {n} dollars on {b}",
            "S4": "schedule a meeting with {p} on {d} at {t}",
            "S5": "log my {m} dose at {t}",
            "S6": "add {bk} to my reading list",
            "S7": "remember that my {c} is {v}",
        }[family]
        kw = _kw(family, rng)
        base = rng.choice(BASES[canon])
        try:
            text = base.format(**kw)
        except Exception:
            text = canon.format(**kw)
        tail = canon.format(**kw)
        seed_tmpl = canon if "{exclude" not in canon else canon
        trace = ID.trace_prefix(seed_tmpl, kw)
        return {"text": text, "tail": tail, "trace": trace,
                "family": family, "separator": "and-value"}
    if family in C_FAMILIES:
        ca, cb = C1_C2_PAIRS[family]
        kwa = _sample_kw(rng, ca)
        kwb = _sample_kw(rng, cb)
        ta = rng.choice(BASES[ca]).format(**kwa)
        tb = rng.choice(BASES[cb]).format(**kwb)
        sep = SEPARATORS[family]
        text = ta + sep + tb
        tail = "%s and %s" % (ca.format(**kwa), cb.format(**kwb))
        trace = "step 1 %s ; step 2 %s" % (
            ID.trace_prefix(ca, kwa), ID.trace_prefix(cb, kwb))
        return {"text": text, "tail": tail, "trace": trace,
                "family": family, "separator": sep.strip()}
    # N1/N2 no-intent/abstain with " and "
    things = ["cat", "dog", "sky", "garden", "train", "bus", "soup",
              "bread", "room", "street", "movie", "phone", "music",
              "tea", "coffee", "book", "flower", "window", "river",
              "mountain", "teacher", "neighbor", "piano", "guitar",
              "car", "bicycle", "chair", "table", "tree", "cloud"]
    adjs = ["blue", "warm", "quiet", "busy", "old", "new", "bright",
            "green", "loud", "soft", "late", "full", "empty", "fresh",
            "hot", "cold", "pretty", "nice", "small", "large"]
    verbs = ["walked", "talked", "slept", "cooked", "read", "watched",
             "played", "smiled", "waited", "ran", "sang", "painted"]
    places = ["park", "kitchen", "office", "street", "garden",
              "station", "library", "market", "beach", "hill"]
    a, b = rng.sample(things, 2)
    forms = [
        "the %s is %s and the %s is %s" % (
            a, rng.choice(adjs), b, rng.choice(adjs)),
        "i like %s and %s in the morning" % (a, b),
        "we %s and %s yesterday" % (rng.choice(verbs),
                                    rng.choice(verbs)),
        "%s and %s are %s" % (a, b, rng.choice(adjs)),
        "my %s likes %s and my %s likes %s" % (
            a, b, rng.choice(things), rng.choice(things)),
        "i %s in the %s and %s in the %s" % (
            rng.choice(verbs), rng.choice(places),
            rng.choice(verbs), rng.choice(places)),
    ]
    text = rng.choice(forms)
    return {"text": text, "tail": "none", "trace": "none",
            "family": family, "separator": "none"}


def signature(r):
    def clean(v):
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()
                    if k not in ("id", "created", "updated", "valid_from",
                                 "valid_to", "timestamp", "created_at",
                                 "updated_at")}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        return v
    return json.dumps(clean(r), sort_keys=True, default=str)


def tools_of(r):
    out = set()
    if r.get("tool"):
        out.add(r["tool"])
    for p in r.get("parts") or []:
        if (p or {}).get("tool"):
            out.add(p["tool"])
    return out


def validate(row, family):
    text, tail, trace = row["text"], row["tail"], row["trace"]
    if not text or len(text.encode()) > SHORT_MAX:
        # long wrapping happens later; a base row must fit in a short row
        return False, "length"
    if " ; " in text or " | " in text:
        return False, "hard-separator"
    if family in N_FAMILIES:
        ctl = seeded_ctl()
        r = ctl.route(text) if hasattr(ctl, "route") else None
        if r and not isinstance(r, dict):
            return False, "routes"
        if ctl.handle(text).get("status") != "abstain":
            return False, "not-abstain"
        return True, ""
    ctl = seeded_ctl()
    if not ctl._echo_ok(tail, text):
        return False, "echo"
    if not ctl._trace_echo_ok(trace + " >> " + tail, text):
        return False, "trace-echo"
    if family in S_FAMILIES:
        if " and " not in text.lower():
            return False, "no-and-single"
        if ctl.route(tail) is None or isinstance(ctl.route(tail), dict):
            return False, "tail-route"
        r = ctl.handle(text)
        if r.get("status") in ("abstain", "plan_repair", "partial"):
            return False, "text-status"
        g = ctl.handle(tail)
        if signature(r) != signature(g):
            return False, "sig"
        return True, ""
    # compounds: canonical halves both route, tail serves both tools
    left, right = tail.split(" and ", 1)
    t1, t2 = ctl.route(left), ctl.route(right)
    if not t1 or isinstance(t1, dict) or not t2 or isinstance(t2, dict):
        return False, "half-route"
    if " and " in text.lower():
        return False, "text-has-and"
    g = ctl.handle(tail)
    if g.get("status") not in ("done", "partial"):
        return False, "tail-status"
    if not {t1, t2} <= tools_of(g):
        return False, "tail-tools"
    r = ctl.handle(text)
    if signature(r) == signature(g):
        return False, "not-hard"
    return True, ""


def wrap_long(text, family, rng, lo, hi):
    t = LD.wrap(text, rng, lo, hi)
    if t is None:
        return None
    # hard negatives long rows may still contain " and " for S family; that is
    # the point. C/N families keep their separator.
    return t


def build(quotas, rng, *, wrap=True, max_attempts_factor=80):
    rows, rejected, stats = [], [], {}
    for family, quota in quotas.items():
        made = 0
        short_target = (quota + 1) // 2 if wrap else quota
        long_target = quota - short_target
        short_made = long_made = 0
        attempts = 0
        while made < quota and attempts < quota * max_attempts_factor:
            attempts += 1
            cand = make_candidate(family, rng)
            if not cand:
                continue
            # Validate the base text (short length) before any long wrapper.
            ok, why = validate(cand, family)
            if not ok:
                rejected.append({"family": family, "why": why,
                                 "text": cand["text"][:120]})
                continue
            if wrap and short_made >= short_target and long_made < long_target:
                lo, hi = LD.BANDS[long_made % len(LD.BANDS)]
                t = wrap_long(cand["text"], family, rng, lo, hi)
                if t is None:
                    continue
                n = len(t.encode())
                if not (lo <= n <= hi):
                    continue
                cand["text"] = t
                long_made += 1
            elif wrap and long_made >= long_target and short_made < short_target:
                short_made += 1
            else:
                if wrap and short_made >= short_target:
                    continue
                short_made += 1
            rows.append({"text": cand["text"], "target": cand["target"]
                         if "target" in cand else
                         ("%s >> %s" % (cand["trace"], cand["tail"])
                          if cand["tail"] != "none" else "none")})
            # attach metadata only to eval-style records later
            rows[-1]["_family"] = family
            rows[-1]["_separator"] = cand["separator"]
            made += 1
        stats[family] = {"quota": quota, "made": made,
                         "attempts": attempts}
        if made < quota:
            print("WARNING: %s underfilled %d/%d" % (family, made, quota),
                  flush=True)
    return rows, rejected, stats


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(SEED)
    rows, rejected, stats = build(
        {**S_FAMILIES, **C_FAMILIES, **N_FAMILIES}, rng)
    # Dedup on text; conflict on target is rejected.
    seen = {}
    clean, conflicts = [], 0
    for r in rows:
        key = r["text"].lower()
        if key in seen:
            if seen[key] != r["target"]:
                conflicts += 1
            continue
        seen[key] = r["target"]
        clean.append(r)
    with open(os.path.join(OUT, "train.jsonl"), "w") as fh:
        for r in clean:
            fh.write(json.dumps({"text": r["text"],
                                 "target": r["target"]}) + "\n")
    # Held-out eval slice: smaller quotas, disjoint text check against train.
    rng_v = random.Random(VAL_SEED)
    eval_quotas = {"S1": 16, "S3": 12, "S4": 8, "S5": 8,
                   "S6": 8, "S7": 12,
                   "C1": 18, "C2": 16, "C3": 14, "C4": 12, "C5": 12,
                   "C6": 8, "N1": 12, "N2": 8}
    ev_rows, ev_rej, ev_stats = build(eval_quotas, rng_v)
    ev_clean, ev_conf = [], 0
    for r in ev_rows:
        key = r["text"].lower()
        if key in seen or key in {x["text"].lower() for x in ev_clean}:
            if key in {x["text"].lower() for x in ev_clean}:
                continue
            continue
        ev_clean.append(r)
    with open(os.path.join(OUT, "eval.jsonl"), "w") as fh:
        for r in ev_clean:
            fh.write(json.dumps({
                "text": r["text"], "target": r["target"],
                "family": r.get("_family"), "separator": r.get("_separator"),
                "shape": ("compound" if r.get("_family", "").startswith("C")
                          else "single" if r.get("_family", "").startswith("S")
                          else "none"),
                "bucket": ("short" if len(r["text"].encode()) <= SHORT_MAX
                           else "long")}) + "\n")
    with open(os.path.join(OUT, "rejected.jsonl"), "w") as fh:
        for r in (rejected + ev_rej)[:5000]:
            fh.write(json.dumps(r) + "\n")
    shapes = Counter("compound" if r.get("_family", "").startswith("C")
                     else "single" if r.get("_family", "").startswith("S")
                     else "none" for r in clean)
    lens = [len(r["text"].encode()) for r in clean]
    rep = {
        "tool": "hard_neg", "seed": SEED, "val_seed": VAL_SEED,
        "train_rows": len(clean), "train_shapes": dict(shapes),
        "rejected": len(rejected), "rejected_eval": len(ev_rej),
        "conflicts": conflicts, "eval_rows": len(ev_clean),
        "eval_conflicts": ev_conf, "short_max": SHORT_MAX,
        "bytes_min": min(lens) if lens else 0,
        "bytes_max": max(lens) if lens else 0,
        "stats": stats, "eval_stats": ev_stats,
        "by_family": dict(Counter(r.get("_family") for r in clean)),
        "eval_by_family": dict(Counter(r.get("_family") for r in ev_clean)),
    }
    with open(os.path.join(OUT, "stats.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
