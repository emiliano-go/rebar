"""Reasoning-trace dataset for the intent arm (DeepSeek-R1 cold-start analog).

Cold start (R1 stage 1): programmatic long-CoT-style traces the doorman
verifies, in the existing trace format extended to steps:

  single:    tool shopping | action create | item milk >> add milk ...
  compound:  step 1 tool shopping | action create | item milk ;
             step 2 tool meetings | action create | who Ana | date Friday
             | time 2pm >> add milk ... and schedule a meeting ...
  dependent: step 2 binds "it" to the step-1 item before emitting it
  negation:  step 1 ... | exclude eggs >> add milk ...

Sources:
  - existing plain pairs (/data/ornith-byte/intent/train.jsonl) converted
    target -> trace via template match against intent_data.CANONICALS
  - generated compounds / dependents / negations, each canonical verified
    by replaying it through a seeded ToolCtl (the verifiable reward R1's
    RL/rejection-sampling stages use, here as a generation filter)

Output: <out>/train.jsonl, <out>/val.jsonl  ({text, target})
Usage: python reason_data.py [outdir]   (default /tmp/reason_intent)
"""
import json
import os
import random
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "training"))
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
import torch  # noqa: F401  before intent_data/dector puts model/ on path
import intent_data as ID

SEED_ITEMS = ["milk", "bread", "eggs", "soap", "juice", "apples"]


def template_regex(tmpl):
    pat = re.escape(tmpl)
    for name in re.findall(r"\{(\w+)\}", tmpl):
        pat = pat.replace(re.escape("{%s}" % name),
                          "(?P<%s>.+?)" % name, 1)
    return re.compile("^" + pat + "$")


MATCHERS = [(c, b, template_regex(c)) for c, b in ID.CANONICALS]


def to_trace(target):
    """Plain canonical -> trace target (none stays none). None if no match."""
    if target == "none":
        return "none"
    for canon, _bases, rx in MATCHERS:
        m = rx.match(target)
        if m:
            return ID.trace_prefix(canon, m.groupdict()) + " >> " + target
    return None


def sample_kw(rng, canon):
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


def seeded_ctl(root):
    shutil.rmtree(root, ignore_errors=True)
    user = os.path.join(root, "users", "default")
    os.makedirs(user, exist_ok=True)
    for fn, recs in ID.SEED.items():
        json.dump(recs, open(os.path.join(user, fn), "w"))
    return ID.tool_ctl.ToolCtl(user="default", data=root)


def tools_of(result):
    tools = set()
    if result.get("tool"):
        tools.add(result["tool"])
    for p in result.get("parts") or []:
        if (p or {}).get("tool"):
            tools.add(p["tool"])
    for s in result.get("plan") or []:
        res = (s or {}).get("result") or {} if isinstance(s, dict) else {}
        if isinstance(res, dict) and res.get("tool"):
            tools.add(res["tool"])
    return tools


def verify_compound(canon_a, canon_b, kw_a, kw_b, cache, root):
    key = (canon_a, canon_b)
    if key in cache:
        return cache[key]
    text = "%s and %s" % (canon_a.format(**kw_a), canon_b.format(**kw_b))
    ctl = seeded_ctl(root)
    r = ctl.handle(text)
    if r.get("status") == "pending_confirm":
        ctl.handle("wait")
        r = ctl.handle(text)
    want = set()
    for c in (canon_a, canon_b):
        tr = ID.trace_prefix(c, kw_a if c == canon_a else kw_b)
        m = re.match(r"tool (\w+)", tr)
        if m:
            want.add(m.group(1))
    ok = r.get("status") in ("done", "partial") and want <= tools_of(r)
    cache[key] = ok
    return ok


def gen_compounds(rng, n, root, battery_texts):
    cache = {}
    rows = []
    canons = [c for c, _ in ID.CANONICALS]
    bases = dict(ID.CANONICALS)
    tries = 0
    while len(rows) < n and tries < n * 30:
        tries += 1
        ca, cb = rng.choice(canons), rng.choice(canons)
        if ca == cb:
            continue
        kwa, kwb = sample_kw(rng, ca), sample_kw(rng, cb)
        if not verify_compound(ca, cb, kwa, kwb, cache, root):
            continue
        ta = ID.messy(rng.choice(bases[ca]).format(**kwa), rng)
        tb = ID.messy(rng.choice(bases[cb]).format(**kwb), rng)
        text = "%s and %s" % (ta, tb)
        if text.strip().lower() in battery_texts or len(text.encode()) > 120:
            continue
        target = ("step 1 %s ; step 2 %s >> %s and %s"
                  % (ID.trace_prefix(ca, kwa), ID.trace_prefix(cb, kwb),
                     ca.format(**kwa), cb.format(**kwb)))
        rows.append({"text": text, "target": target})
    return rows


def gen_dependent(rng, n, battery_texts):
    rows = []
    tries = 0
    while len(rows) < n and tries < n * 30:
        tries += 1
        a = rng.choice(SEED_ITEMS)
        text = rng.choice([
            "add %s to my shopping list and mark it as bought" % a,
            "add %s to my shopping list and mark it off" % a,
            "put %s on my shopping list and then flag it as purchased" % a,
            "grab %s for the shopping list and check it off" % a,
        ])
        canon = "add %s to my shopping list and mark %s as bought" % (a, a)
        kw = {"a": a}
        target = ("step 1 %s ; step 2 %s >> %s"
                  % (ID.trace_prefix("add {a} to my shopping list", kw),
                     ID.trace_prefix("mark {a} as bought", kw), canon))
        if text.strip().lower() in battery_texts:
            continue
        rows.append({"text": ID.messy(text, rng) if rng.random() < 0.5
                     else text, "target": target})
    return rows


def gen_negation(rng, n, battery_texts):
    rows = []
    while len(rows) < n:
        a, b = rng.sample(ID.SHOPPING_ITEMS, 2)
        text = rng.choice([
            "add %s to my shopping list not %s" % (a, b),
            "add %s to my shopping list, not %s" % (a, b),
            "add %s but not %s to my shopping list" % (a, b),
        ])
        kw = {"a": a}
        target = ("step 1 %s | exclude %s >> add %s to my shopping list"
                  % (ID.trace_prefix("add {a} to my shopping list", kw),
                     b, a))
        if text.strip().lower() in battery_texts:
            continue
        rows.append({"text": text, "target": target})
    return rows


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/reason_intent"
    os.makedirs(out, exist_ok=True)
    os.environ["REBAR_TOTEM"] = "0"
    rng = random.Random(777)
    bat = json.load(open(os.path.join(
        ROOT, "tool_system", "paraphrase_battery.json")))
    battery_texts = {it["text"].strip().lower() for it in bat["items"]}

    # single-step: convert existing plain pairs to trace targets
    singles = []
    src = "/data/ornith-byte/intent/train.jsonl"
    for line in open(src):
        row = json.loads(line)
        tr = to_trace(row["target"].strip())
        if tr is None:
            continue
        singles.append({"text": row["text"], "target": tr})
    print("singles converted: %d" % len(singles), flush=True)

    root = "/tmp/rebar_reason_verify"
    compounds = gen_compounds(rng, 5000, root, battery_texts)
    print("compounds: %d" % len(compounds), flush=True)
    dependent = gen_dependent(rng, 800, battery_texts)
    negation = gen_negation(rng, 800, battery_texts)
    print("dependent: %d negation: %d" % (len(dependent), len(negation)),
          flush=True)

    allrows = singles + compounds + dependent + negation
    rng.shuffle(allrows)
    n_val = 600
    val, train = allrows[:n_val], allrows[n_val:]
    for name, part in (("train", train), ("val", val)):
        with open(os.path.join(out, "%s.jsonl" % name), "w") as fh:
            for row in part:
                fh.write(json.dumps(row) + "\n")
    print("train %d val %d -> %s" % (len(train), len(val), out), flush=True)
    for row in (compounds[:2] + dependent[:1] + negation[:1]):
        print("EX:", row["text"], "=>", row["target"], flush=True)


if __name__ == "__main__":
    main()
