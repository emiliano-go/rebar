"""Three-clause compound traces: longer chains than the 2-step training set.

Same verified-generator discipline as reason_data.py (canonicals replayed
through a seeded ToolCtl before inclusion), extended to triples with a
step 1/2/3 trace and an "and"-joined compound canonical. Text is capped
at the decoder's 120 bytes, so clauses use short phrasings and light
messiness - triple-messy compounds mostly exceed the serving ceiling
and would teach targets the decoder refuses at inference.

Output: /tmp/reason_triples.jsonl  ({text, target})
Usage: python reason_data3.py [n]     (default 2000)
Inclusion in training: append to the RFT build mix (reason_rft.py
stage_build currently reads intent2 + rft rows; add triples there or
concatenate manually: cat triples >> train.jsonl of the build dir).
"""
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "training"))
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
sys.path.insert(0, os.path.join(ROOT, "research", "scripts"))
import torch  # noqa: F401  before intent_data puts model/ on the path
import intent_data as ID
from reason_data import sample_kw, seeded_ctl, tools_of


def verify_triple(cans, kws, cache, root):
    key = tuple(cans)
    if key in cache:
        return cache[key]
    text = " and ".join(c.format(**k) for c, k in zip(cans, kws))
    ctl = seeded_ctl(root)
    r = ctl.handle(text)
    if r.get("status") == "pending_confirm":
        ctl.handle("confirm")
        r = ctl.handle(text)
    want = set()
    for c, k in zip(cans, kws):
        m = re.match(r"tool (\w+)", ID.trace_prefix(c, k))
        if m:
            want.add(m.group(1))
    ok = r.get("status") in ("done", "partial") and want <= tools_of(r)
    cache[key] = ok
    return ok


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    out = "/tmp/reason_triples.jsonl"
    os.environ["REBAR_TOTEM"] = "0"
    rng = random.Random(31337)
    bat = json.load(open(os.path.join(
        ROOT, "tool_system", "paraphrase_battery.json")))
    battery_texts = {it["text"].strip().lower() for it in bat["items"]}
    canons = [c for c, _ in ID.CANONICALS]
    bases = dict(ID.CANONICALS)
    cache = {}
    rows = []
    tries = 0
    while len(rows) < n and tries < n * 40:
        tries += 1
        if rng.random() < 0.3:
            # dependent triple: clause 3 refers to clause 1 by pronoun;
            # the trace binds it (step 3 item = step 1 item) - the
            # multi-step case 2-clause data cannot teach
            a = rng.choice(["milk", "bread", "eggs", "soap", "juice",
                            "apples"])
            trio = ["add {a} to my shopping list",
                    "schedule a meeting with {p} on {d} at {t}",
                    "mark {a} as bought"]
            kws = [{"a": a}, sample_kw(rng, trio[1]), {"a": a}]
            if not verify_triple(trio, kws, cache,
                                 "/tmp/rebar_triple_verify"):
                continue
            h1 = bases[trio[0]].format(**kws[0])
            if rng.random() < 0.4:
                h1 = ID.messy(h1, rng)
            h2 = bases[trio[1]].format(**kws[1])
            h3 = rng.choice(["mark it as bought", "flag it as purchased",
                             "check it off"])
            text = "%s and %s and %s" % (h1, h2, h3)
            if len(text.encode()) > 120 \
                    or text.strip().lower() in battery_texts:
                continue
            steps = " ; ".join("step %d %s" % (i + 1, ID.trace_prefix(c, k))
                               for i, (c, k) in enumerate(zip(trio, kws)))
            canon = " and ".join(c.format(**k) for c, k in zip(trio, kws))
            rows.append({"text": text,
                         "target": "%s >> %s" % (steps, canon)})
            continue
        trio = [rng.choice(canons) for _ in range(3)]
        if len(set(trio)) < 3:
            continue
        kws = [sample_kw(rng, c) for c in trio]
        if not verify_triple(trio, kws, cache, "/tmp/rebar_triple_verify"):
            continue
        halves = []
        for c, k in zip(trio, kws):
            base = rng.choice(bases[c]).format(**k)
            halves.append(ID.messy(base, rng) if rng.random() < 0.4
                          else base)
        text = " and ".join(halves)
        if len(text.encode()) > 120 \
                or text.strip().lower() in battery_texts:
            continue
        steps = " ; ".join("step %d %s" % (i + 1, ID.trace_prefix(c, k))
                           for i, (c, k) in enumerate(zip(trio, kws)))
        canon = " and ".join(c.format(**k) for c, k in zip(trio, kws))
        rows.append({"text": text, "target": "%s >> %s" % (steps, canon)})
    with open(out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print("triples: %d verified pairs %d -> %s"
          % (len(rows), len(cache), out), flush=True)
    for r in rows[:2]:
        print("EX:", r["text"][:100], "=>", r["target"][:140], flush=True)


if __name__ == "__main__":
    main()
