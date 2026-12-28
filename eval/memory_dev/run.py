"""Run one split through organ/consumer/memory_concise and say at which stage each miss happens.

Usage: run.py SET.json [OUT.json]
right: the gold value is in the answer's span. retrieved: the planted sentence was among the
sentences read. wrong: answered without the gold. declined: no answer.
"""
import collections
import json
import os
import re
import sys
import time

from organ.consumer import memory_concise

mc = memory_concise
if os.environ.get("REBAR_MEMORY_MODULE"):      # measure another version of the module on the same set
    import importlib.util
    spec = importlib.util.spec_from_file_location("memory_other", os.environ["REBAR_MEMORY_MODULE"])
    mc = importlib.util.module_from_spec(spec)
    sys.modules["memory_other"] = mc
    spec.loader.exec_module(mc)


ROLES = ("dentist", "landlord", "mentor", "vet", "accountant", "physio")


def norm(text):
    return re.sub(r"[\W_]+", "", text).lower()


def main():
    scenarios = json.load(open(sys.argv[1]))
    reader, embed = mc.load_reader(), mc.load_embedder()
    extra = {}
    if os.environ.get("REBAR_MEMORY_RERANK", "1") == "1" and hasattr(mc, "load_ranker"):
        extra["ranker"] = mc.load_ranker()
    if os.environ.get("REBAR_SCORES") == "1":
        from model.rust_encoder import Ranker
        from organ.grounded.choose import VERIFIER
        verifier = Ranker(VERIFIER)
    rows, t0 = [], time.time()
    for scenario in scenarios:
        doc = "\n".join(scenario["messages"])
        # two people with one role ("my dentist is called ...") make two right answers: dropped
        roles = collections.Counter(r for i in scenario["items"] for r in ROLES if r in i["said"].lower())
        for item in scenario["items"]:
            if any(r in item["said"].lower() and roles[r] > 1 for r in ROLES):
                continue
            # asked twice: with the planted sentence, and with it withheld (only a decline is right)
            for withheld in (False, True):
                text = doc.replace(item["said"], "") if withheld else doc
                res = mc.answer(item["q"], text, reader, k=int(os.environ.get("REBAR_MEMORY_K", "6")),
                                embed=embed, **extra)
                span = res.answer.split('. Source: "', 1)[0]
                read = any(norm(item["said"]) in norm(c) or norm(c) in norm(item["said"])
                           for c in res.stages.get("contexts", []) if len(c) > 20)
                if withheld:
                    grade = "declined" if res.abstained else "made_up"
                else:
                    grade = ("declined" if res.abstained
                             else "right" if norm(item["gold"]) in norm(span) else "wrong")
                score = {}
                if res.best is not None and os.environ.get("REBAR_SCORES") == "1":
                    pair = [res.best.sentence]
                    score = {"rank": extra["ranker"](item["q"], pair)[0], "verify": verifier(item["q"], pair)[0]}
                rows.append(item | score | {"span": span, "retrieved": read, "grade": grade, "withheld": withheld})
    if len(sys.argv) > 2:
        json.dump(rows, open(sys.argv[2], "w"), indent=1, ensure_ascii=False)
    held = collections.Counter(r["grade"] for r in rows if r["withheld"])
    print("fact withheld:", dict(held))
    rows = [r for r in rows if not r["withheld"]]
    by = collections.defaultdict(collections.Counter)
    for r in rows:
        by[r["kind"]][r["grade"]] += 1
    total = collections.Counter(r["grade"] for r in rows)
    print(f"{len(rows)} questions", dict(total), "retrieved", sum(r["retrieved"] for r in rows),
          f"{(time.time() - t0) / len(rows):.2f}s each")
    for kind, counts in sorted(by.items()):
        print(f"  {kind:8s} {dict(counts)}")


if __name__ == "__main__":
    main()
