"""Model-free reconstruction ceilings and baselines on saved BFCL/LME rows.

The template trie is the intent-train 4-gram set.  The "prompt" variant adds
the 4-grams of the row's own prompt, which is the schema-conditioned trie the
finding names as a risk mitigation.  No head is involved: this is the best a
grammar with that trie can do before the byte fallback.  Both the document's
greedy longest-match segmentation and the optimal (minimum-fallback) one are
reported, because they disagree materially on out-of-domain targets.

Run:
  .venv/bin/python static_metrics.py
"""
import json
import sys

import common as C

KEYS = ("target_bytes", "steps", "bytes_per_step", "fallback_bytes",
        "fallback_rate")


def parse_stats(prompt, target, templates, optimal):
    mapping = C.align_target_to_prompt(prompt, target)
    segs = (C.parse_segments_optimal(target, mapping, templates)
            if optimal else C.parse_segments(target, mapping, templates))
    n = steps = fallback = 0
    for name, _st, ln, _src in segs:
        n += ln
        steps += 1
        fallback += ln if name == "byte" else 0
    return {"target_bytes": n, "steps": steps,
            "bytes_per_step": n / max(1, steps),
            "fallback_bytes": fallback,
            "fallback_rate": fallback / max(1, n)}


def agg(vals):
    return {k: sum(v[k] for v in vals) / len(vals) for k in KEYS}


def main():
    train = C.read_jsonl(C.INTENT_DIR + "/train.jsonl")
    entries, _ = C.build_template_entries([r["target"] for r in train])
    base = set(entries)

    bfcl_saved = json.load(open(C.BFCL_SAVED))["rows"]["simple"][:20]
    inst = C.read_jsonl(C.BFCL_DATA + "/BFCL_v3_simple.json")
    gold = {r["id"]: r["ground_truth"]
            for r in C.read_jsonl(C.BFCL_DATA + "/gold_simple.json")}
    by_id = {r["id"]: r for r in inst}
    bfcl = {"rows": 0, "baseline_arg_matched": 0, "baseline_arg_total": 0}
    buckets = {(trie, opt): [] for trie in ("intent", "prompt") for opt in (False, True)}
    for row in bfcl_saved:
        if row["id"] not in by_id:
            continue
        bfcl["rows"] += 1
        prompt = C.compact_bfcl_prompt(by_id[row["id"]]).encode()
        target = C.canonical_calls(row.get("calls") or []).encode()
        for trie, templates in (
                ("intent", base),
                ("prompt", base | {prompt[i:i + 4] for i in range(len(prompt) - 3)})):
            for opt in (False, True):
                buckets[(trie, opt)].append(parse_stats(prompt, target, templates, opt))
        m, t, _e = C.argument_em(row.get("calls") or [], gold.get(row["id"], []))
        bfcl["baseline_arg_matched"] += m
        bfcl["baseline_arg_total"] += t
    for (trie, opt), vals in buckets.items():
        bfcl["%s_trie_%s" % (trie, "optimal" if opt else "greedy")] = agg(vals)
    bfcl["baseline_arg_em"] = bfcl["baseline_arg_matched"] / bfcl["baseline_arg_total"]

    lme_all = json.load(open(C.LME_SAVED))["rows"]
    lme_rows = [r for r in lme_all
                if (r.get("result") or {}).get("source_text")]
    lme = {"rows": len(lme_rows)}
    for which in ("pred", "gold"):
        for trie in ("intent", "prompt"):
            for opt in (False, True):
                vals = []
                for row in lme_rows:
                    prompt = C.lme_prompt(row).encode()
                    target = str(row.get(which) or "").encode()
                    templates = base if trie == "intent" else base | {
                        prompt[i:i + 4] for i in range(len(prompt) - 3)}
                    vals.append(parse_stats(prompt, target, templates, opt))
                lme["%s_%s_trie_%s" % (which, trie, "optimal" if opt else "greedy")] = agg(vals)
    lme["baseline_em_rows"] = sum(C.em(r.get("pred"), r.get("gold"))
                                  for r in lme_rows) / len(lme_rows)
    lme["baseline_em_all500"] = sum(C.em(r.get("pred"), r.get("gold"))
                                    for r in lme_all) / len(lme_all)

    out = {"template_entries": len(entries), "bfcl": bfcl, "lme": lme}
    json.dump(out, open("baseline_static.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.exit(main())
