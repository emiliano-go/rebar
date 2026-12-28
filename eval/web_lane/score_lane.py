"""Scores run_lane output. answered = status done; correct = gold matches the answer body
(text before the Sources section, case-insensitive); on unanswerable questions the correct
behaviour is an abstention. Prints per system and split."""
import json, re, sys, collections

rows = [json.loads(l) for l in open(sys.argv[1])]
def body(r):
    return (r["value"] or "").split("**Sources**")[0]
agg = collections.defaultdict(lambda: collections.Counter())
for r in rows:
    for key in (r["system"], r["system"] + "/" + r["split"], r["system"] + "/all"):
        c = agg[key]
        c["n"] += 1
        answered = r["status"] == "done"
        c["answered"] += answered
        ms = r["ms"]; c["ms_sum"] += ms
        if r["answerable"]:
            c["answerable"] += 1
            hit = answered and any(re.search(g, body(r), re.I) for g in r["gold"])
            c["correct"] += hit
            c["wrong_answer"] += answered and not hit
            c["declined_answerable"] += not answered
        else:
            c["unanswerable"] += 1
            c["correct_abstain"] += not answered
            c["false_answer"] += answered
for key in sorted(agg):
    c = agg[key]
    na = c["answerable"] or 1
    print("%-16s n=%3d answered=%3d | answerable=%2d correct=%2d (%.0f%%) wrong=%2d declined=%2d | unanswerable=%2d correct_abstain=%2d false_answer=%2d | mean_ms=%d" % (
        key, c["n"], c["answered"], c["answerable"], c["correct"], 100 * c["correct"] / na,
        c["wrong_answer"], c["declined_answerable"], c["unanswerable"], c["correct_abstain"],
        c["false_answer"], c["ms_sum"] / max(1, c["n"])))
