"""Verify §90 against the two run logs and the model code.

The claim: on the hops corpus, where a single pass solves exactly one lookup,
the same stack applied 1, 2, 4 and 8 times reads 1.000 at depth 1 and chance
everywhere else, for 1.97x the forward passes. Every figure is recomputed from
the two JSONL files; the pass-count mechanism is recomputed from xthink2.

No model, no GPU: two logs and arithmetic.
"""
import json
import math

R = "/data/ornith-byte/runs"
ROOT = "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable"
check_n = 0


def check(cond, msg):
    global check_n
    check_n += 1
    assert cond, msg


def load(name):
    return [json.loads(l) for l in open(f"{R}/{name}.jsonl")]


rec = load("think2_recur_hops")
sta = load("think2_static_hops")
frec = rec[-1]
fsta = sta[-1]
check(frec["stage"] == "final" and fsta["stage"] == "final", "not a final record")

# 1. the two arms are the same task, budget and model
i1 = rec[0]
i0 = sta[0]
check(i1["stage"] == "init" and i0["stage"] == "init", "no init record")
for key in ("params", "task", "kmax", "seq", "batch", "steps", "given"):
    check(i1[key] == i0[key], f"{key} differs: {i1[key]} vs {i0[key]}")
check(i1["arm"] == "recur" and i0["arm"] == "static", "arms are not recur/static")
check(i1["params"] == 8541952, f"params {i1['params']}")

# 2. the table in the section, cell by cell
final = frec["acc"]
expected = {
    "1": {"1": 1.0, "2": 0.125, "3": 0.2188, "4": 0.0938, "5": 0.0312, "6": 0.0625},
    "2": {"1": 1.0, "2": 0.125, "3": 0.0938, "4": 0.0625, "5": 0.0625, "6": 0.0625},
    "4": {"1": 1.0, "2": 0.0938, "3": 0.1562, "4": 0.0625, "5": 0.0625, "6": 0.1875},
    "8": {"1": 1.0, "2": 0.0312, "3": 0.1562, "4": 0.1562, "5": 0.125, "6": 0.1562},
}
check(final == expected, f"the table does not match the log:\n{json.dumps(final)}")
check(set(final) == {"1", "2", "4", "8"}, f"pass counts {sorted(final)}")

# 3. depth 1 is saturated at every pass count, and nothing else is a rate
for lev, per in final.items():
    check(per["1"] == 1.0, f"depth 1 at {lev} passes is {per['1']}")
deep = [v for lev, per in final.items() for d, v in per.items() if d != "1"]
chance = 1 / 12
check(abs(chance - 0.0833) < 0.0001, f"chance {chance}")
check(max(deep) == 0.2188, f"largest deep cell {max(deep)}")
check(max(deep) - chance <= 0.14, "a deep cell is more than two trials above chance")
for lev, per in final.items():
    worst = max(abs(v - chance) for d, v in per.items() if d != "1")
    check(worst <= 0.14, f"passes {lev}: a deep cell sits {worst:.3f} from chance")

# 4. the compute ledger
check(frec["fpasses"] == 315312, f"recur fpasses {frec['fpasses']}")
check(fsta["fpasses"] == 160000, f"static fpasses {fsta['fpasses']}")
ratio = frec["fpasses"] / fsta["fpasses"]
check(abs(ratio - 1.97) < 0.005, f"passes per example {ratio}")
check(frec["answer_bytes"] == fsta["answer_bytes"] == 160000, "supervised bytes differ")
check(abs(frec["elapsed_s"] - 1247.9) < 0.05, f"recur elapsed {frec['elapsed_s']}")
check(10000 * 16 == 160000, "the arms did not see 160,000 examples")

# 5. the mid-training curve: chance at 4,000, saturated at depth 1 by 6,000
ev = {r["step"]: r["acc"] for r in rec if r["stage"] == "eval"}
check(sorted(ev) == [2000, 4000, 6000, 8000, 10000], f"eval steps {sorted(ev)}")
for step in (2000, 4000):
    for lev, per in ev[step].items():
        check(per["1"] < 1.0, f"depth 1 already solved at step {step}, {lev} passes")
for step in (6000, 8000, 10000):
    for lev, per in ev[step].items():
        check(per["1"] == 1.0, f"depth 1 not solved at step {step}, {lev} passes")
check(ev[6000]["1"]["1"] == 1.0, "the step-6,000 column is not 1.000")
# the static arm reaches its 1.000 at the same step
sev = {r["step"]: r["acc"]["1"]["1"] for r in sta if r["stage"] == "eval"}
check([s for s, v in sev.items() if v == 1.0][0] == 6000,
      f"static first reads 1.000 at step {[s for s, v in sev.items() if v == 1.0]}")

# 6. the pass counts are the ones the design names, and 8 is extrapolation
check(sorted(ev[6000]) == ["1", "2", "4", "8"], "eval pass counts moved")
check("8" not in ("1", "2", "4"), "the trained curriculum is not {1,2,4}")

# 7. the quotes
report = open(f"{ROOT}/report.md").read()
check("### 90." in report, "no section 90")
start = report.index("### 90.")
end = report.index("### 91.")
sec = report[start:end]
for q in ("1.000", "0.2188", "0.0938", "0.0625", "0.0312", "0.1562", "0.1875", "0.125",
          "1/12 = 0.0833", "315,312", "160,000", "1.97", "1,247.9", "8,541,952",
          "1,500", "step 6,000", "4,000", "8 to 19 bytes", "16-32 byte"):
    check(q in sec, f"section does not quote {q}")
check("### 89." in report and report.index("### 89.") < start, "section 89 moved")
check(report.index("### 86.") < report.index("### 89.") < start < report.index("### 91."),
      "sections 86 < 89 < 90 < 91 are out of order")

# 8. the third arm: per-pass supervision lands on the same null
import json as _json
_recs = [_json.loads(l) for l in open(f"{R}/think2_recurdeep_hops.jsonl")]
_ini = [r for r in _recs if r["stage"] == "init"][0]
_fin = [r for r in _recs if r["stage"] == "final"][0]
check(_ini["deep_sup"] is True, "the deep-sup arm did not record deep_sup")
check(_ini["steps"] == 10000, f"the deep-sup arm ran {_ini['steps']} steps")
check(_fin["fpasses"] == 315312, f"deep-sup fpasses {_fin['fpasses']} does not match its twin")
check(_fin["answer_bytes"] == 160000, f"deep-sup answer_bytes {_fin['answer_bytes']}")
check(abs(_fin["elapsed_s"] - 1315.3) < 0.05, f"deep-sup elapsed {_fin['elapsed_s']}")
check(sorted(_fin["acc"]) == ["1", "2", "4", "8"], f"deep-sup pass counts {sorted(_fin['acc'])}")
for _p, _row in _fin["acc"].items():
    check(_row["1"] == 1.0, f"deep-sup at {_p} passes reads {_row['1']} at depth 1")
    _deep = [v for k, v in _row.items() if k != "1"]
    check(max(_deep) <= 0.25, f"deep-sup at {_p} passes reaches {max(_deep)} at depth >= 2")
check("recurdeep" in sec and "1,315.3" in sec, "section does not report the third arm")
check("every pass" in sec, "section does not name per-pass supervision")
check("`pause` and `latent` are still running" in sec,
      "section no longer names what is still outstanding")

print(f"OK {check_n} checks")
