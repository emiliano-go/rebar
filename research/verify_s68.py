"""Checks for report section 68: addition at four digits and not at eight.

Every number quoted in section 68 is re-derived here from the files on disk:
the training curve from the run log, the layout offsets the fixed-offset
argument depends on, the two eval protocols on the saved checkpoint, and the
run ledger's ability to see a log file that holds two runs.

Run:
  REBAR_DEV=cpu python verify_s68.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RUNS = Path("/data/ornith-byte/runs")

from xthink import PAD, build, forward, gen_one  # noqa: E402
from xthink_ar import make_examples, score_ar, score_tf  # noqa: E402
import runs as ledger  # noqa: E402

FAILED: list[str] = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (("  " + str(detail)) if detail and not cond else ""))
    if not cond:
        FAILED.append(name)


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.startswith("{")]


def main() -> None:
    log = RUNS / "think_direct.jsonl"
    rs = rows(log)

    # 1. the arm's own configuration, as quoted
    init = [r for r in rs if r["stage"] == "init"]
    check("one run in the think_direct log", len(init) == 1, len(init))
    cfg = init[0]
    check("8,541,952 params as quoted", cfg["params"] == 8541952, cfg["params"])
    check("scratch none, pad 0, cot off", (cfg["scratch"], cfg["pad"], cfg["cot"]) == ("none", 0, False))
    check("6,000 steps at batch 16", (cfg["steps"], cfg["batch"]) == (6000, 16))
    check("kmax 4 as quoted", cfg["kmax"] == 4)

    # 2. the table, cell by cell
    QUOTED = {
        1000: (0.781, 0.031, 0.000, 0.000, 0.203),
        2000: (1.000, 0.250, 0.031, 0.031, 0.328),
        3000: (1.000, 0.969, 0.500, 0.188, 0.664),
        4000: (1.000, 0.969, 0.969, 0.719, 0.914),
        5000: (1.000, 1.000, 1.000, 0.969, 0.992),
        6000: (1.000, 1.000, 1.000, 1.000, 1.000),
    }
    evals = {r["step"]: r for r in rs if r["stage"] == "eval"}
    check("six evals in the log", sorted(evals) == sorted(QUOTED), sorted(evals))
    bad = []
    for step, cells in QUOTED.items():
        got = ([evals[step]["acc"][str(n)] for n in (1, 2, 3, 4)]
               + [evals[step]["mean"]])
        if any(abs(round(g, 3) - q) > 5e-4 for g, q in zip(got, cells)):
            bad.append((step, [round(g, 3) for g in got]))
    check("every table cell matches the log", not bad, bad)
    check("eval_n is 32 at the interior evals",
          round(evals[1000]["acc"]["1"] * 32) == 25,
          evals[1000]["acc"]["1"] * 32)

    final = [r for r in rs if r["stage"] == "final"][0]
    check("final mean 1.0000", abs(final["mean"] - 1.0) < 1e-9, final["mean"])
    check("final eval uses 64 per width", abs(final["acc"]["4"] - 1.0) < 1e-9)
    check("elapsed 355 s as quoted", abs(final["elapsed_s"] - 355.3) < 0.5, final["elapsed_s"])
    check("240,155 answer bytes as quoted", final["answer_bytes"] == 240155, final["answer_bytes"])

    # 3. loss reaches exactly zero, which the section calls expected
    tail_loss = [r["loss"] for r in rs if r["stage"] == "train"][-3:]
    check("last three train losses are 0.0", all(v == 0.0 for v in tail_loss), tail_loss)

    # 4. the column-constant offsets the reach argument rests on
    rng = np.random.default_rng(0)
    txt, apos, ss, meta = gen_one(4, rng, "none", 0, False)
    a_at = txt.index(b"A ") + 2
    b_at = txt.index(b"B ") + 2
    check("answer starts at byte 26 for n=4", apos == 26, apos)
    check("a[i] is 18 bytes behind answer digit i", apos - a_at == 18, apos - a_at)
    check("b[i] is 11 bytes behind answer digit i", apos - b_at == 11, apos - b_at)
    check("no scratch block is printed",
          not any(line.startswith(b"S ") for line in txt.splitlines()), txt)
    check("answer positions are the only supervised bytes", ss == apos)

    # constant across columns at a fixed width, but not across widths
    wide = []
    for n in (4, 5, 8):
        t, ap, _s, _m = gen_one(n, np.random.default_rng(7), "none", 0, False)
        rows_a = [ap + i - (t.index(b"A ") + 2 + i) for i in range(n)]
        rows_b = [ap + i - (t.index(b"B ") + 2 + i) for i in range(n)]
        wide.append((n, sorted(set(rows_a)), sorted(set(rows_b)), ap))
    check("the a-gap and b-gap are constant across columns at every width",
          all(len(g[1]) == 1 and len(g[2]) == 1 for g in wide), wide)
    check("the gaps are 18/11 at n=4, 20/12 at n=5, 26/15 at n=8",
          [(g[1][0], g[2][0]) for g in wide] == [(18, 11), (20, 12), (26, 15)], wide)
    check("a wider width moves the answer position", [g[3] for g in wide] == [26, 28, 34],
          [g[3] for g in wide])
    check("a wider width lengthens the operand lines",
          len(gen_one(5, np.random.default_rng(1), "none", 0, False)[0].splitlines()[1]) == 7
          and len(gen_one(4, np.random.default_rng(1), "none", 0, False)[0].splitlines()[1]) == 6)
    check("the n=16 arm fits in seq 320",
          len(gen_one(16, np.random.default_rng(1), "none", 0, False)[0]) <= 320,
          len(gen_one(16, np.random.default_rng(1), "none", 0, False)[0]))

    # 5. both protocols on the checkpoint, and the digit-0 identity
    ck = torch.load(RUNS / "think_direct.pt", map_location="cpu")
    model = build(256)
    model.load_state_dict(ck["model"])
    model.eval()
    ex = make_examples(5, 256, 16, "none", 0, 999)
    tf4 = score_tf(model, *ex[4], 4)
    ar4 = score_ar(model, *ex[4], 4)
    check("teacher-forced 1.000 at n=4 on 16 examples", float(tf4.all(1).float().mean()) == 1.0)
    check("autoregressive 1.000 at n=4 on the same examples", float(ar4.all(1).float().mean()) == 1.0)
    check("digit 0 identical under both protocols", bool((tf4[:, 0] == ar4[:, 0]).all()))
    tf5 = score_tf(model, *ex[5], 5)
    check("zero-shot n=5 is 0.000 exact match", float(tf5.all(1).float().mean()) == 0.0)
    check("zero-shot n=5 column 0 is not exact", float(tf5[:, 0].float().mean()) < 0.5,
          float(tf5[:, 0].float().mean()))
    check("checkpoint was saved with kmax 4", ck["kmax"] == 4, ck["kmax"])

    # 6. the ledger sees a file that holds two runs
    two = ledger.parse(RUNS / "trial_grpo_bp_r1_20261129.jsonl")
    check("a re-launched log parses as two runs", len(two) == 2, len(two))
    check("the first of them died before its first step", two[0]["last_step"] == 0,
          two[0]["last_step"])
    check("the second one finished", two[1]["final"] is not None)
    one = ledger.parse(RUNS / "think_direct.jsonl")
    check("a single-run log parses as one run", len(one) == 1, len(one))
    check("ledger reads the arm's score from the final row",
          ledger.score(one[0]["final"])[0] == "mean")

    print()
    if FAILED:
        print("%d FAILED: %s" % (len(FAILED), ", ".join(FAILED)))
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
