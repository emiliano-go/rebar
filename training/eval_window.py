"""Score a checkpoint on long documents at the window the checkpoint was trained for.

`intent_decoder` is the served tier and is pinned at 128 bytes: its stepper keeps
a 193-key ring and its Rust dump carries one window. That is correct for a
service and useless for a ladder - S2 through S5 are checkpoints whose whole
point is a different reach, and they cannot be measured by a reader that only
ever attends 128 bytes.

So this reads the checkpoint directly, with the window given on the command line,
and decodes greedily byte by byte. The full re-prefill per byte would be
unaffordable at 8 KB if it decoded one document at a time in a large model; here
the model is 128-wide and 8 layers, so a 560-byte prompt costs about 2 ms and a
160-row set finishes in seconds, which is the right trade for a numbers tool.

The layout matches eval_long.py on purpose - the last `budget` bytes of the
document, a newline, then the question - so a window in this tool and a ceiling
in that one are the same experiment, and S2's number is comparable to S0's.
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch  # noqa: E402
import train_intent as T  # noqa: E402

EOT = T.EOT
TOOL_PREFIX = T.TOOL_PREFIX


def normalise(text):
    """Case and spacing folded, quotes dropped.

    The same comparison eval_long.py makes through the product's own doorman, so
    a row cannot be exact in one tool and wrong in the other because one of them
    cared about a double space.
    """
    out = " ".join((text or "").strip().lower().split())
    return out.strip("\"'` ")


_STEPPER_REFUSED = False


def greedy(model, prompt, dev, max_new, use_stepper=True):
    """Bytes until the command ends.

    `use_stepper` carries the keys the mask lets a byte see and feeds one byte at
    a time, so a step costs one block pass instead of a forward over the whole
    prompt. The two are the same arithmetic, checked at two windows by
    `stepper_equivalence`, so the choice is cost alone - and cost is what decides
    whether a stage's gate is reachable: 160 rows at 512 bytes took fourteen
    minutes re-prefilling and an 8 KB gate would have taken four hours. A
    checkpoint the stepper refuses (index, mem, engram, n_passes > 1) falls back
    to re-prefilling, loudly, rather than failing an evaluation for a reason that
    has nothing to do with the stage.
    """
    global _STEPPER_REFUSED
    out = []
    with torch.no_grad():
        if use_stepper and not _STEPPER_REFUSED:
            try:
                from kvcache import SlowStepper
                st = SlowStepper(model, window=int(model.window))
                logits = st.chunk(torch.tensor([prompt], device=dev,
                                               dtype=torch.long))
                nxt = int(logits[0, -1].argmax())
                for _ in range(max_new):
                    if nxt == EOT or nxt == 10 or nxt >= 256:
                        break
                    out.append(nxt)
                    logits = st.byte(torch.tensor([[nxt]], device=dev,
                                                  dtype=torch.long))
                    nxt = int(logits[0, -1].argmax())
                return bytes(out).decode("utf-8", "replace")
            except (NotImplementedError, ValueError) as why:
                _STEPPER_REFUSED = True
                sys.stderr.write("eval_window: the stepper refused this "
                                 "checkpoint (%s); re-prefilling for the rest "
                                 "of this run\n" % why)
        ids = torch.tensor([prompt], device=dev, dtype=torch.long)
        logits, _ = model(ids, ids_cpu=ids.cpu())
        nxt = int(logits[0, -1].argmax())
        for _ in range(max_new):
            if nxt == EOT or nxt == 10 or nxt >= 256:
                break
            out.append(nxt)
            ids = torch.cat([ids, torch.tensor([[nxt]], device=dev)], dim=1)
            logits, _ = model(ids, ids_cpu=ids.cpu())
            nxt = int(logits[0, -1].argmax())
    return bytes(out).decode("utf-8", "replace")


def context(row, budget):
    """The text one example presents, exactly as eval_long.py builds it."""
    question = row.get("question", "")
    if budget <= 0:
        return question
    doc = row.get("text", "")
    tail = doc[-budget:] if len(doc) > budget else doc
    return tail + "\n" + question


def around_answer(row, budget, depth):
    """The text with the answer-bearing line placed at `depth` inside the window.

    Taking the document's tail measures two things at once - whether the model can
    read, and whether the answer happened to be near the end - and at a 512-byte
    window only ten of 160 documents put it there, which is a coin toss wearing a
    gate's clothes. Placing the answer inside the window measures the reading
    alone, and the depth is varied on purpose: the far end of the window is where
    a reader that only attends its recent bytes fails, and a stage that cannot say
    it reads at 5/6 of its own reach has not widened anything.
    """
    doc = row.get("text", "")
    question = row.get("question", "")
    at = row.get("answer_at")
    if at is None or budget <= 0:
        return context(row, budget)
    at = max(0, min(int(at), max(0, len(doc) - 1)))
    deep = min(len(doc), budget)
    want = int(depth * max(0, deep - 1))
    start = max(0, min(at - want, max(0, len(doc) - deep)))
    tail = doc[start:start + deep]
    if start > at:
        tail = doc[at:at + deep]
    return tail + "\n" + question


def interval(k, n, z=1.96):
    """Wilson score interval for k successes of n, as fractions, or None.

    The decision column is small. S2b read 3 rows of 110, which is 2.7% whose own
    95% interval runs to 7.7%, so a stage could triple its reading and still look
    like noise, or look like progress on a lucky draw. A point estimate cannot
    carry a decision at that size, so the interval is computed here and travels
    with every number that sets a gate.
    """
    if n <= 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def band(k, n):
    """The interval as a printable suffix, empty when there is nothing to show."""
    got = interval(k, n)
    if got is None:
        return ""
    return " [%.1f-%.1f]" % (100 * got[0], 100 * got[1])


def band_pct(k, n):
    got = interval(k, n)
    if got is None:
        return None
    return [round(100 * got[0], 1), round(100 * got[1], 1)]


def visible(row, budget):
    """Whether the answer-bearing line is inside the window that was shown."""
    at = row.get("answer_at")
    if at is None or budget <= 0:
        return None
    return int(at) >= len(row.get("text", "")) - budget


def prior_best(rows):
    """Per family, what always answering its commonest target would score.

    A family where a constant answers a tenth of the time cannot show that a
    stage read anything, and computing this from the rows in hand means the
    judgement follows the corpus instead of a list that would go stale without
    saying so.
    """
    best = {}
    for family in {r["family"] for r in rows}:
        wants = [normalise(r["want"]) for r in rows if r["family"] == family]
        best[family] = max(Counter(wants).values()) / max(1, len(wants))
    return best


def reading_column(rows, best, prior=0.05):
    """The rows whose answer was in the window in a family a guess cannot answer."""
    return [r for r in rows if r["visible"] is True
            and best.get(r["family"], 0.0) < prior]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--window", type=int, default=128,
                    help="bytes of reach to give the model; the checkpoint was "
                         "trained for this number, and reading it narrower or "
                         "wider measures a model nobody has")
    ap.add_argument("--carry", type=int, default=0,
                    help="keys carried across tile joins; defaults to --window")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--around-answer", dest="around_answer",
                    action="store_true",
                    help="place the answer-bearing line inside the window at "
                         "1/6, 1/2 or 5/6 of the reach, so the column measures "
                         "reading rather than whether the needle happened to sit "
                         "near the end of the document")
    ap.add_argument("--decode", choices=("stepper", "repfill"),
                    default="stepper",
                    help="how each byte is produced. `stepper` carries the keys "
                         "a byte may see and costs one block pass a byte; "
                         "`repfill` re-runs the whole prompt, which is what made "
                         "a 512-byte gate fourteen minutes and an 8 KB gate four "
                         "hours. Same bytes either way - keep `repfill` for "
                         "checking that, or for a checkpoint the stepper refuses")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="")
    ap.add_argument("--runlog", default="/data/ornith-byte/xctx/runs.jsonl")
    ap.add_argument("--tag", default="")
    ap.add_argument("--min-exact", type=float, default=None,
                    help="exit non-zero when exact match is below this. A stage "
                         "gate that lives in a plan is a sentence; this makes it "
                         "a command that a supervisor can fail on")
    ap.add_argument("--min-visible-exact", dest="min_visible_exact",
                    type=float, default=None,
                    help="exit non-zero when exact match on the rows whose "
                         "answer was inside the window is below this. This is "
                         "the reading gate: a stage reaches a score above zero "
                         "by answering `none` on every negative row and reading "
                         "nothing, so the overall column cannot be the gate")
    ap.add_argument("--guessable-prior", dest="guessable_prior", type=float,
                    default=0.05,
                    help="a family whose commonest target scores at least this "
                         "fraction of its rows is guessable and is left out of "
                         "the reading column, because a constant would pass it")
    ap.add_argument("--min-unguessable-exact", dest="min_unguessable_exact",
                    type=float, default=None,
                    help="exit non-zero when the reading column over the "
                         "families a guess cannot answer is below this. That "
                         "column is the one that cannot be cleared by a prior")
    a = ap.parse_args()
    dev = (("cuda" if torch.cuda.is_available() else "cpu")
           if a.device == "auto" else a.device)
    carry = a.carry or a.window
    model, ck, kw, _pidx = T.load_model(a.ckpt, dev)
    model.window = a.window
    model.carry = carry
    model.win_kv = carry
    for blk in model.blocks:
        blk.window = a.window
    model.eval()

    rows = [json.loads(l) for l in open(a.val, encoding="utf-8")]
    if a.limit:
        rows = rows[:a.limit]
    results, times = [], []
    for index, row in enumerate(rows):
        if index and index % 20 == 0:
            # a re-prefill decode costs about a second a row at this window, so a
            # silent tool looks hung rather than slow
            print("  %d/%d (%.0fs)" % (index, len(rows), sum(times)),
                  flush=True)
        question = row.get("question", "")
        budget = max(0, a.window - len(question) - 1)
        depth = None
        if a.around_answer:
            # A row with no answer line has no depth. The bucket is read as "how
            # far back was the thing to read", and a control row - which answers
            # from the question alone - would otherwise sit in the same bucket and
            # score 100%, so a stage that has never read anything would appear to
            # read at 1/6 of its reach. Depth is an attribute of rows that have
            # something in them to find.
            if row.get("answer_at") is not None:
                depth = (1.0 / 6, 0.5, 5.0 / 6)[index % 3]
            text = around_answer(row, budget, depth)
        else:
            text = context(row, budget)
        prompt = [EOT] + list(text.encode("utf-8")) + list(TOOL_PREFIX)
        t0 = time.time()
        got = greedy(model, prompt, dev, a.max_new, a.decode == "stepper")
        times.append(time.time() - t0)
        want = row.get("target", "")
        shown = visible(row, budget)
        if a.around_answer and row.get("answer_at") is not None:
            shown = True
        results.append({
            "family": row.get("family", "?"),
            "doc_bytes": len(row.get("text", "")),
            "budget": budget,
            "depth": depth,
            "visible": shown,
            "want": want,
            "got": got,
            "exact": normalise(got) == normalise(want),
            "answered": bool(normalise(got)),
        })

    # Reading is judged on the families where a guess cannot answer, and which
    # those are is measured from the rows in hand rather than declared, because
    # the corpus is not fixed and a hardcoded list goes stale silently.
    best = prior_best(results)
    guessable = sorted(f for f in best if best[f] >= a.guessable_prior)
    hard = reading_column(results, best, a.guessable_prior)
    hard_n = sum(1 for r in hard if r["exact"])
    hard_rate = (hard_n / len(hard)) if hard else None

    def bucket(name, group):
        if not group:
            return
        exact = sum(1 for r in group if r["exact"]) / len(group)
        ans = sum(1 for r in group if r["answered"]) / len(group)
        print("  %-18s n=%-4d exact %5.1f%%  answered %5.1f%%"
              % (name, len(group), 100 * exact, 100 * ans))

    print("window %d, carry %d, %d rows" % (a.window, carry, len(results)))
    clock = sorted(times)
    print("  p50 %.0f ms  p95 %.0f ms"
          % (1000 * clock[len(clock) // 2], 1000 * clock[int(.95 * len(clock))]))
    print("by visibility")
    bucket("answer in window", [r for r in results if r["visible"] is True])
    bucket("out of reach", [r for r in results if r["visible"] is False])
    bucket("no answer line", [r for r in results if r["visible"] is None])
    if a.around_answer:
        print("by depth")
        for name, lo, hi in (("1/6 near", 0.0, 0.34),
                             ("1/2 middle", 0.34, 0.67),
                             ("5/6 far", 0.67, 1.01)):
            bucket(name, [r for r in results if r["depth"] is not None
                          and lo <= r["depth"] < hi])
    print("by length")
    for lo, hi, name in ((0, 2048, "<2k"), (2048, 8192, "2-8k"),
                         (8192, 1 << 30, "8k+")):
        bucket(name, [r for r in results
                      if lo <= r["doc_bytes"] < hi])
    print("by family")
    for fam in sorted({r["family"] for r in results}):
        bucket(fam, [r for r in results if r["family"] == fam])
    exact_n = sum(1 for r in results if r["exact"])
    exact = exact_n / max(1, len(results))
    ans = sum(1 for r in results if r["answered"]) / max(1, len(results))
    seen = [r for r in results if r["visible"] is True]
    seen_n = sum(1 for r in seen if r["exact"])
    visible_exact = (seen_n / len(seen)) if seen else None
    print("exact %.1f%%%s  answered %.1f%%  visible %d/%d  visible exact %s"
          % (100 * exact, band(exact_n, len(results)), 100 * ans,
             len(seen), len(results),
             "none in window" if visible_exact is None
             else "%.1f%%%s" % (100 * visible_exact, band(seen_n, len(seen)))))
    print("read where a guess cannot answer: %s of %d%s"
          % ("none" if hard_rate is None else "%.1f%%" % (100 * hard_rate),
             len(hard), "" if hard_rate is None else band(hard_n, len(hard))))
    if guessable:
        print("  excluded as guessable (a constant target scores this): %s"
              % ", ".join("%s %.0f%%" % (f, 100 * best[f]) for f in guessable))

    if a.out:
        with open(a.out, "w", encoding="utf-8") as handle:
            json.dump({"ckpt": a.ckpt, "window": a.window, "rows": results},
                      handle, indent=1)
        print("wrote %s" % a.out)
    if a.runlog:
        record = {
            "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "tag": a.tag, "kind": "eval", "ckpt": a.ckpt, "val": a.val,
            "window": a.window, "carry": carry, "rows": len(results),
            "around_answer": bool(a.around_answer),
            "exact_pct": round(100 * exact, 1),
            "exact_ci_pct": band_pct(exact_n, len(results)),
            "answered_pct": round(100 * ans, 1),
            "visible_n": len(seen),
            "visible_exact_pct": (
                None if visible_exact is None else round(100 * visible_exact, 1)),
            "visible_exact_ci_pct": band_pct(seen_n, len(seen)),
            "unguessable_n": len(hard),
            "unguessable_exact_pct": (
                None if hard_rate is None else round(100 * hard_rate, 1)),
            "unguessable_ci_pct": band_pct(hard_n, len(hard)),
            "guessable_families": guessable,
            "p50_ms": round(1000 * clock[len(clock) // 2], 1),
            "seconds": round(sum(times), 1),
        }
        with open(a.runlog, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    # A threshold that is not met is a failure, and a threshold set on an empty
    # bucket is an unknown rather than a pass: otherwise a stage clears its
    # reading gate by producing no readable rows at all.
    failed = []
    if a.min_exact is not None and 100 * exact < a.min_exact:
        failed.append("exact %.1f%% is below %.1f%%"
                      % (100 * exact, a.min_exact))
    if a.min_visible_exact is not None:
        if visible_exact is None:
            failed.append("no row had its answer in the window to read")
        elif 100 * visible_exact < a.min_visible_exact:
            failed.append("visible exact %.1f%% is below %.1f%%"
                          % (100 * visible_exact, a.min_visible_exact))
    if a.min_unguessable_exact is not None:
        if hard_rate is None:
            failed.append("every family was guessable, so the reading column "
                          "held no row that a constant could not have answered")
        elif 100 * hard_rate < a.min_unguessable_exact:
            failed.append("reading where a guess cannot answer %.1f%% is below "
                          "%.1f%%" % (100 * hard_rate, a.min_unguessable_exact))
    for why in failed:
        print("GATE-FAILED " + why)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
