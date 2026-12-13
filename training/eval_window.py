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
import ledger  # noqa: E402
from gate_stats import band, band_pct, interval, out_of_view  # noqa: E402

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


def place(doc, at, budget, depth):
    """The window placed around the answer, and what the placement actually did.

    Four things come back rather than one because the caller was inferring them
    and inferred three of them wrongly.

    `sliced` says whether the window was shorter than the document. Only then can
    `depth` move anything, and it usually did not: at an 8,192-byte window with
    6 KB documents all three depths showed the identical whole document, so "0 of
    10 at 1/6, 10 of 10 at 1/2" was one stimulus decoded three times.

    `back` says how many bytes of the window stand between the answer and the
    question, and that is the quantity that decides difficulty. The code places
    `depth` of the reach *before* the answer, so depth 1/6 leaves 5/6 of the
    window to cross - the hard end - and depth 5/6 leaves 1/6. The buckets were
    labelled the other way round and so was the docstring, which made every depth
    table read backwards.

    `inside` says whether the answer really landed in the bytes being shown,
    which the caller used to assert rather than measure.
    """
    doc = doc or ""
    at = max(0, min(int(at), max(0, len(doc) - 1)))
    deep = min(len(doc), budget) if budget > 0 else 0
    sliced = bool(budget > 0 and len(doc) > budget)
    want = int(depth * max(0, deep - 1)) if depth is not None else 0
    start = max(0, min(at - want, max(0, len(doc) - deep)))
    tail = doc[start:start + deep]
    inside = 0 <= (at - start) < len(tail)
    back = len(tail) - (at - start) if tail else None
    return tail, sliced, back, inside


def placement(row, budget, depth):
    """`around_answer`, plus the three facts the summary needs to be honest."""
    at = row.get("answer_at")
    if at is None or budget <= 0:
        return context(row, budget), False, None, None
    tail, sliced, back, inside = place(row.get("text", ""), at, budget, depth)
    return tail + "\n" + row.get("question", ""), sliced, back, inside


def around_answer(row, budget, depth):
    """The text with the answer-bearing line placed at `depth` inside the window.

    Taking the document's tail measures two things at once - whether the model can
    read, and whether the answer happened to be near the end - and at a 512-byte
    window only ten of 160 documents put it there, which is a coin toss wearing a
    gate's clothes. Placing the answer inside the window measures the reading
    alone, and the depth is varied on purpose: the far end of the window is where
    a reader that only attends its recent bytes fails. Far is *small* depth here,
    because depth counts the reach placed before the answer; see `place`.
    """
    return placement(row, budget, depth)[0]


def self_test():
    """The placement facts the summary reads, checked without a model.

    Every gate here is a defect this file had: a depth that did not move anything
    because the window was longer than the document, a `back` that ran the wrong
    way round relative to `depth`, a visibility that was asserted instead of
    measured, and no way to tell a slice from a whole document.
    """
    seen, fails = [], []

    def gate(name, ok, detail=""):
        seen.append(name)
        print("%s  %s%s" % ("ok  " if ok else "FAIL", name,
                            "" if ok else "  [%s]" % (detail,)))
        if not ok:
            fails.append(name)

    # a window longer than the document: no slice, so depth cannot move anything
    doc = "x" * 100
    one = place(doc, 50, 200, 1.0 / 6)
    five = place(doc, 50, 200, 5.0 / 6)
    gate("a document shorter than the window is not sliced",
         one[1] is False and five[1] is False)
    gate("and every depth shows it identically, which is why the old depth "
         "column said nothing", one[0] == five[0])

    # a real slice: depth must move the answer, and smaller depth must be further
    long_doc = "0123456789" * 1000
    near = place(long_doc, 5000, 1000, 5.0 / 6)
    far = place(long_doc, 5000, 1000, 1.0 / 6)
    gate("a document longer than the window is sliced",
         near[1] is True and far[1] is True)
    gate("depth 1/6 leaves more of the window to cross than depth 5/6",
         far[2] > near[2], "%s vs %s" % (far[2], near[2]))
    gate("and it is the far end by the bucket's own threshold",
         far[2] > (2.0 / 3.0) * 1000 and near[2] < (1.0 / 3.0) * 1000,
         "%s / %s" % (far[2], near[2]))

    # back is the distance to the end of the shown text, not to the document end
    gate("back is measured against the window, not the document",
         far[2] == len(far[0]) - (5000 - (5000 - int((1.0 / 6) * 999))),
         "%s" % (far[2],))

    # the answer is really inside the bytes shown
    gate("the answer lands inside the shown bytes at every depth",
         all(p[3] for p in (near, far)))
    gate("and its byte is where the offset says it is",
         far[0][5000 - max(0, min(5000 - int((1.0 / 6) * 999), 9000))] == long_doc[5000])

    # no budget, no answer line, no claim
    gate("a row with no answer line reports no slice and no distance",
         place(long_doc, 5000, 1000, None)[1] is True
         and placement({"text": long_doc}, 1000, 0.5)[1:] == (False, None, None))

    # the summary threshold the buckets use
    gate("a fraction of budget can be formed only when budget is positive",
         (far[2] / 1000.0) > 0.67 and (near[2] / 1000.0) < 0.34)

    # A family is dropped only when a constant is a real prior, not a collision.
    # The reach draw is the case: 90 rows across seven families, most of them
    # with one repeated target, and every one of them was excluded.
    gate("one repeated target in ten rows is a collision, not a prior",
         guessable_family(0.1, 10) is False)
    gate("one repeated target in fourteen rows is a collision too",
         guessable_family(1.0 / 14, 14) is False)
    gate("five of ten sharing a target is a prior worth excluding",
         guessable_family(0.5, 10) is True)
    gate("an all-constant family is excluded at any size",
         guessable_family(1.0, 4) is True)
    gate("and a family with no rows is not evidence either way",
         guessable_family(0.0, 0) is True)
    gate("the whole reach draw keeps every family it measured",
         not any(guessable_family(1.0 / n, n) for n in (14, 18, 11, 10, 15)))

    # the column that caught a regression the visible column could not see
    mixed = [{"visible": None, "exact": True},
             {"visible": False, "exact": False},
             {"visible": True, "exact": True}]
    got = out_of_view_columns(mixed)
    gate("rows without the answer in view are counted apart from those with it",
         got["out_of_view_n"] == 2, got)
    gate("and an unplaced row is out of view rather than absent from the count",
         got["out_of_view_exact_n"] == 1, got)
    gate("an empty group is none rather than zero percent",
         out_of_view_columns([])["out_of_view_exact_pct"] is None)
    real = [{"visible": True, "exact": True}]
    gate("a row with the answer in view is not in this column at all",
         out_of_view_columns(real)["out_of_view_n"] == 0)
    gate("the union is decomposed into the two ways a row can lack its answer",
         got["out_of_view_truncated_n"] + got["out_of_view_absent_n"]
         == got["out_of_view_n"], got)
    gate("and the two halves are counted apart rather than pooled",
         got["out_of_view_truncated_n"] == 1 and got["out_of_view_absent_n"] == 1, got)
    # The whole reason the split exists: a stage can be perfect on one half and empty on
    # the other, and the union then reports a number that describes neither.
    split = ([{"visible": False, "exact": False}] * 3
             + [{"visible": None, "exact": True}] * 3)
    halves = out_of_view_columns(split)
    gate("a stage that stopped reading is not hidden by one that abstained",
         halves["out_of_view_exact_pct"] == 50.0
         and halves["out_of_view_truncated_exact_n"] == 0
         and halves["out_of_view_absent_exact_n"] == 3, halves)

    # The geometry the scorer can express. Both of these were silent failures of one
    # shape - the model being scored was not the model that was trained - and both
    # read as a number rather than as an error until they were refused.
    gate("a summarised carry cannot be scored by the ring decoder",
         "repfill" in (decoder_for(1536, "stepper") or ""))
    gate("and re-prefilling it is accepted",
         decoder_for(1536, "repfill") is None)
    gate("a bank with summaries covering the window reports the full reach",
         reach_line(16384, 4096, 1536, 8) == {"reach": 16384, "legal": True},
         reach_line(16384, 4096, 1536, 8))
    gate("a bank without them reports the reach it actually has",
         reach_line(16384, 4096, 0, 2) == {"reach": 4096, "legal": False},
         reach_line(16384, 4096, 0, 2))
    gate("and a bank at the window is legal with no summaries at all",
         reach_line(8192, 8192, 0, 2) == {"reach": 8192, "legal": True})
    gate("a model without summaries keeps the shipped decoder",
         decoder_for(0, "stepper") is None)
    gate("a checkpoint carrying a compressor cannot be scored without it",
         "summary-tiles" in (uncompressed_refusal(
             0, ["blocks.0.wq.weight", "summary_conv.conv.weight"]) or ""))
    gate("and passing the count clears it",
         uncompressed_refusal(1536, ["summary_conv.conv.weight"]) is None)
    gate("a checkpoint without one needs no flag",
         uncompressed_refusal(0, ["blocks.0.wq.weight"]) is None)

    # The report directory is made at launch, not at the write. On 09/12/26 the base
    # control of the 16,384 stage scored all 160 rows and then died on a missing parent:
    # twenty minutes of GPU computed and discarded, with the numbers stranded in a log.
    deep = os.path.join("/tmp", "ev-gate-%d" % os.getpid(), "a/b/x.json")
    gate("a report path whose directory is missing is made before any row is scored",
         os.path.isdir(ensure_report_dir(deep)), deep)
    blocked = os.path.join("/tmp", "ev-block-%d" % os.getpid())
    with open(blocked, "w", encoding="utf-8") as handle:
        handle.write("x")
    said = ""
    try:
        ensure_report_dir(os.path.join(blocked, "sub/x.json"))
    except SystemExit as why:
        said = str(why)
    gate("and one that cannot be made is refused by name, before the work",
         "cannot write the report" in said and blocked in said, said[:80])
    gate("no report path at all is not an error", ensure_report_dir("") == "")

    # The bar is stated as exact among answered, so the instrument has to state it.
    gate("a model answering everything wrongly is not one that refuses everything",
         among_answered([{"answered": True, "exact": False},
                         {"answered": False, "exact": False},
                         {"answered": False, "exact": False}]) == (1, 0))
    gate("and only answered rows enter its denominator",
         among_answered([{"answered": True, "exact": True},
                         {"answered": True, "exact": False},
                         {"answered": False, "exact": True}]) == (2, 1))
    gate("a row matched by an empty answer enters neither count",
         among_answered([{"answered": False, "exact": True}]) == (0, 0))
    gate("nothing answered is a ratio of none rather than one of zero",
         among_answered([]) == (0, 0))

    print("\nWINDOW-OK: %d gate(s), %d failed" % (len(seen), len(fails)))
    return 1 if fails else 0


def visible(row, budget):
    """Whether the answer-bearing line is inside the window that was shown."""
    at = row.get("answer_at")
    if at is None or budget <= 0:
        return None
    return int(at) >= len(row.get("text", "")) - budget


def guessable_family(score, n, prior=0.05, floor_rows=3):
    """Whether a constant answer would really pass this family.

    The rate alone is not enough, and taking it alone emptied the reading column.
    A 5% prior is tripped by a *single* repeated target as soon as the family has
    fewer than twenty rows, so on a ninety-row reach draw every family was
    excluded - including expense at 7%, meeting at 7% and meds at 10%, which are
    one coincidence each - and the summary printed "read where a guess cannot
    answer: none of 0". An empty column reads as "no evidence" when the evidence
    was in hand.

    So a constant has to be worth `floor_rows` rows before it counts as a prior
    worth excluding rather than a collision. Three is the smallest number that
    cannot be produced by a single duplicated target, which is what the false
    exclusions were.
    """
    n = max(0, int(n))
    if not n:
        return True
    # A family a constant answers wholesale is guessable however few rows it has.
    # The floor is there because one repeated target in a large family is a
    # collision rather than a prior, and that argument does not reach a family the
    # constant covers half of. Without the second clause a two-row family whose two
    # rows share a target entered the reading column - the column the 8,192 verdict
    # rests on - which is the failure this function exists to prevent, in the one
    # shape the floor could not see.
    if score >= 0.5:
        return True
    return bool(score >= prior and score * n >= floor_rows)


def prior_best(rows):
    """Per family, what always answering its commonest target would score.

    A family where a constant answers a tenth of the time cannot show that a
    stage read anything, and computing this from the rows in hand means the
    judgement follows the corpus instead of a list that would go stale without
    saying so. The row count comes back with the rate because the rate alone
    cannot tell a prior from a coincidence (see `guessable_family`).
    """
    best = {}
    for family in {r["family"] for r in rows}:
        wants = [normalise(r["want"]) for r in rows if r["family"] == family]
        n = max(1, len(wants))
        best[family] = (max(Counter(wants).values()) / n, n)
    return best


def reading_column(rows, best, prior=0.05):
    """The rows whose answer was in the window in a family a guess cannot answer."""
    return [r for r in rows if r["visible"] is True
            and not guessable_family(*best.get(r["family"], (1.0, 1)),
                                     prior=prior)]


def out_of_view_columns(results):
    """The rows where the answer was not in front of the model, counted not guessed.

    This is a verdict column, and it was being computed by hand after the fact - which is
    the defect the summary exists to prevent. Paired on reach16k, the step-6,600
    checkpoint at its own 8,192 answered 46 of these 56 rows exactly and at 16,384
    answered 21: 25 rows lost against none gained, p < 0.001. Its exact count on the 104
    rows where the answer was in view went 3 to 0, three discordant rows that no test can
    separate from chance. So the widened window's cost was not where the reach number
    looks, and a report printing only the visible column showed a run that appeared
    neither to improve nor to damage anything.

    The test is visible is not True, because these reports carry True when the answer was
    placed inside the window and None when there was no answer to place at all. A check
    for False alone counts nothing here and prints a confident zero - which this file
    nearly shipped: the first version of this function tested is False and returned zero
    rows on both reach16k reports. The union is what the column means, since the model
    was not shown the answer either way, and it is the union a stage should be judged on.
    """
    out = [r for r in results if out_of_view(r)]
    cut = [r for r in out if r["visible"] is False]
    absent = [r for r in out if r["visible"] is None]
    n = sum(1 for r in out if r["exact"])
    # The union is counted as two halves as well as one number, because the halves fail
    # differently and the union hides which one moved. A row whose answer the window
    # truncated is a reading failure; a row that carried no answer line is a refusal
    # failure. On a three-row probe of the reach profile two of the three were refusals
    # scoring exact for saying none, so a judge reading only the union would call three
    # rows of out-of-view behaviour 66.7% correct, and could not tell a stage that
    # stopped reading from one that started guessing. The printed line beside this
    # column counts the truncated half only, which is why the two disagreed in a log.
    return {"out_of_view_n": len(out), "out_of_view_exact_n": n,
            "out_of_view_exact_pct": (
                None if not out else round(100.0 * n / len(out), 1)),
            "out_of_view_exact_ci_pct": band_pct(n, len(out)),
            "out_of_view_truncated_n": len(cut),
            "out_of_view_truncated_exact_n": sum(1 for r in cut if r["exact"]),
            "out_of_view_absent_n": len(absent),
            "out_of_view_absent_exact_n": sum(1 for r in absent if r["exact"])}


def decoder_for(summary_tiles, decode):
    """Why this decoder cannot score this geometry, or None when it can.

    The stepper carry is a ring of the last keep keys, which is the same past as the
    tile join only while the join deletes everything it does not keep. A model carrying
    summaries keeps bytes the ring has dropped, so the ring would answer from a
    different past - silently, and in the direction that looks better. Refused rather
    than approximated: re-prefilling has no carry to get wrong, so repfill scores it
    correctly. A string rather than a SystemExit so a gate can ask both directions.
    """
    if int(summary_tiles or 0) > 0 and decode == "stepper":
        return ("--decode stepper cannot score a model carrying %d summarised slots: "
                "its carry is a ring of the last keys and the join keeps bytes the "
                "ring has dropped, so it would answer from a different past. Use "
                "--decode repfill" % int(summary_tiles))
    return None


def uncompressed_refusal(summary_tiles, model_keys):
    """Why this checkpoint cannot be scored without its compressor, or None.

    load_model is strict=False, so a checkpoint whose weights include a summary
    compressor loads cleanly into a model that has none - the weights drop, the join
    truncates, and the score describes a model that was never trained. Silence is the
    one answer this must not give, so the keys are checked rather than trusted.
    """
    if int(summary_tiles or 0) == 0 and any(
            str(k).startswith("summary_conv") for k in (model_keys or ())):
        return ("this checkpoint was trained with a summarised carry and "
                "--summary-tiles was not given: loading it would drop the compressor "
                "and score a truncating model instead. Pass --summary-tiles with the "
                "count the run recorded (--summary-rate too if it is not 2)")
    return None


def reach_line(window, carry, summary_tiles, rate=2):
    """The reach this report is about, and whether it is the reach it claims.

    A report that says window 16,384 and bank 4,096 has said two numbers and named no
    reach, and the reach is the third number the reader needs: 4,096 keys is 4,096 bytes
    when nothing compresses them, and 16,384 when summaries stand in for the rest. The
    trainer refuses a bank that falls short; a probe is allowed to measure one, which is
    why this is a field rather than a refusal - but an unlabelled measurement of a shorter
    reach is the number section 2.46 got wrong, so it travels with the report.
    """
    return {"reach": T.carry_span(carry, summary_tiles, rate),
            "legal": T.check_reach(window, carry, summary_tiles, rate) is None}


def ensure_report_dir(out):
    """Make the report's parent directory, or refuse before a single row is scored.

    On 09/12/26 the base control of the 16,384 stage scored all 160 rows, printed its whole
    summary, and then died opening the report because the directory it named did not exist.
    Twenty minutes of GPU were computed and discarded, and the numbers were left stranded in a
    log instead of in a report the curve could pair against its successors.

    The rule is the training cadence's: a run should learn what it cannot do at launch, while
    the person who chose the path is still looking, rather than at the end when the work is
    already done and there is no time left to redo it.
    """
    if not out:
        return ""
    parent = os.path.dirname(os.path.abspath(out))
    try:
        os.makedirs(parent, exist_ok=True)
    except OSError as why:
        raise SystemExit("cannot write the report %s: %s" % (out, why))
    return parent


def among_answered(results):
    """How many rows were answered, and how many of those were right.

    The bar a rung is judged on is stated as exact-among-answered, and that was not a
    column: exact and answered were printed side by side, so the bar had to be obtained
    by dividing one percentage by another, which throws away both counts and therefore
    the interval. The two are not the same measurement - a model that answers every row
    wrongly and one that refuses every row share an exact rate and are not the same
    model - and the second is the failure a widened window produces, so the ratio has to
    be a number the instrument states rather than one a reader reconstructs.

    Counted from the answered rows rather than as exact over answered, because an empty
    expectation can be matched by an empty answer: that row is exact and not answered,
    and taking the ratio of two totals would then exceed 100 percent.
    """
    answered = [r for r in results if r["answered"]]
    return len(answered), sum(1 for r in answered if r["exact"])


def _part1(S):
    S["ap"] = argparse.ArgumentParser()
    S["ap"].add_argument("--self-test", dest="self_test", action="store_true",
                    help="run the placement gates and exit; needs no "
                         "checkpoint and no data")
    S["ap"].add_argument("--ckpt")
    S["ap"].add_argument("--val")
    S["ap"].add_argument("--window", type=int, default=128,
                    help="bytes of reach to give the model; the checkpoint was "
                         "trained for this number, and reading it narrower or "
                         "wider measures a model nobody has")
    S["ap"].add_argument("--carry", type=int, default=0,
                    help="keys carried across tile joins; defaults to --window")
    S["ap"].add_argument("--limit", type=int, default=0)
    S["ap"].add_argument("--min-doc", dest="min_doc", type=int, default=0,
                    help="drop rows whose document is shorter than this before "
                         "decoding anything. A depth test needs documents longer "
                         "than the window or every placement shows the whole "
                         "document, so this is the filter that decides whether "
                         "the test costs anything and means anything")
    S["ap"].add_argument("--around-answer", dest="around_answer",
                    action="store_true",
                    help="place the answer-bearing line inside the window at "
                         "1/6, 1/2 or 5/6 of the reach, so the column measures "
                         "reading rather than whether the needle happened to sit "
                         "near the end of the document")
    S["ap"].add_argument("--summary-tiles", type=int, default=0, dest="summary_tiles",
                    help="the summarised carry the checkpoint was trained with (item "
                         "26d). Required to score one that has it, because the "
                         "compressor is part of the model and dropping it silently "
                         "scores a truncating model instead")
    S["ap"].add_argument("--summary-rate", type=int, default=2, dest="summary_rate",
                    help="evicted keys per summary slot, as the run recorded it")
    S["ap"].add_argument("--pointer-head", action="store_true", dest="pointer_head",
                    help="score with the learned pointer head; the stepper "
                         "carries it (SlowStepper accumulates ptr_k keys, "
                         "parity-gated), so no repfill caveat applies - "
                         "unlike --copy-ngram below")
    S["ap"].add_argument("--copy-ngram", type=int, default=0, dest="copy_ngram",
                    help="score with the hardwired induction bias over this many "
                         "trailing bytes (0 off). Only meaningful with "
                         "--decode repfill, which re-feeds the whole prompt; "
                         "the stepper feeds one byte at a time and the head "
                         "cannot see its own antecedent there")
    S["ap"].add_argument("--tile", type=int, default=0,
                    help="the forward unit, if the run used a supertile; 0 keeps "
                         "the model own")
    S["ap"].add_argument("--decode", choices=("stepper", "repfill"),
                    default="stepper",
                    help="how each byte is produced. `stepper` carries the keys "
                         "a byte may see and costs one block pass a byte; "
                         "`repfill` re-runs the whole prompt, which is what made "
                         "a 512-byte gate fourteen minutes and an 8 KB gate four "
                         "hours. Same bytes either way - keep `repfill` for "
                         "checking that, or for a checkpoint the stepper refuses")
    S["ap"].add_argument("--max-new", type=int, default=64)
    S["ap"].add_argument("--device", default="auto")
    S["ap"].add_argument("--out", default="")
    S["ap"].add_argument("--runlog", default="/data/ornith-byte/xctx/runs.jsonl")
    S["ap"].add_argument("--tag", default="")
    S["ap"].add_argument("--min-exact", type=float, default=None,
                    help="exit non-zero when exact match is below this. A stage "
                         "gate that lives in a plan is a sentence; this makes it "
                         "a command that a supervisor can fail on")
    S["ap"].add_argument("--min-visible-exact", dest="min_visible_exact",
                    type=float, default=None,
                    help="exit non-zero when exact match on the rows whose "
                         "answer was inside the window is below this. This is "
                         "the reading gate: a stage reaches a score above zero "
                         "by answering `none` on every negative row and reading "
                         "nothing, so the overall column cannot be the gate")
    S["ap"].add_argument("--min-among-answered", dest="min_among_answered",
                    type=float, default=None,
                    help="exit non-zero when exact match over the rows the model "
                         "chose to answer is below this. This is the gate the rung's "
                         "own bar is stated in: exact and answered apart can be "
                         "cleared by refusing, and their ratio cannot")
    S["ap"].add_argument("--guessable-prior", dest="guessable_prior", type=float,
                    default=0.05,
                    help="a family whose commonest target scores at least this "
                         "fraction of its rows is guessable and is left out of "
                         "the reading column, because a constant would pass it")
    S["ap"].add_argument("--min-unguessable-exact", dest="min_unguessable_exact",
                    type=float, default=None,
                    help="exit non-zero when the reading column over the "
                         "families a guess cannot answer is below this. That "
                         "column is the one that cannot be cleared by a prior")
    S["a"] = S["ap"].parse_args()
    ensure_report_dir(S["a"].out)
    if S["a"].self_test:
        return self_test()
    if not S["a"].ckpt:
        try:
            from organ.decoder import long_ckpt as _long_ckpt
            S["a"].ckpt = _long_ckpt()
        except Exception:
            pass
    if not S["a"].ckpt or not S["a"].val:
        raise SystemExit("--ckpt and --val are required unless "
                         "--self-test is given")
    S["dev"] = (("cuda" if torch.cuda.is_available() else "cpu")
           if S["a"].device == "auto" else S["a"].device)
    S["carry"] = S["a"].carry or S["a"].window
    # The geometry goes through the trainer own function rather than a copy of its
    # lines. The copy was here first and it drifted: it set window, carry and win_kv
    # and could not set a summarised carry at all, so the one geometry item 26d added
    # was the one the scorer could not express - and it failed quietly, which is how
    # the copy survived. One place is how it stops (section 2.28).
    S["why"] = decoder_for(S["a"].summary_tiles, S["a"].decode)
    if S["why"]:
        raise SystemExit(S["why"])
    S["model"], S["ck"], S["kw"], S["_pidx"] = T.load_model(S["a"].ckpt, S["dev"], summary=S["a"].summary_tiles,
                                        rate=S["a"].summary_rate,
                                        copy_ngram=S["a"].copy_ngram,
                                        pointer_head=1 if S["a"].pointer_head else 0)
    S["why"] = uncompressed_refusal(S["a"].summary_tiles, S["ck"].get("model"))
    if S["why"]:
        raise SystemExit(S["why"])
    T.set_geometry(S["model"], S["a"].window, S["carry"], tile=S["a"].tile or 0,
                   summary=S["a"].summary_tiles, rate=S["a"].summary_rate,
                   copy=S["a"].copy_ngram or None,
                   pointer=1 if S["a"].pointer_head else None)
    S["model"].eval()

    S["rows"] = [json.loads(S["l"]) for S["l"] in open(S["a"].val, encoding="utf-8")]
    if S["a"].limit:
        S["rows"] = S["rows"][:S["a"].limit]
    return None


def _part2(S):
    if S["a"].min_doc:
        S["longest"] = max([len(S["r"].get("text", "")) for S["r"] in S["rows"]] or [0])
        S["kept"] = [S["r"] for S["r"] in S["rows"] if len(S["r"].get("text", "")) >= S["a"].min_doc]
        if not S["kept"]:
            raise SystemExit("no row has a document of %d bytes or more (longest "
                             "is %d): this corpus cannot test a %d-byte window"
                             % (S["a"].min_doc, S["longest"], S["a"].window))
        print("min-doc %d kept %d of %d rows (longest %d)"
              % (S["a"].min_doc, len(S["kept"]), len(S["rows"]), S["longest"]), flush=True)
        S["rows"] = S["kept"]
    S["results"], S["times"] = [], []
    for S["index"], S["row"] in enumerate(S["rows"]):
        if S["index"] and S["index"] % 20 == 0:
            # a re-prefill decode costs about a second a row at this window, so a
            # silent tool looks hung rather than slow
            print("  %d/%d (%.0fs)" % (S["index"], len(S["rows"]), sum(S["times"])),
                  flush=True)
        S["question"] = S["row"].get("question", "")
        S["budget"] = max(0, S["a"].window - len(S["question"]) - 1)
        S["depth"] = None
        if S["a"].around_answer:
            # A row with no answer line has no depth. The bucket is read as "how
            # far back was the thing to read", and a control row - which answers
            # from the question alone - would otherwise sit in the same bucket and
            # score 100%, so a stage that has never read anything would appear to
            # read at 1/6 of its reach. Depth is an attribute of rows that have
            # something in them to find.
            if S["row"].get("answer_at") is not None:
                S["depth"] = (1.0 / 6, 0.5, 5.0 / 6)[S["index"] % 3]
            S["text"], S["sliced"], S["back"], S["inside"] = placement(S["row"], S["budget"], S["depth"])
        else:
            S["text"], S["sliced"], S["back"], S["inside"] = context(S["row"], S["budget"]), False, None, None
        S["prompt"] = [EOT] + list(S["text"].encode("utf-8")) + list(TOOL_PREFIX)
        S["t0"] = time.time()
        S["got"] = greedy(S["model"], S["prompt"], S["dev"], S["a"].max_new, S["a"].decode == "stepper")
        S["times"].append(time.time() - S["t0"])
        S["want"] = S["row"].get("target", "")
        S["shown"] = visible(S["row"], S["budget"])
        if S["a"].around_answer and S["row"].get("answer_at") is not None:
            # Measured rather than asserted: `placement` reports whether the
            # answer really landed inside the bytes the window showed. It did,
            # because `place` clamps it there, but a reader could not previously
            # tell the observation from the claim.
            S["shown"] = S["inside"]
        S["results"].append({
            "family": S["row"].get("family", "?"),
            "doc_bytes": len(S["row"].get("text", "")),
            "budget": S["budget"],
            "depth": S["depth"],
            "sliced": S["sliced"],
            "back": S["back"],
            "visible": S["shown"],
            "want": S["want"],
            "got": S["got"],
            "exact": normalise(S["got"]) == normalise(S["want"]),
            "answered": bool(normalise(S["got"])),
        })

    # Reading is judged on the families where a guess cannot answer, and which
    # those are is measured from the rows in hand rather than declared, because
    # the corpus is not fixed and a hardcoded list goes stale silently.
    S["best"] = prior_best(S["results"])
    S["guessable"] = sorted(S["f"] for S["f"] in S["best"]
                       if guessable_family(*S["best"][S["f"]], prior=S["a"].guessable_prior))
    S["hard"] = reading_column(S["results"], S["best"], S["a"].guessable_prior)
    S["hard_n"] = sum(1 for S["r"] in S["hard"] if S["r"]["exact"])
    S["hard_rate"] = (S["hard_n"] / len(S["hard"])) if S["hard"] else None

    def bucket(name, group):
        if not group:
            return
        exact = sum(1 for r in group if r["exact"]) / len(group)
        ans = sum(1 for r in group if r["answered"]) / len(group)
        print("  %-18s n=%-4d exact %5.1f%%  answered %5.1f%%"
              % (name, len(group), 100 * exact, 100 * ans))

    S["reach"] = reach_line(S["a"].window, S["carry"], S["a"].summary_tiles, S["a"].summary_rate)
    print("window %d, bank %d, reach %d%s, %d rows"
          % (S["a"].window, S["carry"], S["reach"]["reach"],
             "" if S["reach"]["legal"] else
             " (short of the window: this report prices a smaller reach)",
             len(S["results"])))
    S["clock"] = sorted(S["times"])
    print("  p50 %.0f ms  p95 %.0f ms"
          % (1000 * S["clock"][len(S["clock"]) // 2], 1000 * S["clock"][int(.95 * len(S["clock"]))]))
    print("by visibility")
    bucket("answer in window", [S["r"] for S["r"] in S["results"] if S["r"]["visible"] is True])
    bucket("out of reach", [S["r"] for S["r"] in S["results"] if S["r"]["visible"] is False])
    bucket("no answer line", [S["r"] for S["r"] in S["results"] if S["r"]["visible"] is None])
    if S["a"].around_answer:
        # Only a window shorter than its document can place anything, so only
        # those rows carry a distance. Counting them is the difference between a
        # depth profile and a document re-decoded three times.
        S["cut"] = [S["r"] for S["r"] in S["results"] if S["r"]["sliced"]]
        print("by distance back (sliced rows: %d of %d)" % (len(S["cut"]), len(S["results"])))
        if not S["cut"]:
            print("  no window was shorter than its document: depth moved "
                  "nothing, and this run cannot answer a question about reach")
        for S["name"], S["lo"], S["hi"] in (("near  <1/3", 0.0, 0.34),
                             ("middle 1/3-2/3", 0.34, 0.67),
                             ("far   >2/3", 0.67, 1.01)):
            bucket(S["name"], [S["r"] for S["r"] in S["cut"]
                          if S["r"]["back"] is not None and S["r"]["budget"] > 0
                          and S["lo"] <= (S["r"]["back"] / float(S["r"]["budget"])) < S["hi"]])
    print("by length")
    for S["lo"], S["hi"], S["name"] in ((0, 2048, "<2k"), (2048, 8192, "2-8k"),
                         (8192, 1 << 30, "8k+")):
        bucket(S["name"], [S["r"] for S["r"] in S["results"]
                      if S["lo"] <= S["r"]["doc_bytes"] < S["hi"]])
    print("by family")
    for S["fam"] in sorted({S["r"]["family"] for S["r"] in S["results"]}):
        bucket(S["fam"], [S["r"] for S["r"] in S["results"] if S["r"]["family"] == S["fam"]])
    S["exact_n"] = sum(1 for S["r"] in S["results"] if S["r"]["exact"])
    S["exact"] = S["exact_n"] / max(1, len(S["results"]))
    S["ans"] = sum(1 for S["r"] in S["results"] if S["r"]["answered"]) / max(1, len(S["results"]))
    S["answered_n"], S["answered_right_n"] = among_answered(S["results"])
    S["among"] = (S["answered_right_n"] / S["answered_n"]) if S["answered_n"] else None
    S["seen"] = [S["r"] for S["r"] in S["results"] if S["r"]["visible"] is True]
    S["seen_n"] = sum(1 for S["r"] in S["seen"] if S["r"]["exact"])
    S["visible_exact"] = (S["seen_n"] / len(S["seen"])) if S["seen"] else None
    print("exact %.1f%%%s  answered %.1f%%  visible %d/%d  visible exact %s"
          % (100 * S["exact"], band(S["exact_n"], len(S["results"])), 100 * S["ans"],
             len(S["seen"]), len(S["results"]),
             "none in window" if S["visible_exact"] is None
             else "%.1f%%%s" % (100 * S["visible_exact"], band(S["seen_n"], len(S["seen"])))))
    return None


def _part3(S):
    print("of the %d rows it answered: %s%s"
          % (S["answered_n"],
             "none" if S["among"] is None else "%.1f%%" % (100 * S["among"]),
             "" if S["among"] is None
             else band(S["answered_right_n"], S["answered_n"])))
    print("read where a guess cannot answer: %s of %d%s"
          % ("none" if S["hard_rate"] is None else "%.1f%%" % (100 * S["hard_rate"]),
             len(S["hard"]), "" if S["hard_rate"] is None else band(S["hard_n"], len(S["hard"]))))
    S["away"] = out_of_view_columns(S["results"])
    print("read where the answer was not in view: %s of %d%s "
          "(%d cut out by the window, %d with no answer line)"
          % ("none" if S["away"]["out_of_view_exact_pct"] is None
             else "%.1f%%" % S["away"]["out_of_view_exact_pct"],
             S["away"]["out_of_view_n"],
             "" if S["away"]["out_of_view_n"] == 0
             else band(S["away"]["out_of_view_exact_n"], S["away"]["out_of_view_n"]),
             S["away"]["out_of_view_truncated_n"], S["away"]["out_of_view_absent_n"]))
    if S["guessable"]:
        print("  excluded as guessable (a constant target scores this): %s"
              % ", ".join("%s %.0f%% of %d" % (S["f"], 100 * S["best"][S["f"]][0], S["best"][S["f"]][1])
                          for S["f"] in S["guessable"]))

    # The columns a stage is judged on belong in the artifact that records the
    # run, not only in the rolling log. A report that keeps the rows and not the
    # verdict invites a later reader to recompute it, and two recomputations that
    # differ slightly is how a gate stops being a gate.
    S["summary"] = {
        "val": S["a"].val, "window": S["a"].window, "carry": S["carry"], "rows": len(S["results"]),
        **reach_line(S["a"].window, S["carry"], S["a"].summary_tiles, S["a"].summary_rate),
        "around_answer": bool(S["a"].around_answer),
        # How many rows the window actually cut belongs here for the same reason the
        # verdict does: a depth profile over zero slices is the most convincing way to
        # say nothing, and the ledger row is what a later reader has. It was in the
        # report and missing from the record for a day, which is enough to make the
        # reach number uncheckable from the log.
        "sliced_n": sum(1 for S["r"] in S["results"] if S["r"]["sliced"]),
        "exact_pct": round(100 * S["exact"], 1),
        "exact_ci_pct": band_pct(S["exact_n"], len(S["results"])),
        "answered_pct": round(100 * S["ans"], 1),
        # The bar's own column, with its counts, so a later reader can check the ratio
        # and its interval instead of dividing two rounded percentages.
        "answered_n": S["answered_n"],
        "among_answered_n": S["answered_right_n"],
        "among_answered_pct": None if S["among"] is None else round(100 * S["among"], 1),
        "among_answered_ci_pct": band_pct(S["answered_right_n"], S["answered_n"]),
        "visible_n": len(S["seen"]),
        "visible_exact_n": S["seen_n"],
        "visible_exact_pct": (
            None if S["visible_exact"] is None else round(100 * S["visible_exact"], 1)),
        "visible_exact_ci_pct": band_pct(S["seen_n"], len(S["seen"])),
        "unguessable_n": len(S["hard"]),
        "unguessable_exact_n": S["hard_n"],
        "unguessable_exact_pct": (
            None if S["hard_rate"] is None else round(100 * S["hard_rate"], 1)),
        "unguessable_ci_pct": band_pct(S["hard_n"], len(S["hard"])),
        # What the window did not have to cut. Beside the visible column because a
        # widened window fails here first and fails quietly: on reach16k the reading
        # column moved three rows and this one moved twenty-five.
        **S["away"],
        "guessable_families": S["guessable"],
        # The recipe that produced the score, not only the geometry it was scored at.
        # reach_line() states the reach that a bank plus slots implies, but nothing said
        # whether this run of the eval actually passed the summarised carry through, and
        # a report scored without it has the same window and the same bank and is a
        # different model. Found by rehearsing: the flag was given and the artifact said
        # None, so the artifact could not have been checked against the run.
        "summary_tiles": int(S["a"].summary_tiles or 0),
        "summary_rate": int(S["a"].summary_rate) if int(S["a"].summary_tiles or 0) else None,
        "decode": S["a"].decode,
        "tile": int(S["a"].tile or 0),
        "pointer_head": int(S["a"].pointer_head or 0),
        "copy_ngram": int(S["a"].copy_ngram or 0),
    }
    if S["a"].out:
        with open(S["a"].out, "w", encoding="utf-8") as S["handle"]:
            json.dump({"ckpt": S["a"].ckpt, "window": S["a"].window,
                       "summary": S["summary"], "rows": S["results"]},
                      S["handle"], indent=1)
        print("wrote %s" % S["a"].out)
    if S["a"].runlog:
        S["record"] = dict(S["summary"], at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                      tag=S["a"].tag, kind="eval", ckpt=S["a"].ckpt,
                      p50_ms=round(1000 * S["clock"][len(S["clock"]) // 2], 1),
                      seconds=round(sum(S["times"]), 1))
        ledger.append(S["record"], S["a"].runlog)

    # A threshold that is not met is a failure, and a threshold set on an empty
    # bucket is an unknown rather than a pass: otherwise a stage clears its
    # reading gate by producing no readable rows at all.
    S["failed"] = []
    if S["a"].min_exact is not None and 100 * S["exact"] < S["a"].min_exact:
        S["failed"].append("exact %.1f%% is below %.1f%%"
                      % (100 * S["exact"], S["a"].min_exact))
    if S["a"].min_visible_exact is not None:
        if S["visible_exact"] is None:
            S["failed"].append("no row had its answer in the window to read")
        elif 100 * S["visible_exact"] < S["a"].min_visible_exact:
            S["failed"].append("visible exact %.1f%% is below %.1f%%"
                          % (100 * S["visible_exact"], S["a"].min_visible_exact))
    if S["a"].min_among_answered is not None:
        if S["among"] is None:
            S["failed"].append("no row was answered at all, so there is no ratio to gate")
        elif 100 * S["among"] < S["a"].min_among_answered:
            S["failed"].append("exact among answered %.1f%% is below %.1f%%"
                          % (100 * S["among"], S["a"].min_among_answered))
    if S["a"].min_unguessable_exact is not None:
        if S["hard_rate"] is None:
            S["failed"].append("every family was guessable, so the reading column "
                          "held no row that a constant could not have answered")
        elif 100 * S["hard_rate"] < S["a"].min_unguessable_exact:
            S["failed"].append("reading where a guess cannot answer %.1f%% is below "
                          "%.1f%%" % (100 * S["hard_rate"], S["a"].min_unguessable_exact))
    for S["why"] in S["failed"]:
        print("GATE-FAILED " + S["why"])
    return 1 if S["failed"] else 0
    return None



def main():
    S = {}
    r = _part1(S)
    if r is not None:
        return r
    r = _part2(S)
    if r is not None:
        return r
    r = _part3(S)
    if r is not None:
        return r
    return 0


if __name__ == "__main__":
    sys.exit(main())
