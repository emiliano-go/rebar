#!/usr/bin/env python3
"""Score the decoder on documents it cannot fit, so the window has a number.

The question this answers is not "is the model good" but "how much of the
document does the model actually read". A generated row carries a document, a
question that never restates the answer, the canonical command that answers it,
and the byte offset where the answer sits. Given those, two numbers fall out:

  * exact match, the command byte-for-byte after normalisation; and
  * whether the answer was even inside the window the model attends, computed
    from the offset rather than guessed.

Splitting accuracy by that second fact is the whole point. A model that scores
zero on long documents and perfect on short ones has not failed at reasoning, it
has failed at reach, and only the split tells the two apart. So every report
carries accuracy-when-visible and accuracy-when-not, and a reader who wants to
know whether a stage bought depth looks at the first column and whether it broke
anything looks at the second.

The window is set here rather than discovered, because at S0 the checkpoint
attends 128 bytes whatever this program passes it: giving it eight kilobytes of
context would only measure the truncation twice. Later stages raise `--window`
as the trained window grows, and the harness does not change.

Usage:
    PYTHONPATH=... python training/eval_long.py --corpus /data/.../val.jsonl \
        --window 128 --limit 160 --out /data/.../s0.json
"""
import argparse
import json
import os
import statistics
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REBAR = os.path.dirname(HERE)
TOOLS = os.path.join(REBAR, "tool_system")
MCP = os.environ.get("REBAR_MCP",
                     os.path.join(os.path.dirname(REBAR), "rebar-mcp"))
for path in (REBAR, TOOLS, MCP):
    if path not in sys.path:
        sys.path.insert(0, path)


def normalise(text):
    """Compare commands as a doorman would, not as a string comparison would."""
    if text is None:
        return ""
    out = " ".join(str(text).lower().split())
    return out.strip(" .")


def load_rows(path, limit):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows[:limit] if limit else rows


def context_of(row, budget):
    """The text the model is shown: the tail of the document, then the question.

    Three cases, and the difference between them matters. A negative budget is a
    question that does not fit the ceiling at all, so nothing is shown. A budget
    of zero is a question with no document in front of it, which is the control:
    it says whether the decoder can answer when nothing is diluting the request.
    Anything larger is that many bytes of the document's tail, then the question,
    which is never truncated because shortening the question would measure the
    harness rather than the model.
    """
    if budget < 0:
        return ""
    question = row.get("question", "")
    if budget == 0:
        return question
    doc = row.get("text", "")
    tail = doc[-budget:] if len(doc) > budget else doc
    return tail + "\n" + question


def visible(row, budget):
    """Whether the answer sat inside the bytes the model was given."""
    answer_at = row.get("answer_at")
    doc_len = len(row.get("text", ""))
    if answer_at is None or budget <= 0:
        return None
    return int(answer_at) >= doc_len - budget


def bucket_of(doc_len):
    if doc_len < 2048:
        return "<2k"
    if doc_len < 8192:
        return "2-8k"
    return "8-32k"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/data/ornith-byte/longctx/v3/val.jsonl")
    ap.add_argument("--window", type=int, default=128,
                    help="bytes of document offered before the question")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--no-doorman", action="store_true",
                    help="skip replaying proposals through the store")
    ap.add_argument("--ckpt", default=os.environ.get(
        "REBAR_INTENT_CKPT", "/data/ornith-byte/rebar8_intent.pt"),
        help="checkpoint to score; production pins its own in the unit")
    ap.add_argument("--doc-bytes", type=int, default=-1,
                    help="override the document budget, to sweep how much "
                         "preceding text the decoder tolerates")
    args = ap.parse_args()
    os.environ["REBAR_INTENT_CKPT"] = args.ckpt

    rows = load_rows(args.corpus, args.limit)
    if not rows:
        print("EVAL-SKIPPED the corpus is empty")
        return 0

    # `warm()` refuses to load unless the service has opted in, which is the
    # right default for a process that may never be asked a question. A harness
    # that exists to measure the decoder is asking, so it opts in itself.
    os.environ.setdefault("REBAR_DECODER", "1")
    try:
        import intent_decoder
    except ImportError as error:
        print("EVAL-SKIPPED no decoder here: %s" % error)
        return 0
    if not intent_decoder.available():
        print("EVAL-SKIPPED no checkpoint at %s" % args.ckpt)
        return 0

    started = time.perf_counter()
    warm_ms = intent_decoder.warm()
    if warm_ms is None:
        print("EVAL-SKIPPED the decoder would not warm")
        return 0
    ceiling = min(args.window, getattr(intent_decoder, "MAX_TEXT", args.window))
    print("loaded in %.0f ms; %d rows; backend %s; ceiling %d bytes"
          % (warm_ms, len(rows), intent_decoder.backend(), ceiling))

    doorman = None
    if not args.no_doorman:
        from rebartools import tool_ctl
        doorman = tool_ctl

    results = []
    times = []
    for index, row in enumerate(rows):
        question = row.get("question", "")
        room = ceiling - len(question) - 1
        over = room < 0
        if over:
            budget = -1
        elif args.doc_bytes >= 0:
            budget = min(args.doc_bytes, room)
        else:
            budget = room
        text = context_of(row, budget)
        at = time.perf_counter()
        try:
            proposal = intent_decoder.decode(text)
        except Exception as error:  # a decode that raises is a wrong answer
            proposal = None
            row = dict(row, decode_error=str(error))
        times.append((time.perf_counter() - at) * 1000.0)
        want = normalise(row.get("target"))
        got = normalise(proposal)
        status = None
        if doorman is not None and proposal:
            directory = tempfile.mkdtemp(prefix="eval-")
            try:
                ctl = doorman.ToolCtl(user="eval", data=directory, registry=None)
                status = ctl.handle(proposal).get("status")
            except Exception as error:
                status = "raised: %s" % error
        results.append({
            "family": row.get("family"),
            "doc_bytes": len(row.get("text", "")),
            "question_chars": len(row.get("question", "")),
            "visible": visible(row, budget),
            "budget": budget,
            "over_ceiling": over,
            "want": want,
            "got": got,
            "exact": bool(want) and want == got,
            "answered": bool(got) and got != "none",
            "doorman": status,
        })
        if (index + 1) % 25 == 0:
            print("  %d/%d" % (index + 1, len(rows)), flush=True)

    def rate(rows_subset, key):
        if not rows_subset:
            return None
        return round(100.0 * sum(1 for r in rows_subset if r[key]) / len(rows_subset), 1)

    def line(name, subset):
        exact = rate(subset, "exact")
        answered = rate(subset, "answered")
        if exact is None:
            print("  %-18s none" % name)
            return
        print("  %-18s n=%-4d exact %5.1f%%  answered %5.1f%%"
              % (name, len(subset), exact, answered))

    print("\nby visibility")
    for label, subset in (
        ("answer visible", [r for r in results if r["visible"] is True]),
        ("answer out of reach", [r for r in results if r["visible"] is False]),
        ("no answer offset", [r for r in results if r["visible"] is None
                              and not r["over_ceiling"]]),
        ("question over ceiling", [r for r in results if r["over_ceiling"]]),
    ):
        line(label, subset)

    print("\nby length")
    for label in ("<2k", "2-8k", "8-32k"):
        line(label, [r for r in results if bucket_of(r["doc_bytes"]) == label])

    print("\nby family")
    families = sorted({r["family"] for r in results if r["family"]})
    for family in families:
        line(family, [r for r in results if r["family"] == family])

    overall = [r for r in results]
    exact = rate(overall, "exact")
    answered = rate(overall, "answered")
    accepted = [r for r in overall if r["doorman"] == "done"]
    visible_hit = [r for r in overall if r["visible"] is True and r["exact"]]
    times.sort()

    def pct(values, q):
        if not values:
            return None
        return round(values[min(len(values) - 1, int(q * len(values)))], 1)

    report = {
        "corpus": args.corpus,
        "window": args.window,
        "ceiling": ceiling,
        "over_ceiling": sum(1 for r in overall if r["over_ceiling"]),
        "rows": len(overall),
        "exact_pct": exact,
        "answered_pct": answered,
        "doorman_done_pct": round(100.0 * len(accepted) / len(overall), 1),
        "visible_rows": sum(1 for r in overall if r["visible"] is True),
        "visible_exact": len(visible_hit),
        "p50_ms": pct(times, 0.50),
        "p95_ms": pct(times, 0.95),
        "elapsed_s": round(time.perf_counter() - started, 1),
        "by_family": {f: {
            "n": sum(1 for r in overall if r["family"] == f),
            "exact_pct": rate([r for r in overall if r["family"] == f], "exact"),
        } for f in families},
        "results": results,
    }
    print("\nexact %.1f%%  answered %.1f%%  doorman done %.1f%%  p50 %.1f ms  p95 %.1f ms"
          % (exact or 0.0, answered or 0.0, report["doorman_done_pct"],
             report["p50_ms"] or 0.0, report["p95_ms"] or 0.0))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1, sort_keys=True)
        print("wrote %s" % args.out)
    print("EVAL-OK" if exact is not None else "EVAL-EMPTY")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
