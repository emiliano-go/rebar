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


def greedy(model, prompt, dev, max_new):
    """Bytes until the command ends, re-prefilling the whole prompt each step."""
    ids = torch.tensor([prompt], device=dev, dtype=torch.long)
    out = []
    with torch.no_grad():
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


def visible(row, budget):
    """Whether the answer-bearing line is inside the window that was shown."""
    at = row.get("answer_at")
    if at is None or budget <= 0:
        return None
    return int(at) >= len(row.get("text", "")) - budget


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
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="")
    ap.add_argument("--runlog", default="/data/ornith-byte/xctx/runs.jsonl")
    ap.add_argument("--tag", default="")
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
    for row in rows:
        question = row.get("question", "")
        budget = max(0, a.window - len(question) - 1)
        text = context(row, budget)
        prompt = [EOT] + list(text.encode("utf-8")) + list(TOOL_PREFIX)
        t0 = time.time()
        got = greedy(model, prompt, dev, a.max_new)
        times.append(time.time() - t0)
        want = row.get("target", "")
        results.append({
            "family": row.get("family", "?"),
            "doc_bytes": len(row.get("text", "")),
            "budget": budget,
            "visible": visible(row, budget),
            "want": want,
            "got": got,
            "exact": normalise(got) == normalise(want),
            "answered": bool(normalise(got)),
        })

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
    print("by length")
    for lo, hi, name in ((0, 2048, "<2k"), (2048, 8192, "2-8k"),
                         (8192, 1 << 30, "8k+")):
        bucket(name, [r for r in results
                      if lo <= r["doc_bytes"] < hi])
    print("by family")
    for fam in sorted({r["family"] for r in results}):
        bucket(fam, [r for r in results if r["family"] == fam])
    exact = sum(1 for r in results if r["exact"]) / max(1, len(results))
    ans = sum(1 for r in results if r["answered"]) / max(1, len(results))
    seen = [r for r in results if r["visible"] is True]
    print("exact %.1f%%  answered %.1f%%  visible %d/%d"
          % (100 * exact, 100 * ans, len(seen), len(results)))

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
            "exact_pct": round(100 * exact, 1),
            "answered_pct": round(100 * ans, 1),
            "visible_n": len(seen),
            "visible_exact_pct": (
                round(100 * sum(1 for r in seen if r["exact"]) / len(seen), 1)
                if seen else None),
            "p50_ms": round(1000 * clock[len(clock) // 2], 1),
            "seconds": round(sum(times), 1),
        }
        with open(a.runlog, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
