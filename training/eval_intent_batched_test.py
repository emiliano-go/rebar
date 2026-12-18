"""Does the batched audit measure the same model the product serves?

The audit exists to make a recipe search affordable, and the only thing that
makes it believable is that it is not a second answer. Three properties are
gated here, each of which has been a real failure mode somewhere in this
repository:

  * the trace tail is the product's rule. A trace-trained arm answers
    "derivation >> command" and organ/decoder.py replays the tail after the
    last marker. A report that compares the whole decode against a target that
    never contains a derivation reads as a model that cannot answer, and the
    number is wrong in the pessimistic direction, which is the kind that gets
    believed.
  * right padding is causally safe. A row's logits at its last real position
    must equal the logits the same row gets alone - the batched forward pads
    with zeros, and a future change that made the mask read a pad would move
    every short row in a batch.
  * the batched greedy decode emits the same answer as the single-row
    production decode. Different matmul shapes can flip a near-tie between two
    spellings of the same token, so the comparison is on normalise(raw), which
    is the form every scored metric reads; a byte difference that survives it
    is a real one.

It needs torch and the base checkpoint; without either it skips rather than
failing, because "the model is not installed here" is not "the code is wrong".
"""
import json
import os
import sys

try:
    import torch
except Exception:
    print("EVAL-INTENT-BATCHED-SKIP: no torch in this interpreter")
    raise SystemExit(0)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "model"))

import eval_intent as E  # noqa: E402
import eval_intent_batched as B  # noqa: E402
import train_intent as T  # noqa: E402

CKPT = os.environ.get("REBAR_BASE_CKPT",
                      "/data/ornith-byte/rebar8_v6_clean.pt")
FAILS = []


def gate(name, ok, detail=None):
    print("  %-62s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


def test_tail():
    gate("a trace decode is read as its tail",
         B.trace_tail("tool shopping | action query >> what is on my list")
         == "what is on my list")
    gate("the last marker wins when a value contains one",
         B.trace_tail("tool a >> x >> y") == "y")
    gate("a plain decode is left alone",
         B.trace_tail("add milk to my shopping list")
         == "add milk to my shopping list")
    gate("the tail is normalised like the product does",
         B.production("tool x | action y >> Add Milk  To My List")
         == "add milk to my list", B.production("a >> Add Milk"))
    gate("an empty decode stays empty", B.production("") == "")


def test_copy_width():
    gate("an arm with no copy table loads width 0",
         T.recorded_copy_ngram({"model": {}, "arm_kw": {}}) == 0)
    gate("the n-gram width comes from the arm's own record",
         T.recorded_copy_ngram(
             {"model": {"copy_beta": 1}, "arm_kw": {"copy_ngram": 4}}) == 4)
    refused = False
    try:
        T.recorded_copy_ngram({"model": {"copy_beta": 1}, "arm_kw": {}})
    except SystemExit:
        refused = True
    gate("a copy table with no recorded width is refused, not dropped",
         refused)


def test_summary():
    rows = [
        {"exact": False, "prod_exact": True, "trace_gap": True,
         "repair": True, "abstain": False, "copy_byte": 100.0,
         "copy_whole": False, "value_total": 1, "value_copied": 1},
        {"exact": True, "prod_exact": True, "trace_gap": False,
         "repair": False, "abstain": True, "copy_byte": 50.0,
         "copy_whole": True, "value_total": 0, "value_copied": 0},
        {"exact": False, "prod_exact": False, "trace_gap": False,
         "repair": True, "abstain": False, "copy_byte": None,
         "copy_whole": False, "value_total": 1, "value_copied": 0},
    ]
    s = B.summarise(rows)
    gate("the full and served exact rates are separate columns",
         s["exact_pct"] == 33.3 and s["prod_exact_pct"] == 66.7, s)
    gate("a hit that only the tail rescued is a trace gap",
         s["trace_gap_pct"] == 33.3, s)
    gate("abstentions are their own task, not blended into commands",
         s["abstain_n"] == 1 and s["command_n"] == 2, s)
    gate("repair rows are split out", s["repair_n"] == 2, s)
    gate("copy is averaged over the rows that have a byte score",
         s["copy_byte_pct"] == 75.0, s)
    gate("value copy is summed, not averaged per row",
         s["value_total"] == 2 and s["value_copied"] == 1, s)


def test_padding(dev):
    model, _ck, _kw, _pidx = T.load_model(CKPT, dev)
    model.eval()
    texts = ["what is on my shopping list",
             "i got the butter",
             "schedule a meeting with nina on monday at 3pm"]
    prompts = [B.prompt_ids(t) for t in texts]
    width = max(len(p) for p in prompts)
    ids = torch.zeros(len(prompts), width, dtype=torch.long, device=dev)
    for i, p in enumerate(prompts):
        ids[i, :len(p)] = torch.tensor(p, dtype=torch.long, device=dev)
    with torch.no_grad():
        batched, _ = model(ids, ids_cpu=ids.cpu() if dev != "cpu" else ids)
    worst = 0.0
    for i, p in enumerate(prompts):
        one = torch.tensor([p], dtype=torch.long, device=dev)
        with torch.no_grad():
            alone, _ = model(one, ids_cpu=one.cpu() if dev != "cpu" else one)
        diff = (batched[i, len(p) - 1] - alone[0, -1]).abs().max().item()
        worst = max(worst, diff)
    gate("a padded row's last logits equal the row alone (<=1e-4)",
         worst <= 1e-4, worst)


def test_decode_parity(dev):
    rows = E.rows_of("/data/ornith-byte/intent/val.jsonl", 4)
    if not rows:
        gate("val rows are available for a parity check", False)
        return
    model, _ck, _kw, _pidx = T.load_model(CKPT, dev)
    model.eval()
    batched = B.decode_batch(model, [r["text"] for r in rows], dev, 24)
    for row, got in zip(rows, batched):
        alone = E.decode(model, row["text"], dev, 24)
        gate("batched decode matches the single-row decode on %r"
             % row["text"][:24], E.normalise(alone) == E.normalise(got),
             (alone[:40], got[:40]))


def main():
    test_tail()
    test_copy_width()
    test_summary()
    if not os.path.exists(CKPT):
        print("  checkpoint %s missing: parity checks skipped" % CKPT)
    else:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        test_padding(dev)
        test_decode_parity(dev)
    print("EVAL-INTENT-BATCHED-OK" if not FAILS
          else "EVAL-INTENT-BATCHED-FAILED: %d" % len(FAILS))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
