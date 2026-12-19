"""Score an intent arm on code-intent and general-intent rows, batched.

`eval_intent.py` decodes one row at a time: a 3 M model at batch 1 cannot fill
the card, and the per-byte python overhead is the whole cost
(training/device_batch_test.py). That is fine for a single audit and too slow
for choosing between arms, where the same 180 rows are scored after every
recipe. This harness reuses the verified batched chunk decoder
(organ/decoder_decode._decode_chunk, whose equality against the per-row path
is pinned by tool_system/batch_decode_test.py) and two row files:

  code     the held-out synthetic code-command split
           (bench/code/codeintent_probe.py build), every row a command the
           code lane parses
  general  the record-intent validation rows the shipped arm is scored on

Two exact numbers are reported per family, because they answer different
questions:

  raw      the proposal compared with the target after `normalise`, the
           number eval_intent.py reports;
  served   the canonical tail after the last ' >> ' compared with the
           target, which is what intent_decoder hands the doorman: the arm
           may emit a derivation trace, and a trace whose tail is right is a
           correct answer in production while `raw` counts it wrong.

Latency is wall time for the decode of each family, reported as seconds and
milliseconds per row; it is the same batched regime for every arm, so arm
comparisons are meaningful even when the card is shared.

Usage:
  python eval_codeintent.py --ckpt arm.pt \
      --code-val /data/agent-work/tmp/codeintent/val.jsonl \
      --general-val /data/ornith-byte/intent/val.jsonl --general-limit 100
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import torch  # noqa: E402

import train_intent as trainer  # noqa: E402
from intent_build import TOOL_PREFIX  # noqa: E402
from text_norm import normalise  # noqa: E402
from code_ground import KINDS as CODE_KINDS  # noqa: E402
from code_ground import ground_proposal, source_kind  # noqa: E402


def rows_of(path, limit):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def served(text):
    """The canonical tail intent_decoder replays (organ/decoder_ckpt._proposal)."""
    raw = (text or "").strip()
    if " >> " in raw:
        raw = raw.rsplit(" >> ", 1)[1].strip()
    return raw


def score(model, rows, dev, max_new, batch, constrain=False, ground=False,
          vocab=None):
    """(results, seconds) for one row family, decoded in batches."""
    from organ.decoder_decode import _decode_chunk
    texts = [(row.get("text") or "").strip() for row in rows]
    outs = []
    started = time.time()
    with torch.no_grad():
        for at in range(0, len(texts), batch):
            outs.extend(_decode_chunk(model, torch, texts[at:at + batch],
                                      max_new, constrain, dev,
                                      templates=None))
    elapsed = time.time() - started
    results = []
    for row, got in zip(rows, outs):
        want = normalise(row.get("target"))
        item = {
            "text": row.get("text"),
            "kind": row.get("kind", "general"),
            "want": want,
            "got": got,
            "raw": bool(want) and want == normalise(got),
            "served": bool(want) and want == normalise(served(got)),
        }
        if ground and item["kind"] in CODE_KINDS:
            src = row.get("text") or ""
            fixed = ground_proposal(served(got), src, kind=source_kind(src),
                                    vocab=vocab)
            item["grounded"] = fixed
            item["ground_ok"] = bool(want) and want == normalise(fixed)
        results.append(item)
    return results, elapsed


def family(name, results, seconds):
    n = len(results)
    raw = sum(1 for r in results if r["raw"])
    srv = sum(1 for r in results if r["served"])
    print("%-8s n=%3d  raw %3d/%3d = %5.1f%%  served %3d/%3d = %5.1f%%"
          "  %.1fs (%.0f ms/row)"
              % (name, n, raw, n, 100.0 * raw / max(1, n),
                 srv, n, 100.0 * srv / max(1, n), seconds,
                 1000.0 * seconds / max(1, n)), flush=True)
    if results and "ground_ok" in results[0]:
        gnd = sum(1 for r in results if r["ground_ok"])
        print("%-8s grounded %3d/%3d = %5.1f%%"
              % (name, gnd, n, 100.0 * gnd / max(1, n)), flush=True)
    kinds = {}
    for r in results:
        k = r["kind"] or "general"
        hit, tot = kinds.get(k, (0, 0))
        kinds[k] = (hit + int(r["served"]), tot + 1)
    if len(kinds) > 1:
        print("         served by kind: " + "  ".join(
            "%s %d/%d" % (k, h, t) for k, (h, t) in sorted(kinds.items())),
            flush=True)
    return {"n": n, "raw_n": raw, "served_n": srv, "seconds": round(seconds, 2),
            "raw_pct": round(100.0 * raw / max(1, n), 1),
            "served_pct": round(100.0 * srv / max(1, n), 1),
            "by_kind": {k: {"served": h, "n": t}
                        for k, (h, t) in sorted(kinds.items())}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--code-val", default="/data/agent-work/tmp/codeintent/val.jsonl")
    ap.add_argument("--code-limit", type=int, default=0)
    ap.add_argument("--general-val",
                    default="/data/ornith-byte/intent/val.jsonl")
    ap.add_argument("--general-limit", type=int, default=100)
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--constrain", action="store_true",
                    help="decode under the canonical grammar (the shipped path)")
    ap.add_argument("--ground", action="store_true",
                    help="score a copy-grounded variant of every code row: "
                         "kind from the source, values copied from the source")
    ap.add_argument("--vocab", default="",
                    help="JSON list of repo identifiers used to repair a "
                         "mis-copied path/name when --ground is on")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--window", type=int, default=0)
    ap.add_argument("--carry", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    dev = a.device
    model, ck, _kw, _pidx = trainer.load_model(a.ckpt, dev, pointer_head=None,
                                              copy_ngram=None)
    saved = ck.get("arm_kw") or {}
    window = a.window or int(saved.get("window") or 0)
    if window:
        trainer.set_geometry(model, window,
                             a.carry or int(saved.get("carry") or 0) or window)
    model.eval()
    print("ckpt    %s (steps %s, weights %s)"
          % (os.path.basename(a.ckpt), ck.get("steps"),
             (ck.get("weights_sha256") or "")[:16]), flush=True)
    print("window  %d, carry %d, batch %d, max-new %d"
          % (model.window, model.win_kv, a.batch, a.max_new), flush=True)

    vocab = None
    if a.vocab:
        with open(a.vocab, encoding="utf-8") as fh:
            vocab = set(json.load(fh))
    report = {"ckpt": a.ckpt, "weights_sha256": ck.get("weights_sha256"),
              "window": int(model.window), "max_new": a.max_new,
              "batch": a.batch, "constrain": bool(a.constrain)}
    code_rows = rows_of(a.code_val, a.code_limit)
    if code_rows:
        res, sec = score(model, code_rows, dev, a.max_new, a.batch,
                         a.constrain, a.ground, vocab)
        report["code"] = family("code", res, sec)
        report["code_rows"] = res
    general_rows = rows_of(a.general_val, a.general_limit)
    if general_rows:
        res, sec = score(model, general_rows, dev, a.max_new, a.batch,
                         a.constrain, a.ground)
        report["general"] = family("general", res, sec)
        report["general_rows"] = res
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1)
        print("wrote %s" % a.out, flush=True)


if __name__ == "__main__":
    main()
