"""Score an intent arm the way the product answers, several rows per forward.

Why this exists next to eval_intent.py rather than replacing it: eval_intent
decodes one row at a time, which is the right shape for a single audit and the
wrong one for a recipe search. At batch 1 this checkpoint measures about 0.9x
the CPU on a GPU (training/device_batch_test.py), so a sweep of four arms over a
few hundred rows costs hours of underfilled forwards. Rows share the forward
pass here and the same arithmetic runs on the same weights.

Two measurements, kept apart on purpose:

  full  the raw decode against the target, exactly what eval_intent.py's
        `exact` counts;
  prod  the decode after the product's own post-processing - the tail after the
        last ' >> ' marker (organ/decoder.py does this before replay) and then
        text_norm.normalise.

A trace-trained arm emits "derivation >> command", so `full` scores the
derivation against a target that never contains it and reads as a model that
cannot answer. `prod` is the number the served product actually gets. Reporting
only `prod` would hide a model whose trace drifts while its tail is right, so
both are written, and the trace gap between them is a column.

The batched forward is the trunk only, like the product's batched path: a
checkpoint that needs a live index or a per-row think mode is refused rather
than scored with the feature silently dropped. Right padding is causally safe -
a row's logits at position p read only positions <= p - and `--parity N`
checks that against the single-row decode on N rows instead of trusting it.

    python eval_intent_batched.py --ckpt /data/ornith-byte/rebar8_intent_v3d.pt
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
import eval_intent as single  # noqa: E402
from text_norm import normalise  # noqa: E402

EOT = trainer.EOT
TOOL_PREFIX = trainer.TOOL_PREFIX
MARKER = " >> "


def trace_tail(raw):
    """The command a trace decode proposes: the tail after the last marker.

    Same rule as organ/decoder.py's replay and organ/rerank.py's reader. A
    decode without a marker is returned unchanged, because a plain-target arm
    is a supported shape and truncating it would invent a trace that is not
    there.
    """
    text = raw or ""
    if MARKER in text:
        text = text.rsplit(MARKER, 1)[1]
    return text.strip()


def production(raw):
    """The served answer: trace tail, then the product's normaliser."""
    return normalise(trace_tail(raw))


def prompt_ids(text):
    return [EOT] + list(bytes(text, "utf-8")) + list(TOOL_PREFIX)


def decode_batch(model, texts, dev, max_new):
    """Greedy decode of several rows in lockstep, right padded.

    Mirrors organ/decoder.py's _decode_chunk: the rows share one forward and a
    row that hit a stop byte keeps its cursor and is skipped for the rest. Stop
    bytes are the served ones - EOT, newline, and any id at or above the byte
    range.
    """
    prompts = [prompt_ids(text) for text in texts]
    rows_n = len(prompts)
    lens = [len(p) for p in prompts]
    width = max(lens) + max_new
    ids = torch.zeros(rows_n, width, dtype=torch.long, device=dev)
    for i, p in enumerate(prompts):
        ids[i, :len(p)] = torch.tensor(p, dtype=torch.long, device=dev)
    cur = list(lens)
    outs = [[] for _ in range(rows_n)]
    done = [False] * rows_n
    ar = torch.arange(rows_n, device=dev)
    with torch.no_grad():
        for _ in range(max_new):
            w = max(cur)
            logits, _ = model(ids[:, :w],
                              ids_cpu=ids[:, :w].cpu() if dev != "cpu"
                              else ids[:, :w])
            pos = torch.tensor([c - 1 for c in cur], device=dev)
            last = logits[ar, pos]
            live = 0
            for i in range(rows_n):
                if done[i]:
                    continue
                nxt = int(last[i].argmax())
                if nxt == EOT or nxt == 10 or nxt >= 256:
                    done[i] = True
                    continue
                outs[i].append(nxt)
                ids[i, cur[i]] = nxt
                cur[i] += 1
                live += 1
            if not live:
                break
    return [bytes(o).decode("utf-8", "replace") for o in outs]


def through_target_batch(model, texts, targets, dev):
    """Argmax at every target position with the true prefix in front of it.

    The batch form of eval_intent.through_target: returns (hits, total,
    whole) per row. Rows with an empty target score nothing.
    """
    prompts = [prompt_ids(t) for t in texts]
    wants = [list(bytes(t, "utf-8")) for t in targets]
    width = max(len(p) + max(len(w) for w in wants) - 1 for p in prompts)
    ids = torch.zeros(len(prompts), width, dtype=torch.long, device=dev)
    starts = []
    for i, (p, w) in enumerate(zip(prompts, wants)):
        seq = p + w[:-1]
        ids[i, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
        starts.append(len(p) - 1)
    with torch.no_grad():
        logits, _ = model(ids, ids_cpu=ids.cpu() if dev != "cpu" else ids)
    out = []
    for i, (start, want) in enumerate(zip(starts, wants)):
        if not want:
            out.append((0, 0, 0))
            continue
        preds = logits[i, start:start + len(want)].argmax(-1).tolist()
        hits = sum(1 for got, tgt in zip(preds, want) if got == tgt)
        out.append((hits, len(want), int(hits == len(want))))
    return out


def _rate(rows, key):
    if not rows:
        return None
    return round(100.0 * sum(1 for row in rows if row[key]) / len(rows), 1)


def summarise(detail):
    """The report's aggregate block, from per-row records.

    Split the way eval_intent splits it - repair vs clean, command vs
    abstention - because one average over a corpus that is mostly one kind
    flatters whichever kind it is mostly made of.
    """
    repair = [r for r in detail if r["repair"]]
    clean = [r for r in detail if not r["repair"]]
    abstain = [r for r in detail if r["abstain"]]
    command = [r for r in detail if not r["abstain"]]
    scored = [r["copy_byte"] for r in detail if r["copy_byte"] is not None]
    value_total = sum(r["value_total"] for r in detail)
    value_copied = sum(r["value_copied"] for r in detail)
    return {
        "rows": len(detail),
        "exact_pct": _rate(detail, "exact"),
        "prod_exact_pct": _rate(detail, "prod_exact"),
        "trace_gap_pct": _rate(detail, "trace_gap"),
        "repair_n": len(repair),
        "repair_prod_exact_pct": _rate(repair, "prod_exact"),
        "clean_n": len(clean),
        "clean_prod_exact_pct": _rate(clean, "prod_exact"),
        "abstain_n": len(abstain),
        "abstain_prod_exact_pct": _rate(abstain, "prod_exact"),
        "command_n": len(command),
        "command_prod_exact_pct": _rate(command, "prod_exact"),
        "copy_byte_pct": round(sum(scored) / len(scored), 1) if scored else None,
        "copy_whole_pct": _rate(detail, "copy_whole"),
        "value_total": value_total,
        "value_copied": value_copied,
        "value_copy_pct": (round(100.0 * value_copied / value_total, 1)
                           if value_total else None),
    }


def value_keys(row):
    """The recorded slot values that appear in the row's target.

    eval_intent.gold_values owns this rule; called rather than re-derived so the
    two reports cannot disagree about what a copied value means.
    """
    return single.gold_values(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/rebar8_intent_v3d.pt")
    ap.add_argument("--val", default="/data/ornith-byte/intent/val.jsonl")
    ap.add_argument("--train", default="",
                    help="exclude val rows whose text overlaps this file")
    ap.add_argument("--limit", type=int, default=200, help="0 scores every row")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--parity", type=int, default=0,
                    help="check N rows against eval_intent.decode")
    ap.add_argument("--out", default="")
    ap.add_argument("--quiet", action="store_true")
    # Shape sweep: score an arm built at a non-shipped width/depth. Defaults
    # keep the shipped 128x8x4 exactly.
    ap.add_argument("--d", type=int, default=None)
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--heads", type=int, default=None)
    a = ap.parse_args()

    dev = ("cuda" if torch.cuda.is_available() else "cpu") \
        if a.device == "auto" else a.device
    model, ck, _kw, pidx = trainer.load_model(a.ckpt, dev, pointer_head=None,
                                             copy_ngram=None,
                                             d=a.d, layers=a.layers,
                                             heads=a.heads)
    if pidx is not None:
        raise SystemExit("refusing a live index: the batched forward is "
                         "trunk-only and would drop it silently")
    if getattr(model, "think_mode", "off") != "off":
        raise SystemExit("refusing a think-mode checkpoint in a batched decode")
    saved = ck.get("arm_kw") or {}
    window = int(saved.get("window") or 0)
    if window:
        trainer.set_geometry(model, window, int(saved.get("carry") or 0) or window)
    model.eval()

    rows = single.rows_of(a.val, 0 if a.train else a.limit)
    if a.train:
        import holdout_audit as HA
        rows = HA.clean_rows(rows, HA.load_rows(a.train))
        if a.limit:
            rows = rows[:a.limit]
    if not rows:
        raise SystemExit("no rows")

    started = time.time()
    detail = []
    step = max(1, int(a.batch))
    for at in range(0, len(rows), step):
        chunk = rows[at:at + step]
        raws = decode_batch(model, [r.get("text", "") for r in chunk], dev,
                            a.max_new)
        copies = through_target_batch(
            model, [r.get("text", "") for r in chunk],
            [r.get("target", "") for r in chunk], dev)
        for row, raw, copy in zip(chunk, raws, copies):
            want = normalise(row.get("target"))
            got = normalise(raw)
            prod = production(raw)
            hits, total, whole = copy
            values = value_keys(row)
            detail.append({
                "text": row.get("text", ""),
                "want": want,
                "got": got,
                "prod": prod,
                "exact": bool(want) and want == got,
                "prod_exact": bool(want) and want == prod,
                "trace_gap": bool(want) and want != got and want == prod,
                "answered": bool(prod) and prod != "none",
                # The record's own normalised target decides the task, the way
                # eval_intent decides it on its result rows: a `none` target is
                # an abstention and everything else is a command.
                "abstain": want in ("none", ""),
                "repair": single.asks_for_repair(row),
                "copy_byte": None if not total
                else round(100.0 * hits / total, 1),
                "copy_whole": bool(whole),
                "value_total": len(values),
                "value_copied": sum(1 for v in values if v in prod),
            })
        if not a.quiet and (at // step + 1) % 5 == 0:
            print("  %d/%d" % (min(at + step, len(rows)), len(rows)), flush=True)

    parity = None
    if a.parity:
        # Parity is on the answer, not on the bytes: the two paths run
        # different matmul shapes, and on a GPU a reduction order can flip a
        # near-tie between two spellings of the same token. Every scored metric
        # reads normalise(raw), so that is the form compared; a byte difference
        # that survives it is a real one and fails.
        n = min(a.parity, len(rows))
        bad = 0
        case_only = 0
        for i in range(n):
            one = single.decode(model, rows[i].get("text", ""), dev, a.max_new)
            if one != detail[i]["got"]:
                if normalise(one) == detail[i]["got"]:
                    case_only += 1
                else:
                    bad += 1
                    print("PARITY-MISS row %d: single %r batched %r"
                          % (i, one[:60], detail[i]["got"][:60]))
        parity = {"checked": n, "mismatched": bad, "case_only": case_only}
        print("parity  %d rows: %d answer mismatch, %d spelling-only"
              % (n, bad, case_only))
        if bad:
            raise SystemExit("PARITY-FAILED: %d of %d rows differ" % (bad, n))

    report = {
        "ckpt": a.ckpt,
        "steps": int(ck.get("steps") or 0),
        "weights_sha256": trainer.weights_sha256(model),
        "device": dev,
        "window": int(getattr(model, "window", 0) or 0),
        "carry": int(getattr(model, "win_kv", 0) or 0),
        "rows_sha": trainer.rows_digest(rows),
        "val": a.val,
        "train": a.train or None,
        "batch": step,
        "parity": parity,
        "seconds": round(time.time() - started, 1),
        "detail": detail,
    }
    report.update(summarise(detail))
    print("ckpt    %s (steps %d)" % (os.path.basename(a.ckpt), report["steps"]))
    print("rows    %d, digest %s, batch %d, %.1fs"
          % (report["rows"], report["rows_sha"][:16], step,
             report["seconds"]))
    print("exact   full %5.1f%%   prod %5.1f%%   (trace gap %d rows)"
          % (report["exact_pct"] or 0.0, report["prod_exact_pct"] or 0.0,
             sum(1 for r in detail if r["trace_gap"])))
    print("split   command %5.1f%% of %-4d   abstain %5.1f%% of %d"
          % (report["command_prod_exact_pct"] or 0.0, report["command_n"],
             report["abstain_prod_exact_pct"] or 0.0, report["abstain_n"]))
    print("repair  n=%-4d prod %5.1f%%   clean n=%-4d prod %5.1f%%"
          % (report["repair_n"], report["repair_prod_exact_pct"] or 0.0,
             report["clean_n"], report["clean_prod_exact_pct"] or 0.0))
    print("copy    byte %5.1f%%   whole %5.1f%%   values %d/%d"
          % (report["copy_byte_pct"] or 0.0, report["copy_whole_pct"] or 0.0,
             report["value_copied"], report["value_total"]))
    if parity:
        print("parity  %d rows, %d mismatched"
              % (parity["checked"], parity["mismatched"]))
    if a.out:
        parent = os.path.dirname(os.path.abspath(a.out))
        os.makedirs(parent, exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle)
        print("wrote %s" % a.out)
    print("EVAL-INTENT-BATCHED-OK" if detail else "EVAL-INTENT-BATCHED-EMPTY")
    return 0 if detail else 1


if __name__ == "__main__":
    raise SystemExit(main())
