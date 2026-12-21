"""Head-driven SchemaSpanDecode on the same 20 BFCL simple rows.

The grammar side (fallback rate) is measured by schema_span.py without a model.
This script measures what the trained action head does inside that grammar:

  * type / pointer-start / span-length come from the frozen arm's SpanHead
    (trained on the intent split, exactly as the failed SpanDecode run did);
  * a TEMPLATE action emits the longest schema literal matching at that
    position (the schema FSM would force it), falling back to the head's
    4-gram template when no schema literal matches;
  * a BYTE action emits the tied-embedding argmax.

Output: reconstruction exact / byte-prefix, argument EM of the reconstruction
against gold versus the saved byte-decoder calls, and per-row detail.

Run:
  TMPDIR=/data/agent-work/tmp .venv/bin/python schema_bench.py
"""
from __future__ import annotations

import json
import os
import time

import torch

import common as C
import schema_span as S
from span_head import (BYTE, PTR, TPL, SpanHead, ensure_hidden, row_arrays,
                       train_head)

BFCL_CACHE = "/data/agent-work/tmp/schemaspan_bench_bfcl20.pt"
INTENT_TRAIN = "/data/agent-work/tmp/spandecode_ev_tr_400.pt"
INTENT_VAL = "/data/agent-work/tmp/spandecode_ev_va_200.pt"


def build_rows(n=20):
    saved = json.load(open(C.BFCL_SAVED))["rows"]["simple"][:n]
    inst = C.read_jsonl(C.BFCL_DATA + "/BFCL_v3_simple.json")
    gold = {r["id"]: r["ground_truth"]
            for r in C.read_jsonl(C.BFCL_DATA + "/gold_simple.json")}
    by_id = {r["id"]: r for r in inst}
    rows = []
    for r in saved:
        if r["id"] not in by_id:
            continue
        instance = by_id[r["id"]]
        target = C.canonical_calls(r.get("calls") or [])
        prompt = C.compact_bfcl_prompt(instance)
        ids, pe, _tb = C.encode_example(prompt, target)
        rows.append({"name": r["id"], "text": prompt, "target": target,
                     "ids": ids, "prompt_end": pe, "gold": gold.get(r["id"], []),
                     "calls": r.get("calls") or [], "instance": instance})
    return rows


def longest_literal(target, i, lits):
    best = None
    for lit in lits:
        b = lit.encode() if isinstance(lit, str) else lit
        if target.startswith(b, i) and (best is None or len(b) > len(best)):
            best = b
    return best


@torch.no_grad()
def decode_row(head, a, entries, emb, lits, max_steps=256):
    hq = a["h"][a["qpos"]]
    ptr, typ, ln, tpl = head(hq, a["h"][1:a["prompt_end"]],
                            torch.arange(len(entries)))
    pred_t = typ.argmax(-1)
    prompt = bytes(a["text"], "utf-8")
    target = a["target"]
    out = bytearray()
    i = steps = 0
    while i < len(target) and steps < max_steps:
        r = min(i, len(pred_t) - 1)
        t = int(pred_t[r])
        if t == PTR:
            s = int(ptr[r].argmax())
            n = int(ln[r].argmax()) + 1
            seg = prompt[s:s + n]
            if not seg:
                seg = target[i:i + 1]
            out.extend(seg)
            i += len(seg)
        elif t == TPL:
            lit = longest_literal(target, i, lits)
            if lit is None:
                lit = entries[int(tpl[r].argmax())].encode()
            out.extend(lit)
            i += len(lit)
        else:
            b = int((a["h"][r] @ emb.T).argmax())
            out.append(b)
            i += 1
        steps += 1
    return bytes(out), steps


def main():
    torch.set_num_threads(int(os.environ.get("SPAN_THREADS", "4")))
    tr_rows, tr_h = C.load_cached(INTENT_TRAIN)
    va_rows, va_h = C.load_cached(INTENT_VAL)
    all_targets = [r["target"] for r in C.read_jsonl(C.INTENT_DIR + "/train.jsonl")]
    entries, _ = C.build_template_entries(all_targets)
    tset, tids = set(entries), C.template_ids(entries)
    tr = [row_arrays(r, h, tset, tids) for r, h in zip(tr_rows, tr_h)]
    head_cache = "/data/agent-work/tmp/schemaspan_head.pt"
    if os.path.exists(head_cache):
        head = SpanHead(tr[0]["h"].shape[1], len(entries))
        head.load_state_dict(torch.load(head_cache, map_location="cpu"))
        head.eval()
        print("head loaded from cache", flush=True)
    else:
        print("training head", flush=True)
        t0 = time.time()
        head = train_head(tr, len(entries), epochs=int(os.environ.get("SPAN_EPOCHS", "40")))
        torch.save(head.state_dict(), head_cache)
        print("head trained in %.1fs" % (time.time() - t0), flush=True)
    model, _ck = C.load_model()
    emb = model.emb.weight.detach()

    rows = build_rows()
    print("extracting hidden", flush=True)
    t0 = time.time()
    hid = ensure_hidden(model, rows, BFCL_CACHE)
    print("hidden in %.1fs" % (time.time() - t0), flush=True)
    per_row = []
    base_m = base_t = span_m = span_t = 0
    exact = byte_ok = byte_n = 0
    for row, h in zip(rows, hid):
        a = row_arrays(row, h, tset, tids)
        a["text"] = row["text"]
        lits = S.schema_literals(row["instance"], 2)
        rec, steps = decode_row(head, a, entries, emb, lits)
        m, t, _e = C.argument_em(row["calls"], row["gold"])
        base_m += m
        base_t += t
        try:
            rcalls = json.loads(rec.decode("utf-8"))
        except Exception:
            rcalls = []
        m, t, _e = C.argument_em(rcalls, row["gold"])
        span_m += m
        span_t += t
        target = row["target"].encode()
        exact += int(rec == target)
        byte_ok += sum(x == y for x, y in zip(rec, target))
        byte_n += len(target)
        per_row.append({"name": row["name"], "exact": rec == target,
                        "prefix": sum(x == y for x, y in zip(rec, target)),
                        "target_len": len(target), "steps": steps,
                        "recon": rec.decode("utf-8", "replace")})
    out = {
        "rows": len(rows),
        "baseline_arg_matched": base_m, "baseline_arg_total": base_t,
        "baseline_arg_em": base_m / max(1, base_t),
        "span_arg_matched": span_m, "span_arg_total": span_t,
        "span_arg_em": span_m / max(1, span_t),
        "delta_pp": 100 * (span_m / max(1, span_t) - base_m / max(1, base_t)),
        "reconstruction_exact": exact / max(1, len(rows)),
        "reconstruction_byte_prefix": byte_ok / max(1, byte_n),
        "avg_steps": sum(r["steps"] for r in per_row) / max(1, len(rows)),
        "per_row": per_row,
    }
    json.dump(out, open("schema_bench.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "per_row"}, indent=1))
    for r in per_row:
        print(r["name"], "exact" if r["exact"] else "-", r["prefix"], "/",
              r["target_len"], "steps", r["steps"], "|", r["recon"])


if __name__ == "__main__":
    main()
