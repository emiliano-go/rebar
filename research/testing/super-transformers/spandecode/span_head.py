"""Train and measure a SpanDecode head over the frozen 3.08M intent arm.

The head is tiny (about 39k parameters): a 32k bilinear pointer (q/k), a length
categorical, a three-way action type, and a template scorer over the 4-gram
trie.  The trunk is frozen and its hidden states are cached by evidence.py.

Two measurements are kept deliberately separate:
  * grammar reconstruction - oracle segmentation into pointer/template/byte,
    which is the output space's ceiling;
  * head decode - the trained head's own choices, teacher-forced by position or
    greedily run with cached (causal, hence prefix-valid) hidden states.

Run:
  TMPDIR=/data/agent-work/tmp .venv/bin/python span_head.py \
      --train-cache /data/agent-work/tmp/spandecode_ev_tr_400.pt \
      --val-cache /data/agent-work/tmp/spandecode_ev_va_200.pt \
      --bench --bfcl-n 20 --lme-n 40
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F

import common as C

BYTE, TPL, PTR = 0, 1, 2
TYPE_NAMES = ("byte", "template", "pointer")


class SpanHead(nn.Module):
    def __init__(self, d, n_templates, max_span=C.MAX_SPAN):
        super().__init__()
        self.max_span = max_span
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.temp = nn.Parameter(torch.tensor(1.0 / math.sqrt(d)))
        self.len_head = nn.Linear(d, max_span)
        self.type_head = nn.Linear(d, 3)
        self.tpl_w = nn.Linear(d, 1, bias=False)
        self.tpl_bias = nn.Parameter(torch.zeros(n_templates))

    def forward(self, hq, src, tpl_index):
        q = self.q(hq)
        k = self.k(src)
        ptr = (q @ k.T) * self.temp
        typ = self.type_head(hq)
        ln = self.len_head(hq)
        tpl = self.tpl_w(hq) + self.tpl_bias[tpl_index]
        return ptr, typ, ln, tpl


def row_arrays(row, hidden, tset, tids, max_span=C.MAX_SPAN):
    text, target_s = row["text"], row["target"]
    ids, prompt_end, target = C.encode_example(text, target_s)
    target = bytes(target)
    h = hidden["h"]
    prompt = bytes(text, "utf-8")
    mapping = C.align_target_to_prompt(prompt, target)
    segs = C.parse_segments_optimal(target, mapping, tset, max_len=max_span)
    n = len(target)
    kind = torch.zeros(n, dtype=torch.long)
    src_lab = torch.full((n,), -1, dtype=torch.long)
    len_lab = torch.full((n,), -1, dtype=torch.long)
    tpl_lab = torch.full((n,), -1, dtype=torch.long)
    for i, s in enumerate(mapping):
        if s is not None:
            src_lab[i] = s
    for name, start, length, source in segs:
        if name == "ptr":
            kind[start] = PTR
            len_lab[start] = min(length, max_span) - 1
        elif name == "tpl":
            kind[start] = TPL
            g = target[start:start + C.TEMPLATE_N]
            if g in tids:
                tpl_lab[start] = tids[g]
    qpos = torch.arange(n, dtype=torch.long) + prompt_end - 1
    keep = (qpos >= 0) & (qpos < h.shape[0])
    return {"h": h, "prompt_end": prompt_end, "target": target,
            "qpos": qpos[keep], "kind": kind[keep], "src_lab": src_lab[keep],
            "len_lab": len_lab[keep], "tpl_lab": tpl_lab[keep],
            "segs": segs, "name": row.get("name"), "text": text,
            "gold": row.get("gold"), "calls": row.get("calls")}


def train_head(arrays, n_templates, epochs=20, lr=2e-3, seed=0, max_span=C.MAX_SPAN):
    d = arrays[0]["h"].shape[1]
    head = SpanHead(d, n_templates, max_span)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    rng = random.Random(seed)
    tpl_index = torch.arange(n_templates)
    for epoch in range(epochs):
        order = list(range(len(arrays)))
        rng.shuffle(order)
        opt.zero_grad()
        for step, i in enumerate(order):
            a = arrays[i]
            hq = a["h"][a["qpos"]]
            ptr, typ, ln, tpl = head(hq, a["h"][1:a["prompt_end"]], tpl_index)
            loss = F.cross_entropy(typ, a["kind"])
            m = a["src_lab"] >= 0
            if bool(m.any()):
                loss = loss + F.cross_entropy(ptr[m], a["src_lab"][m])
            pm = a["len_lab"] >= 0
            if bool(pm.any()):
                loss = loss + 0.5 * F.cross_entropy(ln[pm], a["len_lab"][pm])
            tm = a["tpl_lab"] >= 0
            if bool(tm.any()):
                loss = loss + 0.5 * F.cross_entropy(tpl[tm], a["tpl_lab"][tm])
            (loss / 8).backward()
            if (step + 1) % 8 == 0 or step + 1 == len(order):
                opt.step()
                opt.zero_grad()
    head.eval()
    return head


@torch.no_grad()
def eval_intent(head, arrays, entries, emb_weight):
    ptr_n = ptr_top1 = ptr_top5 = 0
    chance = 0.0
    type_ok = type_n = 0
    len_ok = len_n = 0
    tpl_ok = tpl_n = 0
    exact = byte_ok = byte_n = 0
    steps = 0
    for a in arrays:
        hq = a["h"][a["qpos"]]
        ptr, typ, ln, tpl = head(hq, a["h"][1:a["prompt_end"]],
                                torch.arange(len(entries)))
        # pointer rank on every copyable byte
        for r in range(len(a["src_lab"])):
            s = int(a["src_lab"][r])
            if s < 0:
                continue
            rank = ptr[r].argsort(descending=True)
            hit = (rank == s)
            ptr_top1 += int(hit[:1].any())
            ptr_top5 += int(hit[:5].any())
            ptr_n += 1
            chance += 1.0 / max(1, a["prompt_end"] - 1)
        pred_t = typ.argmax(-1)
        type_ok += int((pred_t == a["kind"]).sum())
        type_n += len(a["kind"])
        lm = a["len_lab"] >= 0
        if bool(lm.any()):
            len_ok += int((ln[lm].argmax(-1) == a["len_lab"][lm]).sum())
            len_n += int(lm.sum())
        tm = a["tpl_lab"] >= 0
        if bool(tm.any()):
            tpl_ok += int((tpl[tm].argmax(-1) == a["tpl_lab"][tm]).sum())
            tpl_n += int(tm.sum())
        # teacher-forced by position: emit the head's top action, compare bytes
        out = bytearray()
        i = 0
        while i < len(a["target"]):
            r = i
            t = int(pred_t[r])
            if t == PTR:
                s = int(ptr[r].argmax())
                ln_i = int(ln[r].argmax()) + 1
                take = min(ln_i, len(a["target"]) - i)
                # compare against the oracle span when the start is right
                if a["src_lab"][r] >= 0 and s == int(a["src_lab"][r]):
                    seg = a["target"][i:i + take]
                    out.extend(seg)
                    byte_ok += take
                else:
                    out.extend(b"?" * take)
                i += take
            elif t == TPL:
                g = entries[int(tpl[r].argmax())]
                out.extend(g)
                take = min(len(g), len(a["target"]) - i)
                if a["target"][i:i + take] == g[:take]:
                    byte_ok += take
                i += len(g)
            else:
                b = int((a["h"][r] @ emb_weight.T).argmax())
                out.append(b)
                if i < len(a["target"]) and a["target"][i] == b:
                    byte_ok += 1
                i += 1
            steps += 1
        byte_n += len(a["target"])
        exact += int(bytes(out) == a["target"])
    return {
        "pointer": {"n": ptr_n, "top1": ptr_top1 / max(1, ptr_n),
                    "top5": ptr_top5 / max(1, ptr_n),
                    "chance": chance / max(1, ptr_n)},
        "type_acc": type_ok / max(1, type_n),
        "length_acc": len_ok / max(1, len_n), "length_n": len_n,
        "template_acc": tpl_ok / max(1, tpl_n), "template_n": tpl_n,
        "teacher_forced_exact": exact / max(1, len(arrays)),
        "teacher_forced_byte_coverage": byte_ok / max(1, byte_n),
        "teacher_forced_steps": steps / max(1, len(arrays)),
    }


def build_bench_examples(args):
    out = {"bfcl": [], "lme": []}
    # BFCL simple: saved calls are the byte decoder's target, official rows the prompt.
    if args.bfcl_n:
        saved = json.load(open(C.BFCL_SAVED))
        inst = [json.loads(l) for l in open(os.path.join(C.BFCL_DATA, "BFCL_v3_simple.json")) if l.strip()]
        gold = {json.loads(l)["id"]: json.loads(l)["ground_truth"]
                for l in open(os.path.join(C.BFCL_DATA, "gold_simple.json")) if l.strip()}
        by_id = {x["id"]: x for x in inst}
        for r in saved["rows"]["simple"][:args.bfcl_n]:
            if r["id"] not in by_id:
                continue
            target = C.canonical_calls(r.get("calls") or [])
            prompt = C.compact_bfcl_prompt(by_id[r["id"]])
            if len(prompt.encode()) + len(target.encode()) + 8 > args.bench_seq_bytes:
                continue
            ids, pe, tb = C.encode_example(prompt, target)
            out["bfcl"].append({"name": r["id"], "text": prompt, "target": target,
                                "ids": ids, "prompt_end": pe,
                                "gold": gold.get(r["id"], []),
                                "calls": r.get("calls") or []})
    # LME: stratified sample of rows that have evidence text.
    if args.lme_n:
        rows = json.load(open(C.LME_SAVED))["rows"]
        pools = defaultdict(list)
        for r in rows:
            if not ((r.get("result") or {}).get("source_text")
                    or (r.get("result") or {}).get("evidence")):
                continue
            target = str(r.get("pred") or "")
            prompt = C.lme_prompt(r, max_bytes=args.bench_prompt_bytes)
            if (len(prompt.encode()) + len(target.encode()) + 8
                    <= args.bench_seq_bytes):
                pools[r.get("type") or "other"].append(r)
        chosen = []
        keys = sorted(pools)
        at = 0
        while len(chosen) < args.lme_n and any(pools[k] for k in keys):
            k = keys[at % len(keys)]
            if pools[k]:
                chosen.append(pools[k].pop(0))
            at += 1
        for r in chosen:
            target = str(r.get("pred") or "")
            prompt = C.lme_prompt(r, max_bytes=args.bench_prompt_bytes)
            ids, pe, tb = C.encode_example(prompt, target)
            out["lme"].append({"name": r.get("qid"), "text": prompt, "target": target,
                               "ids": ids, "prompt_end": pe,
                               "gold": str(r.get("gold") or ""), "type": r.get("type")})
    return out


def ensure_hidden(model, examples, cache):
    if os.path.exists(cache):
        _e, hid = C.load_cached(cache)
        return hid
    hid = C.extract_hidden(model, examples, max_batch=8, budget=4096)
    C.cache_hidden(cache, examples, hid)
    return hid


def bench_metrics(head, arrays, entries, emb_weight):
    out = []
    for a in arrays:
        hq = a["h"][a["qpos"]]
        ptr, typ, ln, tpl = head(hq, a["h"][1:a["prompt_end"]],
                                torch.arange(len(entries)))
        pred_t = typ.argmax(-1)
        reconstructed = bytearray()
        steps = 0
        i = 0
        while i < len(a["target"]):
            r = i
            t = int(pred_t[r])
            if t == PTR:
                s = int(ptr[r].argmax())
                take = int(ln[r].argmax()) + 1
                # source bytes are prompt positions; recover from prompt text
                pb = bytes(a["text"], "utf-8")
                seg = pb[s:s + take]
                reconstructed.extend(seg)
                i += max(1, len(seg))
            elif t == TPL:
                g = entries[int(tpl[r].argmax())]
                reconstructed.extend(g)
                i += len(g)
            else:
                b = int((a["h"][r] @ emb_weight.T).argmax())
                if b >= 256:
                    # A special token (the byte head can emit EOT): stop, as
                    # the byte decoder would, instead of inventing a byte.
                    break
                reconstructed.append(b)
                i += 1
            steps += 1
            if steps > len(a["target"]) + 8:
                break
        rec = bytes(reconstructed)
        target_b = a["target"] if isinstance(a["target"], bytes) else a["target"].encode("utf-8")
        out.append({"name": a["name"], "target": a["target"], "recon": rec,
                    "exact": rec == target_b,
                    "prefix": common_prefix_len(rec, target_b),
                    "steps": steps, "target_len": len(target_b),
                    "gold": a["gold"], "calls": a.get("calls")})
    return out


def grammar_metrics(arrays):
    n = steps = tpl = ptr = fb = 0
    for a in arrays:
        for name, _st, ln, _src in a["segs"]:
            steps += 1
            n += ln
            if name == "ptr":
                ptr += ln
            elif name == "tpl":
                tpl += ln
            else:
                fb += ln
    return {"target_bytes": n, "steps": steps,
            "bytes_per_step": n / max(1, steps),
            "speedup_vs_byte_decoder": n / max(1, steps),
            "template_bytes": tpl, "pointer_bytes": ptr, "fallback_bytes": fb,
            "fallback_rate": fb / max(1, n)}


def common_prefix_len(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-cache", default="/data/agent-work/tmp/spandecode_ev_tr_400.pt")
    ap.add_argument("--val-cache", default="/data/agent-work/tmp/spandecode_ev_va_200.pt")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--out", default="span_results.json")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--bfcl-n", type=int, default=20)
    ap.add_argument("--lme-n", type=int, default=40)
    ap.add_argument("--bench-prompt-bytes", type=int, default=192)
    ap.add_argument("--bench-seq-bytes", type=int, default=256)
    args = ap.parse_args()

    threads = int(os.environ.get("SPAN_THREADS", "16"))
    torch.set_num_threads(threads)
    tr_rows, tr_h = C.load_cached(args.train_cache)
    va_rows, va_h = C.load_cached(args.val_cache)
    # The trie is data, not a trained parameter: build it from the whole
    # training split even though the frozen hidden states are cached for a
    # smaller row sample.
    all_targets = [r["target"] for r in C.read_jsonl(C.INTENT_DIR + "/train.jsonl")]
    entries, _counts = C.build_template_entries(all_targets)
    tset = set(entries)
    tids = C.template_ids(entries)
    tr = [row_arrays(r, h, tset, tids) for r, h in zip(tr_rows, tr_h)]
    va = [row_arrays(r, h, tset, tids) for r, h in zip(va_rows, va_h)]

    t0 = time.time()
    # The head is a few small matmuls per row; thread-pool overhead dominates
    # at 16 threads (measured 0.5 s/step vs 2 ms/step single-threaded).
    torch.set_num_threads(1)
    head = train_head(tr, len(entries), epochs=args.epochs)
    train_s = time.time() - t0
    model, _ck = C.load_model()
    emb = model.emb.weight.detach()
    intent = eval_intent(head, va, entries, emb)
    torch.set_num_threads(threads)

    # grammar ceiling and decode-step accounting on the same val rows
    g_bytes = g_steps = g_tpl = g_ptr = g_fb = 0
    for a in va:
        for name, _st, ln, _src in a["segs"]:
            g_steps += 1
            if name == "ptr":
                g_ptr += ln
            elif name == "tpl":
                g_tpl += ln
            else:
                g_fb += ln
            g_bytes += ln
    grammar = {"target_bytes": g_bytes, "steps": g_steps,
               "bytes_per_step": g_bytes / max(1, g_steps),
               "template_bytes": g_tpl, "pointer_bytes": g_ptr,
               "fallback_bytes": g_fb,
               "fallback_rate": g_fb / max(1, g_bytes)}

    out = {"checkpoint": C.CKPT, "params": sum(p.numel() for p in model.parameters()),
           "head_params": sum(p.numel() for p in head.parameters()),
           "template_entries": len(entries),
           "train_rows": len(tr), "val_rows": len(va),
           "epochs": args.epochs, "train_seconds": train_s,
           "intent": intent, "grammar": grammar,
           "pointer_head_params": (head.q.weight.numel() + head.k.weight.numel())}

    if args.bench:
        bench_ex = build_bench_examples(args)
        b_cache = "/data/agent-work/tmp/spandecode_bench_bfcl%d_lme%d.pt" % (args.bfcl_n, args.lme_n)
        flat = bench_ex["bfcl"] + bench_ex["lme"]
        hid = ensure_hidden(model, flat, b_cache)
        n1 = len(bench_ex["bfcl"])
        for key, sl in (("bfcl", slice(0, n1)), ("lme", slice(n1, None))):
            rows = flat[sl]
            hs = hid[sl]
            arrays = [row_arrays(r, h, tset, tids) for r, h in zip(rows, hs)]
            rec = bench_metrics(head, arrays, entries, emb)
            if key == "bfcl":
                base = {"matched": 0, "total": 0, "exact": 0}
                span = {"matched": 0, "total": 0, "exact": 0}
                for r in rec:
                    calls = r["calls"] or []
                    gold = r["gold"]
                    m, t, e = C.argument_em(calls, gold)
                    base["matched"] += m; base["total"] += t; base["exact"] += int(e)
                    try:
                        rcalls = json.loads(r["recon"].decode("utf-8"))
                    except Exception:
                        rcalls = []
                    m, t, e = C.argument_em(rcalls, gold)
                    span["matched"] += m; span["total"] += t; span["exact"] += int(e)
                out["bfcl"] = {
                    "rows": len(rec), "baseline_arg_em": base["matched"] / max(1, base["total"]),
                    "span_arg_em": span["matched"] / max(1, span["total"]),
                    "delta_pp": 100 * (span["matched"] / max(1, span["total"]) - base["matched"] / max(1, base["total"])),
                    "baseline_exact_calls": base["exact"], "span_exact_calls": span["exact"],
                    "reconstruction_exact": sum(r["exact"] for r in rec) / max(1, len(rec)),
                    "reconstruction_byte_prefix": sum(r["prefix"] for r in rec) / max(1, sum(r["target_len"] for r in rec)),
                    "avg_steps": sum(r["steps"] for r in rec) / max(1, len(rec)),
                    "avg_target_bytes": sum(r["target_len"] for r in rec) / max(1, len(rec)),
                    "grammar": grammar_metrics(arrays),
                    "per_row": [dict({k: r[k] for k in ("name", "exact", "prefix", "steps", "target_len")},
                                     recon=r["recon"][:60].decode("utf-8", "replace"),
                                     target=(r["target"].decode("utf-8", "replace")
                                             if isinstance(r["target"], bytes)
                                             else r["target"])[:60]) for r in rec],
                }
            else:
                n = len(rec)
                base_em = sum(C.em(r["target"], r["gold"]) for r in rec) / max(1, n)
                span_em = sum(C.em(r["recon"].decode("utf-8", "replace"), r["gold"]) for r in rec) / max(1, n)
                out["lme"] = {
                    "rows": n, "baseline_em": base_em, "span_em": span_em,
                    "delta_pp": 100 * (span_em - base_em),
                    "reconstruction_exact": sum(r["exact"] for r in rec) / max(1, n),
                    "reconstruction_byte_prefix": sum(r["prefix"] for r in rec) / max(1, sum(r["target_len"] for r in rec)),
                    "avg_steps": sum(r["steps"] for r in rec) / max(1, n),
                    "avg_target_bytes": sum(r["target_len"] for r in rec) / max(1, n),
                    "grammar": grammar_metrics(arrays),
                }

    # The candidate is killed unless BFCL argument EM improves by at least
    # 2pp over the byte decoder (finding 09, prediction 3).
    out["kill"] = bool(out.get("bfcl", {}).get("delta_pp", 0) < 2.0) if "bfcl" in out else None
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
